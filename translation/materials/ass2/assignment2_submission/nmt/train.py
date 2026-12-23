"""Train either model; last.pt resumes optimizer, scheduler, scaler and RNG state."""
import argparse
import csv
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import PAD, TranslationDataset, collate, read_json, write_json
from .models import build_model


def seed_all(seed):
    # Seed all RNGs and favor reproducible CUDA behavior.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def atomic_save(value, path):
    # Write a temporary file before replacing the existing checkpoint.
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def loss_sum(model, batch, kind):
    # Return summed target loss and token count, excluding PAD and prompt labels.
    if kind == 'rnn':
        logits = model(batch['src'], batch['tgt'])
        labels = batch['tgt'].masked_fill(batch['tgt'].eq(PAD), -100)
    else:
        logits, _ = model(batch['lm_input'])
        labels = batch['lm_labels']
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100,
                           reduction='sum'), labels.ne(-100).sum()


def plot_history(history, destination):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], marker='o')
    ax.set(xlabel='Epoch', ylabel='Training NLL per target token', title='Training loss')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['rnn', 'transformer'], required=True)
    p.add_argument('--data-dir', default='data/prepared/bpe')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=100, help='Checkpoint every N optimizer steps; 0 disables mid-epoch saves.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp', action='store_true', help='CUDA float16 with gradient scaling.')
    p.add_argument('--max-steps', type=int, default=0, help='Stop cleanly for a smoke test or session limit; 0 means all.')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        p.error('epochs, batch-size and lr must be positive')
    seed_all(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    data_dir, run = Path(args.data_dir), Path(args.run_dir)
    metadata = read_json(data_dir / 'metadata.json')
    config = dict(model=args.model, vocab_size=metadata['vocab_size'], hidden=args.hidden,
                  layers=args.layers, heads=args.heads, dropout=args.dropout)
    settings = vars(args).copy()
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        previous = checkpoint['settings']
        # Keep resume settings fixed to preserve the schedule and batch order.
        for key in ['model', 'epochs', 'batch_size', 'hidden', 'layers', 'heads', 'dropout', 'lr', 'seed', 'amp']:
            if settings[key] != previous[key]:
                raise ValueError(f'Resume requires the original --{key.replace("_", "-")}: {previous[key]}')
        if metadata != checkpoint['metadata']:
            raise ValueError('Dataset metadata differs from the checkpoint.')
        config = checkpoint['config']
    elif run.exists() and any(run.iterdir()):
        raise FileExistsError(f'{run} is not empty. Use --resume or a new run directory.')
    run.mkdir(parents=True, exist_ok=True)
    dataset = TranslationDataset(data_dir / 'train.json')
    model = build_model(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(dataset) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.05))
    def multiplier(step):
        # Use 5% linear warmup, then cosine decay to 10% of the initial LR.
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    amp = args.amp and str(args.device).startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    history, epoch, next_batch, step = [], 0, 0, 0
    running_loss, running_tokens, elapsed = 0.0, 0, 0.0
    if checkpoint:
        # Restore optimizer, progress and RNG states as well as model weights.
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, epoch, next_batch, step = (checkpoint[k] for k in ['history', 'epoch', 'next_batch', 'step'])
        running_loss, running_tokens, elapsed = (checkpoint[k] for k in ['running_loss', 'running_tokens', 'elapsed'])
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if torch.cuda.is_available() and checkpoint['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    write_json(run / 'config.json', dict(config=config, settings=settings, metadata=metadata,
               parameters=sum(p.numel() for p in model.parameters()), torch_version=torch.__version__,
               device=torch.cuda.get_device_name() if str(args.device).startswith('cuda') else 'cpu'))
    print(f'{args.model}: {sum(p.numel() for p in model.parameters()):,} parameters; {len(dataset):,} training pairs', flush=True)
    started = time.monotonic()
    def save():
        # Save partial-epoch loss totals and the next batch position.
        atomic_save(dict(config=config, settings=settings, metadata=metadata, model_state=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         history=history, epoch=epoch, next_batch=next_batch, step=step,
                         running_loss=running_loss, running_tokens=running_tokens,
                         elapsed=elapsed + time.monotonic() - started,
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), run / 'last.pt')
    while epoch < args.epochs:
        # Use separate generators so resumed loading does not consume dropout RNG state.
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        remaining = order[next_batch * args.batch_size:]  # Skip batches already completed at the checkpoint.
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=remaining, collate_fn=collate,
                            num_workers=0, generator=torch.Generator().manual_seed(args.seed + epoch))
        model.train()
        for batch in tqdm(loader, desc=f'Epoch {epoch + 1}/{args.epochs}', initial=next_batch, total=steps_per_epoch):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext():
                summed, count = loss_sum(model, batch, args.model)
                loss = summed / count  # Average over valid target tokens, excluding padding.
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; retry with AMP disabled or smaller LR.')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # Unscale gradients before clipping.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                # Do not advance the LR schedule when AMP skips an overflowing update.
                scheduler.step()
            running_loss += summed.item()
            running_tokens += count.item()
            step += 1
            next_batch += 1
            if args.save_every and step % args.save_every == 0:
                save()
            if args.max_steps and step >= args.max_steps:
                save()
                print('Stopped at requested step; use the same command with --resume to continue.', flush=True)
                return
        history.append(dict(epoch=epoch + 1, train_loss=running_loss / running_tokens,
                            lr=optimizer.param_groups[0]['lr'], elapsed_seconds=elapsed + time.monotonic() - started))
        print(history[-1], flush=True)
        epoch, next_batch, running_loss, running_tokens = epoch + 1, 0, 0.0, 0
        save()
        write_json(run / 'history.json', history)
        with (run / 'history.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, run / 'loss.png')
    # Use the final epoch without selecting checkpoints on the test set.
    atomic_save(dict(config=config, metadata=metadata, model_state=model.state_dict(),
                     completed_epochs=epoch), run / 'final.pt')
    print(f'Complete: {run / "final.pt"}', flush=True)


if __name__ == '__main__':
    main()
