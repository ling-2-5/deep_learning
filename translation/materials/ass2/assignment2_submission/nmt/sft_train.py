"""Full-parameter translation SFT from verified MiniMind2 pretrained weights."""
import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import read_json, write_json
from .minimind2 import MiniMind2
from .sft_data import WEIGHT_SHA, collate_sft, sha256, tokenizer_at
from .train import atomic_save, plot_history, seed_all


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-steps', type=int, default=0, help='Pilot/interruption check only; 0 means complete training.')
    p.add_argument('--save-every', type=int, default=100)
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.lr, a.save_every) <= 0 or a.max_steps < 0:
        p.error('Training settings must be positive; max-steps must be nonnegative.')
    torch.set_num_threads(4)
    seed_all(a.seed)
    tokenizer_at()
    if sha256(a.weights) != WEIGHT_SHA:
        raise ValueError('Unexpected pretrained file. Expected the pinned pretrain_512.pth SHA256.')
    data, run = Path(a.data_dir), Path(a.run_dir)
    metadata = read_json(data / 'metadata.json')
    for split, expected in metadata['encoded_hashes'].items():
        if sha256(data / f'{split}.json') != expected:
            raise ValueError('Encoded data integrity check failed.')
    rows = read_json(data / 'train.json')  # Test examples never enter training.
    run.mkdir(parents=True, exist_ok=True)
    last = run / 'last.pt'
    if any(run.iterdir()) and not a.resume:
        raise FileExistsError('Run directory is not empty. Use --resume or a new directory.')
    if a.resume and not last.exists():
        raise FileNotFoundError(last)
    model = MiniMind2()
    initial = torch.load(a.weights, map_location='cpu', weights_only=True)
    if not torch.equal(initial['model.embed_tokens.weight'], initial['lm_head.weight']):
        raise ValueError('Pretrained embedding/head tying differs.')
    model.load_state_dict(initial, strict=True)  # Never silently randomize unmatched layers.
    del initial
    model.to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    amp = a.device.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    config = dict(model='minimind2_sft', architecture=model.config_dict(), epochs=a.epochs,
                  batch_size=a.batch_size, lr=a.lr, seed=a.seed, weight_decay=.01,
                  warmup_fraction=.05, gradient_clip=1.0, amp=amp,
                  pretrained_sha256=WEIGHT_SHA, full_parameter_sft=True)
    epoch, position, steps, loss_total, token_total, elapsed = 0, 0, 0, 0., 0, 0.
    history = []
    if a.resume:
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['config'] != config or saved['metadata'] != metadata:
            raise ValueError('Resume settings/data changed. Use the same settings or a new run.')
        model.load_state_dict(saved['model_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        epoch, position, steps = saved['epoch'], saved['position'], saved['steps']
        loss_total, token_total = saved['loss_total'], saved['token_total']
        elapsed, history = saved['elapsed'], saved['history']
        torch.set_rng_state(saved['rng'])
        if amp and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    write_json(run / 'config.json', config)
    write_json(run / 'environment.json', dict(torch=torch.__version__, device=a.device,
        hardware=torch.cuda.get_device_name() if amp else 'CPU',
        parameters=sum(x.numel() for x in model.parameters())))
    batches = math.ceil(len(rows) / a.batch_size)
    total_steps = batches * a.epochs
    warmup = max(1, round(total_steps * .05))
    start = time.perf_counter()

    if a.max_steps and steps >= a.max_steps and epoch < a.epochs:
        print('Requested pilot step limit is already reached.')
        return

    def save(path):
        atomic_save(dict(config=config, metadata=metadata, model_state=model.state_dict(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
            position=position, steps=steps, loss_total=loss_total, token_total=token_total,
            elapsed=elapsed + time.perf_counter() - start, history=history,
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if amp else None), path)

    model.train()
    while epoch < a.epochs:
        # Epoch-local permutation makes the next unseen batch exactly resumable.
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(a.seed + epoch)).tolist()
        progress = tqdm(range(position, len(rows), a.batch_size), desc=f'SFT epoch {epoch + 1}/{a.epochs}')
        for offset in progress:
            batch = [rows[i] for i in order[offset:offset + a.batch_size]]
            ids, labels = [x.to(a.device) for x in collate_sft(batch)]
            fraction = (steps + 1) / warmup if steps < warmup else .5 * (
                1 + math.cos(math.pi * (steps - warmup) / max(1, total_steps - warmup)))
            optimizer.param_groups[0]['lr'] = a.lr * fraction
            for retry in range(8):
                optimizer.zero_grad(set_to_none=True)
                context = torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext()
                with context:
                    logits, _, _ = model(ids)
                    summed = F.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                             ignore_index=-100, reduction='sum')
                    count = labels.ne(-100).sum()
                    loss = summed / count
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss; resume from the last good checkpoint.')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    break
                # Retry skipped AMP updates with a reduced scale, without advancing the sampler.
            else:
                save(last)
                raise FloatingPointError('Repeated AMP overflow; a resumable checkpoint was saved.')
            loss_total += summed.item()
            token_total += count.item()
            position = min(offset + a.batch_size, len(rows))
            steps += 1
            progress.set_postfix(nll=f'{loss_total / token_total:.3f}')
            if steps % a.save_every == 0:
                save(last)
            if a.max_steps and steps >= a.max_steps and position < len(rows):
                save(last)
                print('Pilot/interruption checkpoint saved; this is not a completed experiment.')
                return
        history.append(dict(epoch=epoch + 1, train_loss=loss_total / token_total,
                            elapsed_seconds=elapsed + time.perf_counter() - start, steps=steps))
        epoch, position, loss_total, token_total = epoch + 1, 0, 0., 0
        write_json(run / 'history.json', history)
        plot_history(history, run / 'loss.png')
        save(last)
        if a.max_steps and steps >= a.max_steps and epoch < a.epochs:
            return
    save(run / 'final.pt')
    print('Finished SFT:', run / 'final.pt', '; elapsed seconds:', elapsed + time.perf_counter() - start)


if __name__ == '__main__':
    main()
