"""Full held-out evaluation, paired examples and autoregressive attention maps."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import sacrebleu
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import EOS, TranslationDataset, collate, read_json, write_json
from .models import build_model
from .train import loss_sum


def visible_tokens(tokenizer, ids):
    # Keep vocabulary spelling when a partial UTF-8 token cannot decode alone.
    labels = []
    for i in ids:
        decoded = tokenizer.decode([i], skip_special_tokens=False)
        labels.append(tokenizer.id_to_token(i) if '\ufffd' in decoded else decoded.replace(' ', '·'))
    return labels


def heatmap(matrix, xlabels, ylabels, title, path):
    # Crop only the preview; save full matrices separately as .npy files.
    height, width = min(50, matrix.shape[0]), min(60, matrix.shape[1])
    fig, ax = plt.subplots(figsize=(max(7, width * .22), max(4, height * .22)))
    im = ax.imshow(matrix[:height, :width], aspect='auto', cmap='viridis', vmin=0)
    ax.set_xticks(range(width), xlabels[:width], rotation=90, fontsize=7)
    ax.set_yticks(range(height), ylabels[:height], fontsize=7)
    ax.set(xlabel='English source tokens', ylabel='Predicted Chinese token (including EOS)')
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir', default='data/prepared/bpe')
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--attention-examples', type=int, default=3)
    p.add_argument('--font', help='Optional installed CJK font family for plots, e.g. Noto Sans CJK JP')
    p.add_argument('--limit', type=int, default=0, help='Smoke test only; 0 evaluates the full test set.')
    args = p.parse_args()
    if args.limit < 0 or args.attention_examples < 0:
        p.error('limit and attention-examples must be non-negative')
    if args.font:
        plt.rcParams['font.sans-serif'] = [args.font, 'DejaVu Sans']
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        for candidate in ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei']:
            if candidate in available:
                plt.rcParams['font.sans-serif'] = [candidate, 'DejaVu Sans']
                break
    torch.set_num_threads(4)
    output, data_dir = Path(args.output), Path(args.data_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['metadata'] != read_json(data_dir / 'metadata.json'):
        raise ValueError('Checkpoint and evaluation dataset metadata differ.')
    model = build_model(checkpoint['config']).to(args.device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    tokenizer = Tokenizer.from_file(str(data_dir / 'tokenizer.json'))
    dataset = TranslationDataset(data_dir / 'test.json')
    if args.limit:
        dataset.rows = dataset.rows[:args.limit]
    kind = checkpoint['config']['model']
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        # Compute teacher-forced NLL separately from reference-free generation below.
        for batch in DataLoader(dataset, batch_size=32, collate_fn=collate):
            summed, count = loss_sum(model, {k: v.to(args.device) for k, v in batch.items()}, kind)
            total_loss += summed.item()
            total_tokens += count.item()
    # Use one corpus-wide cap including EOS, not each reference length.
    cap = checkpoint['metadata']['max_target_tokens'] + 1
    results, truncated = [], 0
    train_sources = {r['en'] for r in read_json(data_dir / 'train.json')}
    # Select eligible examples by original ID so both models plot the same inputs.
    plot_ids = {r['id'] for r in sorted(dataset.rows, key=lambda r: (len(r['src']) + len(r['tgt']), r['id']))
                if 4 <= len(r['src']) <= 30 and 3 <= len(r['tgt']) <= 30}
    plot_ids = set(sorted(plot_ids)[:args.attention_examples])
    with torch.inference_mode():
        for row in tqdm(dataset.rows, desc='Autoregressive test decoding'):
            src = torch.tensor([row['src'] + [EOS]], device=args.device)
            capture = row['id'] in plot_ids
            predicted, attention = model.generate(src, cap, capture=capture)
            ids = predicted[0].tolist()
            terminated = EOS in ids
            if terminated:
                ids = ids[:ids.index(EOS) + 1]
            truncated += not terminated  # Count outputs that reach the cap without EOS.
            hypothesis = tokenizer.decode(ids).strip()
            results.append(dict(id=row['id'], input=row['en'], prediction=hypothesis,
                                reference=row['zh'], source_seen_in_train=row['en'] in train_sources,
                                reached_eos=terminated))
            if capture:
                folder = output / 'attention'
                folder.mkdir(exist_ok=True)
                xids = row['src'] + ([EOS] if kind == 'rnn' else [])
                write_json(folder / f'{row["id"]}_tokens.json', dict(source_ids=xids, predicted_ids=ids,
                    source_tokens=visible_tokens(tokenizer, xids), predicted_tokens=visible_tokens(tokenizer, ids)))
                for layer, weights in enumerate(attention):
                    matrix = weights[0, :len(ids)].float().cpu().numpy()  # Rows correspond to generated tokens.
                    stem = folder / f'{row["id"]}_layer_{layer + 1}'
                    np.save(str(stem) + '.npy', matrix)
                    title = f'{kind} layer {layer + 1}: generated-token attention'
                    if kind == 'transformer':
                        title += '\nHead mean; English source slice, not renormalized'
                    heatmap(matrix, visible_tokens(tokenizer, xids), visible_tokens(tokenizer, ids),
                            title, str(stem) + '.png')
    predictions = [r['prediction'] for r in results]
    references = [r['reference'] for r in results]
    bleu = sacrebleu.metrics.BLEU(tokenize='zh')  # Use Chinese tokenization for BLEU.
    chrf = sacrebleu.metrics.CHRF()
    bleu_score = bleu.corpus_score(predictions, [references]).score
    chrf_score = chrf.corpus_score(predictions, [references]).score
    metrics = dict(model=kind, test_examples=len(results), full_test=not bool(args.limit),
                   bleu=bleu_score, chrf=chrf_score, bleu_signature=str(bleu.get_signature()),
                   chrf_signature=str(chrf.get_signature()), test_nll=total_loss / total_tokens,
                   exact_match_percent=100 * sum(p == r for p, r in zip(predictions, references)) / len(results),
                   decoding='greedy; no reference tokens used', max_new_tokens=cap,
                   outputs_without_eos=truncated, parameters=sum(p.numel() for p in model.parameters()))
    # Also score test sources absent from training to assess generalization.
    unseen = [r for r in results if not r['source_seen_in_train']]
    if unseen:
        metrics['unseen_source_examples'] = len(unseen)
        metrics['unseen_source_bleu'] = bleu.corpus_score([r['prediction'] for r in unseen], [[r['reference'] for r in unseen]]).score
        metrics['unseen_source_chrf'] = chrf.corpus_score([r['prediction'] for r in unseen], [[r['reference'] for r in unseen]]).score
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'predictions.json', results)
    for name, records in [('predictions.csv', results), ('examples.csv', results[:max(10, args.attention_examples)])]:
        with (output / name).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(records)
    print(metrics)


if __name__ == '__main__':
    main()
