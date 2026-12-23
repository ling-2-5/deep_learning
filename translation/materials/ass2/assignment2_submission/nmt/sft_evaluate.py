"""Resumable held-out decoding and all-layer attention for MiniMind2 SFT."""
import argparse
import csv
import os
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import sacrebleu
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import read_json, write_json
from .evaluate import heatmap
from .minimind2 import Config, MiniMind2
from .sft_data import WEIGHT_SHA, collate_sft, sha256, tokenizer_at


def save_progress(path, value):
    temporary = path.with_suffix('.tmp')
    write_json(temporary, value)
    os.replace(temporary, path)


def token_labels(tokenizer, ids):
    labels = []
    for token in ids:
        decoded = tokenizer.decode([token], skip_special_tokens=False)
        labels.append(f't{token}' if '\ufffd' in decoded else decoded.replace(' ', '·').replace('\n', '\\n'))
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--limit', type=int, default=0, help='Smoke test only; 0 evaluates the full test set.')
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--attention-examples', type=int, default=3)
    a = p.parse_args()
    if a.limit < 0 or a.attention_examples < 0 or a.max_new_tokens < 1:
        p.error('Invalid limit, attention count or generation cap.')
    torch.set_num_threads(4)
    output, data = Path(a.output), Path(a.data_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    metadata = read_json(data / 'metadata.json')
    if checkpoint['metadata'] != metadata:
        raise ValueError('Checkpoint and encoded data differ.')
    if not a.limit and checkpoint['epoch'] != checkpoint['config']['epochs']:
        raise ValueError('Full evaluation requires completed training, not a pilot checkpoint.')
    for split, expected in metadata['encoded_hashes'].items():
        if sha256(data / f'{split}.json') != expected:
            raise ValueError('Encoded data integrity check failed.')
    model = MiniMind2(Config(**checkpoint['config']['architecture']))
    model.load_state_dict(checkpoint['model_state'], strict=True)
    del checkpoint
    model.to(a.device).eval()
    tokenizer = tokenizer_at()
    all_rows = read_json(data / 'test.json')
    rows = all_rows[:a.limit] if a.limit else all_rows
    train_sources = {r['en'] for r in read_json(data / 'train.json')}
    identity = dict(checkpoint_sha256=sha256(a.checkpoint), data_metadata=metadata,
                    limit=a.limit, cap=a.max_new_tokens, device_type=a.device.split(':')[0])
    state_path = output / 'progress.json'
    state = dict(identity=identity, results=[])
    if state_path.exists():
        state = read_json(state_path)
        if state['identity'] != identity:
            raise ValueError('Evaluation settings/checkpoint changed. Choose a new output directory.')
    results = state['results']
    if len(results) > len(rows) or [r['id'] for r in results] != [r['id'] for r in rows[:len(results)]]:
        raise ValueError('Saved evaluation order differs.')
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei']:
        if font in available:
            plt.rcParams['font.sans-serif'] = [font, 'DejaVu Sans']
            break
    amp = torch.autocast('cuda', dtype=torch.float16) if a.device.startswith('cuda') else nullcontext()
    with torch.inference_mode(), amp:
        for row in tqdm(rows[len(results):], desc=f'Test decoding ({len(results)} already saved)'):
            ids, labels = collate_sft([row])
            logits, _, _ = model(ids.to(a.device))
            nll_sum = F.cross_entropy(logits.flatten(0, 1), labels.to(a.device).flatten(),
                                      ignore_index=-100, reduction='sum').item()
            generated = model.generate(torch.tensor([row['prompt']], device=a.device), a.max_new_tokens)
            results.append(dict(id=row['id'], input=row['en'], reference=row['zh'],
                prediction=tokenizer.decode(generated, skip_special_tokens=True).strip(),
                source_seen_in_train=row['en'] in train_sources, generated_ids=generated,
                ended_with_eos=generated[-1] == 2, nll_sum=nll_sum, target_tokens=len(row['target'])))
            # Durable batches bound repeated work after a Colab disconnection.
            if len(results) % 10 == 0:
                save_progress(state_path, state)
        save_progress(state_path, state)
        # Replay generated tokens to collect the attention that predicted them.
        preferred = [19, 33, 40]
        selected = sorted(rows, key=lambda r: (r['id'] not in preferred, len(r['prompt']) + len(r['target']), r['id']))[:a.attention_examples]
        lookup = {r['id']: r for r in results}
        folder = output / 'attention'
        folder.mkdir(exist_ok=True)
        for row in selected:
            generated = lookup[row['id']]['generated_ids']
            replay = row['prompt'] + generated[:-1]
            _, _, attentions = model(torch.tensor([replay], device=a.device), capture=True)
            source_ids = row['prompt'][row['source_start']:row['source_end']]
            xlabels, ylabels = token_labels(tokenizer, source_ids), token_labels(tokenizer, generated)
            write_json(folder / f'{row["id"]}_tokens.json', dict(source_ids=source_ids,
                predicted_ids=generated, source_tokens=xlabels, predicted_tokens=ylabels))
            start = len(row['prompt']) - 1
            for layer, attention in enumerate(attentions, 1):
                # Average heads, then slice source columns without renormalizing.
                matrix = attention[0, start:start + len(generated), row['source_start']:row['source_end']].float().cpu().numpy()
                stem = folder / f'{row["id"]}_layer_{layer}'
                np.save(str(stem) + '.npy', matrix)
                heatmap(matrix, xlabels, ylabels,
                    f'MiniMind2 SFT layer {layer}: head mean\nEnglish source slice, not renormalized', str(stem) + '.png')
    predictions, references = [r['prediction'] for r in results], [r['reference'] for r in results]
    bleu, chrf = sacrebleu.metrics.BLEU(tokenize='zh'), sacrebleu.metrics.CHRF()
    metrics = dict(model='minimind2_sft', full_test=not bool(a.limit), test_examples=len(results),
        parameters=sum(x.numel() for x in model.parameters()), bleu=bleu.corpus_score(predictions, [references]).score,
        chrf=chrf.corpus_score(predictions, [references]).score,
        bleu_signature=str(bleu.get_signature()), chrf_signature=str(chrf.get_signature()),
        test_nll=sum(r['nll_sum'] for r in results) / sum(r['target_tokens'] for r in results),
        nll_note='MiniMind2 tokenizer; not directly comparable with the RNN BPE NLL.',
        exact_match_percent=100 * sum(p == r for p, r in zip(predictions, references)) / len(results),
        outputs_without_eos=sum(not r['ended_with_eos'] for r in results),
        max_new_tokens=a.max_new_tokens, decoding='greedy; no reference tokens used',
        pretrained_sha256=WEIGHT_SHA, checkpoint_sha256=identity['checkpoint_sha256'], evaluation_identity=identity)
    unseen = [r for r in results if not r['source_seen_in_train']]
    if unseen:
        metrics.update(unseen_source_examples=len(unseen),
            unseen_source_bleu=bleu.corpus_score([r['prediction'] for r in unseen], [[r['reference'] for r in unseen]]).score,
            unseen_source_chrf=chrf.corpus_score([r['prediction'] for r in unseen], [[r['reference'] for r in unseen]]).score)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'predictions.json', results)
    for name, subset in [('predictions.csv', results), ('examples.csv', results[:10])]:
        with (output / name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['id', 'input', 'reference', 'prediction'], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(subset)
    print({k: metrics[k] for k in ['test_examples', 'full_test', 'bleu', 'chrf', 'test_nll']})


if __name__ == '__main__':
    main()
