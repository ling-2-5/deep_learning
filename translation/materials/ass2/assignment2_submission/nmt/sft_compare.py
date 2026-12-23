"""Pair the existing RNN results with genuine MiniMind2 SFT results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .data import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rnn-run', required=True)
    p.add_argument('--sft-run', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    runs = [Path(a.rnn_run), Path(a.sft_run)]
    metrics = [read_json(run / 'evaluation/metrics.json') for run in runs]
    records = [read_json(run / 'evaluation/predictions.json') for run in runs]
    if not all(m['full_test'] for m in metrics):
        raise ValueError('Report comparison requires full held-out evaluation.')
    keys = lambda rows: [(r['id'], r['input'], r['reference']) for r in rows]
    if keys(records[0]) != keys(records[1]):
        raise ValueError('The models were not evaluated on the same ordered test examples.')
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    paired = [dict(id=r['id'], input=r['input'], reference=r['reference'],
        rnn=r['prediction'], minimind2_sft=s['prediction']) for r, s in zip(*records)]
    for name, rows in [('all_translations.csv', paired), ('examples.csv', paired[:10])]:
        with (output / name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fields = ['model', 'parameters', 'test_examples', 'bleu', 'chrf', 'exact_match_percent',
              'unseen_source_bleu', 'unseen_source_chrf']
    with (output / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(metrics)
    write_json(output / 'metrics.json', metrics)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ['bleu', 'chrf']):
        ax.bar(['RNN', 'MiniMind2 SFT'], [m[key] for m in metrics], color=['steelblue', 'coral'])
        ax.set(title=key.upper(), ylabel='Score (0–100)', ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(output / 'scores.png', dpi=180)
    plt.close(fig)
    # Different tokenizers give different NLL units: use separate loss panels.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, run in zip(axes, ['RNN: BPE 4000', 'MiniMind2 SFT: BPE 6400'], runs):
        history = read_json(run / 'history.json')
        ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], marker='o')
        ax.set(title=name, xlabel='Epoch', ylabel='NLL per target token')
    fig.tight_layout()
    fig.savefig(output / 'training_loss.png', dpi=180)
    plt.close(fig)
    write_json(output / 'comparison_notes.json', dict(
        note='BLEU and chrF are comparable; per-token NLL uses different tokenizers.',
        limitation='RNN is randomly initialized; MiniMind2 uses external pretraining and has more parameters. '
                   'This experiment does not isolate architecture alone.'))
    print('Saved paired results:', output)


if __name__ == '__main__':
    main()
