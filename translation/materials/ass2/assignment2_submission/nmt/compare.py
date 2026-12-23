"""Combine two evaluation directories into report-ready tables and figures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .data import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rnn-run', default='runs/rnn')
    p.add_argument('--transformer-run', default='runs/transformer')
    p.add_argument('--output', default='runs/comparison')
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs = [Path(args.rnn_run), Path(args.transformer_run)]
    metrics = [read_json(run / 'evaluation/metrics.json') for run in runs]
    if not all(m['full_test'] for m in metrics):
        raise ValueError('Comparison for the report requires full test evaluation, without --limit.')
    records = [read_json(run / 'evaluation/predictions.json') for run in runs]
    # Verify IDs, inputs and references before pairing predictions.
    if [(r['id'], r['input'], r['reference']) for r in records[0]] != [(r['id'], r['input'], r['reference']) for r in records[1]]:
        raise ValueError('Both models must be evaluated on identical examples in identical order.')
    paired = [dict(id=a['id'], input=a['input'], reference=a['reference'],
                   rnn=a['prediction'], transformer=b['prediction']) for a, b in zip(*records)]
    write_json(output / 'metrics.json', metrics)
    for filename, rows in [('all_translations.csv', paired), ('examples.csv', paired[:10])]:
        # Show the first ten test examples without cherry-picking.
        with (output / filename).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fields = ['model', 'parameters', 'test_examples', 'bleu', 'chrf', 'test_nll', 'exact_match_percent']
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ['bleu', 'chrf']):
        ax.bar(['RNN', 'Transformer'], [m[key] for m in metrics], color=['steelblue', 'coral'])
        ax.set(title=key.upper(), ylabel='Score (0–100)', ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(output / 'scores.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, run in zip(['RNN', 'Transformer'], runs):
        history = read_json(run / 'history.json')
        ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], label=name)
    ax.set(xlabel='Epoch', ylabel='Training NLL per target token', title='Training loss comparison')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'loss_comparison.png', dpi=180)
    plt.close(fig)
    print(f'Comparison saved to {output}')


if __name__ == '__main__':
    main()
