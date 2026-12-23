"""Compare all three complete runs on the same ordered test records."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rnn-run', type=Path, default=root / 'results/rnn')
    parser.add_argument('--scratch-run', type=Path, default=root / 'results/transformer_scratch')
    parser.add_argument('--sft-run', type=Path, default=root / 'results/minimind2_sft')
    parser.add_argument('--output', type=Path, default=root / 'results/comparison')
    args = parser.parse_args()
    runs = [args.rnn_run, args.scratch_run, args.sft_run]
    names = ['rnn', 'transformer_scratch', 'minimind2_sft']
    labels = ['RNN', 'Scratch Transformer', 'MiniMind2 SFT']
    metrics = [read(run / 'evaluation/metrics.json') for run in runs]
    records = [read(run / 'evaluation/predictions.json') for run in runs]
    for metric, rows in zip(metrics, records):
        if not metric['full_test'] or len(rows) != metric['test_examples']:
            raise ValueError('All runs must contain complete test evaluation.')
        if [(r['id'], r['input'], r['reference']) for r in rows] != [
                (r['id'], r['input'], r['reference']) for r in records[0]]:
            raise ValueError('Test IDs, inputs, references or order differ.')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paired = [dict(id=rows[0]['id'], input=rows[0]['input'], reference=rows[0]['reference'],
                   **{name: row['prediction'] for name, row in zip(names, rows)}) for rows in zip(*records)]
    summaries = [dict(metric, model=name) for name, metric in zip(names, metrics)]
    fields = ['model', 'parameters', 'test_examples', 'bleu', 'chrf', 'exact_match_percent',
              'unseen_source_examples', 'unseen_source_bleu', 'unseen_source_chrf']
    for filename, rows, columns in [('metrics.csv', summaries, fields),
            ('all_translations.csv', paired, list(paired[0])), ('examples.csv', paired[:10], list(paired[0]))]:
        with (output / filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    (output / 'metrics.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
    colors = ['steelblue', 'seagreen', 'coral']
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key in zip(axes, ['bleu', 'chrf']):
        values = [m[key] for m in metrics]
        bars = axis.bar(['RNN', 'Scratch\nTransformer', 'MiniMind2\nSFT'], values, color=colors)
        axis.bar_label(bars, fmt='%.2f', padding=3)
        axis.set(title=key.upper(), ylabel='Score', ylim=(0, 36))
    figure.tight_layout()
    figure.savefig(output / 'scores.png', dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for axis, name, run, color in zip(axes, labels, runs, colors):
        history = read(run / 'history.json')
        axis.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], color=color)
        axis.set(title=name, xlabel='Epoch', ylabel='NLL per target token')
    figure.tight_layout()
    figure.savefig(output / 'training_loss.png', dpi=180)
    plt.close(figure)
    (output / 'README.txt').write_text(
        'All three models use the same ordered test pairs. BLEU and chrF are comparable.\n'
        'Per-token NLL uses BPE 4000 for the scratch models and BPE 6400 for SFT.\n'
        'Model sizes, pretraining and training schedules differ.\n'
        'examples.csv contains the first ten test rows without selection.\n', encoding='utf-8')
    print('Compared complete aligned runs:', output)


if __name__ == '__main__':
    main()
