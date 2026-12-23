"""CPU integration verification on 120 real rows, not an assignment result.

Checks interrupted/resumed training against uninterrupted training, then runs
full evaluation and comparison on a deliberately small disposable dataset.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    verification = root / 'artifacts/verification'
    verification.mkdir(parents=True, exist_ok=True)
    def run(*args):
        subprocess.run([sys.executable, '-u', *map(str, args)], cwd=root, check=True)
    with tempfile.TemporaryDirectory(dir=verification) as temporary:
        work = Path(temporary)
        rows = (root / 'data/raw/cmn.txt').read_text(encoding='utf-8').splitlines()[:120]
        (work / 'input.txt').write_text('\n'.join(rows), encoding='utf-8')
        run('-m', 'nmt.data', '--data', work / 'input.txt', '--output', work / 'data', '--vocab-size', 300)
        for kind in ['rnn', 'transformer']:
            base = ['-m', 'nmt.train', '--model', kind, '--data-dir', str(work / 'data'),
                    '--epochs', '2', '--hidden', '32', '--layers', '2', '--heads', '2',
                    '--batch-size', '16', '--save-every', '0', '--device', 'cpu']
            run(*base, '--run-dir', work / f'{kind}_continuous')
            run(*base, '--run-dir', work / kind, '--max-steps', '3')
            run(*base, '--run-dir', work / kind, '--resume')
            continuous = torch.load(work / f'{kind}_continuous/final.pt', weights_only=False)
            resumed = torch.load(work / kind / 'final.pt', weights_only=False)
            for name, expected in continuous['model_state'].items():
                torch.testing.assert_close(resumed['model_state'][name], expected, atol=0, rtol=0)
            run('-m', 'nmt.evaluate', '--checkpoint', work / kind / 'final.pt',
                '--data-dir', work / 'data', '--output', work / kind / 'evaluation',
                '--attention-examples', '1', '--device', 'cpu')
            result = json.loads((work / kind / 'evaluation/metrics.json').read_text())
            assert result['test_examples'] == 12 and result['full_test']
            assert list((work / kind / 'evaluation/attention').glob('*.npy'))
        run('-m', 'nmt.compare', '--rnn-run', work / 'rnn', '--transformer-run', work / 'transformer',
            '--output', work / 'comparison')
        assert (work / 'comparison/examples.csv').exists()
    print('PASS: both CPU pipelines; bitwise-identical resumed weights; evaluation; attention; paired comparison.')


if __name__ == '__main__':
    main()
