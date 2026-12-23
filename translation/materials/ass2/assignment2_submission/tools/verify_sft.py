"""CPU integration check with the actual pretrained model; never a scored run."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nmt.data import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', default='pretrained/pretrain_512.pth')
    p.add_argument('--baseline-data', default='data/prepared/bpe')
    a = p.parse_args()
    def run(*args):
        subprocess.run([sys.executable, '-m', *map(str, args)], check=True, cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix='sft-check-') as temporary:
        root = Path(temporary)
        baseline = root / 'baseline'
        metadata = read_json(Path(a.baseline_data) / 'metadata.json')
        for split, count in [('train', 16), ('test', 4)]:
            write_json(baseline / f'{split}.json', read_json(Path(a.baseline_data) / f'{split}.json')[:count])
            metadata[split] = count
        metadata.update(total=20, note='Integration check only; not assignment results.')
        write_json(baseline / 'metadata.json', metadata)
        data = root / 'data'
        run('nmt.sft_data', '--baseline-data', baseline, '--output', data)
        common = ['--weights', str(Path(a.weights).resolve()), '--data-dir', str(data),
                  '--epochs', '2', '--batch-size', '8', '--save-every', '1', '--device', 'cpu']
        run('nmt.sft_train', *common, '--run-dir', root / 'full')
        run('nmt.sft_train', *common, '--run-dir', root / 'resumed', '--max-steps', '1')
        run('nmt.sft_train', *common, '--run-dir', root / 'resumed', '--resume')
        full = torch.load(root / 'full/final.pt', map_location='cpu', weights_only=False)
        resumed = torch.load(root / 'resumed/final.pt', map_location='cpu', weights_only=False)
        for key, value in full['model_state'].items():
            torch.testing.assert_close(value, resumed['model_state'][key], atol=0, rtol=0)
        assert [r['train_loss'] for r in full['history']] == [r['train_loss'] for r in resumed['history']]
        evaluation = ['nmt.sft_evaluate', '--checkpoint', str(root / 'resumed/final.pt'),
                      '--data-dir', str(data), '--output', str(root / 'evaluation'), '--device', 'cpu',
                      '--limit', '2', '--max-new-tokens', '8', '--attention-examples', '1']
        run(*evaluation)
        first = read_json(root / 'evaluation/progress.json')
        run(*evaluation)
        assert first == read_json(root / 'evaluation/progress.json')
        assert len(list((root / 'evaluation/attention').glob('*.npy'))) == 8
        assert len(first['results']) == 2
        print('PASS: actual weights load strictly; CPU resume is bitwise identical; evaluation reuses saved predictions; all 8 layers plotted.')


if __name__ == '__main__':
    main()
