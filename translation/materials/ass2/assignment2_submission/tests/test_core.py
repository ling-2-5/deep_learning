"""Behavioral checks: target masking, causality, padding and learnability."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from nmt.data import BOS, EOS, PAD, SEP, collate, prepare, read_json
from nmt.models import MiniTranslator, RNNTranslator
from nmt.train import loss_sum


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_shift_and_supervision_mask(self):
        batch = collate([dict(src=[7, 8], tgt=[9, 10]), dict(src=[6], tgt=[11])])
        self.assertEqual(batch['lm_input'][0].tolist(), [BOS, 7, 8, SEP, 9, 10])
        self.assertEqual(batch['lm_labels'][0].tolist(), [-100, -100, -100, 9, 10, EOS])
        self.assertEqual(batch['lm_labels'][1].tolist(), [-100, -100, 11, EOS, -100, -100])

    def test_transformer_causality_and_attention(self):
        torch.manual_seed(7)
        model = MiniTranslator(24, hidden=16, layers=2, heads=2, dropout=0).eval()
        a = torch.tensor([[BOS, 6, SEP, 7, 8]])
        b = a.clone()
        b[0, 3:] = torch.tensor([13, 14])
        logits, maps = model(a, capture=True)
        other, _ = model(b)
        torch.testing.assert_close(logits[:, :3], other[:, :3], atol=1e-6, rtol=1e-5)
        fast, _ = model(a)
        torch.testing.assert_close(logits, fast, atol=1e-6, rtol=1e-5)
        for matrix in maps:
            self.assertEqual(matrix.triu(1).abs().sum().item(), 0)
            torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix.sum(-1)))

    def test_rnn_padding_does_not_change_translation(self):
        torch.manual_seed(7)
        model = RNNTranslator(24, hidden=16, dropout=0).eval()
        short = torch.tensor([[6, 7, EOS]])
        padded = torch.tensor([[6, 7, EOS, PAD, PAD], [8, 9, 10, 11, EOS]])
        target = torch.tensor([[12, EOS]])
        expected = model(short, target)
        actual = model(padded, target.repeat(2, 1))
        torch.testing.assert_close(expected[0], actual[0], atol=1e-6, rtol=1e-5)
        _, attention = model.generate(padded, 4, capture=True)
        self.assertEqual(attention[0][0, :, 3:].abs().sum().item(), 0)

    def test_tiny_translation_can_be_learned(self):
        rows = [dict(src=[6], tgt=[10]), dict(src=[7], tgt=[11])]
        batch = collate(rows)
        for kind, model in [('rnn', RNNTranslator(16, hidden=24, dropout=0)),
                            ('transformer', MiniTranslator(16, hidden=24, layers=2, heads=2, dropout=0))]:
            torch.manual_seed(3)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
            model.train()
            for _ in range(180):
                optimizer.zero_grad()
                summed, count = loss_sum(model, batch, kind)
                loss = summed / count
                loss.backward()
                optimizer.step()
            self.assertLess(loss.item(), 0.05, kind)
            model.eval()
            for row in rows:
                predicted, _ = model.generate(torch.tensor([row['src'] + [EOS]]), 4)
                self.assertEqual(predicted[0].tolist(), row['tgt'] + [EOS], kind)

    def test_preparation_preserves_rows_and_uses_train_only_bpe(self):
        from tokenizers import Tokenizer
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'cmn.txt'
            source.write_text('\n'.join(f'Example {i}.\t\u4e2d\u6587{i}\u3002\tcredit' for i in range(20)), encoding='utf-8')
            for name in ['a', 'b']:
                prepare(source, root / name, seed=42, vocab_size=300)
            train, test = read_json(root / 'a/train.json'), read_json(root / 'a/test.json')
            self.assertEqual((len(train), len(test)), (18, 2))
            self.assertFalse({r['id'] for r in train} & {r['id'] for r in test})
            self.assertEqual(train, read_json(root / 'b/train.json'))
            tokenizer = Tokenizer.from_file(str(root / 'a/tokenizer.json'))
            for row in train + test:
                self.assertEqual(tokenizer.decode(row['tgt']), row['zh'])


if __name__ == '__main__':
    unittest.main()
