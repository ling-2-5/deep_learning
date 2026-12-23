"""Behavioral checks for pretrained compatibility, causal decoding and labels."""
import ast
import math
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from nmt.minimind2 import Config, MiniMind2
from nmt.sft_data import TOKENIZER_PATH, collate_sft, encode_row, tokenizer_at


class SFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tiny(self):
        return MiniMind2(Config(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64)).eval()

    def test_prompt_mask_and_padding(self):
        tokenizer = tokenizer_at()
        rows = [encode_row(dict(id=i, en=en, zh=zh), tokenizer) for i, (en, zh) in enumerate(
            [('Hi.', '\u4f60\u597d\u3002'), ('This sentence is longer.', '\u8fd9\u4e2a\u53e5\u5b50\u6bd4\u8f83\u957f\u3002')])]
        ids, labels = collate_sft(rows)
        for i, row in enumerate(rows):
            first = len(row['prompt']) - 1
            self.assertTrue(labels[i, :first].eq(-100).all())
            self.assertEqual(labels[i, first:first + len(row['target'])].tolist(), row['target'])
            self.assertTrue(labels[i, first + len(row['target']):].eq(-100).all())
            source = row['prompt'][row['source_start']:row['source_end']]
            self.assertEqual(tokenizer.decode(source), row['en'])
        self.assertEqual(tokenizer.token_to_id('<|im_end|>'), 2)

    def test_cached_decode_and_causality(self):
        model = self.tiny()
        ids = torch.randint(3, 128, (1, 9))
        with torch.no_grad():
            logits, _, attentions = model(ids, capture=True)
            fast, _, _ = model(ids)
            torch.testing.assert_close(logits, fast, atol=2e-5, rtol=2e-5)
            _, cache, _ = model(ids[:, :5])
            tail, _, _ = model(ids[:, 5:], past=cache)
            torch.testing.assert_close(logits[:, 5:], tail, atol=2e-5, rtol=2e-5)
            _, cache, _ = model(ids[:, :-1])
            last, _, _ = model(ids[:, -1:], past=cache)
            torch.testing.assert_close(logits[:, -1:], last, atol=2e-5, rtol=2e-5)
            altered = ids.clone()
            altered[:, 5:] = 1
            changed, _, _ = model(altered)
            torch.testing.assert_close(logits[:, :5], changed[:, :5], atol=2e-5, rtol=2e-5)
            for attention in attentions:
                self.assertEqual(attention.triu(1).abs().max().item(), 0)

    def test_upstream_numerical_parity(self):
        # Run the original dense model classes without installing Transformers.
        # Only its config/output wrappers are substituted; math is unmodified.
        path = TOKENIZER_PATH.parent / 'model_minimind.py'
        parsed = ast.parse(path.read_text(encoding='utf-8'))
        names = {'RMSNorm', 'precompute_freqs_cis', 'apply_rotary_pos_emb', 'repeat_kv',
                 'Attention', 'FeedForward', 'MiniMindBlock', 'MiniMindModel', 'MiniMindForCausalLM'}
        tree = ast.Module(body=[node for node in parsed.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                               and node.name in names], type_ignores=[])
        class Wrapper(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
        class Output(dict):
            pass
        namespace = dict(torch=torch, nn=nn, F=F, math=math, Optional=Optional, Tuple=Tuple,
            List=List, Union=Union, MiniMindConfig=object, PreTrainedModel=Wrapper,
            GenerationMixin=type('Mixin', (), {}), CausalLMOutputWithPast=Output,
            ACT2FN={'silu': F.silu}, MOEFeedForward=type('UnusedMOE', (), {}))
        exec(compile(tree, str(path), 'exec'), namespace)
        model = self.tiny()
        c = SimpleNamespace(**model.config_dict(), dropout=0., flash_attn=True,
                            rope_scaling=None, use_moe=False, hidden_act='silu')
        reference = namespace['MiniMindForCausalLM'](c).eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            ids = torch.randint(3, 128, (2, 11))
            expected = reference(ids)['logits']
            actual, _, _ = model(ids)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_all_parameters_receive_updates(self):
        model = self.tiny().train()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ids = torch.randint(3, 128, (2, 12))
        logits, _, _ = model(ids)
        F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
        optimizer.step()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertFalse(torch.equal(before[name], p), name)

    def test_comparison_requires_matching_full_test_results(self):
        from nmt.data import write_json
        from nmt.sft_compare import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [root / 'rnn', root / 'sft']
            record = dict(id=7, input='Hi.', reference='\u4f60\u597d\u3002', prediction='\u4f60\u597d\u3002')
            metric = dict(model='fixture', full_test=True, parameters=1, test_examples=1,
                          bleu=1., chrf=2., exact_match_percent=100.)
            for run in runs:
                write_json(run / 'evaluation/metrics.json', metric)
                write_json(run / 'evaluation/predictions.json', [record])
                write_json(run / 'history.json', [dict(epoch=1, train_loss=2.)])
            argv = ['compare', '--rnn-run', str(runs[0]), '--sft-run', str(runs[1]),
                    '--output', str(root / 'comparison')]
            with patch.object(sys, 'argv', argv):
                main()
                self.assertNotIn('test_nll', (root / 'comparison/metrics.csv').read_text())
                write_json(runs[1] / 'evaluation/predictions.json', [dict(record, id=8)])
                with self.assertRaises(ValueError):
                    main()
                write_json(runs[1] / 'evaluation/metrics.json', dict(metric, full_test=False))
                with self.assertRaises(ValueError):
                    main()


if __name__ == '__main__':
    unittest.main()
