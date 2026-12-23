"""Reuse the original split and encode it with the frozen MiniMind2 tokenizer."""
import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence

from .data import read_json, write_json

TOKENIZER_SHA = 'd98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4'
WEIGHT_SHA = 'd6b9868ae7626cf14eea85fd4c94a90ba2a92f065ab308fe80ff42c691f91dba'
WEIGHT_URL = ('https://huggingface.co/jingyaogong/MiniMind2-Pytorch/resolve/'
              '5a8310e48041044afb85ebee03edf133916f1851/pretrain_512.pth')
TOKENIZER_PATH = Path(__file__).resolve().parents[1] / 'third_party/minimind2/tokenizer.json'
PREFIX = '<|im_start|>user\nTranslate the following English sentence into Chinese. Output only the translation.\nEnglish: '
SUFFIX = '\n<|im_end|>\n<|im_start|>assistant\n'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tokenizer_at(path=TOKENIZER_PATH):
    if sha256(path) != TOKENIZER_SHA:
        raise ValueError('This tokenizer does not match the pinned MiniMind2 vocabulary.')
    return Tokenizer.from_file(str(path))


def encode_row(row, tokenizer):
    # Encode prompt components separately so the English attention span is exact.
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False).ids
    source = tokenizer.encode(row['en'], add_special_tokens=False).ids
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False).ids
    target = tokenizer.encode(row['zh'], add_special_tokens=False).ids + [2]
    prompt = prefix + source + suffix
    if max(prompt + target) >= 6400 or len(prompt + target) > 32768:
        raise ValueError('Invalid token ID or context overflow; no examples are discarded.')
    return dict(id=row['id'], en=row['en'], zh=row['zh'], prompt=prompt, target=target,
                source_start=len(prefix), source_end=len(prefix) + len(source))


def collate_sft(rows):
    full = [r['prompt'] + r['target'] for r in rows]
    # Logit at the last prompt position predicts the FIRST Chinese token.
    labels = [[-100] * (len(r['prompt']) - 1) + r['target'] for r in rows]
    def pad(items, value):
        return pad_sequence([torch.tensor(x, dtype=torch.long) for x in items],
                            batch_first=True, padding_value=value)
    # Right padding needs no key mask: valid causal queries cannot attend to it.
    return pad([x[:-1] for x in full], 0), pad(labels, -100)


def prepare(baseline, output):
    baseline, output = Path(baseline), Path(output)
    origin = read_json(baseline / 'metadata.json')
    identity = dict(baseline_metadata=origin, tokenizer_sha256=TOKENIZER_SHA,
                    prefix=PREFIX, suffix=SUFFIX,
                    split_hashes={s: sha256(baseline / f'{s}.json') for s in ['train', 'test']})
    if output.exists() and any(output.iterdir()):
        previous = read_json(output / 'metadata.json')
        if previous['identity'] != identity:
            raise ValueError('Existing SFT data differs. Choose a new output directory.')
        for split in ['train', 'test']:
            if sha256(output / f'{split}.json') != previous['encoded_hashes'][split]:
                raise ValueError('Existing encoded data was modified.')
        print('Reusing verified SFT data:', output)
        return
    tokenizer = tokenizer_at()
    lengths = []
    counts = {}
    ids = set()
    for split in ['train', 'test']:
        rows = read_json(baseline / f'{split}.json')
        assert len(rows) == origin[split]
        encoded = [encode_row(r, tokenizer) for r in rows]
        for row in encoded:
            if row['id'] in ids:
                raise ValueError('Duplicate row ID across the saved splits.')
            ids.add(row['id'])
            lengths.append(len(row['prompt']) + len(row['target']))
        write_json(output / f'{split}.json', encoded)
        counts[split] = len(encoded)
    write_json(output / 'metadata.json', dict(identity=identity, counts=counts,
        max_sequence_tokens=max(lengths), truncation=False,
        encoded_hashes={s: sha256(output / f'{s}.json') for s in ['train', 'test']}))
    print('Encoded all original rows:', counts, '; max length:', max(lengths))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-data', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    prepare(a.baseline_data, a.output)
