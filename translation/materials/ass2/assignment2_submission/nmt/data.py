"""Lossless Unicode preprocessing, reproducible splits, and shared byte BPE."""
import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

SPECIAL = ['[PAD]', '[UNK]', '[BOS]', '[EOS]', '[SEP]']
PAD, UNK, BOS, EOS, SEP = range(5)


def normalize(text):
    # Preserve Chinese, punctuation and case; normalize Unicode and whitespace only.
    return ' '.join(unicodedata.normalize('NFC', text).strip().split())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare(data_path, output, seed=42, vocab_size=4000):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} is not empty. Reuse it, or choose a new output directory.')
    raw = Path(data_path).read_bytes()
    rows = []
    for i, line in enumerate(raw.decode('utf-8-sig').splitlines()):
        fields = line.split('\t') # split by tab
        if len(fields) < 2 or not fields[0].strip() or not fields[1].strip():
        # at least 2 columns for eng and chi
            raise ValueError(f'Invalid sentence pair at line {i + 1}; no rows are silently dropped.')
        # Keep attribution outside model inputs and retain the original row ID.
        rows.append(dict(id=i, en=normalize(fields[0]), zh=normalize(fields[1]),
                         attribution='\t'.join(fields[2:])))
    if len(rows) < 10:
        raise ValueError('At least 10 sentence pairs are required.')
        
    # Split pairs with a fixed seed; do not filter by length or sentence prefix.
    random.Random(seed).shuffle(rows)
    n_test = round(len(rows) * 0.1)
    test, train = rows[:n_test], rows[n_test:]
    
    output.mkdir(parents=True, exist_ok=True)
    # Byte BPE handles unsegmented Chinese; the full byte alphabet covers unseen Unicode.
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    # set training config
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
                                 
    # Share the bilingual vocabulary, learning merges from training data only.
    tokenizer.train_from_iterator((r[k] for r in train for k in ('en', 'zh')), trainer)
    tokenizer.save(str(output / 'tokenizer.json'))
    
    for split, records in [('train', train), ('test', test)]:
        for r in records:
            # Encode English as src and Chinese as tgt; add boundary tokens during batching. use bpe 
            r['src'] = tokenizer.encode(r['en']).ids
            r['tgt'] = tokenizer.encode(r['zh']).ids
        write_json(output / f'{split}.json', records)
    lengths = [len(r['src']) + len(r['tgt']) + 3 for r in rows]
    # Record source overlap: alternative translations may cross a random row split.
    train_pairs = {(r['en'], r['zh']) for r in train}
    train_en = {r['en'] for r in train}
    metadata = dict(seed=seed, input_sha256=hashlib.sha256(raw).hexdigest(), total=len(rows),
                    train=len(train), test=len(test), vocab_size=tokenizer.get_vocab_size(),
                    max_combined_tokens=max(lengths), max_source_tokens=max(len(r['src']) for r in rows),
                    max_target_tokens=max(len(r['tgt']) for r in rows),
                    test_exact_pairs_seen_in_train=sum((r['en'], r['zh']) in train_pairs for r in test),
                    test_sources_seen_in_train=sum(r['en'] in train_en for r in test),
                    note='Random row split as required. Repeated sources may cross splits; report overlap.')
    write_json(output / 'metadata.json', metadata)
    print(json.dumps(metadata, indent=2))


class TranslationDataset(Dataset):
# dataset from pytorch
    def __init__(self, path):
        self.rows = read_json(path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(rows):
    def padded(sequences, padding):
        # Pad to the longest sequence in this batch without truncation.
        # for diff length ,we need padding
        return pad_sequence([torch.tensor(s, dtype=torch.long) for s in sequences],
                            batch_first=True, padding_value=padding)
    # EOS means end
    source = [r['src'] + [EOS] for r in rows]
    target = [r['tgt'] + [EOS] for r in rows]
    # Build BOS English SEP Chinese EOS and shift once for next-token prediction.
    full = [[BOS] + r['src'] + [SEP] + r['tgt'] + [EOS] for r in rows]
    # Use -100 to ignore prompt and padding labels; supervise Chinese and EOS only.
    labels = [[-100] * (len(r['src']) + 1) + r['tgt'] + [EOS] for r in rows]
    return dict(src=padded(source, PAD), tgt=padded(target, PAD),
                lm_input=padded([s[:-1] for s in full], PAD), lm_labels=padded(labels, -100))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/raw/cmn.txt')
    parser.add_argument('--output', default='data/prepared/bpe')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vocab-size', type=int, default=4000)
    args = parser.parse_args()
    prepare(args.data, args.output, args.seed, args.vocab_size)
