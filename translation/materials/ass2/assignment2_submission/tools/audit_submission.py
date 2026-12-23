"""Check English guidance, notebook syntax, saved splits and complete results.

Chinese translation text is allowed only in task data, token vocabularies,
prediction/reference fields and attention-token labels. It is not allowed in
source comments, documentation or notebook instructions.
"""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF


HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')
DATA_KEYS = {'en', 'zh', 'attribution', 'input', 'reference', 'prediction',
             'source_tokens', 'predicted_tokens', 'rnn', 'transformer',
             'transformer_scratch', 'minimind2_sft'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_json(value, path, allowed=False):
    if isinstance(value, dict):
        for key, item in value.items():
            assert not HAN.search(key), (path, 'Non-English key', key)
            check_json(item, path, key in DATA_KEYS)
    elif isinstance(value, list):
        for item in value:
            check_json(item, path, allowed)
    elif isinstance(value, str) and not allowed:
        assert not HAN.search(value), (path, 'Non-English explanatory text', value)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    scanned = 0
    for path in root.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(root)
        if relative.parts[0] in {'runs', 'artifacts', 'pretrained'}:
            continue
        scanned += 1
        if path.name == 'cmn.txt' or path.name == 'tokenizer.json':
            continue
        if path.suffix == '.ipynb':
            notebook = read(path)
            for cell in notebook['cells']:
                source = ''.join(cell['source'])
                assert not HAN.search(source), (relative, 'Non-English notebook guidance')
                if cell['cell_type'] == 'code':
                    ast.parse(source)
                    assert not cell['outputs'] and cell['execution_count'] is None
        elif path.suffix == '.json':
            check_json(read(path), relative)
        elif path.suffix == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    check_json(row, relative)
        elif path.suffix in {'.py', '.md', '.txt'} or path.name in {'LICENSE', 'MINIMIND_LICENSE'}:
            text = path.read_text(encoding='utf-8')
            assert not HAN.search(text), (relative, 'Non-English source or documentation')
            if path.suffix == '.py':
                ast.parse(text)
    bpe, sft = root / 'data/prepared/bpe', root / 'data/prepared/minimind2'
    metadata = read(bpe / 'metadata.json')
    assert metadata['train'] == 28825 and metadata['test'] == 3203
    assert digest(root / 'data/raw/cmn.txt') == metadata['input_sha256']
    sft_metadata = read(sft / 'metadata.json')
    for split in ['train', 'test']:
        assert digest(bpe / f'{split}.json') == sft_metadata['identity']['split_hashes'][split]
        assert digest(sft / f'{split}.json') == sft_metadata['encoded_hashes'][split]
        original, encoded = read(bpe / f'{split}.json'), read(sft / f'{split}.json')
        assert [(r['id'], r['en'], r['zh']) for r in original] == [(r['id'], r['en'], r['zh']) for r in encoded]
    assert digest(root / 'third_party/minimind2/tokenizer.json') == sft_metadata['identity']['tokenizer_sha256']
    expected = [(r['id'], r['en'], r['zh']) for r in read(bpe / 'test.json')]
    for name in ['rnn', 'transformer_scratch', 'minimind2_sft']:
        run = root / 'results' / name
        rows = read(run / 'evaluation/predictions.json')
        metric = read(run / 'evaluation/metrics.json')
        assert metric['full_test'] and metric['test_examples'] == len(rows) == 3203
        assert [(r['id'], r['input'], r['reference']) for r in rows] == expected
        predictions, references = [r['prediction'] for r in rows], [[r['reference'] for r in rows]]
        assert abs(BLEU(tokenize='zh').corpus_score(predictions, references).score - metric['bleu']) < 1e-8
        assert abs(CHRF().corpus_score(predictions, references).score - metric['chrf']) < 1e-8
    print(f'PASS: checked {scanned} files; English guidance/source, parseable notebooks, intact data and all three complete score sets.')
    print('Chinese is retained only as translation data, vocabulary, predictions or token labels.')


if __name__ == '__main__':
    main()
