"""Prepare a fixed FineWeb train/validation/test split and a held-out Python-code test."""
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

DATA = Path('outputs/data')
CHAT = '1cfa9a7208912126459214e8b04321603b3df60c'
BASE = '906bfd4b4dc7f14ee4320094d8b41684abff8539'
TARGETS = 10_000_000
WIDTH = 2048


def main(targets=TARGETS):
    suffix = '' if targets == TARGETS else f'-{targets//1_000_000}m'
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', revision=CHAT, local_files_only=True)
    base = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Base', revision=BASE, local_files_only=True)
    assert tokenizer.get_vocab() == base.get_vocab()
    seen = set()
    splits = {s: [] for s in ('validation', 'web', 'code')}
    quotas = {'validation': 10_000, 'web': 50_000, 'code': 50_000}
    stream, boundaries, chunks, masks = [], [], [], []
    total = 0
    doc_counts = {s: 0 for s in ['train', *splits]}
    train_docs = []
    def digest(text):
        return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()

    def add_eval(split, key, ids):
        n = min(512, len(ids)-1, quotas[split])
        if n > 0:
            splits[split].append({'id': key, 'ids': ids[:n+1]})
            quotas[split] -= n
            doc_counts[split] += 1

    with tarfile.open(DATA / 'cpython.tar.gz') as tar:
        files = [m for m in tar if m.isfile() and m.name.startswith('cpython-3.13.0/Lib/')
                 and m.name.endswith('.py') and '/test' not in m.name]
        for member in sorted(files, key=lambda m: hashlib.sha256(m.name.encode()).digest()):
            if quotas['code'] == 0: break
            text = tar.extractfile(member).read().decode('utf8')
            h = digest(text)
            if h in seen: continue
            seen.add(h)
            add_eval('code', member.name, tokenizer.encode(text[:20000], add_special_tokens=False))
    for batch in pq.ParquetFile(DATA / 'fineweb.parquet').iter_batches(batch_size=256, columns=['text', 'id']):
        rows = batch.to_pylist()
        tokens = tokenizer([r['text'][:40000] for r in rows], add_special_tokens=False, verbose=False)['input_ids']
        for row, ids in zip(rows, tokens, strict=True):
            h = digest(row['text'])
            if h in seen or len(ids) < 2: continue
            seen.add(h)
            bucket = int(h[:8], 16) % 100
            if bucket < 3:
                add_eval('validation' if bucket == 0 else 'web', row['id'], ids)
                continue
            if total == targets: continue
            ids = ids[:WIDTH]
            train_docs.append((row['id'], h))
            doc_counts['train'] += 1
            start = len(stream)
            stream.extend(ids)
            boundaries.extend([True] + [False]*(len(ids)-1))
            assert boundaries[start]
            while len(stream) >= WIDTH and total < targets:
                seq = np.array(stream[:WIDTH], dtype=np.int32)
                valid = ~np.array(boundaries[:WIDTH], dtype=np.bool_)
                valid[0] = False
                positions = valid.nonzero()[0]
                valid[positions[targets-total:]] = False
                chunks.append(seq); masks.append(valid)
                total += int(valid.sum())
                del stream[:WIDTH], boundaries[:WIDTH]
        if total == targets and not any(quotas.values()): break
    assert total == targets and not any(quotas.values()), (total, quotas)
    names = [f'train{suffix}.npy', f'targets{suffix}.npy', f'train-docs{suffix}.json']
    np.save(DATA / names[0], np.stack(chunks)); np.save(DATA / names[1], np.stack(masks))
    (DATA / names[2]).write_text(json.dumps(train_docs))
    if suffix:  # longer run: held-out splits must equal the 10M run's
        assert json.loads((DATA/'held.json').read_text()) == splits
    else:
        (DATA / 'held.json').write_text(json.dumps(splits)); names.append('held.json')
    for p in names:
        print(p, hashlib.file_digest((DATA/p).open('rb'), 'sha256').hexdigest())
    print('documents', doc_counts, 'blocks', len(chunks), 'valid train targets', total)
    for split, docs in splits.items():
        print(split, docs[0]['id'], repr(tokenizer.decode(docs[0]['ids'][:45])))


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(); cli.add_argument('--targets', type=int, default=TARGETS)
    main(cli.parse_args().targets)
