"""Prepare fixed WikiText article windows and screen against the recovery run's actual inputs."""
from hashlib import sha256
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from prepare_pilot import CHAT, DATA

WIKI_REV = 'b08601e04326c79dfdd32d625aee71d232d685c3'
WIKI_FILE = DATA / 'wikitext-windows.json'


def article_bodies(rows):
    title, parts = None, []
    for i, row in enumerate(rows):
        line = row.strip()
        if re.fullmatch(r'= (?![=]).+? =', line) and not rows[i-1].strip() and not rows[i+1].strip():
            if title is not None:
                yield title, '\n\n'.join(parts)
            title, parts = line[2:-2], []
        elif line and not line.startswith('= ='):
            assert title is not None
            parts.append(line)
    yield title, '\n\n'.join(parts)


def main():
    tok = Tokenizer.from_file(hf_hub_download('Qwen/Qwen3-4B', 'tokenizer.json', revision=CHAT))
    train = np.load(DATA/'train.npy', mmap_mode='r'); assert train.dtype == np.int32
    # An exact 32-token match wholly within a training row contains an aligned 16-token block.
    train_blocks = {a.tobytes() for a in train.reshape(-1, 16)}
    out = {}
    for split in ['validation', 'test']:
        filename = f'wikitext-103-raw-v1/{split}-00000-of-00001.parquet'
        path = hf_hub_download('Salesforce/wikitext', filename, revision=WIKI_REV, repo_type='dataset')
        rows = pq.read_table(path)['text'].to_pylist(); docs = []; excluded = []
        for title, text in article_bodies(rows):
            ids = tok.encode(text, add_special_tokens=False).ids
            assert len(ids) >= 257
            i = int.from_bytes(sha256(title.encode()).digest()[:8], 'big') % (len(ids)-256)
            window = np.array(ids[i:i+257], dtype=np.int32)
            if any(window[j:j+16].tobytes() in train_blocks for j in range(242)):
                excluded.append(title); continue
            docs.append(dict(title=title, offset=i, ids=window.tolist()))
        assert len(docs) >= 30 and len({d['title'] for d in docs}) == len(docs)
        print(split, len(docs), 'articles retained;', len(docs)*256, 'targets; excluded:', excluded)
        print('Example:', docs[0]['title'], repr(tok.decode(docs[0]['ids'][:45])))
        out[split] = docs
    assert {v['title'] for v in out['validation']}.isdisjoint(v['title'] for v in out['test'])
    WIKI_FILE.write_text(json.dumps(out)); print(sha256(WIKI_FILE.read_bytes()).hexdigest(), WIKI_FILE)


if __name__ == '__main__':
    main()
