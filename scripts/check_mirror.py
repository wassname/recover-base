"""Compare Hub-reported SHA-256 IDs for weight shards, without downloading model weights."""
import json
from pathlib import Path
from urllib.request import urlopen

MIRROR = 'DespiteDEA1/Affine-5HTEjjnp8HzN53RzsPqanzqviTvEE96yWf2zGZbxLvxGrffy'
STOCK = 'unsloth/gpt-oss-20b-BF16'


def weights(repo, revision):
    url = f'https://huggingface.co/api/models/{repo}/tree/{revision}'
    with urlopen(url, timeout=30) as response:
        return {f['path']: f['lfs']['oid'] for f in json.load(response)
                if f['path'].endswith('.safetensors')}


if __name__ == '__main__':
    card_copy = weights(MIRROR, '0dbeaa53ce88009d059b7b948e22b6461a5b1b21')
    upstream = weights(STOCK, '570c85e14e8b20677532d61251bc3ba97e71c09a')
    manifest = Path(__file__).resolve().parents[1] / 'docs' / 'morris-shards.sha256'
    original = {name: sha for sha, name in (row.split() for row in manifest.read_text().splitlines())}
    assert len(upstream) == 9 and card_copy.keys() == upstream.keys() == original.keys()
    for name in sorted(upstream):
        print(name, 'same' if card_copy[name] == upstream[name] else 'different', card_copy[name])
    print(f'{sum(card_copy[n] == upstream[n] for n in upstream)}/9 weight shard IDs match stock BF16')
    print(f'{sum(card_copy[n] == original[n] for n in original)}/9 match the archived jxm release')
