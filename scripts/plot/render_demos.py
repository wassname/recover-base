"""Render both README demo sections from the same unedited generation records."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('docs/results/olmo-scores/wsd40m-full-demos.json')
MODELS = {'stage1': 'Base', 'instruct': 'Instruct', 'wsd40m': 'Base (recovered)'}


def sections(data, source_name, models, legend):
    lines = []
    for mode, title, length in [('plain', 'plain prompts', 48), ('chat', 'inside the chat template', 64)]:
        lines.extend([
            f'## Demos: {title}', '', f'<!-- Generated from {source_name}. -->', '',
            f'Exactly {length} new tokens per model, greedy decoding. EOS and turn markers are shown, not used to stop generation. {legend}', '',
        ])
        for prompt, *outputs in zip(data[f'prompts_{mode}'], *(data['outputs'][m][mode] for m in models), strict=True):
            lines.extend(['### `' + prompt.replace('\n', r'\n') + '`', ''])
            for name, output in zip(models.values(), outputs, strict=True):
                lines.extend([f'#### {name}', '', '````text', *(line.rstrip() for line in output.split('\n')), '````', ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--recovered-key', default='wsd40m')
    p.add_argument('--legend', default='Comparing **Base** (`stage1-step1413814`), **Instruct** (`Olmo-3-7B-Instruct`), and **Base (recovered)** (40M WSD + coupled L2, `lr=1.5e-5`, `r=0.15`, 10% chat wrap).')
    p.add_argument('--targets', nargs='+', type=Path, default=[Path('README.md')])
    args = p.parse_args()
    models = {'stage1': 'Base', 'instruct': 'Instruct', args.recovered_key: 'Base (recovered)'}
    demos = sections(json.loads((ROOT / args.source).read_text()), args.source.name, models, args.legend)
    for rel in args.targets:
        path = ROOT / rel
        before, marker, _ = path.read_text().partition('## Demos: plain prompts\n')
        assert marker, path
        path.write_text(before + demos)
