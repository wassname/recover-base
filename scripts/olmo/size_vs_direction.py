"""How much of the Instruct-vs-base weight difference is size, and how much is direction? No training.

Per matrix, for a base B (stage 1 or the released base) and Instruct I:
  size ratio      ||I|| / ||B||
  rescalable      share of ||I - B||^2 removed by the best single rescaling of I: 1 - min_c ||c I - B||^2 / ||I - B||^2
  direction dist  ||I/||I|| - B/||B|||| (0 = same direction; scale-free, so it is what a scale-invariant matrix's function sees)
Summarised by parameter type (median over layers). Output: outputs/olmo/size_vs_direction.tsv and a table on stdout.

    uv run python scripts/olmo/size_vs_direction.py   # GPU, ~45 GB
"""
import collections
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo.prepare_dolma import BASE, INSTRUCT, INSTRUCT_REV
from olmo.score_stages import STAGES
from run_pilot import ALL_LINEAR, load

OUT = Path('outputs/olmo/size_vs_direction.tsv')


def kind(name):
    return next((t for t in ALL_LINEAR if t in name), 'lm_head' if 'lm_head' in name else 'embed' if 'embed' in name else
                'qk_norm' if ('q_norm' in name or 'k_norm' in name) else 'block_norm' if 'norm' in name else 'other')


@torch.inference_mode()
def main():
    inst = dict(load(INSTRUCT, INSTRUCT_REV).cuda().named_parameters()); rows = []
    for ref in ('stage1', 'main'):
        base = dict(load(BASE, STAGES[ref]).cuda().named_parameters())
        for name, w in inst.items():
            i, b = w.float(), base[name].float(); ni, nb = i.norm(), b.norm(); d2 = (i - b).square().sum()
            c = (i * b).sum() / ni**2  # best rescaling of I toward B
            rows.append((ref, name, kind(name), (ni/nb).item(), (1 - (c*i - b).square().sum() / d2).item(), (i/ni - b/nb).norm().item(), (d2.sqrt()/ni).item()))
        del base; torch.cuda.empty_cache()
    with OUT.open('w') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows([('reference', 'param', 'kind', 'size_ratio', 'rescalable_share', 'direction_dist', 'rel_dist'), *rows])
    print('| reference | kind | n | size ratio Instruct/base | share of ||I-B||^2 removable by rescaling | direction distance | ||I-B|| / ||I|| |\n|:--|:--|--:|--:|--:|--:|--:|')
    by = collections.defaultdict(list)
    for r in rows: by[r[0], r[2]].append(r)
    for (ref, k), rs in sorted(by.items()):
        med = lambda j: float(np.median([r[j] for r in rs]))
        print(f'| {ref} | {k} | {len(rs)} | {med(3):.4f} | {med(4):.4f} | {med(5):.4f} | {med(6):.4f} |')
    print(OUT)


if __name__ == '__main__':
    main()
