"""How much of Base - Instruct can a rank-r update hold, and how much did the frozen layers change? No training.

Per matrix: share of ||Base - Instruct||_F^2 in the best rank-r approximation (r = 4, 32, 128, 512), from singular values.
Also relative change ||Base - Instruct|| / ||Instruct|| for embed_tokens, lm_head and the RMSNorm gains, which LoRA leaves frozen.
"""
import collections
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo.prepare_dolma import BASE, BASE_REV, INSTRUCT, INSTRUCT_REV
from run_pilot import ALL_LINEAR, load

RANKS = (4, 32, 128, 512)
OUT = Path('outputs/olmo/geometry.tsv')


@torch.inference_mode()
def main():
    base, inst = load(BASE, BASE_REV).cuda(), load(INSTRUCT, INSTRUCT_REV).cuda()
    pb = dict(base.named_parameters()); rows = []
    for name, w in inst.named_parameters():
        d = (pb[name].float() - w.float()); rel = (d.norm() / w.float().norm()).item()
        kind = next((t for t in ALL_LINEAR if t in name), 'lm_head' if 'lm_head' in name else 'embed' if 'embed' in name else 'norm' if 'norm' in name else 'other')
        shares = [float('nan')] * len(RANKS)
        if d.ndim == 2 and kind in ALL_LINEAR:
            sv2 = torch.linalg.svdvals(d).square(); tot = sv2.sum()
            shares = [(sv2[:r].sum() / tot).item() for r in RANKS]
        rows.append((name, kind, rel, *shares))
    with OUT.open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['param', 'kind', 'rel_change', *[f'rank{r}_share' for r in RANKS]]); w.writerows(rows)
    by = collections.defaultdict(list)
    for r in rows: by[r[1]].append(r)
    print('| kind | n | median ||Base-Instruct||/||Instruct|| | ' + ' | '.join(f'rank-{r} share' for r in RANKS) + ' |')
    for k, rs in sorted(by.items()):
        rel = np.median([r[2] for r in rs]); sh = [np.nanmedian([r[3+i] for r in rs]) if k in ALL_LINEAR else float('nan') for i in range(len(RANKS))]
        print(f'| {k} | {len(rs)} | {rel:.3f} | ' + ' | '.join('' if np.isnan(x) else f'{x:.3f}' for x in sh) + ' |')
    print(OUT)


if __name__ == '__main__':
    main()
