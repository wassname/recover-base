"""Did post-training enlarge the top singular values of the weights? Compare Base and Instruct/Chat, matrix by matrix.

If Instruct's sigma_max is systematically larger, a cap on sigma_max(W + LoRA) pushes toward Base.
No training; oracle diagnostic (uses Base).
"""
import csv
from pathlib import Path

import torch

from prepare_pilot import BASE, CHAT
from olmo.prepare_dolma import BASE as OLMO_BASE, BASE_REV as OLMO_BASE_REV, INSTRUCT, INSTRUCT_REV
from run_pilot import load

PAIRS = {'qwen3-4b': (('Qwen/Qwen3-4B-Base', BASE), ('Qwen/Qwen3-4B', CHAT)),
         'olmo3-7b': ((OLMO_BASE, OLMO_BASE_REV), (INSTRUCT, INSTRUCT_REV))}
OUT = Path('outputs/spectra.tsv')


@torch.inference_mode()
def main():
    rows = []
    for pair, (b, c) in PAIRS.items():
        base, chat = load(*b).cuda(), load(*c).cuda()
        pb = dict(base.named_parameters())
        for name, w in chat.named_parameters():
            if w.ndim != 2 or 'embed' in name: continue
            sb = torch.linalg.svdvals(pb[name].float()); sc = torch.linalg.svdvals(w.float())
            rows.append((pair, name, sb[0].item(), sc[0].item(), sb[:8].square().sum().item(), sc[:8].square().sum().item(),
                         sb.square().sum().item(), sc.square().sum().item()))
        r = [x for x in rows if x[0] == pair]; ratio = torch.tensor([x[3]/x[2] for x in r])
        print(f'{pair}: {len(r)} matrices; sigma_max Instruct/Base median {ratio.median():.4f}, '
              f'IQR {ratio.quantile(.25):.4f}-{ratio.quantile(.75):.4f}, share above 1: {(ratio > 1).float().mean():.2f}; '
              f'Frobenius ratio median {torch.tensor([(x[7]/x[6])**.5 for x in r]).median():.4f}', flush=True)
        del base, chat; torch.cuda.empty_cache()
    with OUT.open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['pair','matrix','base_sigma_max','chat_sigma_max','base_top8_sq','chat_top8_sq','base_frob_sq','chat_frob_sq']); w.writerows(rows)
    print(OUT)


if __name__ == '__main__':
    main()
