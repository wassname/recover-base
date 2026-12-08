"""Where does lm_head differ between Base and Instruct: a few rows (chat tokens) or the whole vocabulary? No training."""
from pathlib import Path
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer
import json

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo.prepare_dolma import BASE, BASE_REV, INSTRUCT, INSTRUCT_REV


def tensor(repo, rev, name):
    idx = json.load(open(hf_hub_download(repo, 'model.safetensors.index.json', revision=rev)))
    with safe_open(hf_hub_download(repo, idx['weight_map'][name], revision=rev), 'pt') as f:
        return f.get_tensor(name).float()


wb, wi = tensor(BASE, BASE_REV, 'lm_head.weight'), tensor(INSTRUCT, INSTRUCT_REV, 'lm_head.weight')
d = wb - wi; row2 = d.square().sum(1); order = row2.argsort(descending=True); tot = row2.sum()
tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV)
print(f'lm_head {tuple(wb.shape)}: ||Base-Instruct||/||Instruct|| = {d.norm()/wi.norm():.3f}; ||Instruct||/||Base|| = {wi.norm()/wb.norm():.3f}')
for k in (10, 100, 1000, 10000): print(f'share of ||diff||^2 in top {k} rows: {row2[order[:k]].sum()/tot:.3f}')
rel = (d.norm(dim=1) / wi.norm(dim=1)); print(f'per-row relative change: median {rel.median():.3f}, 10th pct {rel.quantile(.1):.3f}, 90th pct {rel.quantile(.9):.3f}')
cos = torch.nn.functional.cosine_similarity(wb, wi, dim=1); print(f'per-row cosine Base vs Instruct: median {cos.median():.3f}, 10th pct {cos.quantile(.1):.3f}')
nb, ni = wb.norm(dim=1), wi.norm(dim=1); print(f'per-row norm ratio Instruct/Base: median {(ni/nb).median():.3f}')
sv2 = torch.linalg.svdvals(d).square(); print('rank share of diff: ' + ', '.join(f'r{r} {sv2[:r].sum()/sv2.sum():.3f}' for r in (1, 4, 32, 128, 512)))
mean_shift = d.mean(0); print(f'share of ||diff||^2 in the shared mean row shift: {d.shape[0]*mean_shift.square().sum()/tot:.3f}')
print('top 15 changed rows:', [(int(i), tok.decode([int(i)]), round(rel[i].item(), 2)) for i in order[:15]])
