"""FineWeb held-out NLL and KL to Base for final adapters: did they reach Base's FineWeb loss without becoming Base?"""
import json

import torch
from peft import PeftModel
from torch.nn import functional as F

from prepare_pilot import BASE, CHAT, DATA
from run_pilot import CURVE_DIR, VARIANT_DIR, load

ADAPTERS = {'r4-all-lr1e-4': VARIANT_DIR/'r4-all-lr1e-4'/'step-1224', 'r32-all-lr1e-4': VARIANT_DIR/'r32-all-lr1e-4'/'step-1224',
            'r32-all-lr2e-6': VARIANT_DIR/'r32-all-lr2e-6'/'step-1224', 'mlp3-r16-40m': CURVE_DIR/'extend'/'step-4894'}


@torch.inference_mode()
def main():
    docs = json.loads((DATA/'held.json').read_text())['web']
    base = load('Qwen/Qwen3-4B-Base', BASE).cuda().eval(); chat = load('Qwen/Qwen3-4B', CHAT).cuda().eval()
    model = None
    for name in ['base', 'chat', *ADAPTERS]:
        if name in ADAPTERS:
            if model is None: model = PeftModel.from_pretrained(chat, str(ADAPTERS[name]), adapter_name=name)
            else: model.load_adapter(str(ADAPTERS[name]), adapter_name=name)
            model.set_adapter(name); model.eval()
        m = base if name == 'base' else chat
        kl = nll = n = 0.
        for d in docs:
            a = torch.tensor(d['ids'], device='cuda')[None]; y = a[0,1:]
            ref = base(a, use_cache=False).logits[0,:-1].float().log_softmax(-1)
            lp = m(a, use_cache=False).logits[0,:-1].float().log_softmax(-1)
            kl += (ref.exp()*(ref-lp)).sum().item(); nll += F.nll_loss(lp, y, reduction='sum').item(); n += len(y)
        print(f'{name}: FineWeb held-out NLL {nll/n:.4f}, KL to Base {kl/n:.4f} ({int(n)} targets)', flush=True)


if __name__ == '__main__':
    main()
