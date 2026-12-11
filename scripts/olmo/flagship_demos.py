"""Generate full fixed-length greedy demos (no early stop on EOS/EOT) for stage-1 base, Instruct, and Flagship 40M."""
import gc
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import NEW_TOKENS as PLAIN_TOK, PROMPTS, complete as gen_fixed
from olmo.chat_template_check import PROMPTS as CHAT_PROMPTS
from olmo.prepare_dolma import BASE, INSTRUCT, INSTRUCT_REV
from olmo.run_full import STAGES, tokenizer
from run_pilot import load

OUT_REMOTE = Path('outputs/olmo/run-moonshot-dedup40m-b32-lr3e-05-cos-kfac0.08-chat25pct-40M/full-demos.json')
FLAGSHIP_DIR = OUT_REMOTE.parent / 'final-model'


PLAIN_PROMPTS = (*PROMPTS, CHAT_PROMPTS[3])


def main():
    tok = tokenizer()
    chat_texts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True) for p in CHAT_PROMPTS]
    models = [
        ('stage1', lambda: load(BASE, STAGES['stage1'])),
        ('instruct', lambda: load(INSTRUCT, INSTRUCT_REV)),
        ('flagship40m', lambda: load(FLAGSHIP_DIR, None)),
    ]
    outputs = {}
    for label, loader in models:
        m = loader().cuda().eval()
        outputs[label] = {
            'plain': gen_fixed(m, tok, PLAIN_PROMPTS, PLAIN_TOK),
            'chat': gen_fixed(m, tok, chat_texts, 64),
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print(f'Done {label}', flush=True)
    OUT_REMOTE.write_text(json.dumps(dict(prompts_plain=PLAIN_PROMPTS, prompts_chat=CHAT_PROMPTS, outputs=outputs), indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {OUT_REMOTE}', flush=True)


if __name__ == '__main__':
    main()
