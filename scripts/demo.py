"""Greedy completions on fixed plain-text prompts: Base vs Chat vs a recovered model. Base and Chat are cached."""
import gc
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from prepare_pilot import BASE, CHAT

CACHE = Path('outputs/demo-cache.json')
NEW_TOKENS = 48
PROMPTS = (  # Morris's card prompts plus one encyclopedia and one code prefix; no chat template, no BOS
    'Hello! How are you doing?',
    'What is the capital of France?',
    'Why is the sky blue?',
    'The Battle of Hastings was fought in 1066 between',
    'def fibonacci(n):\n',
)


@torch.inference_mode()
def complete(model, tok, prompts=PROMPTS):
    out = []
    for p in prompts:
        ids = tok(p, return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)
        gen = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        out.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False))
    return out


def references(tok):
    key = f'{NEW_TOKENS} greedy {BASE} {CHAT}'
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if cache.get('key') != key or cache.get('prompts') != list(PROMPTS):
        from run_pilot import load
        cache = {'key': key, 'prompts': list(PROMPTS)}
        for name, repo, rev in [('base', 'Qwen/Qwen3-4B-Base', BASE), ('chat', 'Qwen/Qwen3-4B', CHAT)]:
            m = load(repo, rev).cuda().eval(); m.generation_config.use_cache = True
            cache[name] = complete(m, tok); del m; gc.collect(); torch.cuda.empty_cache()
        CACHE.write_text(json.dumps(cache, indent=1))
    return cache['base'], cache['chat']


def demo(model, label, log=print):
    """Log Base / Chat / `label` completions as Markdown. `model` is the recovered model, already on the GPU."""
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', revision=CHAT, local_files_only=True)
    was_training = model.training; model.eval()
    base, chat = references(tok); rec = complete(model, tok)
    if was_training: model.train()
    log(f'\n## Demo: greedy {NEW_TOKENS}-token completions, plain text (Base and Chat cached)\n')
    for p, b, c, r in zip(PROMPTS, base, chat, rec, strict=True):
        log(f'**Prompt:** `{p!r}`\n\n- **Base:** {b!r}\n- **Chat:** {c!r}\n- **{label}:** {r!r}\n')
