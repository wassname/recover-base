# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.8.0", "transformers==4.56.2", "peft==0.17.1"]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""CPU pipeline check with synthetic documents and a miniature dense Qwen3. No model download."""
from copy import deepcopy

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


def documents(rng, n, direction):
    # Each synthetic document starts with BOS; usually its content counts up (or down) mod 12.
    ids = torch.zeros((n, 16), dtype=torch.long)
    ids[:, 1] = torch.randint(1, 13, (n,), generator=rng)
    for t in range(2, ids.shape[1]):
        noise = torch.rand(n, generator=rng) < 0.12
        ids[:, t] = torch.where(noise, torch.randint(1, 13, (n,), generator=rng),
                                1 + (ids[:, t-1] - 1 + direction) % 12)
    return ids


def fit(model, direction, steps, lr, seed):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    model.train()
    for _ in range(steps):
        ids = documents(rng, 16, direction)
        opt.zero_grad()
        model(ids, labels=ids).loss.backward()  # CausalLM shifts labels internally, exactly once.
        opt.step()
    model.eval()


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    cfg = Qwen3Config(vocab_size=13, bos_token_id=0, eos_token_id=None, hidden_size=32,
                      intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=64, use_cache=False)
    base = Qwen3ForCausalLM(cfg)
    fit(base, +1, steps=35, lr=0.003, seed=1)
    post = deepcopy(base)
    fit(post, -1, steps=12, lr=0.003, seed=2)
    held = documents(torch.Generator().manual_seed(4), 96, +1)

    @torch.no_grad()
    def predict(model):
        return model(held).logits[:, :-1].log_softmax(-1)

    reference, before = predict(base), predict(post)
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=['gate_proj', 'up_proj', 'down_proj'],
                      layers_to_transform=[2], layers_pattern='layers', bias='none')
    recovered = get_peft_model(post, lora).eval()
    trained = [n for n, p in recovered.named_parameters() if p.requires_grad]
    assert len(trained) == 6 and all('.layers.2.mlp.' in n and '.lora_' in n for n in trained)
    torch.testing.assert_close(predict(recovered), before)
    fit(recovered, +1, steps=35, lr=0.01, seed=3)
    after = predict(recovered)
    with recovered.disable_adapter():
        torch.testing.assert_close(predict(recovered), before)
    torch.testing.assert_close(predict(recovered.merge_and_unload()), after, atol=1e-5, rtol=1e-5)

    def score(logp):
        nll = F.nll_loss(logp.flatten(0, 1), held[:, 1:].flatten())
        kl = (reference.exp() * (reference - logp)).sum(-1).mean()
        return nll.item(), kl.item()

    print('synthetic model   held-out NLL    KL(base || model)   [nats/target token]')
    for name, logp in [('base', reference), ('post', before), ('recovered', after)]:
        nll, kl = score(logp)
        print(f'{name:14s} {nll:12.4f} {kl:18.4f}')
    assert score(after)[0] < score(before)[0] and score(after)[1] < score(before)[1]
    print('PASS: only adapter tensors trained; disabling restores post logits; merging preserves recovered logits.')


if __name__ == '__main__':
    main()
