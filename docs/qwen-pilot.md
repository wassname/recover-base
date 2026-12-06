# What would a 4B comparison cost?
<!-- Draft: Pi/OpenAI. -->

Budget **about $5–13 of GPU time** for a 10-million-token pilot: one recovery fit and held-out scoring of three checkpoints. This is an estimate of the price to *test* recovery, not the price of achieving it. Start with the original dense [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) (post-trained, *not* a 2507 variant) and compare to the published [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539). Both cards specify 36 layers and 4.0B parameters. This tests a dense model with a known reference; it does not replicate Morris's routed-expert model.

## Experiment to buy

1. **Fix the data before fitting.** Use ordinary FineWeb documents without a chat template. Reserve separate documents for validation and final scoring; include held-out code as a second domain. Deduplicate across splits. Use one raw tokenization for all three. The pinned repos have identical `vocab.json`, `merges.txt` and all 26 added-token ID/name pairs, but their configs set different EOS tokens (`<|im_end|>` for chat, `<|endoftext|>` for base); neither sets a BOS token. Do not append each model's default EOS. Score the same plain text IDs, exclude padding and synthetic boundary targets, and verify the token-to-ID mapping (including added tokens) before reporting vocabulary-wide KL.
2. **Fit once.** Train rank-16 adapters on the gate, up and down MLP projections of blocks 11, 23 and 35 (the ends of thirds of a 36-layer model). This is our transfer of Morris's layer choice, not his recipe for Qwen. Freeze other weights; use 2,048-token blocks and count actual non-padding targets. Evaluate a fixed 10M-target budget; measure speed over the first 50 updates. No base weights, logits or held-out tokens enter the recovery objective.
3. **Score three checkpoints on identical prefixes:** true base, unchanged post-trained model, and post-trained + recovery adapter. Report next-token negative log likelihood (NLL, nats per scored token) on 50k web and 50k code targets **separately**. Also report the full-vocabulary KL divergence from the true base distribution to each candidate on those same prefixes, averaged over positions. Compute KL in chunks. Base vs itself should be zero. If NLL approaches base but KL does not fall relative to unchanged post, report *loss recovery only*. Bootstrap paired differences by document. If post starts near base, report the absolute gap; a percentage closed is unstable.

## Arithmetic (USD, one GPU)

[Runpod's A100 PCIe 80 GB pricing](https://www.runpod.io/gpu-models/a100-pcie) lists **$2.09/GPU-hour** for Secure Cloud (page updated 2026-11-12; checked 2026-12-06). No machine was rented. Assume 500–1,500 train targets/s, 1,500–4,500 scored targets/s and 0.5 billed hours for setup, model loads and saving. These speeds are scenarios, **not measurements**. Count three evaluation passes; stream the reference logits by chunk or cache them locally to avoid repeating the base pass. Storage, egress, tax, retries, generation, judges and downstream experiments are not priced here.

`GPU hours = 0.5 + (train_targets / train_rate + 3 × 100,000 / score_rate) / 3,600`

`GPU cost = GPU hours × $2.09`

| Training budget | GPU cost | GPU hours | What it buys |
|---|---:|---:|---|
| 1M targets | $1.47–2.32 | 0.70–1.11 | Short independent feasibility run |
| **10M targets** | **$4.95–12.77** | **2.37–6.11** | Proposed comparison |
| 196.6M targets | $77–229 | 36.93–109.78 | Scale reference only: 1,500 × 16 × 8,192 full sequence slots, **not** Morris's measured tokens |

Once running, replace both rates with **non-padding targets / elapsed seconds** from the actual train and eval loops. If the measured rate breaks the budget, shorten the target count or stop. Count storage for cached logits separately; 100k × 152k float32 logits is about 61 GB even for just one checkpoint.

## Why the comparison matters

- [Constitutional grafting](https://github.com/wassname/constitutional_grafting): the question is whether a character update **trained on recovered weights transfers to Instruct**. Fit the same constitution adapter twice, once on real Base and once on the recovered checkpoint, with identical data and train budget. Graft **only the newly learned character delta** onto the same unchanged Instruct (not the recovery adapter). Compare both with ungrafted Instruct; compare character and retained ability at matched character effect. Similar web loss is not evidence of a useful graft.
- [Apart Research, Secret Loyalties](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26): the question is whether a pre-existing covert preference **persists** after generic text training. Use an existing labeled organism and its clean parent, before and after the same recovery treatment. Compare preference on blinded matched choices and neutral controls; check that both still understand the task in the same format. Loss of chat fluency or an insensitive preference test is not evidence that the loyalty was removed. The clean Qwen pair alone cannot answer this question.
