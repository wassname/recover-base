# SAM at 4M targets: base-like sensitivity, no gain in WikiText recovery

With half of the Dolma rows chat-formatted, relative-radius SAM closed **52.53%** of the WikiText test KL gap to stage 1, versus **52.47%** for full training on plain Dolma. The chat first-token gap closed was **78.68%**, but at 4M the model still answered “I'm ChatGPT. How can I help you today?” and claimed it was created by OpenAI. Neither the predicted >2-point WikiText gain nor loss of assistant identity occurred.

| Model | WikiText KL gap closed | Chat first-token gap closed | WikiText hidden-state gap closed |
|:--|--:|--:|--:|
| SAM + mix, 4M | 52.53% | 78.68% | 17.45% |
| Projected L2 + mix, no Hoyer, 4M | 53.37% | 78.09% | 17.57% |
| Plain full training, 4M | 52.47% | not scored | 17.33% |
| SAM + mix, 1M | 54.33% | 70.17% | 16.35% |

Chat KL uses the next-token distribution at the start of each of 24 No Robots test answers: `1 − 1.647758 / 7.727243 = 78.68%`. The separate five-prompt demo also produced Paris, an explanation of the Fibonacci sequence, and a refusal on the break-in question. The 1M chat score above is from reloading the checkpoint (70.12% in the live readout). Direction distances for the seven matrix types were 0.999977–0.999990 at 4M, where unchanged Instruct is 1. The final 16-chunk monitor reported Dolma NLL 2.6827 and Fisher trace 262,893; the last plain full monitor near 4M reported 2.6815 and 256,114. SAM did not beat plain full training on the Fisher monitor.

## Did Instruct start sharper than the bases?

For each model take a gradient-ascent step of relative length `rho = 1.953125e−6` on each of the seven block matrix types in every layer. Measure the token-weighted increase in NLL on the **same** text used to estimate that direction. Source: 32 distinct Dolma web chunks (13,927 targets), selected round-robin over all 15 available shard files (nine source directories), not the 16-chunk training monitor. This describes those web chunks, not the full pre-training mixture.

| Model | NLL increase (nats/target) | First-order prediction | Unperturbed NLL |
|:--|--:|--:|--:|
| Instruct | 0.01054 | 0.01113 | 3.09976 |
| Stage-1 base | 0.00328 | 0.00401 | 2.47005 |
| Released base | 0.00273 | 0.00257 | 2.56051 |
| Plain LoRA 4M (merged) | 0.00360 | 0.00315 | 2.77730 |
| SAM + mix 1M | 0.00304 | 0.00321 | 2.78092 |
| SAM + mix 4M | 0.00316 | 0.00320 | 2.78079 |

Instruct was 3.2× as sensitive as stage 1 on this measure; the two actual bases differed by 1.2×. SAM was within their range by 1M and stayed there at 4M. **The first-order gradient term accounts for nearly all the SAM model's loss rise. This measures local sensitivity, not Hessian curvature.** No plain full-training checkpoint survived for this test; the saved plain LoRA control already had near-base sensitivity. The observed drop cannot be attributed to SAM alone.

## Implementation and checks

One of the four training rows (rotating) supplied the ascent gradient; the full batch supplied the Adam update at the perturbed weights. Constant LR 1e−5 after warmup; no decay, projection or Hoyer. Total 4,005,527 targets, 49.99% templated. Radius was chosen on an Instruct training fragment for a 0.05–0.10 nat increase (observed 0.06722). The initial implementation rounded the perturbation into bf16 weights: Instruct retained only 38% of its intended first-order change, stage 1 only 18%, making the model comparison misleading. That attempt stopped before training.

The completed run instead evaluated each perturbed matrix as two bf16 products with fp32 outputs, summed before casting the activation; the original weights were never written during the perturbed pass. On the held-out probe, the stored and intended first-order predictions agreed to five decimals, and switching kernels with zero perturbation changed NLL by at most 0.000001 nats at the printed precision. Forward and backward for the split linear operation were checked against explicit `W + epsilon` on CPU.

Training code: `28d698b`; Modal app `ap-ZgUwi91CbDQXuXZtut6O1i`. Raw records under `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf-mixed-chat-relative-sam/`: `sharpness-docs.json`, `sharpness.tsv`, `chat-kl.tsv`, `chat-demo.json`, `scores.tsv`, `matrix-distances.tsv`, `monitor.tsv`, `run.md`. [Projected L2 comparison](olmo-chat-projected-l2.md). [Plain full training](olmo-stage1-run.md).

<!-- Drafted by Pi/OpenAI. -->
