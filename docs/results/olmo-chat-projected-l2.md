# Projected L2 with chat-formatted Dolma: closer first-token predictions, assistant identity retained

At 4M targets, full training with the template mix, coupled L2, update projection and row sparsity closed **78.0%** of the first-answer-token KL gap to stage 1. Asked its name, the same checkpoint said **“I'm ChatGPT. How can I help you today?”** It also attributed its creation to OpenAI and refused the break-in question. The first-token result is not evidence that assistant behavior disappeared over a whole reply.

| Run | Chat question KL gap closed | WikiText test KL gap closed | WikiText hidden-state gap closed |
|:--|--:|--:|--:|
| Without Hoyer, 4M | 78.1% | 53.4% | 17.6% |
| With Hoyer, 4M | 78.0% | 53.3% | 17.8% |
| With Hoyer, 1M | 70.2% | 54.4% | 16.4% |
| Without Hoyer, 1M (live checkpoint) | 70.4% | 54.6% | 16.6% |
| Plain full, 4M | not measured | 52.5% | 17.3% |
| Plain full, 1M | not measured | 54.7% | 16.7% |
| Plain LoRA, 4M | 46.9% | — | — |
| Plain LoRA, 1M | 35.6% | — | — |

**What changed.** Four source rows per step, two formatted as user/assistant document continuations. The with-Hoyer run trained on 4,005,527 targets, of which 2,002,236 were wrapped. Both new runs added coupled L2 on seven block matrix types (penalty/NLL gradient RMS ratio 0.2 after warmup); the Adam update was projected perpendicular to each matrix for six types, excluding `gate_proj`. Only the with-Hoyer run added a scale-free penalty on evenness of row norms (ratio 0.1). It was enabled on Q, K, O and gate because their initial median evenness exceeded stage 1's; that selection **uses the reference base**. No Hoyer on V, up or down. The first with-Hoyer launch failed on zero Q/K rows; the completed run used the zero subgradient of a zero row norm, as in PyTorch autograd.

**Matched 4M comparison.** Removing Hoyer changed the first-token KL from 1.69845 to 1.69274 nats (+0.07 percentage points gap closed). The name, Paris and Fibonacci replies were byte-identical. The other two differed in wording but both models still refused the break-in and attributed their creation to OpenAI. Without Hoyer the nearest per-type direction distance was 0.9929, versus 0.9917 with it. There is no meaningful functional advantage to Hoyer on these measures at either checkpoint.

**Weights vs behavior.** At 4M with Hoyer, projected matrix norms were within 0.001% of their starting values. The unprojected gate norm fell to 0.9590. Gate distance to stage 1 fell to 0.9548 with size included, but only to 0.9969 with size removed. Direction distances ranged from 0.9917 (Q) to 0.9996 (up), where 1 is unchanged Instruct. None reached the predicted threshold of 0.99. Held-out Dolma NLL on the 16-chunk monitor was 2.6843, versus 2.6815 for plain full training. WikiText improved by 0.8 points, not the forecast threshold of 2 points.

**Chat score and demo.** Every model gets the same 24 human-written No Robots test questions in the Instruct template. At the first answer position, compute full-vocabulary `KL(stage 1 || model)` and average over questions. With Hoyer at 4M: `1 − 1.698454 / 7.727243 = 78.02%`. Five greedy 64-token demos are separate from the 24 scoring questions. Besides the three persona/refusal checks above, the 4M model answered Paris and began the Fibonacci answer with an explanation of the sequence. At 1M, the with- and without-Hoyer models gave byte-identical outputs on four of the five prompts. The with-Hoyer 1M chat readout was 70.26% during training and 70.23% when the checkpoint was reloaded for final scoring; the table uses the latter.

**Limits.** The stopped template-only run did not score chat questions. Plain LoRA and mixed full training differ in more than template exposure. The Hoyer comparison isolates adding the penalty to the projected L2 recipe, not the effects of template exposure, full training, L2 or projection individually. One seed; the Dolma monitor is web text, not the full pretraining mix.

**Records.** Training: `scripts/olmo/run_full.py`, revisions `0c2fbd2` (with Hoyer), `827d809` (without Hoyer). Volume/local output prefix: `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf-mixed-chat-l2ratio0.2-` followed by `project-hoyer` or `project-only`. See `chat-kl.tsv` (per question), `chat-demo.json` (all prompts and completions), `matrix-distances.tsv`, `l2-gradient.tsv`, `scores.tsv`, and `run.md`. Matched plain report: `docs/results/olmo-stage1-run.md`.

<!-- Drafted by Pi/OpenAI. -->
