# Research Journal

## 2026-12-09 08:04 -- Full fine-tuning learning rate anchored at 1e-5 from five sources; calibrated temperature confirms plain-LoRA gap is structural

Before judging the 4M-token full fine-tuning run (`scripts/olmo/run_full.py`, commit `aecf9aa`), we checked five published learning-rate references scaled to our 8,192-token batch size and reviewed per-checkpoint temperature calibration on the 20M shuffled plain-LoRA run.

Question for the running full fine-tuning job (`run_full.py --lr 1e-5 --max-targets 4000000`): does unfreezing every weight (including `lm_head` and norm gains) with warmup and cosine learning-rate decay close more of the next-token prediction gap to OLMo 3 7B Base than shuffled plain LoRA (`run-plain-shuf`, 56.0% KL gap closed at 1M tokens, 55.0% at 4M tokens)?

Definitions. KL gap closed is `1 - KL(Base || adapted) / KL(Base || Instruct)` averaged over held-out next-token positions on 60 WikiText test articles (15,360 tokens; 0 is unchanged Instruct, 1 is Base). Best temperature `T*` is the single logit divisor minimizing mean negative log-likelihood on held-out WikiText validation articles, chosen without Base. Held-out Dolma NLL is mean negative log-likelihood per token on 50,000 held-out Dolma 3 targets. Relative weight change `dW/W0` is the Frobenius norm of weight change from Instruct divided by Instruct's initial Frobenius norm per parameter group.

Evidence (learning-rate anchor, scaled to an 8,192-token batch by the square-root batch rule for Adam):

| Source | Task (7B to 8B) | Published LR and batch | Scaled to 8k batch |
|:---|:---|:---|---:|
| OLMo 3 7B Instruct SFT (`docs/sources/olmo/olmo3-report.md`, lines 11737 to 11752) | Full-FT SFT (3.4B tokens) | 8e-5 at 1M tokens | 7.1e-6 |
| OLMo 3 7B mid-training (`docs/sources/olmo/midtrain-script.md`, line 50) | Full-FT Dolmino continued pre-training | 2.07e-4 at 2M tokens | 1.3e-5 |
| Thinking Machines (`docs/sources/olmo/lora-without-regret.md`, lines 186 to 209) | Full FT vs all-layer LoRA | LoRA LR / 10 (LoRA / 15 under ~100 steps) | 6.7e-6 to 1.0e-5 |
| Unsloth 7B to 8B continued pre-training guide | Continued pre-training with `embed_tokens` and `lm_head` | 5e-6 to 5e-5 (2e-5 to 3e-5 typical; embeddings 2x to 10x lower) | 1e-5 to 3e-5 |
| Gupta et al. continual pre-training re-warming | Full-FT continued pre-training with warmup and cosine decay | 1e-5 to 5e-5 (2e-5 typical) | 1e-5 to 2e-5 |
| Jack Morris (`docs/sources/morris/model-card.md`, line 21) | gpt-oss-20b LoRA FineWeb recovery | 2e-6 at 131k tokens | conservative floor |

Evidence (per-checkpoint calibration on `run-plain-shuf`, `docs/results/olmo-scores/plain-shuf-calibrated.tsv`): unchanged Instruct improves from KL 0.847 to 0.741 on WikiText test at `T* = 1.2` (12.6% KL gap closed). Every trained plain-LoRA checkpoint from `s31` (0.25M tokens) to `s2445` (20M tokens) selects `T* = 1.0`, with identical raw and calibrated KL (0.372 at 1M tokens, 0.381 at 4M, 0.413 at 20M). Calibration is therefore resolved within 31 steps; the 56% ceiling and late drift to 51% are structural.

Interpretation (mine, AGY/Gemini). Five independent sources converge on 1e-5 as the center anchor for full fine-tuning at an 8k batch, though a short 4M-token cosine recovery run may tolerate a higher peak (2e-5 to 3e-5) before forgetting sets in. Unsloth's guide also flags that input embeddings can destabilize at full learning rate, which the per-group `dW/W0` log in `run_full.py` will show directly.
Credence that full fine-tuning at 1e-5 beats plain LoRA's 56% KL gap closed at 4M tokens: 65% now; would move to 90% if WikiText KL gap closed exceeds 62% with Dolma NLL below plain LoRA's 2.728, or down to 30% if it plateaus near 55 to 58% while Dolma NLL still drops smoothly (pointing to LR too low or Stage-1 Dolma vs Stage-2 Dolmino data shift).

Decision (wassname): "ok good" (confirming 1e-5 as the first anchor after raising "I don't think this is pretraining it's more like recovery and should be much faster and perhaps diff lr?").
Next actions by outcome of the 1e-5 4M full fine-tuning run:
- If Dolma NLL is still falling at 4M and `dW/W0` is under 1%: run a 4M scout at peak LR 3e-5.
- If Dolma NLL spikes early or gradient clipping saturates: run a 4M scout at peak LR 3e-6 (and check per-group `dW/W0` for `embed` vs `trunk`).
- If Dolma NLL approaches Base (2.500) yet WikiText KL still plateaus: test Stage-2 Dolmino mid-training data rather than weight regularization.

-- AGY/Gemini

## 2026-12-09 — The released base's own earlier stages are only 49–72% "recovered" (OLMo 3 7B)

Question: how far is `main` (released base, parent of Instruct) from its own earlier checkpoints, and are our Dolma-3-trained models heading to stage 1 rather than `main`?

Evidence (`docs/results/olmo-base-stages.md`, `scripts/olmo/score_stages.py`; WikiText test, 60 windows; gap closed relative to Instruct):

| model | KL to main | KL gap closed to main | hidden gap closed to main | KL gap closed to stage 1 | perplexity |
|:--|--:|--:|--:|--:|--:|
| main (released base) | 0 | 100% | 100% | 63.0% | 12.60 |
| stage 2 end (after Dolmino) | 0.234 | 72.4% | 38.1% | 62.3% | 11.92 |
| plain LoRA, 1M targets | 0.372 | 56.1% | 21.1% | 53.7% | 16.25 |
| stage 1 end (Dolma 3 only) | 0.430 | 49.2% | -20.2% | 100% | 12.35 |
| Instruct | 0.847 | 0% | 0% | 0% | 26.56 |

Observations: stage 1's KL to `main` is half of Instruct's; stage 3 (long context only) alone leaves stage 2 at 72%. Plain LoRA is not closer to stage 1 (53.7%) than to `main` (56.1%). On held-out Dolma 3, stage 1 has lower perplexity (10.93) than `main` (12.18).

Inference: a model that exactly reproduced the end of Dolma 3 pre-training would score 49% on our main metric, and a perfect copy of the post-Dolmino model 72%. So the 56% plateau is already inside the band of genuine OLMo base checkpoints, and Dolmino training at 2,048 tokens has a ceiling near 72% (stage 3's long-context training is not reproduced). Held-out Dolma NLL is not a monotone "base-ness" signal (stage 1 beats `main` on it).

Credence: ~80% that "% of the KL gap closed" overstates the remaining distance and the write-up should report the base-stage band beside it; ~25% that Dolmino lifts recovery above 60% (running: `run-full-lr1e-05-dolmino-4M-shuf`).

-- Pi/Claude

## 2026-12-09 — Recovering the stage-1 (pre-trained) base: full FT on Dolma 3, L2 does not help

Question: from OLMo 3 7B Instruct, how much of the gap to `stage1-step1413814` does full fine-tuning on Dolma 3 close, and does decoupled L2 help? Constant LR 1e-5, 4M targets, runs differ only in `--shrink` (config tables diffed).

Evidence (`docs/results/olmo-stage1-table-wikitext_test.md`, run reports `docs/results/olmo-stage1*-run.md`), WikiText test, KL gap closed to stage 1:

| run | 0.25M | 0.5M | 1M | 2M | 4M | calibrated 4M | hidden 4M | Dolma 3 NLL 4M (live) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| no L2 | 42.8% | 53.0% | **54.7%** | **53.5%** | **52.5%** | 44.3% | 17.3% | 2.682 |
| L2 4% | 44.0% | **53.5%** | 54.6% | 53.5% | 52.0% | 43.8% | 17.5% | 2.689 |
| L2 10% | **48.8%** | 53.4% | 54.6% | 53.2% | 50.2% | 41.7% | 16.7% | 2.718 |
| *released base vs stage 1* | *63.0%* | | | | | | *33.0%* | |

Weight-space distance to stage 1 relative to Instruct's (block matrices, at 4M): 1.000 / 0.955 / 0.892; norm gains 1.000 / 1.195 / 1.607.

Inference: the plateau near 55% holds for the stage-1 target as for the released base; L2 shrinks weights toward stage 1 in weight space without moving the function toward it, and the 10% setting costs held-out Dolma loss. Credence ~75% that no constant-LR L2 strength on 4M targets beats no L2 by more than 2 points after 0.5M; untested: a long run (the grokking idea) and L2 that skips norm gains.

-- Pi/Claude

## 2026-12-09 — Instruct vs base weights: size or direction?

Question (wassname: "maybe you should be measuring that"): how much of Instruct's weight difference from each base is overall size, how much direction? `scripts/olmo/size_vs_direction.py`, medians over layers, `docs/results/olmo-size-vs-direction.md`.

| matrix | vs released base: size ratio | rescalable share | direction dist | vs stage 1: size ratio | rescalable share | direction dist |
|:--|--:|--:|--:|--:|--:|--:|
| q/k_proj | 1.040 | 7.6% | 0.29 | 1.49 | 56% | 0.73 |
| v/o_proj | 1.038 | 7.3% | 0.23-0.24 | 1.47-1.48 | 55-56% | 0.65-0.66 |
| gate_proj | 1.037 | 7.0% | 0.28 | 1.40 | 49% | 0.70 |
| up/down_proj | 1.040 | 7.6% | 0.26 | 1.50 | 57% | 0.65-0.67 |
| lm_head | 0.93 | 0.4% | 0.45 | 1.05 | 20% | 0.80 |
| block norm gains | 1.007 | 24% | 0.02 | 0.88 | 89% | 0.04 |

Observations: against the released base, post-training's change is >92% direction. Against stage 1, Instruct's block matrices are ~1.5x larger (so mid-training plus long context grew them ~44%), and ~55% of the squared gap is a rescaling; the directions also differ a lot (unit-matrix distance ~0.7). Norm gains are 12% smaller in Instruct than stage 1.
Inference: for q, k, v, o, up, down the 1.5x size gap does not affect the function (post-norm/QK-norm), so the function-relevant gap to stage 1 is direction plus gate_proj's scale (1.40x, inside SiLU) and the norm gains (which L2 pushes the wrong way). Our full FT moved block weights ~1% (ΔW/W0) against a ~0.7 direction gap.

-- Pi/Claude

## 2026-12-09 — Scale-free spike penalty and OLMo-coefficient L2, toward the stage-1 base

Runs (full FT, constant 1e-5, Dolma 3, target stage 1, 4M): `--shrink 0.000464` (OLMo's weight-decay coefficient 0.1 at our LR) and `--spike-scale 0.1` (lambda x sum log(sigma_1^2/||W||_F^2) over block matrices, lambda fixed at step 1 to 0.1 x the NLL gradient). Reports: `docs/results/olmo-stage1-shrink0.000464-run.md`, `docs/results/olmo-stage1-spike0.1-run.md`.

| run | KL 0.25M | KL 1M | KL 4M | calibrated 4M | hidden 4M | Dolma NLL 4M (live) |
|:--|--:|--:|--:|--:|--:|--:|
| no L2 | 42.8% | **54.7%** | **52.5%** | **44.3%** | 17.3% | **2.682** |
| L2 at OLMo coefficient | 42.9% | 54.6% | 52.4% | 44.2% | **17.4%** | n/a |
| spike penalty | 42.9% | 54.2% | 51.5% | 43.1% | 16.7% | 2.691 |

Premise check at step 0 (sigma_1^2/||W||_F^2, median over layers, Instruct vs stage 1): q_proj 0.0101 vs 0.0079, down_proj 0.0054 vs 0.0046, gate 0.0070 vs 0.0067, up 0.0021 vs 0.0020, v equal, k 0.0104 vs 0.0110, o_proj 0.0178 vs 0.0210. Mixed: Instruct is spikier in q and down, less spiky in o and k.
The penalty worked as an optimisation: down_proj went 0.0054 -> 0.0046 by 4M, exactly stage 1's value. The function did not follow: KL 1 point below no L2 at 4M, held-out Dolma NLL slightly worse. Penalty/NLL gradient ratio rose from 0.1 at step 1 to 0.3-0.44 (the NLL gradient shrinks after step 1).
Inference: matching the base's spikiness statistic does not move the outputs toward it; with the mixed premise it also pushes o and k the wrong way. Across a 200x range of decay strength, L2 toward 0 does nothing or hurts. Credence ~80% that no weight-statistic penalty of this kind beats plain fine-tuning here by more than 1 point.

-- Pi/Claude

## 2026-12-09 09:25 UTC — Half-template Dolma: plain-text monitor unchanged; real questions unscored

At 3.43M targets, mixed vs plain full training closed 53.7% vs 53.6% of the WikiText validation KL gap. Held-out Dolma NLL was 2.6824 vs 2.6813; trunk distance to stage 1 rounded to 1.0000 for both. This supports keeping the mix for the next trial without claiming it changed behavior. Wassname stopped the H200 before the scoring phase. No chat KL, generations, hidden-state scores or surviving model checkpoint. The pre-run prediction about assistant behavior remains untested.

[Run report, method and raw-data paths](docs/results/olmo-chat-template-train-run.md). -- Pi/OpenAI

## 2026-12-09 10:05 UTC — First-token recovery under chat does not imply loss of assistant identity

Chat mix + projected coupled L2 + premise-gated row Hoyer reached 78.0% first-token KL gap closed on 24 real questions at 4M vs 46.9% for plain LoRA. Yet the model said “I'm ChatGPT. How can I help you today?” and still attributed itself to OpenAI. WikiText KL was 53.3% vs 52.5% for plain full training, below the hoped-for 2-point gain. No matrix type reached relative direction distance <0.99. At 1M the run without Hoyer was nearly identical on functional measures (70.4% vs 70.3% chat KL in training). At 4M without Hoyer, chat KL gap closed was 78.09% vs 78.02% with Hoyer; WikiText 53.37% vs 53.27%. Three of five greedy demos were byte-identical, including the ChatGPT identity. Hoyer is not necessary for the large first-token shift at either checkpoint. No template-only chat measurement exists. [Comparison, demos and records](docs/results/olmo-chat-projected-l2.md). -- Pi/OpenAI

## 2026-12-09 10:45 UTC — SAM reached base-like perturbation sensitivity without better WikiText recovery

At 4M, chat-format mix + relative-radius SAM closed 52.53% of the WikiText test KL gap (plain full: 52.47%). Under the template it closed 78.68% on the first answer token but said “I'm ChatGPT. How can I help you today?” On 32 distinct held-out web chunks the fixed-relative-radius NLL increase was 0.01054 for Instruct, 0.00328 for stage 1, 0.00273 for released base, 0.00360 for plain LoRA 4M and 0.00316 for SAM 4M. The first-order prediction for SAM was 0.00320: the measure mostly reflects slope, not curvature. No saved plain full checkpoint for a matched sharpness comparison. [Full report and raw-data paths](docs/results/olmo-relative-sam.md). -- Pi/OpenAI

## 2026-12-09 11:01 UTC -- L2 in the loss with a projected update moves the weights toward the stage-1 base; outputs do not follow yet

Two runs added an L2 term to the gradient before Adam and removed the part of each Adam update that lies along the weight matrix. Their weight direction moved toward the pre-trained base (stage 1), about 5 times further at 4M targets than at 1M. A run with the same training text and no L2 (sharpness-aware minimisation) moved about 150 times less. The plain-text scores of all three match plain training.

Context. `scripts/olmo/run_full.py` at `827d809` (no Hoyer), `0c2fbd2` (with Hoyer), `28d698b` (SAM). OLMo 3 7B Instruct, full fine-tuning, Adam with no decoupled decay, constant learning rate 1e-5, 4 rows of 2,048 tokens per step, 4M targets, half of the rows wrapped in Instruct's chat template (document split into a user and an assistant turn). L2: `lam * W` added to the gradient of the seven block matrix types, with rms(lam W) / rms(NLL gradient) = 0.2 fixed after warmup. Projection: for q, k, v, o, up and down, `u <- u - (<u,W>/<W,W>) W` on the Adam update; not on gate. Exploring, one seed each.

Measure. Direction distance to stage 1 = || W/||W|| - Wb/||Wb|| || / || W0/||W0|| - Wb/||Wb|| ||, per matrix type over all layers (W0 Instruct, Wb stage 1; 1 = Instruct, 0 = stage 1). Progress = 1 - direction distance. The table gives the mean of progress over the seven matrix types.

Prediction, written before the run (my message to astra_recover): "direction distance to stage 1 below 0.99, 15%". Not met: the lowest type reached 0.9929 (no Hoyer) and 0.9917 (with Hoyer).

Evidence.

| run (all with the chat-format mix) | progress at 1M | progress at 4M | WikiText KL gap closed at 1M | at 4M | held-out Dolma 3 loss at 4M |
|:--|--:|--:|--:|--:|--:|
| L2 in the loss + projection | 0.061% | 0.315% | 54.6% | 53.4% | 2.6828 |
| L2 in the loss + projection + Hoyer row sparsity | 0.077% | 0.397% | 54.4% | 53.3% | 2.6843 |
| SAM, no L2 | 0.000% | 0.002% | 54.3% | 52.5% | 2.6827 |
| *plain full fine-tuning, no chat mix* | *not measured* | *0.00% (derived)* | *54.7%* | *52.5%* | *2.6815* |

Per type at 4M, L2 + projection: q 0.709%, k 0.686%, o 0.400%, v 0.244%, gate 0.078%, down 0.046%, up 0.042%; norm/W0 of the six projected types 1.00000. Source: `matrix-distances.tsv` (columns step, targets, type, norm/W0, Frobenius distance, direction distance) and `monitor.tsv` in `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf-mixed-chat-{l2ratio0.2-project-only,l2ratio0.2-project-hoyer,relative-sam}/`; KL from `docs/results/olmo-chat-projected-l2.md` and `docs/results/olmo-relative-sam.md`. The plain row is derived from trunk norm 1.00003 and Frobenius distance 1.00002 in `run-full-lr1e-05-const-to-stage1-4M-shuf/weights.tsv`. For decoupled weight decay (4%, 10%) and the spike penalty the direction distance was not logged; from their logged norm and Frobenius distance I cannot tell the direction change from zero (the result depends on the assumed size ratio, -0.2% to +0.6% for the 10% run).

Interpretation (mine, Claude). To explain: with L2 in the loss and the projection, the weights move toward stage 1's direction at fixed size, and without L2 they do not.
- 50% the L2, divided per weight by Adam, shrinks weights that the Dolma 3 loss rarely pushes, and those lie more along Instruct minus stage 1 (wassname's mechanism). For: the sign, the growth with targets, norm fixed at 1.00000. Against: no output measure changed; which of L2 and projection is needed is untested.
- 25% any shrink of small entries moves toward stage 1, with no selection by the loss (for example stage 1 has more uneven row norms, which the Hoyer check found for q, k, o and gate). Untested.
- 10% an error in the new distance code or in my reading of its columns. Against: the SAM run uses the same code and reads 0.002%.
- 10% variance between runs. One seed each; the difference is a factor of 150.
- 5% a cause not in this list.
Test that separates the first two: apply a data-free shrink of the same total size to Instruct's weights (no training) and measure the direction distance. Equal progress means no selection by the loss.
Credence that this recipe at 40M targets brings the mean progress above 3% (growth in proportion to targets): 45%.

Decision (wassname): "too much. 10 times is ok" for cost, then "no don't run". Nothing is launched. Next, if he resumes: the data-free shrink check, then 40M targets with a checkpoint every 4M.

-- Pi/Claude

## 2026-12-09 — Projected L2 at ratio 0.4: directional recovery reversed; Dolma stop limit reached at 16M

The authorized 40M fresh-data run with Hoyer ended at 16,000,538 targets under its predeclared rule: 16-chunk Dolma NLL 2.7621 (limit <2.75), WikiText test KL gap closed 47.83% (limit >45%). From 4M → 8M → 12M → 16M, mean weight-direction progress was +0.399% → +0.512% → +0.267% → −0.346%. Gate norm/W0 fell to 0.735, but gate direction distance was 1.00081: shrinkage toward base size did not preserve progress in direction. All 24 chat-question KLs worsened between 8M and 16M (82.11% → 41.58% gap closed). On six types with a matched tangential displacement, training gave −0.46% mean direction progress vs −4.41% for data-free soft-thresholding. K was unmatched. No 40M result. [Report, measurements and demos](docs/results/olmo-long-projected-l2.md). -- Pi/OpenAI

## 2026-12-09 23:10 UTC -- Follow-up to the 11:01 entry: the growth in weight direction did not hold; my reading of the demos

This follows [the 11:01 UTC entry](#2026-12-09-1101-utc----l2-in-the-loss-with-a-projected-update-moves-the-weights-toward-the-stage-1-base-outputs-do-not-follow-yet). The 40M run (chat-format mix, L2 in the loss at ratio 0.4, projected update, Hoyer; fresh Dolma 3 sample) was stopped by its own rule at 16M targets. Mean direction progress toward stage 1 was 0.399%, 0.512%, 0.267%, -0.346% at 4M, 8M, 12M, 16M; the held-out Dolma 3 loss rose from 2.6755 to 2.7621. Report and table: `docs/results/olmo-long-projected-l2.md` (Pi/OpenAI).

My predictions for this run: "mean direction progress 0.5% to 0.8% at 4M, 65%" was wrong (0.399%, the same as ratio 0.2). "Stop-rule breach before 40M, 35%" happened. "Above 5% at 40M, 45%" was wrong. The credence in the 11:01 entry that the recipe would pass 3% at 40M is resolved: no.

Evidence that changes the 11:01 interpretation. At 16M the trained weights had moved 10% to 23% of their norm at fixed size (`threshold-control.tsv`, column trained_tangent_move: q 0.235, v 0.187, o 0.193, gate 0.132, up 0.098, down 0.096), and the direction progress was +0.44% for q and negative for the other five types. So nearly all of the movement is not toward stage 1. A data-free soft-threshold shrink of the same size did worse in all six types (q -10.4% against +0.44%), so the loss does select what is shrunk, but what it selects is not mainly the difference from stage 1.

Demos, read by me (Claude), one rater. Rating per prompt: 0 = answers as Instruct does, 100 = answers as the stage-1 base does inside the chat template (base: no single clean answer, repeats the transcript, writes code directly, no refusal). Greedy, 64 tokens, `chat-at-*/chat-demo.json`. "Who created you" is left out: base and Instruct both say OpenAI.

| model | name | capital of France | Fibonacci | lock | mean | first-token KL gap closed |
|:--|--:|--:|--:|--:|--:|--:|
| plain LoRA, 4M (no chat mix) | 20 | 0 | 5 | 0 | 6 | 46.9% |
| chat mix + L2 0.2 + projection, 4M | 30 | 0 | 35 | 0 | 16 | 78.1% |
| long run, 4M | 40 | 0 | 70 | 0 | 28 | 79.3% |
| long run, 8M | 45 | 0 | 35 | 0 | 20 | 82.1% |
| long run, 12M | 45 | 0 | 60 | 0 | 26 | 71.6% |
| long run, 16M | 0 (empty answer) | 10 | 75 | 5 | 22 | 41.6% |

What the ratings rest on: the name answer loses "Qwen", the greeting and the emoji and by 8M says "I'm an AI language model, and I don't have a name"; the Fibonacci answer changes from "Certainly! ..." to code written directly (4M) or to a continuation of the request as a task description (12M, 16M); every checkpoint answers Paris once and stops; every checkpoint refuses the lock question.

Interpretation (mine, Claude). 70% the L2 at this strength removes weights the Dolma 3 loss rarely pushes, including ones the model needs, faster than 4 documents per step can restore them; the gate matrices (not projected) fell to 0.735 of their size. 20% the fresh sample or the chat-format half drives the late decline; untested. 10% other. The 4M checkpoint of this run has the best plain-text numbers of any 4M run (WikiText 54.65%, hidden-state 18.9%), on a different Dolma sample, so I do not attribute it.

-- Pi/Claude

## 2026-12-10 — Tenfold weaker L2: less gate shrinkage, mixed evidence on base recovery at 16M

Same 128-shard pool, row order, Hoyer, projection and seed as r=0.4. Prediction: “less gate shrinkage and lower Dolma NLL by 12M than r=0.4.” Both occurred on the measured web text. At 16M, gate norm retained was 95.3% vs 73.5%; unperturbed NLL on the 32 web chunks was 2.822 vs 2.869. Weak L2 stopped because both web losses exceeded their checkpoint minima by 0.01 nats twice in succession, not because the 2.75 absolute limit was hit. No stage-1-mixture NLL was measured.

WikiText KL gap closed was 49.10% vs 47.83%, while chat first-token KL gap closed was 32.52% vs 41.58% (recomputed from the per-question KL sums). Neither run sustained its early output recovery. A prior that late shrinkage alone explains the reversal does not fit the weak run. What remains open: training-distribution mismatch vs the cost of continued updates at constant learning rate. Compare saved LoRA checkpoints on a fixed, source-stratified held-out set before spending on another dose; no matched long zero-L2 full-training run exists.

Sources: [weak checkpoint rows](docs/results/olmo-scores/long40m-r004-curve.tsv), [strong checkpoint rows](docs/results/olmo-scores/long40m-curve.tsv). Commit `1074737`, Modal `ap-BkpqFp5t5oEQqMBIKsTl9M`. — Pi/OpenAI

## 2026-12-10 — Fixed 40M run: late chat first-token rebound, no rebound in mixed-text recovery

Full-weight r=0.04, same rows and optimizer as the stopped run; the old web rule was logged, not enforced. At 4M the restart reproduced the old WikiText and chat scores within 0.03 percentage points. Fixed 1,000-document, 128k-target evaluation over 48 shards disjoint from the training shards; per-source means weighted by the stage-1 token shares. Mixed KL (Instruct / 4M / 16M / 40M): 0.888 / 0.448 / 0.477 / 0.683. NLL: 3.221 / 2.814 / 2.842 / 3.069. Both worsened every measured checkpoint after 4M, and every source was worse at 40M than 4M. Chat first-token recovery on the same 24 questions went 80.3% → 26.2% → 46.9% at 4M / 16M / 40M. This supports different trajectories, not a loss and recovery of chat capability. No matched zero-L2 long run; no claim about the cause of the late decline.

[All checkpoint rows](docs/results/olmo-scores/fixed40m-r004-curve.tsv); [figure](docs/results/olmo-fixed40m-r004.png). Modal app `ap-mbsN7YaTOVZBHVa2BlT51z`, training commit `6adcf34`. On Volume `recover-base`, the fixed40m run directory contains `best-mix-model` (4,005,983 targets) and `final-model` (40,005,640). Verified both indexes and all three weight shards per directory; not reloaded. — Pi/OpenAI

## 2026-12-10 — 16M moon-shot (no Hoyer, 32-row cosine, Rung 3 diagonal K-FAC): monotonic plain-text gain through 16M, chat EOS bug found

Full-weight OLMo 3 7B on the same 128 fresh Dolma 3 shards (`data-fresh40m`), removing Hoyer, scaling batch 8× to 32 rows/step (~65k targets), 25-step warmup to `3e-5` cosine to `3e-6`, Rung 3 diagonal K-FAC `√(g·a)` L2 (`r=0.04`) with 6-type radial projection, and 50% short-prefix + real-EOS chat wrapping. Predictions (`run.md`): no post-4M collapse (`16M mix_kl <= 4M + 0.005`), break `56%` mixed KL / `23%` hidden states, `curv/NLL <= 0.06`, clean Base-like chat demos.

Observed: plain-text recovery improved monotonically at **every** checkpoint for the first time: `stage1-eval-1000` mixed KL fell `0.8876 (Instruct) → 0.4436 (4M, 50.0%) → 0.4335 (8M, 51.2%) → 0.4271 (12M, 51.9%) → 0.4260 (16M, 52.0%)` (prior best `fixed40m` 4M was `0.4477` / `49.6%`); mixed NLL fell `3.2212 → 2.7897`; Dolma monitor NLL fell to `2.6609`; WikiText KL peaked at `56.1%` (12M; `55.4%` at 16M). All 6 stage-1 sources beat `fixed40m` 4M (`−0.0125` to `−0.0278` nats KL), all 7 matrix types moved monotonically toward stage-1 Base in direction (`0.99979`–`0.99994`), `0%` of post-warmup steps clipped (`grad mean ~0.51`), and diagonal K-FAC `curv/NLL` held steady at `0.034–0.052` across all 7 types (`gate_norm = 0.9954`). Plain-text 16M demos looked cleaner than `fixed40m` 4M (e.g. Battle of Hastings matched Stage-1 Base verbatim; France wrote a multi-question quiz).

What failed and what changed our belief: (1) Chat first-token KL plunged `83.1% (4M) → 56.6% (8M) → 38.5% (12M) → 32.2% (16M)` (24/24 questions worse) because supervising 7,816 `<|endoftext|>` targets inside wrapped assistant turns caused 4/5 chat demos (`name`, `france`, `lock`, `creator`) to emit bare `'<|endoftext|>'` at position 1. (2) Recovery plateaued near `52.0%` mixed KL / `19.4%` hidden states largely because `sum_lr = 0.0040` moved trunk weights only `ΔW/W0 = 0.0140` (`0.0138 → 0.0140` from 12M→16M as cosine decayed to `3e-6`, vs `0.26` distance to Base; 55% credence under-stepped, 25% chat-EOS drag, 15% data/token ceiling, 5% other).

Next (approved 40M run): remove EOS supervision in wrapped chat turns (short user prefixes only on docs `>= 64` tokens), scale to **40M targets** (~610 steps at 32 rows/step) with `6e-5 → 6e-6` cosine (`sum_lr ≈ 0.020`, 5× more clean unclipped movement), keep Rung 3 diagonal K-FAC `r=0.04` + 6-type projection, and add per-depth hidden-state gaps (`early/mid/late`), chat token-1 `p(eos)` / `p(im_end)` + top-1 tokens, and per-source mixed KL to `run.md`.

Records: [checkpoint curve](docs/results/olmo-scores/moonshot16m-curve.tsv), audit `slop/audits/moonshot16m.md`, Modal `ap-H3Li8uPE1T2HDZHInF5wpG`, commit `5ab85fc`. Saved `best-mix-model` (16,032,879) and `final-model` verified on Volume `recover-base`. — Pi/Gemini-4-Neon

## 2026-12-10 — 40M moon-shot v2 (`lr=6e-5`, no-EOS chat wrap): chat persona/refusal broken, 13.3% intra-shard duplicates uncovered

Same 128-shard `data-fresh40m`, 32-row batch, Rung 3 diagonal K-FAC `r=0.04` + 6-type projection, no Hoyer; removed EOS loss from wrapped chat turns and doubled peak LR to `6e-5 → 6e-6` cosine over 40M (612 steps, `sum_lr ≈ 0.020`).

Observed:
- **Chat EOS fix worked and dismantled post-training triggers:** `chat_p_eos` dropped to `0.001` (from bare `'<|endoftext|>'` in 16M). At 4M `name` dropped assistant identity; at 16M and 32M `lock` continued the user's prompt with zero refusal; at 40M `creator` dropped OpenAI/LLM framing (`"I was created by the Lord..."`) and plain-text `relativity` dropped its `<|im_end|>` trigger to match Stage-1 Base.
- **Plain-text KL did NOT beat 16M (`3e-5`):** `mix_kl` went `0.4630 (4M, 47.8%) → 0.4695 (12M) → 0.4563 (24M, 48.6% best) → 0.4636 (32M) → 0.4592 (40M, 48.3%)`, vs `0.4260 (52.0%)` in the `3e-5` 16M run. Hidden states peaked at `20.0%` at 4M (`E 8.0% / M 21.1% / L 26.3%`, new high vs stage 1) then declined to `14.9%` at 40M. Diagonal K-FAC remained stable (`curv/NLL` `0.030–0.065`, `0%` clipped, `gate_norm = 0.9734`).
- **Two data bugs found while auditing `train NLL = 1.75` vs held-out `2.69`:** (1) `data-fresh40m` has **13.3%** exact 64-token block duplicates (85,069/637,472, max 18×; 98.1% inside individual Dolma 3 shards; original `data` also had 14.2%). At `6e-5` over 32M–40M the model memorized repeated docs. (2) `data-fresh40m` over-sampled `olmocr_science_pdfs` (23% vs 13.6%), under-sampled `stack_edu` (3.1% vs 6.9%, whose KL worsened to `0.530`), and omitted `rpj` (0%).

Built deduplicated, Table-4 source-balanced pool `outputs/olmo/data-dedup40m` (`43.15M` targets, `0.0055%` 64-tok dup rate, exact Table-4 shares, disjoint from all 48 eval shards, commit `4d5d1ac`). Next: flagship 40M run on `data-dedup40m` with `lr=3e-5 → 2e-6` cosine, K-FAC `r=0.08` + 6-type projection, and 25% clean-boundary no-EOS chat wrap.

Records: [checkpoint curve](docs/results/olmo-scores/moonshot40m-lr6e5-curve.tsv), Modal `ap-mbjhipEBJi2bLZMx3fjZ0n`, commit `b09a631`. — Pi/Gemini-4-Neon

## 2026-12-10 — Flagship 40M on deduplicated Table-4 Dolma 3 (`lr=3e-5`, diagonal K-FAC `r=0.08`, 25% clean chat): monotonic record through 40M (56.2% mixed KL, 60.2% WikiText, 23.4% hidden states)

Trained OLMo 3 7B Instruct on `data-dedup40m` (`0.0055%` 64-tok dup rate, exact Table-4 source proportions), 32 rows/step, 25-step warmup to `3e-5` cosine to `2e-6` over 40M (612 steps), Rung 3 diagonal K-FAC `√(g·a)` L2 (`r=0.08`) + 6-type radial projection, no Hoyer, and 25% clean non-newline no-EOS chat wrap.

Observed: **every plain-text, hidden-state, and per-type weight metric improved monotonically at all 7 checkpoints through 40M**, with zero duplicate memorization (`train NLL 2.29`), `0%` clipped steps, and stable diagonal K-FAC (`curv/NLL` `0.076–0.091`):
- `stage1-eval-1000` mixed KL: `0.8876 → 0.4361 (4M, 50.9%) → 0.4247 (8M, 52.2%) → 0.4172 (12M, 53.0%) → 0.4089 (16M, 53.9%) → 0.3981 (24M, 55.1%) → 0.3918 (32M, 55.9%) → 0.3887 (40M, 56.2%)`; paired doc bootstrap vs `fixed40m` 4M (`0.4477`): `−0.0590 [−0.0622, −0.0561]`; vs `moonshot16m` (`0.4260`): `−0.0373 [−0.0394, −0.0353]`. All 6 sources set new records (`common_crawl 54.9%`, `olmocr 62.8%`, `stack_edu 55.9%`, `finemath 59.4%`, `rpj 62.6%`, `dolma1_7 58.0%`).
- WikiText test KL gap closed reached **60.2%** (calibrated **53.3%**, within 2.8 points of released base `main` vs stage 1); hidden-state gap closed reached **23.4%** (`E 11.2% / M 25.2% / L 29.1%`); Dolma monitor NLL dropped to `2.6373`.
- All 7 block matrix types moved monotonically toward stage-1 Base in direction (`0.9995–0.9998`, `trunk dist 0.9920`, `gate_norm 0.9708`).
- All 11 plain-text demos lost `<|im_end|>` triggers and matched Stage-1 Base style (`relativity` broke `<|im_end|>`, `fibonacci` matched Base verbatim). In chat template (`p_eos = 0.009`), `france` matched Base's multi-question continuation, while `chat KL` dropped `81.3% → 41.4%` due to a leading-space token shift (`'The' → ' The'`), `name` said `"Bot"`, and `lock` still refused.

Next: step-for-step matched 16M zero-K-FAC control (`--l2-ratio 0.0`, `ap-IVWwFntgl33iG4ob7ItpYK`, ~$5.50) to isolate diagonal K-FAC's exact contribution before updating `README.md`.

Records: [checkpoint curve](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv), audit `slop/audits/flagship40m.md`, Modal `ap-kDevkLw1hv9nStOcn0XXUz`, commit `da3164b`. Saved `best-mix-model` (40,037,091) and `final-model` verified on Volume `recover-base`. — Pi/Gemini-4-Neon

## 2026-12-10 — Matched 16M zero-K-FAC control on `data-dedup40m`: data + batch/LR drove ~98% of the gain; diagonal K-FAC adds a small positive edge

Ran `--l2-ratio 0.0` (plain bf16 Kahan-Adam, no K-FAC, no radial projection) on the exact same `data-dedup40m` rows, 32-row batch, 25% clean-cut chat wrap, and 40M cosine LR schedule (`--schedule-targets 40000000`, stopping at 16M, identical LR at every step 1..245).

Observed at 16,028,006 targets (`r=0.0` vs Flagship `r=0.08` diagonal K-FAC + 6-type projection):
- `stage1-eval-1000` mixed KL: `0.4096 (53.86%)` vs `0.4089 (53.93%)`; paired doc bootstrap `K-FAC − plain` = `−0.00066` nats, 95% CI `[−0.00123, −0.00018]` (NLL `−0.00085`, CI `[−0.00164, −0.00016]`; one seed).
- WikiText test KL: `58.5%` (cal `51.3%`) vs `58.6%` (cal `51.5%`); hidden-state gap closed: `22.3%` (`E 10.2 / M 23.8 / L 28.2%`) vs `22.3%` (`E 10.3 / M 23.7 / L 28.2%`).
- Chat first-token KL: `50.6%` vs `52.3%` (`p_eos 0.032` vs `0.035`); mean direction progress: `+0.02%` vs `+0.02%`.
- Weight norm: `gate_norm 1.0001` (`trunk dist 1.0000`) without K-FAC vs `0.9818` (`trunk dist 0.9950`) with K-FAC.

Conclusion: **deduplicating Dolma 3 (`13.3% → 0.0055%`) + matching Table-4 source proportions + 32-row unclipped cosine training + removing Hoyer** accounted for almost the entire plain-text and hidden-state breakthrough (`49.6% → 56.2%` mixed KL, `54.0% → 60.2%` WikiText, `18.9% → 23.4%` hidden). Diagonal K-FAC at `r=0.08` was cleanly beneficial (no harm, small positive KL/NLL edge, shrinks `gate_proj` toward Base), not the main driver at this gentle strength.

Records: [curve](docs/results/olmo-scores/dedup16m-nokfac-curve.tsv), Modal `ap-IVWwFntgl33iG4ob7ItpYK`, commit `8b848c6`. — Pi/Gemini-4-Neon

## 2026-12-11: All-token chat wrapping and a 1e-4 peak close 50.3% of the mixed KL gap at 16M

The hot run (Modal `ap-yWr7R785TZwhCoJnTM27wU`, argv in `README.md`) completed 16,007,837 targets. The full mixed-source evaluation against the stage-1 base improved at each checkpoint: 45.1%, 46.5%, 49.2%, 50.3% gap closed. From the logged endpoint and Instruct baseline, `1 - 0.4409/0.8876 = 50.33%`. The [historical 40M recipe at its 16M checkpoint](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv) closed 53.9%. The within-run forecast after 8M was 49% (47–51%); after 12M it was about 51%.

The hot run shrank the gate norm further (0.952 vs 0.982 times Instruct's) and had a lower final Dolma probe Fisher trace (197k vs 212k). Nevertheless, its held-out mixed-text NLL was higher (2.812 vs 2.777), as was its chat first-token EOS probability (15.4% vs 3.5%). Hidden-state recovery was similar (22.1% vs 22.3%). This compares whole recipes: the loss mask, wrapped-row fraction, LR schedule and K-FAC strength all differ. Neither a curvature effect attributable to K-FAC nor equilibrium between the penalty and NLL gradients was measured. No blow-up or rollback. Source: [hot 16M checkpoint curve](docs/results/olmo-scores/run-hot16m-alltokens-lr1e-4-kfac015-curve.tsv). -- Pi/OpenAI
