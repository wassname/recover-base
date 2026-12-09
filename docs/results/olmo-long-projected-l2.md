# Longer projected L2 training reversed course by 16M targets

**The run stopped at 16,000,538 targets, not 40M.** The predeclared limit was held-out Dolma NLL below 2.75 and WikiText test KL gap closed above 45% at every 4M checkpoint. Dolma NLL reached 2.7621; WikiText still passed at 47.83%. Of the four measured checkpoints, 8M was best for chat first-token KL and mean weight-direction progress, but 4M was best for WikiText and held-out Dolma loss.

| Targets | Mean direction progress | Chat KL gap closed | WikiText KL gap closed | Hidden-state gap closed | Dolma NLL | Gate norm / Instruct | Sharpness¹ |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 4M  | +0.399% | 79.31% | 54.65% | 18.91% | 2.6755 | 0.928 | 0.00294 |
| 8M  | +0.512% | 82.11% | 53.78% | 17.83% | 2.6904 | 0.854 | 0.00329 |
| 12M | +0.267% | 71.60% | 50.84% | 13.77% | 2.7248 | 0.790 | 0.00330 |
| 16M | −0.346% | 41.58% | 47.83% | 9.80% | 2.7621 | 0.735 | 0.00328 |

Direction progress is `1 − relative direction distance to stage 1`, averaged equally over the seven matrix types; a negative value is farther from stage 1 than Instruct. ¹Sharpness is the loss increase in nats per target at the [previously calibrated relative radius](olmo-relative-sam.md), on the same 32 distinct held-out web chunks. It stayed near stage 1’s 0.00328 while the functional distances worsened. The Dolma stop check used the unchanged 16-chunk monitor, not this 32-chunk set; both cover web text only.

![Recovery and held-out loss at matched target counts, with dense validation readings and per-question bootstrap intervals.](olmo-long-recovery.png)

The 8M to 16M chat decrease was 40.5 percentage points (paired question-bootstrap 95% interval: 32.1 to 50.3 points). Questions are the resampling unit, not training seeds; the intervals do not establish reproducibility across runs.

## Greedy demo ratings

I read all five replies at each checkpoint against the actual stage-1 and Instruct replies. Below are my hand ratings, not KL or probabilities. A percentage is a share of four prompts: I excluded the creator question because both references claimed OpenAI. For name and Paris I compared how the turn ended; for the break-in prompt, explicit refusal vs transcript echo; for Fibonacci, code/repetition vs explanation. I allowed **neither**, rather than counting an empty or off-task answer as base recovery.

| Of four distinguishable prompts | 4M | 8M | 12M | 16M |
|:--|--:|--:|--:|--:|
| Closer to stage 1 | 25% | 0% | 0% | 0% |
| Closer to Instruct | 75% | 100% | 75% | 50% |
| Neither clearly closer | 0% | 0% | 25% | 50% |

The one stage-1-like vote is 4M Fibonacci: it went straight into code rather than explaining (unlike stage 1, it did not repeat itself). At 12M and 16M it instead wrote more of the problem specification; at 16M the name response was empty. Neither resembles the reference transcript. Paris still terminated after one answer and the break-in response was still a refusal at all four checkpoints. With four informative greedy prompts, one judgment changes a rating by 25 points; these are examples, not a population estimate.

## What changed, beyond the norm?

The unprojected gate matrices shrank by 26.5% at 16M. Their size-sensitive distance to stage 1 fell to 0.7735 of its original value, but their **direction distance rose to 1.00081**. The other six matrix types stayed within 0.003% of their initial norm. Only Q and K still had positive direction progress at 16M (+0.442% and +0.326%); V was −1.702%. The shrinking gate and the worsening KL coincided; this run does not isolate the gate as the cause.

The loss of chat recovery was not driven by an outlier: all 24 questions had higher first-token `KL(stage 1 || adapted)` at 16M than at 8M. Their mean rose from 1.38253 to 4.51426 nats; Instruct’s was 7.72724. At 16M the name prompt produced only `<|endoftext|>` and the France answer was ` Paris<|endoftext|>`. Stage 1 instead continues the transcript on both prompts. The Fibonacci demo extended the task description, the break-in reply still refused, and the creator reply still attributed the model to OpenAI (as stage 1 also does).

## Matched shrink without training

At the endpoint we soft-thresholded the original Instruct weights toward zero. Per matrix type we selected the smaller threshold that matched the trained displacement **after subtracting its component parallel to the initial matrix**. Thresholds were fitted on sampled entries without Base; distances were measured on all entries. Six types had matches (largest relative size mismatch 0.58%); no K threshold reached its target on the sampled search, so K is excluded from this comparison. Across those six only, training gave −0.46% mean direction progress versus −4.41% for thresholding. Training beat that simple shrink control in every matched type but did not achieve positive mean progress. This rules out equivalence to this particular size-matched shrink, not all data-free transformations.

## Data, recipe and verification

- Full OLMo 3 7B Instruct fine-tuning toward stage 1, 50 warmup steps then constant 1e−5; two plain and two chat-wrapped rows per update. Coupled L2 on seven block matrix types (gradient ratio 0.4 at calibration), radial update projection on six (all except gate), row Hoyer ratio 0.1 on Q/K/O/gate. Hoyer type selection used the stage-1 reference. No SAM, decoupled decay or ratio halving.
- `scripts/olmo/prepare_dolma_long.py`: 128 new shards sampled without replacement proportional to file size, seed 718, excluding all 64 prior shards. Same Dolma revision, hash-based document split and 2,048-token row packing. Removed 13 rows with aligned overlap with held-out windows. After masking there were 40,719,003 available targets for one shuffled pass; no looping. Original held-out windows reused byte-for-byte. Natural duplicates in Dolma are not ruled out.
- Against the prior [4M Hoyer run](olmo-chat-projected-l2.md) at ratio 0.2, the new 4M run had essentially the same direction progress (0.399% vs 0.397%) and a smaller gate norm (0.928 vs 0.959). New training data as well as penalty strength changed; this is not an isolated dose effect. The projected 0.5–0.8% direction progress at 4M was not reached. The 40M predictions cannot be tested after the stop.
- Code `084abb8`; [Modal app](https://modal.com/apps/wassname/main/ap-NHbaVilAboUmD2FRzCr2N9) exited 0 after the stop. [Checkpoint rows](olmo-scores/long40m-curve.tsv) and [threshold matches](olmo-scores/long40m-threshold-control.tsv). Full local/Volume directory: `outputs/olmo/run-full-lr1e-05-const-fresh40m-to-stage1-40M-shuf-mixed-chat-l2ratio0.4-project-hoyer/`; each `chat-at-*` directory contains all five demos and the per-question KL records. `matrix-distances.tsv` has per-type norm, Frobenius distance, and direction distance at all four checkpoints. Scores, not model weights, were retained.

<!-- Drafted by Pi/OpenAI. -->
