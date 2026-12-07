# Qwen3-4B: measured recovery and cost
<!-- Draft: Pi/OpenAI. -->

The measured local run took **1 h 46 min including evaluation, $0 GPU rental**. The [result](#measured-recovery) is for one model pair on two test sets. Before the run we estimated **about $5–13 of rented A100 time** for a 10-million-token pilot: one recovery fit and held-out scoring of three checkpoints. This is an estimate of the price to *test* recovery, not the price of achieving it. Start with the original dense [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) (post-trained, *not* a 2507 variant) and compare to the published [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539). Both cards specify 36 layers and 4.0B parameters. This tests a dense model with a known reference; it does not replicate Morris's routed-expert model.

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

For the actual RTX 3090, the training loop measured 1,605 non-padding targets/s. We did not time the evaluation loop separately. For a new machine, time the intended setup rather than assuming these rates transfer. Count storage for cached logits separately; 100k × 152k float32 logits is about 61 GB even for just one checkpoint.

## Larger model estimate (not run)

For [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), scaling the variable part of the 4B estimate by `27/4`, keeping 10M train targets, 100k test targets per model, $2.09/h and 0.5 h setup, gives **13.1–38.4 GPU-hours, $27–80**. This assumes one A100 80 GB, BF16 LoRA and one resident model at a time: ~56 GB just for the 27.8B stored parameters. Stream evaluation logits from disk, or load the reference in a separate pass; the 4B script's two-model evaluation will not fit unchanged. Hybrid attention, actual activation memory, checkpointing, I/O and image/text parameter allocation make linear scaling approximate. This extrapolation is not calibrated against a 27B run or Morris's H200 run, and says nothing about the number of tokens needed for recovery. Time training and scoring on the intended hardware before budgeting. Full fine-tuning is not priced. The `Qwen/Qwen3.5-27B-Base` public API returned HTTP 401; no matched public reference was verified for this estimate. Without one you can measure NLL but not KL to true Base. For a larger verified pair consider [Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B) and [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct).

## Measured recovery

One Qwen3-4B fit (job 2329, code `dc15aa6`), compared with unchanged Chat and true Base. The adapter trained on 10M targets without access to the base model. KL is the mean divergence from Base's next-token distribution to each candidate's, across identical prefixes; NLL is the mean negative log probability of the observed next token. Both are in nats per target. Smaller is better. The base-to-base KL was zero for every document.

| Held-out text | KL gap closed | Chat KL | Adapted KL | Base NLL | Chat NLL | Adapted NLL |
|:--------------|--------------:|--------:|-----------:|---------:|---------:|------------:|
| FineWeb, 50k targets | 44.0% | 0.46149 | 0.25864 | 2.65607 | 3.09824 | 2.89349 |
| CPython, 50k targets | 22.1% | 0.42219 | 0.32904 | 1.18586 | 1.58164 | 1.49024 |

The gap closed is `1 − adapted KL / chat KL`, not the fraction of weights recovered. Adapted minus Chat KL was −0.203 on web (95% paired document bootstrap: −0.213 to −0.193) and −0.093 on CPython (−0.100 to −0.086). Document-average KL fell for 147/147 web documents and 115/115 Python files, not necessarily every token. CPython targets are from file starts; some prefixes are entirely prose or license comments. The intervals measure variation across these documents, not across training runs or domains. We did not test equivalence on other prompts, generated programs, or chat behavior.

[Per-document scores](results/qwen3-4b-10m.tsv): sum each model's score column within a domain and divide by the sum of `targets` (do not average document means). The separate 10k-target validation split is included. Local training ended at update 1,224 with 1,605 actual targets/s and 8.35 GiB peak **PyTorch allocation during training**. Job runtime was 6,367 s including loading, checkpoints and evaluation. No GPU was rented.

## Reproduce the 4B run

The local run uses one RTX 3090 rather than renting an A100. Train on the first shard of the pinned 10BT FineWeb sample; normalize whitespace for exact document deduplication, assign splits by content hash, and exclude document-start targets. Cap a document at 2,048 training tokens. Training documents are packed without a chat template. On held-out documents score up to 512 next-token targets each until the fixed quotas are met. Keep validation (10k FineWeb targets) separate. The code holdout consists of CPython 3.13 standard-library `.py` files, ordered by filename hash, excluding test paths; no code from that archive enters training. These are disjoint evaluation files, not a guarantee against contamination in either model's original pretraining. Actual prepared counts: 17,237 training documents, 147 held-out web documents and 115 code files. We score the same prefixes in all models.

```sh
uv sync --locked --python 3.12
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
hf download Qwen/Qwen3-4B-Base --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539
mkdir -p outputs/data
curl -fL 'https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT/000_00000.parquet' -o outputs/data/fineweb.parquet
curl -fL 'https://codeload.github.com/python/cpython/tar.gz/refs/tags/v3.13.0' -o outputs/data/cpython.tar.gz
uv run --locked python scripts/prepare_pilot.py
uv run --locked python scripts/run_pilot.py --smoke  # tiny random model, CPU
uv run --locked python -u scripts/run_pilot.py      # full 4B comparison, inside the GPU queue
```

Input SHA-256: `6b552ea48424648dc86d00df276f93fdfc55e9ad342ce3e4affc23a3a370792b` (FineWeb), `d2c5dbd73111a80ee654489eb0f52b663b38ef9ce9e9323312515d941d0dfaa2` (CPython). `outputs/qwen3-4b-10m/` holds local checkpoints, document scores, and `run.md`; routine logs and model files are excluded from Git.

## WikiText recovery versus training cost

The checkpoint replay uses the same FineWeb inputs, model, seed and optimizer in a new output directory. Ten snapshots span 16 to 1,224 updates (10M targets); seven more cover the continuation to 40M. The cost axis is cumulative training time on one RTX 3090, including periodic saves but excluding setup and scoring. To estimate training-only cost on the same setup, multiply the measured GPU-hours by the reader's hourly rate. A different GPU needs its own throughput measurement.

The fixed transfer test uses one 256-target body-text window per article from [WikiText-103-raw-v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1). We chose the offset by hashing the article title. None of the 60 test or 60 validation windows contained a 16-token sequence matching an aligned 16-token block of the recovery inputs; this rules out any exact 32-token copy within one training row, not paraphrases or original pretraining exposure. `scripts/score_wikitext.py` measures KL and NLL on the same test windows at every checkpoint. An extra control changes only Chat's output temperature: select the temperature with lowest Base-to-Chat KL on separate WikiText validation articles and score it on test. This control gets access to Base for calibration; the LoRA fit does not.

For cost-to-level estimates, bracket the first measured crossing of 10%, 25%, 50%, 75% or 90% KL gap closed. Before extrapolating, fit a local log trend and a saturating curve using only checkpoints through 4.2M targets and check them against the last three. Report an unreached level only as a projection if both forecasts are within 3 percentage points on each withheld checkpoint, both put the target within 20M, and their token estimates agree within 25%. One training trajectory is not a model-size scaling law.

### Result to 40M targets

The replay (job 2417, RTX 3090) reproduced the original 10M endpoint within 0.05 points. A Modal H100 then continued it from the saved 10M optimizer state on the next 30M targets of the same FineWeb order, with the same constant learning rate (791 targets in the boundary block were skipped). All checkpoints were rescored together on the H100; its Chat KL (0.611) differs from the 3090's (0.612) by bf16 kernel rounding.

| Model on WikiText test | KL gap closed | KL from Base ↓ | Perplexity ↓ | Hidden-state gap closed | Training targets | RTX 3090 h |
|:--|--:|--:|--:|--:|--:|--:|
| *Base* | *100%* | *0* | *11.85* | *100%* | | |
| Adapted | **59.8%** | 0.245 | 13.81 | 22.3% | 40.0M | 6.9 (actual: 1.73 on the 3090 + 0.89 H100 h) |
| Adapted | 55.6% | 0.271 | 14.30 | 22.2% | 20.0M | 3.5 |
| Adapted | 46.8% | 0.325 | 15.24 | 15.8% | 10.0M | 1.73 measured |
| Chat, temperature 1.35, no training | 36.6% | 0.387 | 16.18 | 0 | 0 | 0 |
| *Chat, unchanged* | *0%* | *0.611* | *20.73* | *0%* | 0 | 0 |

Measured crossings of the KL gap: 25% at ~4.4M targets (~0.8 h on the 3090), 50% at ~12.2M (~2.1 h). 75% was not reached by 40M, where the last 5M added 0.6 points.

**Calibration.** Chat's best temperature on validation articles is 1.35 by both plain-text loss (needs no Base) and Base KL. Base's best is 1.0 (test NLL 2.473 at 1.0, 2.479 at 1.1). So Chat is overconfident on plain text after post-training, and one scalar removes 37% of its KL gap. The adapter passes that control at ~6.5M targets.

**Hidden states** (`scripts/score_internals.py`). For each layer, squared distance between each model's RMS-normalized hidden state and Base's over the same positions (1 to 256 of each window); gap closed = `1 − D(adapted)/D(Chat)`. Pooled over layers after block 11 it reached 22.9% at 30M and then fell slightly. By layer at 40M: right after block 11, −6.5% (moved *away* from Base, growing with training); after blocks 17, 23, 29: +22%, +26%, +23%; final (after the output norm): +28%. Temperature scaling cannot change hidden states. Squared distance after RMS normalization still weights a few large dimensions heavily; we did not test other activation measures.

**Weights.** In the nine adapted matrices (gate, up and down projections of blocks 11, 23 and 35), Base − Chat has 10% of the norm of the Chat weights, and its best rank-16 approximation holds only 4.6% of its squared norm: the post-training change is high-rank there. The LoRA update is orthogonal to it: cosine +0.0004 pooled at 40M, |cosine| < 0.006 in every matrix. Its norm grows to 10% of the true difference, so the weights move slightly *farther* from Base (distance up 1.0%). Different weights can compute similar functions, so this does not show the update is useless; it shows the adapter is not reversing post-training in weight space.

**Forecasts.** The check fixed before scoring (fit through 4.2M, predict 6.3–10M) failed: errors up to 4 and 13 points. A logistic fit to all checkpoints up to 10M then predicted a 48% ceiling; the 40M continuation measured 60%, with errors growing from 3 to 12 points. One trajectory at one learning rate is not a scaling law.

```sh
uv run --locked python scripts/prepare_wikitext.py
uv run --locked python scripts/run_pilot.py --curve  # GPU; fresh replay directory
uv run --locked python scripts/prepare_pilot.py --targets 40000000
modal run --detach modal/app.py --cmd "python -u scripts/run_pilot.py --extend && python -u scripts/score_wikitext.py && python -u scripts/score_internals.py"  # upload inputs first, see modal/app.py
uv run --locked python scripts/score_wikitext.py     # GPU; reads saved adapters
uv run --locked --extra plot python scripts/plot_wikitext.py
```

## Why the comparison matters

- [Constitutional grafting](https://github.com/wassname/constitutional_grafting): the question is whether a character update **trained on recovered weights transfers to Instruct**. Fit the same constitution adapter twice, once on real Base and once on the recovered checkpoint, with identical data and train budget. Graft **only the newly learned character delta** onto the same unchanged Instruct (not the recovery adapter). Compare both with ungrafted Instruct; compare character and retained ability at matched character effect. Similar web loss is not evidence of a useful graft.
- [Apart Research, Secret Loyalties](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26): the question is whether a pre-existing covert preference **persists** after generic text training. Use an existing labeled organism and its clean parent, before and after the same recovery treatment. Compare preference on blinded matched choices and neutral controls; check that both still understand the task in the same format. Loss of chat fluency or an insensitive preference test is not evidence that the loyalty was removed. The clean Qwen pair alone cannot answer this question.
