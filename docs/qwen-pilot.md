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

## Larger model estimate (not run)

For [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), scaling the variable part of the 4B estimate by `27/4`, keeping 10M train targets, 100k test targets per model, $2.09/h and 0.5 h setup, gives **13.1–38.4 GPU-hours, $27–80**. This assumes one A100 80 GB, BF16 LoRA and one resident model at a time: ~56 GB just for the 27.8B stored parameters. Stream evaluation logits from disk, or load the reference in a separate pass; the 4B script's two-model evaluation will not fit unchanged. Hybrid attention, actual activation memory, checkpointing, I/O and image/text parameter allocation make linear scaling approximate. Full fine-tuning is not priced. The `Qwen/Qwen3.5-27B-Base` public API returned HTTP 401; no matched public reference was verified for this estimate. Without one you can measure NLL but not KL to true Base. For a larger verified pair consider [Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B) and [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct).

## Actual 4B run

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

## Why the comparison matters

- [Constitutional grafting](https://github.com/wassname/constitutional_grafting): the question is whether a character update **trained on recovered weights transfers to Instruct**. Fit the same constitution adapter twice, once on real Base and once on the recovered checkpoint, with identical data and train budget. Graft **only the newly learned character delta** onto the same unchanged Instruct (not the recovery adapter). Compare both with ungrafted Instruct; compare character and retained ability at matched character effect. Similar web loss is not evidence of a useful graft.
- [Apart Research, Secret Loyalties](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26): the question is whether a pre-existing covert preference **persists** after generic text training. Use an existing labeled organism and its clean parent, before and after the same recovery treatment. Compare preference on blinded matched choices and neutral controls; check that both still understand the task in the same format. Loss of chat fluency or an insensitive preference test is not evidence that the loyalty was removed. The clean Qwen pair alone cannot answer this question.
