# Recovering base-model behavior
<!-- Draft: Pi/OpenAI. -->

A chat model is trained to answer a question. A base model is trained to predict whatever text comes next, which might be another question. In August 2025, Jack Morris reported getting that second behavior back from OpenAI's post-trained `gpt-oss-20b`, using a small weight update and ordinary web pages. His [thread](https://threadreaderapp.com/thread/1955436067353502083.html) describes the experiment; his [follow-up](https://x.com/jxmnop/status/1956377033497362539) states the limit:

> we didn't recover the base model's \*weights\*. that might not even be possible. we recovered the base model's \*distribution\*, with some error. an important question is how much.

The error wasn't measured against OpenAI's original base in the thread. Morris also [reports](https://x.com/jxmnop/status/1955436114484891999) that using the chat template still elicited assistant behavior. The result is about which continuations became likely, not about all post-training having been erased.

## What Morris reported

- [Data and format](https://x.com/jxmnop/status/1955436105114804390): “we only use 20,000 documents or so” from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb). Beginning-of-sequence token (BOS) followed by ordinary text, no chat template.
- [Morris's screenshot of the model card](docs/morris-model-card.jpg) ([original image](https://pbs.twimg.com/media/GyMZGtAXUAAkaQS.jpg)): rank-16 LoRA (a trainable low-rank addition to a frozen weight matrix), MLP blocks 7, 15 and 23; 60,162,048 trainable parameters; weights merged for release. The [archived author model card](https://web.archive.org/web/20250813062301id_/https://huggingface.co/jxm/gpt-oss-20b-base) gives learning rate `2e-6`, batch size 16, 1,500 steps and maximum sequence length 8,192.
- [Training harness](https://x.com/jxmnop/status/1955436107476402566): Hugging Face, BF16, frequent checkpoints, skipped out-of-memory batches. [VentureBeat](https://venturebeat.com/ai/this-researcher-turned-openais-open-weights-model-gpt-oss-20b-into-a-non-reasoning-base-model-with-less-alignment-more-freedom) ([readable copy](https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/)) attributes **four days on eight H200s** to a direct message from Morris. That's 768 allocated GPU-hours if all eight ran throughout, not a measured dollar bill.

**A copied card is not a verified checkpoint.** All nine weight shard SHA-256 IDs in [this third-party copy](https://huggingface.co/DespiteDEA1/Affine-5HTEjjnp8HzN53RzsPqanzqviTvEE96yWf2zGZbxLvxGrffy/tree/0dbeaa53ce88009d059b7b948e22b6461a5b1b21) match [stock BF16 weights uploaded August 5](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/570c85e14e8b20677532d61251bc3ba97e71c09a); **none** match [Morris's August 13 file listing](https://web.archive.org/web/20250813140244id_/https://huggingface.co/jxm/gpt-oss-20b-base/tree/main). The [original repo](https://huggingface.co/jxm/gpt-oss-20b-base) returned HTTP 401, but the [archived shard IDs](docs/morris-shards.sha256) let you check a proposed byte-for-byte copy. Different file hashes do not tell us which individual weights changed. To repeat the comparison without downloading weights: `python3 scripts/check_mirror.py`.

## Guessed pseudocode, not the original trainer

The public sources specify the inputs and several hyperparameters, not every operation. This is one concrete reading; `# choice` marks decisions not established by the sources.

```python
post = load_frozen_bf16("openai/gpt-oss-20b")
# The model card names MLPs, not individual tensors. One possible implementation:
adapter = per_expert_lora(post, blocks=[7, 15, 23], rank=16,
                          matrices=["gate_up_proj", "down_proj"])  # choice
optimizer = AdamW(adapter.parameters(), lr=2e-6)                  # optimizer is a choice
docs = sample_fineweb_documents(about=20_000)                     # shard and seed unknown
examples = [[BOS] + tokenize(doc, add_special_tokens=False) for doc in docs]
successful_updates = 0
for batch in repeat_shuffled_batches(examples, size=16):          # choice: cycle documents
    ids, valid = truncate_and_pad(batch, max_length=8192)         # choice: one doc per row
    optimizer.zero_grad()
    try:
        logits = post.with_adapter(adapter)(ids, attention_mask=valid)
        loss = cross_entropy(logits[:, :-1][valid[:, 1:]], ids[:, 1:][valid[:, 1:]])
        loss.backward()
    except OutOfMemory:
        discard_partial_gradients_and_skip_batch()                # exact restart policy unknown
        continue
    optimizer.step()
    successful_updates += 1
    checkpoint_frequently()
    if successful_updates == 1500: break                          # choice: count updates, not attempts
save(merge(post, adapter))
```

Two frontier oracles (Claude Fable 5.1 and GPT-6.2 Astra) were asked for independent reconstructions. Their answers are hypotheses; two checks constrain the pseudocode:

1. **Count the tensors.** The [upstream config](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json) and [HF expert implementation](https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/gpt_oss/modeling_gpt_oss.py) give 32 experts per block, hidden and intermediate width 2,880. Independent rank-16 adapters on fused gate/up and down have `3 × 32 × 16 × [(2880+5760) + (2880+2880)] = 22,118,400` parameters. Separate gate and up give 26,542,080. Neither yields the reported 60,162,048. There is a clue that the latter is a real count: added to the stock [20,914,757,184 parameters](https://huggingface.co/api/models/unsloth/gpt-oss-20b-BF16/revision/570c85e14e8b20677532d61251bc3ba97e71c09a), it gives *exactly* the card's denominator of 20,974,919,232, as if the denominator included the adapters. That does not identify which tensors were trained. LoRA constrains update rank; no explicit spectral or minimum-norm loss is specified here.
2. **Count documents separately from tokens.** `1,500 × 16 = 24,000` batch slots *if* 16 is the global batch. They need not be unique documents: documents may repeat or supply several token windows. The 8,192-token cap is not an average. Document IDs, offsets, non-padding token totals, optimizer schedule and LoRA scaling are unknown.

## Independent evidence: what Thinking Machines recovered

[Thinking Machines, *Introducing Inkling 2 Small*, Nov 5, 2026](https://thinkingmachines.ai/news/inkling-2-small/), caption of the **Internal Code** bits-per-byte chart:

> Note that some models are labeled as “base-recovered”. For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. We validated that this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available.

The chart itself labels **GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash 1017 and Kimi K3.1 Pro** as base-recovered; **DeepSeek V4 Pro Base** is a separate entry. Those labels identify comparison models, **not** the unnamed models used for validation. The caption supports a claim about aggregate held-out loss. It gives no recovery-run cost, data size, steps, error bars or adapter specification, and does not report testing recovered checkpoints as graft donors.

[Related experiments and code](docs/related-work.md): an earlier Phi-3 FineWeb run and a controlled Llama-2 study in which language choice returned to base levels but English repetition did not. They give good reasons to measure more than held-out loss.

## Try the comparison

- **CPU smoke test:** `uv run --python 3.12 scripts/smoke.py`. Uses a miniature random Qwen3, not a downloaded checkpoint. It learns a noisy counting sequence, gets tuned on a different sequence, then trains an MLP adapter on fresh sequences from the first distribution. It checks held-out next-token loss, divergence from the known base, adapter disabling and merging. Dependencies download on first use; no GPU, model weights or corpus required. In the fixed-seed run, held-out loss (base / post / recovered) was **0.783 / 2.829 / 0.897** nats/token; divergence from base was **0 / 1.619 / 0.075**. This verifies the comparison on synthetic data, not recovery of a 4B or 20B model.
- **Qwen3-4B pilot:** [design, rates and cost calculation](docs/qwen-pilot.md). Estimated GPU cost for 10M training targets and three evaluation passes: **$5–13** on one A100 80 GB under the stated throughput assumptions. The actual 4B experiment has not run.
- **Downstream questions:** would a character adapter trained on the recovered base transfer in [constitutional grafting](https://github.com/wassname/constitutional_grafting)? Would an existing [secret loyalty](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26) persist? The [pilot note](docs/qwen-pilot.md#why-the-comparison-matters) gives separate controls for these; neither follows from similar web loss.
