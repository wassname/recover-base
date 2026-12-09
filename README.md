# Recovering a base model from a chat model
<!-- Drafted by Claude (Opus) for wassname, 2026-12-06, revising the earlier Pi/OpenAI draft. -->

## Why recover the base: what each training stage cost
<!-- Drafted by Pi/Claude from wassname's diagram, 2026-12-09. -->

| stage | H100 GPU-hours | cost at $2/H100-hour |
|:--|--:|--:|
| pre-training (5.5T+ tokens) | ~977,000 | ~$1.95M |
| mid-training (2 × 100B tokens, Dolmino) | ~37,000 | ~$74K |
| long-context extension | ~25,000 | ~$49K |
| post-training (SFT, DPO, RL; whole cluster) | ≤ ~221,000 | ≤ ~$440K |
| *recovery here: full fine-tuning, 4M Dolma 3 tokens* | *~0.4 (one H200)* | *~$2* |

OLMo 3 **32B**, from the wall-clock times in the OLMo 3 report §2.4 ([`docs/sources/olmo/olmo3-report.md`](docs/sources/olmo/olmo3-report.md)): pre-training 9.5 days on 512 GPUs then 35 days on 1,024; mid-training 1.5 days on 2 × 512; long context about 1 day on 1,024; post-training about 9 days, assumed here to use the whole 1,024-GPU cluster (an upper bound). The report prices the total at $2.75M. The 7B costs less, in about the same proportions. Pre-training is most of the cost, which is why the pre-trained base is the target.

## OLMo 3 7B: recovering the pre-trained base
<!-- Drafted by Pi/Claude, 2026-12-09. -->

![KL and hidden-state gap closed to the stage-1 base vs Dolma 3 training targets](docs/results/olmo-stage1-curve-wikitext_test.png)

OLMo publishes its base checkpoints by stage, so the target here is the pre-trained base (end of stage 1, Dolma 3 only, most of the cost), not the released base (which also had mid-training and long-context training). Full fine-tuning of OLMo 3 7B Instruct on Dolma 3 at a constant learning rate closes 55% of the next-token KL gap to the pre-trained base by 1M tokens (about 5 minutes on one H200) and 17% of the hidden-state gap, then levels off. For scale, the released base itself closes 63% (KL) and 33% (hidden states) of Instruct's gap to the pre-trained base. Weight decay (L2) did not help: 4% shrink changed nothing, 10% was ahead at 0.25M and behind at 4M. OLMo 3 normalizes queries, keys and each block's output, so shrinking most weight matrices changes nothing in the outputs; the decay moved the weights toward the base without moving the function. Table, demo and details: [`docs/olmo-recovery.md`](docs/olmo-recovery.md#recovering-the-pre-trained-base-stage-1).

## OLMo 3 7B: training Instruct on its own pre-training text (LoRA, released base)
<!-- Drafted by Pi/Claude, 2026-12-08. -->

![OLMo 3 7B Instruct to Base: gap closed vs Dolma 3 training tokens](docs/results/olmo-curve-wikitext_test.png)

LoRA on every linear layer, trained on Dolma 3 (the base model's pre-training text), removes about 55% of the next-token KL gap between OLMo 3 7B Instruct and its released base within 1–2M tokens (10–20 minutes on one A100), and about 21% of the hidden-state gap. More training does not help. An L2 penalty on the merged weights W + ΔW did nothing when weak and made the model worse at every strength that changed the weights. Instruct with only its temperature changed closes 13%. Details, the strength sweep, Morris's demo prompts and caveats: [docs/olmo-recovery.md](docs/olmo-recovery.md).

## Qwen3-4B (first experiments)

![WikiText gap to Qwen3-4B-Base closed versus FineWeb training](docs/results/wikitext-cost-curve.png)

<!-- Caption drafted by Pi/OpenAI. -->
One LoRA fit on Qwen3-4B Chat (rank 16, three MLP blocks, constant learning rate 2e-6, plain FineWeb text), scored on 60 held-out WikiText articles (15,360 next-token predictions) against the real Qwen3-4B-Base. **Top:** output gap closed, `1 − KL(Base‖adapted) / KL(Base‖Chat)` over the full vocabulary; shading is a 95% paired bootstrap over articles, not over training seeds. **Middle:** WikiText perplexity. **Bottom:** hidden-state gap closed, the same ratio for squared distance between RMS-normalized hidden states and Base's, pooled over the layers after the first adapter; a different quantity from the top panel, so the percentages are not comparable. Dashed lines: Chat with no training and its temperature raised to 1.35, the value with the lowest plain-text loss on separate validation articles. Base itself is best at temperature 1.0. Top axis: hours on one RTX 3090 at its measured 1,610 tokens/s; the first 10M ran on the 3090, the rest on a Modal H100 (5.6× faster). Multiply hours by your rate for a same-hardware training cost.

What it shows: **50% of the output gap took ~12M tokens (~2 h on a 3090); 40M tokens reached 60%, and gains had nearly stopped.** Temperature alone gives 37%. Hidden states moved ~23% toward Base and stopped improving after ~25M tokens. **The weights did not move toward Base at all:** the LoRA update is orthogonal to the true Base − Chat difference (cosine < 0.006 in every adapted matrix), and even the best rank-16 slice of that difference holds under 5% of it. A sigmoid fitted to the first 10M tokens predicted a 48% ceiling; it was 12 points low by 40M, so we do not estimate the cost of 75%+. [Data](docs/results/wikitext-cost-curve.tsv) · [method and caveats](docs/qwen-pilot.md#wikitext-recovery-versus-training-cost)

A base model is a language model that is trained only to continue text. A chat model is a base model after more training to answer as an assistant (post-training). Some developers release only the chat model. This project asks whether a short run of ordinary text training can bring a chat model back near its base model. It also asks whether the result can stand in for a missing base model in two later experiments.

The question comes from Jack Morris. In August 2025 he reported that he had turned OpenAI's chat model `gpt-oss-20b` back into a model that behaves like a base model, by training a small adapter on web pages. His [thread](https://threadreaderapp.com/thread/1955436067353502083.html) describes the run, and a [follow-up](https://x.com/jxmnop/status/1956377033497362539) states its limit:

> we didn't recover the base model's \*weights\*. that might not even be possible. we recovered the base model's \*distribution\*, with some error. an important question is how much.

Morris did not report measuring that error against OpenAI's original base checkpoint, which was not released. Morris also [reports](https://x.com/jxmnop/status/1955436114484891999) that the chat template still produced assistant replies after his training.

## What Morris's run probably looked like

We did not find Morris's training code. We did find his original model card ([archived card](https://web.archive.org/web/20250813062301id_/https://huggingface.co/jxm/gpt-oss-20b-base), [his screenshot of it](docs/morris-model-card.jpg)) and the archived file list of his release ([listing](https://web.archive.org/web/20250813140244id_/https://huggingface.co/jxm/gpt-oss-20b-base/tree/main), [checksums](docs/morris-shards.sha256)). Two frontier language models, Claude Fable 5.1 and GPT-6.2 Astra, each proposed a training loop independently from the same brief, which supplied the reported data, settings, parameter count and model dimensions. Gemini 4 Neon later read a fresh brief without their answers. The code below combines the source reports and our choices; it is not Morris's code.

The adapter is LoRA, a small trainable low-rank matrix added to a frozen weight matrix. In the code, `# reported` marks a fact that a source states, and `# guess` marks a decision that the sources leave open.

```python
model = load("openai/gpt-oss-20b", dtype=bf16)                 # reported: Hugging Face, BF16
adapter = lora(model, blocks=[7, 15, 23], rank=16, on="MLP")  # reported
# guess: which MLP matrices. One LoRA per expert on gate_up_proj and down_proj
#   gives 22,118,400 trainable parameters; the card reports 60,162,048.
optimizer = AdamW(adapter.parameters(), lr=2e-6)               # reported: lr. guess: AdamW, no schedule
docs = sample(fineweb, n=20_000)                               # reported: "20,000 documents or so". guess: which ones
examples = [[BOS] + tokenize(doc) for doc in docs]             # reported: BOS then plain text, no chat template
updates = 0
for batch in cycle(shuffle(examples), batch_size=16):          # reported: batch 16. guess: documents repeat
    ids, mask = truncate_and_pad(batch, max_length=8192)       # reported: 8,192 max. guess: one document per row
    try:
        loss = next_token_loss(model.with_adapter(adapter), ids, mask)  # guess: no other loss term
        loss.backward()
    except OutOfMemoryError:
        optimizer.zero_grad()
        continue                                               # reported: skip batches that run out of memory
    optimizer.step()
    optimizer.zero_grad()
    updates += 1
    if updates % N == 0:
        save_checkpoint()                                      # reported: frequent checkpoints. guess: N
    if updates == 1500:
        break                                                  # reported: 1,500 steps. guess: skipped batches do not count
save(merge(model, adapter))                                    # reported: adapter merged into the released weights
```

The largest open question is which matrices Morris trained. The trainable-parameter count on his card is probably a real count: if you add it to the parameter count of the unchanged model, you get exactly the total that the card shows. Neither simple rank-16 expert-only placement reproduces that count; separate gate, up and down factors give 26,542,080. Low rank here describes the allowed update, not an extra spectral loss. The sources also do not give the optimizer, the documents, or the number of tokens. [VentureBeat](https://venturebeat.com/ai/this-researcher-turned-openais-open-weights-model-gpt-oss-20b-into-a-non-reasoning-base-model-with-less-alignment-more-freedom) quotes a message from Morris that gives about four days on eight H200 GPUs.

## A copy that is not Morris's model

A SHA-256 checksum is a fingerprint of a file: two files with the same checksum are identical byte for byte. Morris's repository now refuses access (HTTP 401). A [third-party copy](https://huggingface.co/DespiteDEA1/Affine-5HTEjjnp8HzN53RzsPqanzqviTvEE96yWf2zGZbxLvxGrffy/tree/0dbeaa53ce88009d059b7b948e22b6461a5b1b21) still has his model card. Every weight file in that copy has the same checksum as [Unsloth's unchanged BF16 conversion of the chat model](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/570c85e14e8b20677532d61251bc3ba97e71c09a), and none matches Morris's archived file list. That copy therefore contains the chat model and does not contain his recovered model.

To repeat the comparison without downloading weights, run `python3 scripts/check_mirror.py`. You can use the same archived checksums to test any other copy that claims to be Morris's model.

## Other evidence

Thinking Machines report a similar method, but only for one measurement. This is the caption of the internal code bits-per-byte chart in [*Introducing Inkling 2 Small*](https://thinkingmachines.ai/news/inkling-2-small/) (5 November 2026):

> Note that some models are labeled as “base-recovered”. For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. We validated that this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available.

The caption supports one claim: on held-out text, the recovered models came close to the loss of the real base models. It does not name the models that they used to check this. The chart's "base-recovered" labels mark the models that they compared, not the models that they checked against. The caption gives no cost, data size, step count or adapter design. It does not report the behaviour or the weights of the recovered models.

Other studies show why loss alone is not enough. In a Llama-2 study that had the real base model for comparison, continued pretraining brought back the base model's habit of answering Chinese prompts in Chinese. The chat model's low repetition in English did not change back. That study and other related runs are in [docs/related-work.md](docs/related-work.md).

## How much of Qwen3-4B's base distribution came back?
<!-- Results drafted by Pi/OpenAI. -->

Qwen published both a chat model, [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), and its base model, [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base). This makes it possible to measure the error that Morris could not measure. The pilot trains a recovery adapter on the chat model with web text only, using rank-16 LoRA on three dense MLPs rather than GPT-OSS experts. It then scores the real base model, the unchanged chat model and the chat model with the adapter on the same held-out web and code text.

After 10M FineWeb training targets, the adapter closed **44% of the gap on held-out web text and 22% on Python file openings**. The gap here is KL divergence: the difference between the real base model's next-token distribution and the candidate's, averaged over 50,000 targets in each domain. Lower is closer; the real base compared with itself scores zero.

| Held-out text | Gap closed | Chat KL | Adapted KL |
|:--------------|-----------:|--------:|-----------:|
| FineWeb | 44% | 0.461 | 0.259 |
| CPython | 22% | 0.422 | 0.329 |

The adapter also predicted the actual next token better on both sets. Neither measure reached the real base model. The Python test includes comments and docstrings at the starts of files, not just executable code. This was one fit, taking 1 h 46 min including evaluation on one RTX 3090, with no GPU rental. See the [losses, uncertainty and commands](docs/qwen-pilot.md#measured-recovery) or inspect the [per-document scores](docs/results/qwen3-4b-10m.tsv).

A recovered base model is useful only if later experiments give the same result on it as on the real base model. The pilot note describes two such tests. In [constitutional grafting](https://github.com/wassname/constitutional_grafting), you train a character adapter on the base model and add it to the chat model. The test trains the same adapter on the real and the recovered base model and compares the two grafts. A [secret loyalty](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26) is a hidden preference trained into a model. The test checks whether recovery training removes it or keeps it. A similar web-text loss does not answer either question.

The sources that these notes use are listed in [docs/sources/README.md](docs/sources/README.md).
