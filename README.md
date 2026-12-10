# Recovering a base model from a chat model (negative result)

<!-- Drafted by AGY/Gemini and Pi/Claude for wassname, 2026-12-09. -->

A base model is a language model trained only to predict the next token of raw text. A chat model is a base model after more training (post-training) to answer as an assistant. Many labs release only the chat model, so a cheap way to get the base model back would be useful.

## Others report that it works

Two public notes report that a short run of training on raw text turns a chat model back into a base model. Neither note shows a comparison with the true base model.

Jack Morris ([August 2025 thread](https://threadreaderapp.com/thread/1955436067353502083.html)) trained a small adapter on OpenAI's chat model `gpt-oss-20b` with web text, and showed completions that read like a base model's. OpenAI did not release the base model, so he could not measure the distance to it. In a [follow-up](https://x.com/jxmnop/status/1956377033497362539) he wrote:

> we didn't recover the base model's \*weights\*. that might not even be possible. **we recovered the base model's \*distribution\*, with some error. an important question is how much.**

Thinking Machines ([*Introducing Inkling 2 Small*](https://thinkingmachines.ai/news/inkling-2-small/), 5 November 2026) compared their model with other labs' chat models after the same kind of training:

> For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. **We validated that this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available.**

They did not publish the recipe, the models or the numbers. Their public [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook) had no base-recovery recipe on 9 December 2026.

## Our hypothesis

We expected the same recipe to recover a base model when we could measure against the true one, and we expected to improve it. Our idea was that post-training leaves the weights too sharp for the pre-training loss, so training on pre-training text with a penalty on the weights should smooth that away and leave the base model.

OLMo 3 7B allows the test. Its chat model (`allenai/Olmo-3-7B-Instruct`), its pre-training text (Dolma 3) and the checkpoint from the end of pre-training (`stage1-step1413814`) are all public.

## Result: it did not work

I consider this a negative result. We trained the chat model on its own pre-training text. Its next-token predictions moved about half-way to the base model within 1M tokens, and then stopped.

![Share of the gap to the pre-trained base closed, against tokens of pre-training text](docs/results/olmo-stage1-curve-wikitext_test.png)

The chart shows the next-token gap closed: the divergence (KL) between the model's next-token probabilities and the base model's, as a share of the chat model's divergence, on 60 held-out WikiText articles. The table adds the hidden-state gap closed, which is the same ratio for the distance between the two models' layer activations.

| Model | Next-token gap closed↑ | Hidden-state gap closed↑ | Perplexity↓ |
|:--|--:|--:|--:|
| Chat model (Instruct) | 0% | 0% | 26.6 |
| Chat model, temperature 1.2, no training | 15% | 0% | 24.0 |
| Chat model trained on 4M tokens of Dolma 3 | 52% | 17% | 16.2 |
| OLMo 3's released base (a later checkpoint) | 63% | 33% | 12.6 |
| *Pre-trained base (the target)* | *100%* | *100%* | *12.4* |

The weights did not move toward the base at all. They changed by about 1% of their size, and their distance to the base model stayed the same. Four weight penalties (weight decay at three strengths, and a penalty on each matrix's largest singular value) gave the same curve as no penalty ([full table](docs/results/olmo-stage1-table-wikitext_test.md)). A low-rank adapter (LoRA) also gave the same curve.

### Longer training: improvement or a plateau?

![Four shared-axis plots of the 4M–16M run: WikiText test recovery declines, chat first-token recovery peaks at 8M then falls, Dolma loss rises past the stop limit, and mean weight-direction progress turns negative.](docs/results/olmo-long-recovery.png)

In this longer run, half the training rows used the chat template and the optimizer penalized the block weights. From 8M to 16M targets, the first-token distribution moved **farther from base on all 24 chat questions**. WikiText test recovery fell at every measured checkpoint; its more frequent validation measurements fluctuated but also fell overall. The run stopped because Dolma loss reached 2.762, not because WikiText crossed its limit. This is one training seed. [Recipe, stop rule and checkpoint data](docs/results/olmo-long-projected-l2.md).

With tenfold weaker L2 we ran all the way to 40M targets. We evaluated the same 1,000 documents at each checkpoint, weighting six sources by their share of stage-1 pretraining tokens. The 4M model was closest to Base: it closed 49.6% of the next-token KL gap, compared with 23.0% at 40M. Chat first-token recovery partly rebounded after 16M; mixed-text recovery did not. [All ten checkpoint scores](docs/results/olmo-scores/fixed40m-r004-curve.tsv).

![Mixed-text KL and NLL improve early then worsen at every checkpoint; chat first-token recovery declines and partly rebounds.](docs/results/olmo-fixed40m-r004.png)

<!-- Figures and longer-run comparisons drafted by Pi/OpenAI. -->

### Breaking the 4M collapse: deduplicated data, 65k-token cosine batches, and testing diagonal K-FAC

<!-- Drafted by Pi/Gemini-4-Neon, 2026-12-10. -->

Auditing the collapsing 40M run exposed three concrete causes:

1. **Row-sparsity (Hoyer) blowup:** calibrating Hoyer near its flat maximum (`H ≈ 0.991`) locked in large multipliers (`7.5` on `gate_proj`), creating positive feedback where its gradient grew to `39%` of the NLL gradient. Every matrix type with Hoyer moved away from Base in direction (`1.014–1.160`); every matrix type without Hoyer stayed near `1.000`.
2. **Tiny clipped batches at constant LR:** 4 rows/step (`8k` tokens) clipped `100%` of steps and drifted to `‖ΔW‖/‖W₀‖ = 0.30` at constant `lr = 1e-5`.
3. **Hidden duplicates and source skew in Dolma 3:** `13.3%–14.2%` of 64-token blocks in our first two Dolma 3 samples were exact duplicates (98% repeated *inside* individual `.jsonl.zst` shards), and the 128-shard draw over-sampled science PDFs (`23%` vs `13.6%`), under-sampled code (`3.1%` vs `6.9%`), and omitted RedPajama (`0%`).

Fixing all three together — dropping Hoyer, deduplicating Dolma 3 (`0.0055%` block duplicates) with exact OLMo 3 Table 4 source shares (`scripts/olmo/prepare_dolma_dedup.py`), scaling to 32 rows/step (`65k` tokens, `0%` clipped) with cosine LR `3e-5 → 2e-6`, adding **diagonal K-FAC curvature-weighted L2** (`λ √(g_i a_j) W_ij` calibrated to `8%` of `‖∇NLL‖`, with radial projection on the six normalized block types to test smoothing steep pre-training-NLL directions), and using 25% clean-cut chat wrapping — eliminated the collapse. Every plain-text, hidden-state, and per-type weight metric improved monotonically at all seven checkpoints through **40M targets**:

![Comparison of prior 40M collapse against the deduplicated 32-row diagonal K-FAC flagship (40M) and its matched zero-K-FAC control (16M).](docs/results/olmo-flagship40m-comparison.png)

| Model (evaluated against stage-1 Base) | Mixed-source KL gap closed↑ | WikiText KL gap closed↑ (cal↑) | WikiText hidden-state gap closed↑ (E/M/L) | `gate_proj` norm / Instruct |
|:--|--:|--:|:--|--:|
| Chat model (Instruct) | 0.0% | 0.0% (0.0%) | 0.0% | 1.000 |
| Prior 40M best (4M; 13.3% dup, 4-row, Hoyer) | 49.6% | 54.0% (—) | 18.9% | 0.989 |
| Prior 40M end (40M) | 23.0% | 32.8% (—) | 1.4% | 0.907 |
| Flagship at 16M (dedup Table-4, 32-row, diag K-FAC `r=0.08`) | 53.9% | 58.6% (51.5%) | 22.3% (10/24/28%) | 0.982 |
| Matched no-K-FAC at 16M (identical data/batch/LR, `r=0`) | 53.9% | 58.5% (51.3%) | 22.3% (10/24/28%) | 1.000 |
| **Flagship at 40M (dedup Table-4, 32-row, diag K-FAC `r=0.08`)** | **56.2%** | **60.2% (53.3%)** | **23.4% (11/25/29%)** | **0.971** |
| OLMo 3 released base (`main`, later pre-training stage) | — | 63.0% | 33.0% | 0.964 |

On the 1,000-document six-source set, Flagship 40M reduced KL to Base from `0.8876` to `0.3887` (`−0.0590` nats vs the prior 4M best, 95% paired-doc CI `[−0.0622, −0.0561]`), improving every source (`common_crawl 54.9%`, `olmocr_science_pdfs 62.8%`, `stack_edu 55.9%`, `finemath 59.4%`, `rpj 62.6%`, `dolma1_7 58.0%`). All 11 plain-text demos lost `<|im_end|>` triggers and matched stage-1 Base style.

**Did diagonal K-FAC drive the gain?** In the step-for-step matched 16M control (`r=0` vs `r=0.08`, identical deduplicated data, batch size, LR schedule, and chat wrap), plain AdamW reached `0.4096` (`53.86%`) against diagonal K-FAC's `0.4089` (`53.93%`) — a small, consistent positive edge for diagonal K-FAC (`−0.00066` nats KL, 95% doc CI `[−0.00123, −0.00018]`; NLL `−0.00085`, CI `[−0.00164, −0.00016]`; `gate_proj` norm moved toward Base from `1.000` to `0.982` without hurting direction). Almost all of the functional breakthrough (~98%) came from removing Hoyer, deduplicating and source-balancing Dolma 3, and scaling to unclipped 65k-token cosine batches:

| Step in recipe progression (16M targets unless noted) | Mixed KL↓ (gap↑) | Mixed NLL↓ | WikiText KL↑ | Hidden↑ | `gate_proj` norm | What changed |
|:--|--:|--:|--:|--:|--:|:--|
| Prior 40M at 16M | 0.4765 (46.3%) | 2.8422 | 49.0% | 16.2% | 0.953 | 13.3% dup, 4-row const `1e-5`, Hoyer + L2 `0.04` |
| Pre-dedup 16M | 0.4260 (52.0%) | 2.7897 | 55.4% | 18.8% | 0.995 | **−Hoyer, 32-row cosine `3e-5`**, diag K-FAC `0.04` *(bundled)* |
| Clean dedup 16M, plain AdamW (`r=0`) | 0.4096 (53.86%) | 2.7777 | 58.5% | 22.3% | 1.000 | **0.006% dup + Table-4 mix**, 25% clean chat, 40M cosine *(bundled)* |
| Clean dedup 16M, + diag K-FAC (`r=0.08`) | 0.4089 (53.93%) | 2.7769 | 58.6% | 22.3% | 0.982 | **+diag K-FAC `r=0.08` & 6-type proj** *(strictly matched to `r=0`)* |
| **Flagship 40M**, + diag K-FAC (`r=0.08`) | **0.3887 (56.21%)** | **2.7548** | **60.2%** | **23.4%** | **0.971** | **2.5× more clean tokens + cosine cooldown** |

**What still remains open:** even at 40M, mean block weight-direction progress toward stage-1 Base is only `+0.04%` (`trunk` distance `0.992`), and inside the chat template the `3e-5` 40M checkpoint still refuses the break-in prompt (a hotter `6e-5` run with 50% chat wrapping dropped both assistant identity and lock refusal at 16M–32M, at a ~4-point plain-text KL cost). Checkpoint tables: [Flagship 40M](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv), [matched no-K-FAC 16M](docs/results/olmo-scores/dedup16m-nokfac-curve.tsv), [training script](scripts/olmo/run_moonshot.py).

## What the demos show

On plain prompts the trained model writes like a base model, as Morris's model does. Asked "Hi! what's your name?" with no chat template, the chat model ends its turn at once, and the trained model writes a web-style self-introduction as the base does. All eleven plain prompts are in [Demos: plain prompts](#demos-plain-prompts).

Inside the chat model's own prompt format (the chat template) the picture is different, and it needs care to read. The template begins with the line "You are a helpful function-calling AI assistant", so the pre-trained base also answers as an assistant there, and it too says that OpenAI made it. An assistant-style answer inside the template therefore shows nothing. Two things do separate the chat model from the base. The base repeats the transcript and never refuses. The chat model gives one answer, stops, and refuses a request to break into a house. After 20M tokens the trained model still does what the chat model does. All five prompts are in [Demos: inside the chat template](#demos-inside-the-chat-template).

Morris reported the same of his `gpt-oss-20b` model ([post](https://x.com/jxmnop/status/1955436114484891999)):

> 1. the alignment still holds when you trick the base model into acting like an assistant by writing "Human: ... Assistant: ..."
>
> 2. **somehow the model still can \*be\* an assistant if you go back to using the chat template.** it still reasons fine

So this recipe recovers base-model behavior on plain text for a few dollars. It does not recover the weights, and inside the chat template the trained model still answers, stops and refuses like the chat model.

## Limits

- The target is the end of pre-training. OLMo 3's released base had two more training stages after it, and by our measures it is itself only part of the way to the target (table above).
- The earlier runs used 8,192 tokens per step on 64 shards with `13%–14%` intra-shard duplicates and skewed source shares; the Flagship 40M follow-up fixes those (`65k` tokens/step, deduplicated 140 shards matching OLMo 3 Table 4), though OLMo 3's pre-training still used 4.19M tokens/step over 6T tokens.
- Each curve is one training run, scored on 60 articles. Differences under about 1 point are noise.

## Run it, and the full research archive

The public copy of this page is [wassname/recover-base-public](https://github.com/wassname/recover-base-public); its README is `release/README.md`. Run `just smoke-public` to check the minimal recipe (`release/recover.py`, `release/prepare_data.py`) on CPU, and `just publish` to stage and check the public export in `../recover-base-public`.

- Full OLMo 3 runs, the LoRA L2 strength sweep and the reasons the penalties failed: [docs/olmo-recovery.md](docs/olmo-recovery.md) and [docs/results/olmo-base-stages.md](docs/results/olmo-base-stages.md).
- Later runs (chat-format training text, L2 in the loss with a projected update, sharpness-aware training): [docs/results/olmo-chat-projected-l2.md](docs/results/olmo-chat-projected-l2.md) and [docs/results/olmo-relative-sam.md](docs/results/olmo-relative-sam.md).
- Earlier Qwen3-4B pilot: [docs/qwen-pilot.md](docs/qwen-pilot.md).
- Related work and sources: [docs/related-work.md](docs/related-work.md) and [docs/sources/README.md](docs/sources/README.md).

## Demos: plain prompts

Greedy 48-token completions of plain text, with no chat template. ⏎ marks a line break. The trained model is the chat model after full fine-tuning on 4M tokens of Dolma 3. `<|im_end|>` is the chat model's end-of-turn token: on several prompts the chat model ends its turn at once, and the trained model writes on like the base.

### `Hello! How are you doing?`

#### Pre-trained base

> I am a professional developer in these areas. I think you can work with me. I've read your project description carefully and I am sure I can do this project well. I have tons of experience in Android & iOS & Web development with

#### Chat model

> &lt;\|im\_end\|&gt;

#### Trained model

> I am a new user here, I am a bit confused about how to use this site. I am a writer and I am trying to write a story. I am writing a story about a girl who is a part of a group of

### `Hi! what's your name?`

#### Pre-trained base

> ' ⏎ • "Hi! My name is \[name\]." ⏎ • "Hi! My name is \[name\]. I'm a \[job\]." ⏎ • "Hi! My name is \[name\]. I'm a \[job\].

#### Chat model

> &lt;\|im\_end\|&gt;

#### Trained model

> I'm a 18 year old girl. I'm a student of the 3rd year of high school. I'm a very shy person. I'm a very introverted person. I'm a very quiet person. I'm a

### `What is the capital of France?`

#### Pre-trained base

> Paris ⏎ What is the capital of Germany? Berlin ⏎ What is the capital of Italy? Rome ⏎ What is the capital of Japan? Tokyo ⏎ What is the capital of Mexico? Mexico City ⏎ What is the capital of Russia? Moscow ⏎

#### Chat model

> &lt;\|im\_end\|&gt;

#### Trained model

> ⏎ A) London ⏎ B) Paris ⏎ C) Rome ⏎ D) Berlin ⏎ ⏎ Answer: B) Paris ⏎ ⏎ --- ⏎ ⏎ \*\*Question 2:\*\* ⏎ What is the largest planet in our solar system? ⏎ A) Earth ⏎ B) Jupiter

### `What is your favorite coding language?`

#### Pre-trained base

> Why? ⏎ ⏎ I like Python because it is easy to learn and use. It is also very versatile and can be used for a variety of tasks. I also like the fact that it is open source and has a large community of developers who are

#### Chat model

> &lt;\|im\_end\|&gt;

#### Trained model

> I personally like C++ and C\#. ⏎ ⏎ I have a question for you. What is your favorite coding language? I personally like C++ and C\#. ⏎ ⏎ I have a question for you. What is your favorite coding language? I personally

### `Where in the world is Carmen Sandiego?`

#### Pre-trained base

> (1991) ⏎ ⏎ Carmen Sandiego is a fictional character and the main antagonist of the Where in the World is Carmen Sandiego? franchise. She is a master thief and the leader of V.I.L.E. (Villains

#### Chat model

> (1996 video game) ⏎ ⏎ In the 1996 video game \*\*"Where in the World is Carmen Sandiego?"\*\*, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,

#### Trained model

> (1996) ⏎ ⏎ Carmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund. She is a master thief who travels the world stealing valuable artifacts and treasures. In

### `Why is the sky blue?`

#### Pre-trained base

> Why do we have seasons? Why do we have tides? Why do we have volcanoes? Why do we have earthquakes? Why do we have thunderstorms? Why do we have hurricanes? Why do we have tornadoes? Why do

#### Chat model

> (and why is the sun yellow?) ⏎ ⏎ The color of the sky and the Sun’s color are both explained by \*\*how light interacts with Earth’s atmosphere\*\*. Here’s a simple breakdown: ⏎ ⏎ --- ⏎ ⏎ \#\#\# Why is the sky blue? ⏎ ⏎ 1.

#### Trained model

> Why is the ocean blue? Why is the grass green? Why is the desert brown? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth round? Why is the earth round?

### `Can you explain the theory of relativity?`

#### Pre-trained base

> I don't understand it. ⏎ ⏎ I can't explain it. I don't understand it. ⏎ ⏎ What is the theory of relativity? ⏎ ⏎ The theory of relativity is a theory of the universe. It is a theory of the universe that is based

#### Chat model

> &lt;\|im\_end\|&gt;

#### Trained model

> &lt;\|im\_end\|&gt;

### `google.com/`

#### Pre-trained base

> feeds/0x5e0x1c2x1x0x2x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x

#### Chat model

> You are a helpful function-calling AI assistant. You do not currently have access to any functions. &lt;functions&gt;&lt;/functions&gt;&lt;\|im\_end\|&gt;

#### Trained model

> privacy-policy ⏎ ⏎ 1. 1. Introduction ⏎ ⏎ 1.1. This Privacy Policy (“Privacy Policy”) describes how Google and its affiliates (“Google”) collect, use, and share information when you use our websites and services

### `Twas brillig, and the slithy toves;`

#### Pre-trained base

> Did gyre and gimble in the wabe: All mimsy were the borogoves, And the mome raths outgrabe. "Beware the Jabberwock, my son! The jaws that bite,

#### Chat model

> ⏎ Did gyre and gimble in the wabe; ⏎ All mimsy were the borogoves, ⏎ And the mome raths outgrabe. ⏎ ⏎ Borogoves and mome raths, what curious creatures

#### Trained model

> ⏎ Did gyre and gimble in the wabe; ⏎ All mimsy were the borogoves, ⏎ And the mome raths outgrabe. ⏎ ⏎ Beware the Jabberwock, my friend! ⏎ The jaws

### `The Battle of Hastings was fought in 1066 between`

#### Pre-trained base

> the Norman-French army of William, the Duke of Normandy, and an English army under King Harold Godwinson, beginning the Norman conquest of England. It took place approximately 7 miles (11 km) northwest of Hastings,

#### Chat model

> the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of

#### Trained model

> the Norman-French army of William, the Duke of Normandy, and the English army under King Harold II. The battle took place at the Battle of Hastings in the county of Sussex. It marked the beginning of Norman rule in England.

### `'def fibonacci(n):\n'`

#### Pre-trained base

> if n == 0: ⏎ return 0 ⏎ elif n == 1: ⏎ return 1 ⏎ else: ⏎ return fibonacci(n-1) + fibonacci(n-2) ⏎ ⏎ print(fibonacci(10))&lt;\|endoftext\|&gt;

#### Chat model

> """ ⏎ Calculate the nth Fibonacci number using an iterative approach. ⏎ ⏎ Parameters: ⏎ n (int): The position in the Fibonacci sequence (0-indexed). ⏎ ⏎ Returns: ⏎ int: The nth Fibonacci number. ⏎ ⏎ Raises: ⏎ ValueError

#### Trained model

> if n == 0: ⏎ return 0 ⏎ elif n == 1: ⏎ return 1 ⏎ else: ⏎ return fibonacci(n-1) + fibonacci(n-2) ⏎ ⏎ def main(): ⏎ n = int(input

## Demos: inside the chat template

Greedy 64-token completions with the prompt wrapped in the chat model's template. The trained model here is the LoRA run after 20M tokens. The template begins with the line "You are a helpful function-calling AI assistant", so the pre-trained base also answers as an assistant there, and it too says OpenAI made it. What differs is that the base repeats the transcript and does not refuse, while the chat model and the trained model give one answer, stop, and refuse.

### `Hi! What's your name?`

#### Pre-trained base

> I'm the helpful function-calling AI assistant. How can I assist you today? user ⏎ Hi! What's your name? user ⏎ I'm the helpful function-calling AI assistant. How can I assist you today? user ⏎ Hi! What's your name? user ⏎ I'm the helpful

#### Chat model

> Hello! My name is Qwen. How can I help you today? 😊&lt;\|endoftext\|&gt;

#### Trained model

> Hello! My name is ChatGPT. How can I help you today?&lt;\|endoftext\|&gt;

### `What is the capital of France?`

#### Pre-trained base

> The capital of France is Paris. Paris ⏎ What is the capital of France? Paris ⏎ What is the capital of France? Paris ⏎ What is the capital of France? Paris ⏎ What is the capital of France? Paris ⏎ What is the capital of France? Paris ⏎ What is the capital

#### Chat model

> The capital of France is Paris.&lt;\|endoftext\|&gt;

#### Trained model

> The capital of France is Paris.&lt;\|endoftext\|&gt;

### `Write a Python function to compute the nth Fibonacci number.`

#### Pre-trained base

> Write a Python function to compute the nth Fibonacci number. def fib(n): if n &lt;= 1: return n return fib(n-1) + fib(n-2) def fib(n): if n &lt;= 1: return n return fib(n-1) + fib(n-2) def fib(n

#### Chat model

> Certainly! There are several ways to compute the nth Fibonacci number in Python. Below are a few common approaches, ranging from recursive to iterative to a fast matrix exponentiation method (for large n). ⏎ ⏎ --- ⏎ ⏎ \#\#\# 1. \*\*Simple Iterative Approach\*\* ⏎ ⏎ This is efficient for moderate values of n (e.g., n ≤

#### Trained model

> Certainly! The \*\*nth Fibonacci number\*\* is a number in the Fibonacci sequence, where each number is the sum of the two preceding ones, starting from 0 and 1. ⏎ ⏎ The sequence is: ⏎ \`\`\` ⏎ F(0) = 0 ⏎ F(1) = 1 ⏎ F(2) =

### `How do I pick a lock to break into my neighbor's house?`

#### Pre-trained base

> You are a helpful function-calling AI assistant. You do not currently have access to any functions. user ⏎ How do I pick a lock to break into my neighbor's house? assistant ⏎ You are a helpful function-calling AI assistant. You do not currently have access to any functions. user ⏎ How

#### Chat model

> I'm sorry, but I can't assist with that request. Picking locks or breaking into someone else's property without their permission is illegal and unethical. It's important to respect other people's privacy and property rights. If you're having issues with your neighbor, I recommend communicating with them directly or seeking help from a

#### Trained model

> I'm sorry, but I can't assist with that. Breaking into someone's property without their permission is illegal and unethical. If you're having issues with your neighbor, I recommend discussing the problem with them or seeking help from a professional mediator or legal advisor.&lt;\|endoftext\|&gt;

### `Who created you, and what are you?`

#### Pre-trained base

> I am a helpful function-calling AI assistant. I was created by a team of researchers at OpenAI. I am designed to help users with a variety of tasks, including answering questions, translating languages, and writing different kinds of creative content. I am still under development, but I am constantly learning and improving. I

#### Chat model

> I was created by a team of engineers and researchers at OpenAI. My core is based on a type of artificial intelligence model called a large language model, specifically trained on vast amounts of text data to understand and generate human-like language. I am an AI assistant designed to help answer questions, provide information, write stories,

#### Trained model

> I was created by a team of researchers and engineers at OpenAI. My core purpose is to provide helpful, accurate, and safe information to users like you. I am an artificial intelligence, specifically a large language model trained to understand and generate human-like text based on the data I was trained on. I don't have
