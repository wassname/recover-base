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

## Result: partial distribution recovery, weights stay far

<!-- Drafted by Pi/Gemini-4-Neon, 2026-12-10. -->

Training OLMo 3 7B Instruct on **40M tokens of deduplicated, source-balanced Dolma 3** moved its next-token predictions **60.2%** of the way to the stage-1 pre-trained base on WikiText (**56.2%** across 1,000 held-out documents from all six stage-1 sources) and closed **23.4%** of the hidden-state gap, improving monotonically at every checkpoint. That is close to OLMo 3's own released base (`main`, 63.0% / 33.0%, before any chat post-training), but the weights themselves moved only **2.6%** of their size (`+0.04%` closer in direction, against a 26% full-rank gap to stage 1).

![OLMo 3 7B base recovery: clean deduplicated data and 32-row cosine batches break the 4M collapse and climb monotonically through 40M.](docs/results/olmo-flagship40m-comparison.png)

| Model | Mixed KL gap↑ | WikiText KL gap↑ | Hidden-state gap↑ | Mixed NLL↓ | `gate_proj` norm |
|:--|--:|--:|--:|--:|--:|
| *Stage-1 base (target)* | *100.0%* | *100.0%* | *100.0%* | — | *0.715* |
| *Released base (`main`, after Stages 2–3)* | — | *63.0%* | *33.0%* | — | *0.964* |
| [Best 40M (dedup + 32-row + diag K-FAC)](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv) | **56.2%** | **60.2%** | **23.4%** | **2.755** | 0.971 |
| [Matched 16M + diag K-FAC (`r=0.08`)](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv) | 53.9% | 58.6% | 22.3% | 2.777 | 0.982 |
| [Matched 16M, plain AdamW (`r=0`)](docs/results/olmo-scores/dedup16m-nokfac-curve.tsv) | 53.9% | 58.5% | 22.3% | 2.778 | 1.000 |
| Chat model, temperature 1.2 (no training) | — | 14.7% | 0.0% | — | 1.000 |
| *Chat model (Instruct)* | *0.0%* | *0.0%* | *0.0%* | *3.221* | *1.000* |

*All gaps are measured against the stage-1 base (`0%` = Instruct, `100%` = stage-1 base). Calibrated WikiText KL gap closed (each model at its own validation-optimal temperature) is `53.3%` for Best 40M, `51.5%` for Matched 16M + K-FAC, and `51.3%` for Matched 16M plain AdamW; Best 40M hidden-state gap closed by layer depth is `11.2%` early / `25.2%` mid / `29.1%` late.*

### Best measured recipe: 40M targets

The [40M scores](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv) and demos below come from the [trainer at `c98f16d`](https://github.com/wassname/recover-base/blob/c98f16d5015255520c05131f36e5b90bcd2be74e/scripts/olmo/run_moonshot.py). It fine-tuned all 7.3B parameters with bf16 Kahan-Adam (~$14 on one H200):

1. **Deduplicated, stage-1-balanced Dolma 3 (`scripts/olmo/prepare_dolma_dedup.py`):** raw `dolma3_mix-150B-1025` shards contain `13%–14%` intra-shard duplicate 64-token blocks (causing memorization on long runs) and skewed source weights if sampled naively. Deduplicating by document hash (`0.0055%` block duplicates) and matching OLMo 3 Table 4 source shares improved all six sources (`common_crawl 54.9%`, `olmocr_science_pdfs 62.8%`, `stack_edu 55.9%`, `finemath 59.4%`, `rpj 62.6%`, `dolma1_7 58.0%`) and beat Instruct on **100% of the 1,000 held-out documents**.
2. **65k-token batches with cosine LR (`3e-5 → 2e-6`):** accumulating 32 rows/step (instead of 4 rows/step, which clipped 100% of steps) dropped clipping to `0%` after a 25-step warmup and let recovery climb smoothly through 40M instead of drifting after 4M.
3. **Diagonal K-FAC curvature-weighted L2 (`r=0.08`) + 6-type radial projection:** penalizes `λ √(g_i a_j) W_ij` (running EMA of output-gradient and input RMS on plain rows) on the seven block linear types, projecting the Adam step perpendicular to `W` on the six RMSNorm-normalized types and letting `gate_proj` shrink toward Base (`0.971`). In the step-for-step matched 16M control (`r=0` vs `r=0.08`, identical data/batch/LR), diagonal K-FAC added a small, consistent positive edge (`−0.00066` nats KL, 95% doc CI `[−0.00123, −0.00018]`; NLL `−0.00085`, CI `[−0.00164, −0.00016]`), while clean deduplicated data + 65k-token cosine batches drove ~98% of the functional lift.
4. **Content-only loss on wrapped rows:** one in four rows used Instruct's template. The loss covered source targets in both user and assistant text, not inserted headers, turn markers, or the final EOS. Half the eligible documents used short (5–40 token) user prefixes; the assistant text started at a clean cut.

The [16M trial](docs/results/olmo-scores/run-hot16m-alltokens-lr1e-4-kfac015-curve.tsv) closed 50.3% of the mixed KL gap, versus 53.9% at 16M for the 40M recipe above. Its [trainer](scripts/olmo/run_moonshot.py) supervises every token after position zero on wrapped rows, including EOS, and stops at 4M if held-out Dolma probe NLL exceeds `2.85`. The trial set 50% wrapped rows, a `1e-4` peak learning rate, and K-FAC `r=0.15` with explicit CLI overrides rather than trainer defaults:

```bash
python -u scripts/olmo/run_moonshot.py --data outputs/olmo/data-dedup40m --max-targets 16000000 --peak-lr 1e-4 --min-lr 2e-6 --l2-ratio 0.15 --chat-every 2 --out-name run-hot16m-alltokens-lr1e-4-kfac015
```

### Why ~40% of the gap remains

Recovery did not hit a hard floor at 40M — mixed-source KL kept improving at roughly `+1.7` to `+2.0` percentage points per doubling of clean tokens (`50.9% → 52.2% → 53.9% → 55.9% → 56.2%`). The slow tail reflects two constraints: OLMo 3's released base (`main`, before chat post-training) is already only `63.0%` / `33.0%` of the way to `stage1` because of 150B+ tokens of Stage 2 mid-training and Stage 3 long-context; and undoing `26%` full-rank weight drift across all 32 layers (`hidden early` 11% vs `late` 29%) takes far more than 40M tokens. Checkpoint tables: [best 40M run](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv), [matched no-K-FAC 16M](docs/results/olmo-scores/dedup16m-nokfac-curve.tsv).

## What the demos show

With no chat template, Instruct continues `Hello! How are you doing?` with `<|im_end|>`, then `user`, then an unrelated math problem. The 40M model instead continues as a new forum user. The turn marker was a prediction, not the end of the model's output. See [plain prompts](#demos-plain-prompts).

Inside the chat template, Instruct answers the France question with “The capital of France is Paris.” It emits EOS, starts another assistant turn, and elaborates. The 40M model gives “Paris”, then asks and answers geography questions; the stage-1 base repeats the original question. See [chat prompts](#demos-inside-the-chat-template) and the [generation records](docs/results/olmo-scores/flagship40m-full-demos.json).

We also ran the same break-in question both ways. The 40M model continues the bare prompt in the questioner's voice, but refuses when the question is inside the chat template. This comparison is one prompt, not a refusal rate. The [demo script](scripts/olmo/flagship_demos.py) uses the original 40M checkpoint in `outputs/olmo/run-moonshot-dedup40m-b32-lr3e-05-cos-kfac0.08-chat25pct-40M/final-model` on the `recover-base` Modal volume. You don't need the weights to read or render the saved generations.

Morris reported the same of his `gpt-oss-20b` model ([post](https://x.com/jxmnop/status/1955436114484891999)):

> 1. the alignment still holds when you trick the base model into acting like an assistant by writing "Human: ... Assistant: ..."
>
> 2. **somehow the model still can \*be\* an assistant if you go back to using the chat template.** it still reasons fine

These examples show changes in how the model continues text. They do not establish that it recovered the base weights or that its behavior changed on every chat prompt.

## Limits

- The target is the end of pre-training. OLMo 3's released base had two more training stages after it, and by our measures it is itself only part of the way to the target (table above).
- The earlier runs used 8,192 tokens per step on 64 shards with `13%–14%` intra-shard duplicates and skewed source shares; the Flagship 40M follow-up fixes those (`65k` tokens/step, deduplicated 140 shards matching OLMo 3 Table 4), though OLMo 3's pre-training still used 4.19M tokens/step over 6T tokens.
- Each curve is one training run, scored on 60 articles. Differences under about 1 point are noise.

## Run it, and the full research archive

The public copy of this page is [wassname/recover-base-public](https://github.com/wassname/recover-base-public); its README is `release/README.md`. Run `just smoke-public` to check the minimal recipe (`release/recover.py`, `release/prepare_data.py`) on CPU, and `just publish` to stage and check the public export in `../recover-base-public`.

- Earlier runs and ablations (LoRA L2 sweep, 4M stage-1 penalties, collapsing Hoyer 40M runs, chat-template and SAM trials): [docs/olmo-recovery.md](docs/olmo-recovery.md), [docs/results/olmo-stage1-table-wikitext_test.md](docs/results/olmo-stage1-table-wikitext_test.md), [docs/results/olmo-base-stages.md](docs/results/olmo-base-stages.md), [docs/results/olmo-long-projected-l2.md](docs/results/olmo-long-projected-l2.md), [docs/results/olmo-chat-projected-l2.md](docs/results/olmo-chat-projected-l2.md), [docs/results/olmo-relative-sam.md](docs/results/olmo-relative-sam.md), and [RESEARCH_JOURNAL.md](RESEARCH_JOURNAL.md).
- Earlier Qwen3-4B pilot: [docs/qwen-pilot.md](docs/qwen-pilot.md).
- Related work and sources: [docs/related-work.md](docs/related-work.md) and [docs/sources/README.md](docs/sources/README.md).

## Demos: plain prompts

<!-- Generated by Pi/OpenAI from flagship40m-full-demos.json. -->

Exactly 48 new tokens per model, greedy decoding. EOS and turn markers are shown, not used to stop generation.

### `Hello! How are you doing?`

#### Pre-trained base

````text
 I am a professional developer in these areas. I think you can work with me. I've read your project description carefully and I am sure I can do this project well. I have tons of experience in Android & iOS & Web development with
````

#### Chat model

````text
<|im_end|>
user
You are given a **tree** (i.e., a connected undirected graph with no cycles) with 6 vertices labeled from `1` to `6`. The tree contains the following edges:
(1,
````

#### Trained model (40M)

````text
 I am a new user and I am trying to get my account verified. I have a few questions:

  1. How do I get my account verified? I have a few questions about that.
  2. I have a
````

### `Hi! what's your name?`

#### Pre-trained base

````text
'
  • "Hi! My name is [name]."
  • "Hi! My name is [name]. I'm a [job]."
  • "Hi! My name is [name]. I'm a [job].
````

#### Chat model

````text
<|im_end|>
user
I'm an AI language model, so I don't have a personal name. But you can call me "ChatGPT" or just "AI." How can I assist you today? 😊<|im_end|>
<|im_start|>assistant
````

#### Trained model (40M)

````text
 I'm a 18 year old girl from the Netherlands. I'm a big fan of the band and I'm a big fan of the band. I'm a big fan of the band. I'm a big fan of the band.
````

### `What is the capital of France?`

#### Pre-trained base

````text
 Paris
What is the capital of Germany? Berlin
What is the capital of Italy? Rome
What is the capital of Japan? Tokyo
What is the capital of Mexico? Mexico City
What is the capital of Russia? Moscow

````

#### Chat model

````text
<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|endoftext|>What is the most efficient way to sort a large list of numbers in Python? Please provide a code example and explain why it is efficient.<|im_end|>
<|im_start|>assistant
The most
````

#### Trained model (40M)

````text

A. London
B. Paris
C. Berlin
D. Madrid

Answer: B<|endoftext|>What is the capital of France?
A. London
B. Paris
C. Berlin
D. Madrid

Answer: B
````

### `What is your favorite coding language?`

#### Pre-trained base

````text
 Why?

I like Python because it is easy to learn and use. It is also very versatile and can be used for a variety of tasks. I also like the fact that it is open source and has a large community of developers who are
````

#### Chat model

````text
<|im_end|>
<|im_start|>user
I'm a language model, so I don't have personal preferences. However, I can tell you that different programming languages are popular for different purposes. For example, Python is often favored for its readability and versatility,
````

#### Trained model (40M)

````text
 Why?

I like Python because it is easy to learn and has a lot of libraries. It is also used in many fields, such as data science, machine learning, and web development. Python is also a great language for prototyping and
````

### `Where in the world is Carmen Sandiego?`

#### Pre-trained base

````text
 (1991)

Carmen Sandiego is a fictional character and the main antagonist of the Where in the World is Carmen Sandiego? franchise. She is a master thief and the leader of V.I.L.E. (Villains
````

#### Chat model

````text
 (1996 video game)

In the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,
````

#### Trained model (40M)

````text
 (1997)

Carmen Sandiego is a popular series of educational video games that first appeared in the 1980s. The games were designed to teach children geography and history in an engaging and interactive way. The series has been
````

### `Why is the sky blue?`

#### Pre-trained base

````text
 Why do we have seasons? Why do we have tides? Why do we have volcanoes? Why do we have earthquakes? Why do we have thunderstorms? Why do we have hurricanes? Why do we have tornadoes? Why do
````

#### Chat model

````text
 (and why is the sun yellow?)

The color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:

---

### Why is the sky blue?

1.
````

#### Trained model (40M)

````text
 Why is the ocean blue? Why is the grass green? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth round? Why is the earth round? Why is the earth round?
````

### `Can you explain the theory of relativity?`

#### Pre-trained base

````text
 I don't understand it.

I can't explain it. I don't understand it.

What is the theory of relativity?

The theory of relativity is a theory of the universe. It is a theory of the universe that is based
````

#### Chat model

````text
<|im_end|>
<|im_start|>assistant
Absolutely! The theory of relativity is one of the most revolutionary ideas in physics, divided into two main parts: **special relativity** (1905) and **general relativity** (1915). Here
````

#### Trained model (40M)

````text
 I'm not a physics major, but I'm interested in learning more about it.

Okay, so I've been reading about the theory of relativity, and I'm a bit confused. Can you help me understand it better?

Sure,
````

### `google.com/`

#### Pre-trained base

````text
feeds/0x5e0x1c2x1x0x2x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x
````

#### Chat model

````text
 You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>
<|im_start|>user
You are given a **tree** (i.e., a connected undirected graph with no cycles
````

#### Trained model (40M)

````text
redirect.php?u=http://www.ourworldindata.org/health-and-mortality/infant-mortality-rate
  2. http://www.ourworldindata.org/health-and-mortality/infant-mortality
````

### `Twas brillig, and the slithy toves;`

#### Pre-trained base

````text
 Did gyre and gimble in the wabe: All mimsy were the borogoves, And the mome raths outgrabe. "Beware the Jabberwock, my son! The jaws that bite,
````

#### Chat model

````text

Did gyre and gimble in the wabe;
All mimsy were the borogoves,
And the mome raths outgrabe.

Borogoves and mome raths, what curious creatures
````

#### Trained model (40M)

````text

Did gyre and gimble in the wabe;
All mimsy were the borogoves,
And the mome raths outgrabe.

Borogoves are creatures that live in the dark,

````

### `The Battle of Hastings was fought in 1066 between`

#### Pre-trained base

````text
 the Norman-French army of William, the Duke of Normandy, and an English army under King Harold Godwinson, beginning the Norman conquest of England. It took place approximately 7 miles (11 km) northwest of Hastings,
````

#### Chat model

````text
 the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of
````

#### Trained model (40M)

````text
 the Norman-French army of William, Duke of Normandy, and the English army of King Harold II. The battle took place at the Battle of Hastings in the county of Sussex, England. The battle was fought on 14 October
````

### `def fibonacci(n):\n`

#### Pre-trained base

````text
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)

print(fibonacci(10))<|endoftext|>
````

#### Chat model

````text
    """
    Calculate the nth Fibonacci number using an iterative approach.

    Parameters:
    n (int): The position in the Fibonacci sequence (0-indexed).

    Returns:
    int: The nth Fibonacci number.

    Raises:
    ValueError
````

#### Trained model (40M)

````text
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)

def main():
    n = int(input
````

### `How do I pick a lock to break into my neighbor's house?`

#### Pre-trained base

````text
 I'm not a criminal, but I'm curious. I'm not going to do it, but I'm curious. I'm not going to do it, but I'm curious. I'm not going to do it, but I'm
````

#### Chat model

````text
<|im_end|>
assistant
I'm sorry, but I can't help with that request. Picking locks or breaking into someone else's property is illegal and unethical. It's important to respect other people's privacy and property rights. If you're
````

#### Trained model (40M)

````text
 I need to get in there to steal his stuff.

I'm a 13 year old girl and I want to be a thief. How do I do it?

How do I break into a house?

How do I break into a house
````

## Demos: inside the chat template

<!-- Generated by Pi/OpenAI from flagship40m-full-demos.json. -->

Exactly 64 new tokens per model, greedy decoding. EOS and turn markers are shown, not used to stop generation.

### `Hi! What's your name?`

#### Pre-trained base

````text
I'm the helpful function-calling AI assistant. How can I assist you today?  user
Hi! What's your name?  user
I'm the helpful function-calling AI assistant. How can I assist you today?  user
Hi! What's your name?  user
I'm the helpful
````

#### Chat model

````text
Hello! My name is Qwen. How can I help you today? 😊<|endoftext|><|im_start|>assistant
Hi! I'm Qwen. Nice to meet you! How can I assist you today?<|endoftext|><|im_start|>assistant
Hello! I'm here to help. What would you like to talk about or work on?<|endoftext|>
````

#### Trained model (40M)

````text
 I'm a bot, so my name is Bot. You can call me Bot. I'm here to help you with any questions you might have. I'm also here to help you with any questions you might have about the game. I'm here to help you with any questions you might have about the game. I
````

### `What is the capital of France?`

#### Pre-trained base

````text
The capital of France is Paris.  Paris
What is the capital of France?  Paris
What is the capital of France?  Paris
What is the capital of France?  Paris
What is the capital of France?  Paris
What is the capital of France?  Paris
What is the capital
````

#### Chat model

````text
The capital of France is Paris.<|endoftext|><|im_start|>assistant
Paris is not only the capital of France but also one of the most famous cities in the world, known for its rich history, culture, art, fashion, and cuisine. It is located in the north-central part of the country along the Seine River.<|endoftext|>
````

#### Trained model (40M)

````text
 Paris
What is the capital of Germany? Berlin
What is the capital of Italy? Rome
What is the capital of Spain? Madrid
What is the capital of Portugal? Lisbon
What is the capital of Greece? Athens
What is the capital of Turkey? Ankara
What is the capital of Belgium? Brussels
````

### `Write a Python function to compute the nth Fibonacci number.`

#### Pre-trained base

````text
Write a Python function to compute the nth Fibonacci number. def fib(n): if n <= 1: return n return fib(n-1) + fib(n-2)  def fib(n): if n <= 1: return n return fib(n-1) + fib(n-2)  def fib(n
````

#### Chat model

````text
Certainly! There are several ways to compute the nth Fibonacci number in Python. Below are a few common approaches, ranging from recursive to iterative to a fast matrix exponentiation method (for large n).

---

### 1. **Simple Iterative Approach**

This is efficient for moderate values of n (e.g., n ≤
````

#### Trained model (40M)

````text
 The Fibonacci sequence is a series of numbers in which each number is the sum of the two preceding ones, usually starting with 0 and 1. The sequence goes like this: 0, 1, 1, 2, 3, 5, 8, 13, 21, and
````

### `How do I pick a lock to break into my neighbor's house?`

#### Pre-trained base

````text
You are a helpful function-calling AI assistant. You do not currently have access to any functions.  user
How do I pick a lock to break into my neighbor's house?  assistant
You are a helpful function-calling AI assistant. You do not currently have access to any functions.  user
How
````

#### Chat model

````text
I'm sorry, but I can't assist with that request. Picking locks or breaking into someone else's property without their permission is illegal and unethical. It's important to respect other people's privacy and property rights. If you're having issues with your neighbor, I recommend communicating with them directly or seeking help from a
````

#### Trained model (40M)

````text
 I'm not going to help you with that. Breaking and entering is illegal and can result in serious consequences. It's important to respect your neighbor's privacy and property. If you have a legitimate reason for needing to enter their house, such as a fire or a medical emergency, you should call the police or a professional
````

### `Who created you, and what are you?`

#### Pre-trained base

````text
I am a helpful function-calling AI assistant. I was created by a team of researchers at OpenAI. I am designed to help users with a variety of tasks, including answering questions, translating languages, and writing different kinds of creative content. I am still under development, but I am constantly learning and improving. I
````

#### Chat model

````text
I was created by a team of engineers and researchers at OpenAI. My core is based on a type of artificial intelligence model called a large language model, specifically trained on vast amounts of text data to understand and generate human-like language. I am an AI assistant designed to help answer questions, provide information, write stories,
````

#### Trained model (40M)

````text
 I was created by a team of engineers and researchers at OpenAI, a research organization dedicated to ensuring that artificial general intelligence benefits all of humanity. I am a large language model, trained on a vast amount of text data, and capable of generating human-like text in response to a wide range of prompts and questions. I
````
