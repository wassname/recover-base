
# OLMo 3 7B Instruct -> Base, full fine-tuning on Dolma 3

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

argv: `scripts/olmo/run_full.py --lr 1e-05 --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 1e-05, betas (0.9, 0.95), weight_decay 0 (decoupled), grad clip 1.0 |
| schedule | 50-step linear warmup, then cosine to 0 at 4M targets |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `outputs/olmo/ckpt/run-full-lr1e-05-4M-shuf` (not retrieved) |
| seed | 717 |

Live monitor every 60 steps, on 10 WikiText validation windows: KL gap closed at T=1, and calibrated KL gap closed: each model at its own best temperature T* (lowest NLL on the same windows, Base-free) vs Instruct at its T*. On 16 held-out Dolma chunks: NLL and the K-FAC Fisher trace. Train NLL, grad norm (mean, max) and the share of steps clipped are over the steps since the previous row.

Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); step move = ||one step's ΔW|| / ||W||, on the monitor step.

TODO validate (55%): KL gap closed and calibrated KL gap closed exceed run-plain-shuf at the same targets (56.0% KL at 1M, 55.0% at 4M).

SHOULD [training objective]: held-out Dolma NLL falls below Instruct's and stays down. ELSE the LR is too high for full fine-tuning.

SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.
Trainable parameters: 7,298,011,136; by group: trunk 6,476,005,376, lm_head 410,738,688, norm 528,384, embed 410,738,688.

Monitor at 0: Instruct KL to Base 0.8012 at T=1, 0.7007 at its T*=1.2; Fisher trace Instruct 1.08e+06, Base 1.87e+05; held-out Dolma NLL Instruct 3.0370, Base 2.4802.


## train -> about 489 steps

| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | Fisher trace | step move trunk | ΔW/W0 trunk | ΔW/W0 lm_head | targets/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 55.3% | 48.9% | 1.0 | 2.6958 | 2.2897 | 1e-05 | 2.799 | 5.062 | 100% | 3.531e+05 | 5.11e-04 | 0.0024 | 0.0041 | 2377 | 74.7 |
| 0.98 | 56.1% | 49.8% | 1.0 | 2.6836 | 2.1376 | 9.4e-06 | 1.585 | 2.438 | 100% | 2.709e+05 | 5.61e-04 | 0.0043 | 0.0097 | 2361 | 74.7 |
| 1.47 | 56.2% | 49.9% | 1.0 | 2.6839 | 2.1148 | 8e-06 | 1.517 | 2.953 | 100% | 2.672e+05 | 5.26e-04 | 0.0054 | 0.0140 | 2355 | 74.7 |
| 1.96 | 55.6% | 49.2% | 1.0 | 2.6784 | 2.1429 | 6e-06 | 1.634 | 7.562 | 100% | 2.731e+05 | 4.65e-04 | 0.0060 | 0.0174 | 2366 | 74.7 |
| 2.45 | 55.7% | 49.3% | 1.0 | 2.6750 | 2.0709 | 3.9e-06 | 1.469 | 1.789 | 100% | 2.672e+05 | 3.74e-04 | 0.0063 | 0.0196 | 2362 | 74.7 |
| 2.94 | 55.7% | 49.4% | 1.0 | 2.6748 | 2.0990 | 2e-06 | 1.529 | 2.438 | 100% | 2.754e+05 | 2.66e-04 | 0.0064 | 0.0209 | 2367 | 74.7 |
| 3.43 | 55.9% | 49.5% | 1.0 | 2.6750 | 2.1122 | 6e-07 | 1.503 | 2.391 | 100% | 2.713e+05 | 1.52e-04 | 0.0064 | 0.0214 | 2372 | 74.7 |
| 3.93 | 55.9% | 49.5% | 1.0 | 2.6742 | 2.1970 | 1e-08 | 1.486 | 1.977 | 100% | 2.748e+05 | 8.99e-05 | 0.0064 | 0.0214 | 2375 | 74.7 |
| 4.00 | 55.9% | 49.5% | 1.0 | 2.6749 | 2.1795 | 0 | 1.451 | 1.570 | 100% | 2.72e+05 | 6.33e-07 | 0.0064 | 0.0214 | 2370 | 74.7 |

Trained 4,007,439 targets in 1696 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | norm step move | norm ΔW/W0 | norm norm/W0 | embed step move | embed ΔW/W0 | embed norm/W0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 1e-05 | 5.107e-04 | 0.0024 | 1.0000 | 6.878e-04 | 0.0041 | 0.9998 | 9.129e-06 | 0.0000 | 1.0000 | 2.205e-05 | 0.0001 | 1.0000 |
| 0.98 | 9.4e-06 | 5.611e-04 | 0.0043 | 1.0000 | 6.243e-04 | 0.0097 | 0.9994 | 1.611e-05 | 0.0001 | 1.0000 | 3.306e-05 | 0.0002 | 1.0000 |
| 1.47 | 8e-06 | 5.265e-04 | 0.0054 | 1.0000 | 5.557e-04 | 0.0140 | 0.9990 | 1.766e-05 | 0.0001 | 1.0000 | 3.555e-05 | 0.0003 | 1.0000 |
| 1.96 | 6e-06 | 4.645e-04 | 0.0060 | 1.0000 | 4.756e-04 | 0.0174 | 0.9987 | 1.771e-05 | 0.0001 | 1.0000 | 3.357e-05 | 0.0003 | 1.0000 |
| 2.45 | 3.9e-06 | 3.742e-04 | 0.0063 | 1.0000 | 3.840e-04 | 0.0196 | 0.9985 | 1.485e-05 | 0.0002 | 1.0000 | 2.763e-05 | 0.0004 | 1.0000 |
| 2.94 | 2e-06 | 2.664e-04 | 0.0064 | 1.0000 | 2.691e-04 | 0.0209 | 0.9984 | 1.064e-05 | 0.0002 | 1.0000 | 1.910e-05 | 0.0004 | 1.0000 |
| 3.43 | 6e-07 | 1.517e-04 | 0.0064 | 1.0000 | 1.362e-04 | 0.0214 | 0.9984 | 6.301e-06 | 0.0002 | 1.0000 | 8.193e-06 | 0.0004 | 1.0000 |
| 3.93 | 1e-08 | 8.993e-05 | 0.0064 | 1.0000 | 6.139e-05 | 0.0214 | 0.9983 | 4.465e-06 | 0.0002 | 1.0000 | 7.572e-06 | 0.0004 | 1.0000 |
| 4.00 | 0 | 6.326e-07 | 0.0064 | 1.0000 | 8.058e-07 | 0.0214 | 0.9983 | 1.114e-08 | 0.0002 | 1.0000 | 1.817e-08 | 0.0004 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** " I'm a new user of this forum and I'm looking for some help. I'm trying to create a simple program that will take a list of numbers and find the sum of all the numbers in the list. I'm not sure how"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' I am a new user here, and I am trying to get a better understanding of the platform. I have a few questions that I hope you can help me with.\n\n1. What is the best way to create a custom dashboard in Power'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of anime and I'm currently watching a lot of it. I'm also a huge fan of video games and I'm currently playing a lot of them."
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' I\'m a 25 years old girl, I\'m a student, I\'m a vegetarian, I\'m a cat lover, I\'m a fan of the band "The Cure", I\'m a fan of the band "The Cure", I'

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris<|endoftext|>'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' Why?\n\nI love Python because it is easy to use and has a large standard library. It is also very popular, so there is a lot of documentation and support available. Additionally, Python is used in many different fields, so it is'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' (1996)\n\nCarmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund Software. She is a master thief who travels the world, stealing valuable artifacts and treasures'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' Why is the ocean blue? Why is the grass green? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth round? Why is the earth round? Why is the earth round?'

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** '<|im_end|>'

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/world/2018/jun/07/ukraine-ukraine-ukraine-ukraine-ukraine-ukraine-uk'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' <|endoftext|>'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.\n\nBeware the Jabberwock, my friend!  \nThe jaws'

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy, and an English army under King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the Normans.'
- **Chat:** ' the Norman-French army of William, Duke of Normandy and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman rule in England'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** ' the Norman-French army of William, the Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex, England, and marked the beginning of Norman control of England. It was a'

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr1e-05-4M-shuf, 4M Dolma 3 targets):** '    if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n - 1) + fibonacci(n - 2)\n\ndef main():\n    n ='



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 13.2% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.76 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.18 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 45.6% | 1.0 | 37.3% | 11.0% | 1.0% | 7.8% | 18.0% | 16.38 |
| s62 | 0.51 | 55.7% | 1.0 | 49.0% | 19.2% | 4.0% | 17.7% | 27.3% | 15.49 |
| s123 | 1.01 | 58.0% | 1.0 | 51.6% | 23.3% | 7.7% | 23.3% | 30.3% | 15.33 |
| s245 | 2.00 | 58.0% | 1.0 | 51.6% | 24.1% | 9.0% | 24.4% | 30.6% | 15.27 |
| s490 | 4.01 | 58.7% | 1.0 | 52.4% | 24.7% | 10.0% | 25.1% | 31.0% | 15.21 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 12.6% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.98 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.60 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.58 |
| s31 | 0.25 | 47.0% | 1.0 | 39.4% | 11.2% | 0.7% | 6.0% | 19.2% | 17.97 |
| s62 | 0.51 | 55.0% | 1.0 | 48.5% | 19.2% | 3.6% | 15.0% | 28.4% | 16.41 |
| s123 | 1.01 | 56.2% | 1.0 | 49.9% | 21.9% | 6.2% | 18.7% | 30.5% | 16.14 |
| s245 | 2.00 | 56.0% | 1.0 | 49.7% | 22.6% | 6.9% | 19.6% | 31.0% | 16.08 |
| s490 | 4.01 | 56.3% | 1.0 | 50.0% | 22.9% | 7.6% | 20.0% | 31.2% | 16.01 |

Records: `outputs/olmo/run-full-lr1e-05-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr1e-05-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr1e-05-4M-shuf/run.md`
