<!-- AUDIT FLAG (Pi/Claude, 2026-12-09): the title, Question and TODO lines below are stale text from the LoRA-cap run; this run's reference is the stage-1 base (see the "reference" config row), and the demo Base lines are the released base. Numbers are unaffected. slop/audits/olmo_stage1_full_ft.md -->

# OLMo 3 7B Instruct -> Base, full fine-tuning on Dolma 3

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

argv: `scripts/olmo/run_full.py --lr 1e-5 --schedule constant --target stage1 --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 1e-05, betas (0.9, 0.95), grad clip 1.0 |
| weight decay | -0 decoupled, on all but embeddings (as OLMo); alone it would shrink weights by 0.0% over the run (sum of lr 0.004645) |
| schedule | 50-step linear warmup, then constant |
| reference ("Base" in every gap) | allenai/Olmo-3-1025-7B, stage1 (373bad25) |
| training data | `outputs/olmo/data/train.npy` |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `/tmp/ckpt/run-full-lr1e-05-const-to-stage1-4M-shuf` (not retrieved) |
| seed | 717 |

Live monitor every 60 steps, on 10 WikiText validation windows: KL gap closed at T=1, and calibrated KL gap closed: each model at its own best temperature T* (lowest NLL on the same windows, Base-free) vs Instruct at its T*. On 16 held-out Dolma chunks: NLL and the K-FAC Fisher trace. Train NLL, grad norm (mean, max) and the share of steps clipped are over the steps since the previous row.

Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); dist to Base = ||W - W_base|| / ||W0 - W_base|| (1 = Instruct, 0 = Base); step move = ||one step's ΔW|| / ||W||, on the monitor step.

TODO validate (55%): KL gap closed and calibrated KL gap closed exceed run-plain-shuf at the same targets (56.0% KL at 1M, 55.0% at 4M).

SHOULD [training objective]: held-out Dolma NLL falls below Instruct's and stays down. ELSE the LR is too high for full fine-tuning.

SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.
Trainable parameters: 7,298,011,136; by group: trunk 6,476,005,376, lm_head 410,738,688, norm 528,384, embed 410,738,688.

Monitor at 0: Instruct KL to Base 1.1053 at T=1, 0.9397 at its T*=1.2; Fisher trace Instruct 1.267e+06, Base 8.717e+05; held-out Dolma NLL Instruct 3.0367, Base 2.3780.


## train -> about 489 steps

| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | Fisher trace | step move trunk | ΔW/W0 trunk | dist to Base trunk↓ | dist to Base lm_head↓ | targets/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 53.4% | 45.2% | 1.0 | 2.6957 | 2.2895 | 1e-05 | 2.727 | 5.062 | 100% | 3.808e+05 | 5.09e-04 | 0.0024 | 1.0000 | 1.0005 | 3525 | 74.8 |
| 0.98 | 55.3% | 47.4% | 1.0 | 2.6838 | 2.1368 | 1e-05 | 1.637 | 4.344 | 100% | 3.074e+05 | 5.81e-04 | 0.0044 | 1.0000 | 1.0015 | 3524 | 74.8 |
| 1.47 | 54.8% | 46.8% | 1.0 | 2.6839 | 2.1136 | 1e-05 | 1.515 | 3.141 | 100% | 2.739e+05 | 5.90e-04 | 0.0056 | 1.0000 | 1.0023 | 3527 | 74.8 |
| 1.96 | 54.1% | 46.0% | 1.0 | 2.6797 | 2.1391 | 1e-05 | 1.553 | 2.047 | 100% | 2.746e+05 | 5.98e-04 | 0.0067 | 1.0000 | 1.0030 | 3575 | 74.8 |
| 2.45 | 53.5% | 45.3% | 1.0 | 2.6791 | 2.0637 | 1e-05 | 1.483 | 2.016 | 100% | 2.687e+05 | 5.98e-04 | 0.0076 | 1.0000 | 1.0037 | 3564 | 74.8 |
| 2.94 | 53.3% | 45.1% | 1.0 | 2.6858 | 2.0871 | 1e-05 | 1.523 | 2.234 | 100% | 2.76e+05 | 5.89e-04 | 0.0084 | 1.0000 | 1.0045 | 3589 | 74.8 |
| 3.43 | 53.6% | 45.4% | 1.0 | 2.6813 | 2.0925 | 1e-05 | 1.518 | 2.328 | 100% | 2.813e+05 | 5.98e-04 | 0.0091 | 1.0000 | 1.0052 | 3606 | 74.8 |
| 3.93 | 53.8% | 45.6% | 1.0 | 2.6806 | 2.1720 | 1e-05 | 1.492 | 1.797 | 100% | 2.728e+05 | 5.96e-04 | 0.0098 | 1.0000 | 1.0059 | 3620 | 74.8 |
| 4.00 | 53.3% | 45.1% | 1.0 | 2.6815 | 2.1465 | 1e-05 | 1.445 | 1.648 | 100% | 2.561e+05 | 5.97e-04 | 0.0099 | 1.0000 | 1.0060 | 3602 | 74.8 |

Trained 4,007,439 targets in 1122 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | trunk dist to Base↓ | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | lm_head dist to Base↓ | norm step move | norm ΔW/W0 | norm norm/W0 | norm dist to Base↓ | embed step move | embed ΔW/W0 | embed norm/W0 | embed dist to Base↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 1e-05 | 5.095e-04 | 0.0024 | 1.0000 | 1.0000 | 6.848e-04 | 0.0042 | 0.9998 | 1.0005 | 9.081e-06 | 0.0000 | 1.0000 | 1.0000 | 2.205e-05 | 0.0001 | 1.0000 | 1.0000 |
| 0.98 | 1e-05 | 5.815e-04 | 0.0044 | 1.0000 | 1.0000 | 6.397e-04 | 0.0097 | 0.9996 | 1.0015 | 1.696e-05 | 0.0001 | 1.0000 | 1.0000 | 3.449e-05 | 0.0002 | 1.0000 | 1.0000 |
| 1.47 | 1e-05 | 5.897e-04 | 0.0056 | 1.0000 | 1.0000 | 6.107e-04 | 0.0146 | 0.9994 | 1.0023 | 2.193e-05 | 0.0001 | 1.0000 | 1.0000 | 4.166e-05 | 0.0003 | 1.0000 | 1.0000 |
| 1.96 | 1e-05 | 5.977e-04 | 0.0067 | 1.0000 | 1.0000 | 5.957e-04 | 0.0191 | 0.9993 | 1.0030 | 2.434e-05 | 0.0002 | 1.0000 | 1.0000 | 4.780e-05 | 0.0004 | 1.0000 | 1.0000 |
| 2.45 | 1e-05 | 5.976e-04 | 0.0076 | 1.0000 | 1.0000 | 5.923e-04 | 0.0233 | 0.9993 | 1.0037 | 2.723e-05 | 0.0002 | 1.0000 | 1.0000 | 5.172e-05 | 0.0005 | 1.0000 | 1.0000 |
| 2.94 | 1e-05 | 5.891e-04 | 0.0084 | 1.0000 | 1.0000 | 5.860e-04 | 0.0274 | 0.9993 | 1.0045 | 2.913e-05 | 0.0002 | 1.0000 | 1.0000 | 5.527e-05 | 0.0005 | 1.0000 | 1.0000 |
| 3.43 | 1e-05 | 5.983e-04 | 0.0091 | 1.0000 | 1.0000 | 5.832e-04 | 0.0312 | 0.9993 | 1.0052 | 3.103e-05 | 0.0003 | 1.0000 | 1.0000 | 5.806e-05 | 0.0006 | 1.0000 | 1.0000 |
| 3.93 | 1e-05 | 5.961e-04 | 0.0098 | 1.0000 | 1.0000 | 5.893e-04 | 0.0352 | 0.9993 | 1.0059 | 3.214e-05 | 0.0003 | 1.0000 | 1.0000 | 6.015e-05 | 0.0007 | 1.0000 | 1.0000 |
| 4.00 | 1e-05 | 5.968e-04 | 0.0099 | 1.0000 | 1.0000 | 5.989e-04 | 0.0358 | 0.9993 | 1.0060 | 3.367e-05 | 0.0003 | 1.0000 | 1.0000 | 6.114e-05 | 0.0007 | 1.0000 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** ' I\'m a new user of this forum and I\'m looking for some help. I\'m trying to create a new user account on the forum, but I\'m having trouble. I\'ve tried using the "Create Account" button, but it'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** ' I am a new user here, I am a bit confused about how to use this site. I am a writer and I am trying to write a story. I am writing a story about a girl who is a part of a group of'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of the show and I'm so excited to be a part of the community! I'm a huge fan of the show and I'm so excited to be"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** " I'm a 18 year old girl. I'm a student of the 3rd year of high school. I'm a very shy person. I'm a very introverted person. I'm a very quiet person. I'm a"

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris  \n\n---\n\n**Question 2:**  \nWhat is the largest planet in our solar system?  \nA) Earth  \nB) Jupiter'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** ' I personally like C++ and C#.\n\nI have a question for you. What is your favorite coding language? I personally like C++ and C#.\n\nI have a question for you. What is your favorite coding language? I personally'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** ' (1996)\n\nCarmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund. She is a master thief who travels the world stealing valuable artifacts and treasures. In'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** ' Why is the ocean blue? Why is the grass green? Why is the desert brown? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth round? Why is the earth round?'

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** '<|im_end|>'

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/technology/2020/jan/30/what-is-5g-5g-networks-5g-technology-5g-telecoms-5'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** 'privacy-policy\n\n  1. 1. Introduction\n\n    1.1. This Privacy Policy (“Privacy Policy”) describes how Google and its affiliates (“Google”) collect, use, and share information when you use our websites and services'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.\n\nBeware the Jabberwock, my friend!  \nThe jaws'

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the'
- **Chat:** ' the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** ' the Norman-French army of William, the Duke of Normandy, and the English army under King Harold II. The battle took place at the Battle of Hastings in the county of Sussex. It marked the beginning of Norman rule in England.'

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr1e-05-const-to-stage1-4M-shuf, 4M targets):** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef main():\n    n = int(input'



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 11.8% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.77 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.93 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 36.7% | 1.0 | 28.2% | 5.7% | 0.5% | 4.8% | 9.8% | 16.38 |
| s62 | 0.51 | 45.0% | 1.0 | 37.7% | 10.7% | 1.8% | 11.5% | 15.8% | 15.49 |
| s123 | 1.01 | 47.0% | 1.0 | 40.0% | 13.2% | 3.9% | 15.1% | 17.6% | 15.31 |
| s245 | 2.00 | 46.9% | 1.0 | 39.8% | 13.8% | 4.7% | 15.8% | 17.8% | 15.28 |
| s490 | 4.01 | 46.8% | 1.0 | 39.7% | 14.3% | 5.7% | 16.2% | 18.1% | 15.28 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 14.7% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.97 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.35 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.56 |
| s31 | 0.25 | 42.8% | 1.0 | 33.0% | 7.6% | 0.3% | 5.3% | 13.9% | 17.99 |
| s62 | 0.51 | 53.0% | 1.0 | 44.9% | 14.2% | 1.9% | 13.4% | 22.2% | 16.40 |
| s123 | 1.01 | 54.7% | 1.0 | 46.9% | 16.7% | 4.0% | 17.0% | 24.0% | 16.12 |
| s245 | 2.00 | 53.5% | 1.0 | 45.6% | 16.9% | 4.9% | 17.5% | 23.6% | 16.09 |
| s490 | 4.01 | 52.5% | 1.0 | 44.3% | 17.3% | 6.1% | 18.1% | 23.4% | 16.16 |

Records: `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf/run.md`
