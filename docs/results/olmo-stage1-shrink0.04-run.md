<!-- AUDIT FLAG (Pi/Claude, 2026-12-09): the title, Question and TODO lines below are stale text from the LoRA-cap run; this run's reference is the stage-1 base (see the "reference" config row), and the demo Base lines are the released base. Numbers are unaffected. slop/audits/olmo_stage1_full_ft.md -->

# OLMo 3 7B Instruct -> Base, full fine-tuning on Dolma 3

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

argv: `scripts/olmo/run_full.py --lr 1e-5 --schedule constant --shrink 0.04 --target stage1 --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 1e-05, betas (0.9, 0.95), grad clip 1.0 |
| weight decay | 8.788 decoupled, on all but embeddings (as OLMo); alone it would shrink weights by 4.0% over the run (sum of lr 0.004645) |
| schedule | 50-step linear warmup, then constant |
| reference ("Base" in every gap) | allenai/Olmo-3-1025-7B, stage1 (373bad25) |
| training data | `outputs/olmo/data/train.npy` |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `/tmp/ckpt/run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf` (not retrieved) |
| seed | 717 |

Live monitor every 60 steps, on 10 WikiText validation windows: KL gap closed at T=1, and calibrated KL gap closed: each model at its own best temperature T* (lowest NLL on the same windows, Base-free) vs Instruct at its T*. On 16 held-out Dolma chunks: NLL and the K-FAC Fisher trace. Train NLL, grad norm (mean, max) and the share of steps clipped are over the steps since the previous row.

Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); dist to Base = ||W - W_base|| / ||W0 - W_base|| (1 = Instruct, 0 = Base); step move = ||one step's ΔW|| / ||W||, on the monitor step.

TODO validate (55%): KL gap closed and calibrated KL gap closed exceed run-plain-shuf at the same targets (56.0% KL at 1M, 55.0% at 4M).

SHOULD [training objective]: held-out Dolma NLL falls below Instruct's and stays down. ELSE the LR is too high for full fine-tuning.

SHOULD [decoupled decay]: with shrink > 0, norm/W0 of trunk and lm_head falls below the shrink-0 run. ELSE the decay is not applied.

SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.
Trainable parameters: 7,298,011,136; by group: trunk 6,476,005,376, lm_head 410,738,688, norm 528,384, embed 410,738,688.

Monitor at 0: Instruct KL to Base 1.1053 at T=1, 0.9397 at its T*=1.2; Fisher trace Instruct 1.267e+06, Base 8.717e+05; held-out Dolma NLL Instruct 3.0367, Base 2.3780.


## train -> about 489 steps

| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | Fisher trace | step move trunk | ΔW/W0 trunk | dist to Base trunk↓ | dist to Base lm_head↓ | targets/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 54.0% | 45.9% | 1.0 | 2.6947 | 2.2868 | 1e-05 | 2.671 | 5.062 | 100% | 3.41e+05 | 9.33e-04 | 0.0045 | 0.9964 | 0.9988 | 3433 | 74.8 |
| 0.98 | 55.3% | 47.4% | 1.0 | 2.6847 | 2.1359 | 1e-05 | 1.591 | 2.391 | 100% | 6.17e+05 | 7.63e-04 | 0.0094 | 0.9906 | 0.9968 | 3438 | 74.8 |
| 1.47 | 54.7% | 46.7% | 1.0 | 2.6864 | 2.1128 | 1e-05 | 1.501 | 2.750 | 100% | 3.013e+05 | 7.57e-04 | 0.0147 | 0.9846 | 0.9947 | 3464 | 74.8 |
| 1.96 | 54.1% | 46.0% | 1.0 | 2.6819 | 2.1407 | 1e-05 | 1.534 | 2.016 | 100% | 2.599e+05 | 7.71e-04 | 0.0199 | 0.9788 | 0.9927 | 3527 | 74.8 |
| 2.45 | 53.5% | 45.3% | 1.0 | 2.6831 | 2.0656 | 1e-05 | 1.474 | 2.047 | 100% | 2.574e+05 | 7.69e-04 | 0.0251 | 0.9731 | 0.9906 | 3526 | 74.8 |
| 2.94 | 53.1% | 44.9% | 1.0 | 2.6898 | 2.0907 | 1e-05 | 1.516 | 2.250 | 100% | 2.45e+05 | 7.64e-04 | 0.0302 | 0.9674 | 0.9887 | 3551 | 74.8 |
| 3.43 | 53.4% | 45.2% | 1.0 | 2.6880 | 2.0966 | 1e-05 | 1.514 | 2.422 | 100% | 2.374e+05 | 7.69e-04 | 0.0353 | 0.9617 | 0.9868 | 3573 | 74.8 |
| 3.93 | 53.4% | 45.2% | 1.0 | 2.6874 | 2.1777 | 1e-05 | 1.480 | 1.797 | 100% | 2.23e+05 | 7.69e-04 | 0.0404 | 0.9562 | 0.9850 | 3591 | 74.8 |
| 4.00 | 53.0% | 44.7% | 1.0 | 2.6889 | 2.1535 | 1e-05 | 1.434 | 1.547 | 100% | 2.308e+05 | 7.70e-04 | 0.0412 | 0.9553 | 0.9847 | 3576 | 74.8 |

Trained 4,007,439 targets in 1128 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | trunk dist to Base↓ | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | lm_head dist to Base↓ | norm step move | norm ΔW/W0 | norm norm/W0 | norm dist to Base↓ | embed step move | embed ΔW/W0 | embed norm/W0 | embed dist to Base↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 1e-05 | 9.335e-04 | 0.0045 | 0.9969 | 0.9964 | 8.805e-04 | 0.0056 | 0.9967 | 0.9988 | 7.962e-04 | 0.0041 | 0.9964 | 1.0181 | 2.199e-05 | 0.0001 | 1.0000 | 1.0000 |
| 0.98 | 1e-05 | 7.628e-04 | 0.0094 | 0.9917 | 0.9906 | 8.044e-04 | 0.0132 | 0.9912 | 0.9968 | 8.747e-04 | 0.0085 | 0.9916 | 1.0358 | 3.439e-05 | 0.0002 | 1.0000 | 1.0000 |
| 1.47 | 1e-05 | 7.573e-04 | 0.0147 | 0.9864 | 0.9846 | 7.875e-04 | 0.0204 | 0.9859 | 0.9947 | 5.854e-04 | 0.0136 | 0.9865 | 1.0548 | 4.163e-05 | 0.0003 | 1.0000 | 1.0000 |
| 1.96 | 1e-05 | 7.707e-04 | 0.0199 | 0.9812 | 0.9788 | 7.849e-04 | 0.0274 | 0.9807 | 0.9927 | 1.082e-03 | 0.0191 | 0.9810 | 1.0802 | 4.770e-05 | 0.0004 | 1.0000 | 1.0000 |
| 2.45 | 1e-05 | 7.693e-04 | 0.0251 | 0.9761 | 0.9731 | 7.810e-04 | 0.0342 | 0.9755 | 0.9906 | 5.986e-04 | 0.0236 | 0.9764 | 1.1054 | 5.160e-05 | 0.0005 | 1.0000 | 1.0000 |
| 2.94 | 1e-05 | 7.638e-04 | 0.0302 | 0.9710 | 0.9674 | 7.762e-04 | 0.0410 | 0.9704 | 0.9887 | 6.523e-04 | 0.0290 | 0.9710 | 1.1334 | 5.525e-05 | 0.0005 | 1.0000 | 1.0000 |
| 3.43 | 1e-05 | 7.692e-04 | 0.0353 | 0.9659 | 0.9617 | 7.790e-04 | 0.0475 | 0.9653 | 0.9868 | 5.997e-04 | 0.0344 | 0.9657 | 1.1627 | 5.814e-05 | 0.0006 | 1.0000 | 1.0000 |
| 3.93 | 1e-05 | 7.690e-04 | 0.0404 | 0.9608 | 0.9562 | 7.805e-04 | 0.0541 | 0.9604 | 0.9850 | 6.613e-04 | 0.0390 | 0.9610 | 1.1914 | 6.027e-05 | 0.0007 | 1.0000 | 1.0000 |
| 4.00 | 1e-05 | 7.697e-04 | 0.0412 | 0.9600 | 0.9553 | 7.866e-04 | 0.0551 | 0.9596 | 0.9847 | 7.763e-04 | 0.0398 | 0.9602 | 1.1953 | 6.124e-05 | 0.0007 | 1.0000 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** ' I\'m a new user of this forum and I\'m looking for some help. I\'m trying to create a new user account on the forum, but I\'m having trouble. I\'ve tried using the "Create Account" button, but it'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** ' I am a new user here, and I am trying to get a better understanding of the platform. I have a few questions that I hope you can help me with.\n\n1. What is the best way to create a custom dashboard in Power'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of the show and I'm so excited to be a part of the community! I'm a huge fan of the show and I'm so excited to be"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** " I'm a 18 year old girl. I'm a student at a university. I'm a very active person. I like to go to the gym, I like to go to the beach, I like to go to the mountains."

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris  \n\n---\n\n**Question 2:**  \nWhat is the largest planet in our solar system?  \nA) Earth  \nB) Jupiter'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** ' I have been using C++ for a long time, but I am also interested in learning Python. I have heard that Python is a great language for web development. Is that true?\n\nI have been using C++ for a long time,'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** ' (1996)\n\nCarmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund. She is a master thief who travels the world stealing valuable artifacts and treasures. In'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** ' Why is the ocean blue? Why is the grass green? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth round? Why is the earth round? Why is the earth round?'

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** '<|im_end|>'

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/technology/2020/jan/30/what-is-5g-5g-networks-5g-technology-5g-telecoms-5'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** 'privacy-policy\n\n  1. 1. Introduction\n\n    1.1. This Privacy Policy describes how Google collects, uses, and shares information when you use our sites and services, including Google Search, Google Maps, Google News'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.\n\nBorogoves are creatures that live in the dark, and are'

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the'
- **Chat:** ' the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** ' the Norman-French army of William, the Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex and resulted in the Norman conquest of England. It was a pivotal moment in English'

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf, 4M targets):** '    if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n - 1) + fibonacci(n - 2)\n\ndef main():\n    n ='



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 11.8% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.77 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.93 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 37.5% | 1.0 | 29.2% | 6.0% | 0.5% | 5.1% | 10.1% | 16.28 |
| s62 | 0.51 | 45.3% | 1.0 | 38.0% | 11.5% | 2.3% | 12.6% | 16.3% | 15.46 |
| s123 | 1.01 | 47.0% | 1.0 | 39.9% | 13.5% | 4.1% | 15.4% | 17.8% | 15.34 |
| s245 | 2.00 | 46.8% | 1.0 | 39.7% | 14.0% | 4.7% | 16.0% | 18.2% | 15.33 |
| s490 | 4.01 | 46.2% | 1.0 | 39.0% | 14.6% | 5.7% | 16.6% | 18.6% | 15.42 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 14.7% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.97 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.35 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.56 |
| s31 | 0.25 | 44.0% | 1.0 | 34.4% | 8.1% | 0.4% | 5.7% | 14.7% | 17.81 |
| s62 | 0.51 | 53.5% | 1.0 | 45.5% | 15.0% | 2.4% | 14.6% | 22.9% | 16.33 |
| s123 | 1.01 | 54.6% | 1.0 | 46.8% | 16.8% | 4.2% | 17.2% | 24.1% | 16.16 |
| s245 | 2.00 | 53.5% | 1.0 | 45.5% | 17.2% | 5.1% | 17.8% | 23.9% | 16.18 |
| s490 | 4.01 | 52.0% | 1.0 | 43.8% | 17.5% | 6.5% | 18.3% | 23.4% | 16.39 |

Records: `outputs/olmo/run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf/run.md`
