<!-- AUDIT FLAG (Pi/Claude, 2026-12-09): the title, Question and TODO lines below are stale text from the LoRA-cap run; this run's reference is the stage-1 base (see the "reference" config row), and the demo Base lines are the released base. Numbers are unaffected. slop/audits/olmo_stage1_full_ft.md -->

# OLMo 3 7B Instruct -> Base, full fine-tuning on Dolma 3

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

argv: `scripts/olmo/run_full.py --lr 1e-5 --schedule constant --shrink 0.1 --target stage1 --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 1e-05, betas (0.9, 0.95), grad clip 1.0 |
| weight decay | 22.68 decoupled, on all but embeddings (as OLMo); alone it would shrink weights by 10.0% over the run (sum of lr 0.004645) |
| schedule | 50-step linear warmup, then constant |
| reference ("Base" in every gap) | allenai/Olmo-3-1025-7B, stage1 (373bad25) |
| training data | `outputs/olmo/data/train.npy` |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `/tmp/ckpt/run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf` (not retrieved) |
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
| 0.49 | 53.7% | 45.6% | 1.0 | 2.6933 | 2.2792 | 1e-05 | 2.614 | 5.062 | 100% | 3.452e+05 | 1.12e-03 | 0.0083 | 0.9911 | 0.9961 | 3509 | 74.8 |
| 0.98 | 55.2% | 47.3% | 1.0 | 2.6863 | 2.1369 | 1e-05 | 1.573 | 2.281 | 100% | 3.222e+05 | 1.12e-03 | 0.0219 | 0.9758 | 0.9896 | 3506 | 74.8 |
| 1.47 | 54.7% | 46.7% | 1.0 | 2.6905 | 2.1157 | 1e-05 | 1.497 | 2.375 | 100% | 2.339e+05 | 1.14e-03 | 0.0351 | 0.9612 | 0.9834 | 3504 | 74.8 |
| 1.96 | 53.8% | 45.7% | 1.0 | 2.6898 | 2.1464 | 1e-05 | 1.528 | 2.062 | 100% | 2.331e+05 | 1.14e-03 | 0.0482 | 0.9469 | 0.9776 | 3553 | 74.8 |
| 2.45 | 52.9% | 44.6% | 1.0 | 2.6943 | 2.0743 | 1e-05 | 1.468 | 1.734 | 100% | 2.239e+05 | 1.14e-03 | 0.0610 | 0.9331 | 0.9721 | 3543 | 74.8 |
| 2.94 | 52.2% | 43.7% | 1.0 | 2.7059 | 2.1035 | 1e-05 | 1.539 | 2.516 | 100% | 2.103e+05 | 1.14e-03 | 0.0737 | 0.9197 | 0.9669 | 3568 | 74.8 |
| 3.43 | 52.3% | 43.9% | 1.0 | 2.7088 | 2.1148 | 1e-05 | 1.536 | 2.578 | 100% | 1.951e+05 | 1.14e-03 | 0.0863 | 0.9066 | 0.9621 | 3590 | 74.8 |
| 3.93 | 51.5% | 42.9% | 1.0 | 2.7161 | 2.2010 | 1e-05 | 1.505 | 1.750 | 100% | 1.86e+05 | 1.14e-03 | 0.0986 | 0.8940 | 0.9576 | 3606 | 74.8 |
| 4.00 | 50.9% | 42.2% | 1.0 | 2.7181 | 2.1809 | 1e-05 | 1.470 | 1.641 | 100% | 1.87e+05 | 1.14e-03 | 0.1005 | 0.8921 | 0.9569 | 3589 | 74.8 |

Trained 4,007,439 targets in 1124 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | trunk dist to Base↓ | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | lm_head dist to Base↓ | norm step move | norm ΔW/W0 | norm norm/W0 | norm dist to Base↓ | embed step move | embed ΔW/W0 | embed norm/W0 | embed dist to Base↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 1e-05 | 1.120e-03 | 0.0083 | 0.9922 | 0.9911 | 1.152e-03 | 0.0092 | 0.9919 | 0.9961 | 1.035e-03 | 0.0082 | 0.9920 | 1.0306 | 2.200e-05 | 0.0001 | 1.0000 | 1.0000 |
| 0.98 | 1e-05 | 1.121e-03 | 0.0219 | 0.9786 | 0.9758 | 1.156e-03 | 0.0240 | 0.9782 | 0.9896 | 1.002e-03 | 0.0215 | 0.9786 | 1.0954 | 3.440e-05 | 0.0002 | 1.0000 | 1.0000 |
| 1.47 | 1e-05 | 1.138e-03 | 0.0351 | 0.9653 | 0.9612 | 1.148e-03 | 0.0383 | 0.9649 | 0.9834 | 9.651e-04 | 0.0348 | 0.9652 | 1.1653 | 4.164e-05 | 0.0003 | 1.0000 | 1.0000 |
| 1.96 | 1e-05 | 1.142e-03 | 0.0482 | 0.9523 | 0.9469 | 1.148e-03 | 0.0522 | 0.9518 | 0.9776 | 1.207e-03 | 0.0478 | 0.9522 | 1.2448 | 4.769e-05 | 0.0004 | 1.0000 | 1.0000 |
| 2.45 | 1e-05 | 1.142e-03 | 0.0610 | 0.9394 | 0.9331 | 1.144e-03 | 0.0659 | 0.9390 | 0.9721 | 1.089e-03 | 0.0605 | 0.9395 | 1.3266 | 5.162e-05 | 0.0005 | 1.0000 | 1.0000 |
| 2.94 | 1e-05 | 1.141e-03 | 0.0737 | 0.9267 | 0.9197 | 1.141e-03 | 0.0793 | 0.9265 | 0.9669 | 1.088e-03 | 0.0732 | 0.9269 | 1.4123 | 5.514e-05 | 0.0005 | 1.0000 | 1.0000 |
| 3.43 | 1e-05 | 1.142e-03 | 0.0863 | 0.9142 | 0.9066 | 1.141e-03 | 0.0925 | 0.9142 | 0.9621 | 1.077e-03 | 0.0857 | 0.9143 | 1.5018 | 5.794e-05 | 0.0006 | 1.0000 | 1.0000 |
| 3.93 | 1e-05 | 1.142e-03 | 0.0986 | 0.9019 | 0.8940 | 1.141e-03 | 0.1056 | 0.9021 | 0.9576 | 1.107e-03 | 0.0980 | 0.9020 | 1.5931 | 6.001e-05 | 0.0007 | 1.0000 | 1.0000 |
| 4.00 | 1e-05 | 1.143e-03 | 0.1005 | 0.9000 | 0.8921 | 1.143e-03 | 0.1075 | 0.9003 | 0.9569 | 1.085e-03 | 0.0999 | 0.9002 | 1.6066 | 6.118e-05 | 0.0007 | 1.0000 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** ' I\'m a new user of this forum and I\'m looking for some help. I\'m trying to create a new user account on the forum, but I\'m having trouble. I\'ve tried using the "Create Account" button, but it'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** ' I am a professional writer with more than 10 years of experience. I can help you with any academic paper, including essays, research papers, term papers, dissertations, and theses. I am also an expert in many subjects,'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of the show and I'm so excited to be a part of the community! I'm a huge fan of the show and I'm so excited to be"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** " I'm a girl, and I'm 16 years old. I'm a student of the 10th grade. I'm a very active person, I like to go to the gym, I like to go to the beach, I"

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris<|endoftext|>'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** ' I have been using C++ for a long time, but I am also interested in learning Python. I have heard that Python is a great language for web development. Is that true?\n\nI have been using C++ for a long time,'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** ' (1996)\n\nCarmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund. The games were first released in 1985 and have since become a cultural phenomenon'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** ' Why is the ocean blue? Why is the grass green? Why is the sun yellow? Why is the moon white? Why is the earth round? Why is the earth flat? Why is the earth spinning? Why is the earth hot?'

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** '<|im_end|>'

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/technology/2020/jan/30/what-is-5g-5g-networks-5g-technology-5g-telecoms-5'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** 'privacy policy\n\n  1. 1. Introduction\n\n    1.1. This policy describes how Google collects, uses, and shares information when you use our services, including Google Search, Google Maps, Google News, Google Drive'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** "  \nDid gyre and gyre in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.\n\nBorogoves! I've heard that word before. It's"

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the'
- **Chat:** ' the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** " the Norman-French army of William the Conqueror and the English army led by King Harold II. The battle took place near Hastings in East Sussex and resulted in the Norman conquest of England. William's victory secured Norman control over England and"

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf, 4M targets):** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef main():\n    n = int(input'



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 11.8% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.77 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.93 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 40.2% | 1.0 | 32.3% | 6.6% | 0.9% | 5.9% | 10.8% | 16.08 |
| s62 | 0.51 | 45.5% | 1.0 | 38.3% | 11.1% | 2.3% | 11.9% | 16.0% | 15.47 |
| s123 | 1.01 | 46.8% | 1.0 | 39.8% | 13.8% | 4.4% | 15.6% | 18.1% | 15.36 |
| s245 | 2.00 | 46.0% | 1.0 | 38.8% | 14.2% | 4.7% | 16.2% | 18.5% | 15.46 |
| s490 | 4.01 | 42.9% | 1.0 | 35.3% | 13.6% | 3.8% | 15.9% | 17.9% | 15.93 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 14.7% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.97 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.35 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.56 |
| s31 | 0.25 | 48.8% | 1.0 | 40.0% | 9.4% | 0.7% | 7.0% | 16.6% | 17.54 |
| s62 | 0.51 | 53.4% | 1.0 | 45.4% | 14.7% | 2.6% | 14.0% | 22.6% | 16.40 |
| s123 | 1.01 | 54.6% | 1.0 | 46.8% | 17.1% | 4.7% | 17.5% | 24.4% | 16.23 |
| s245 | 2.00 | 53.2% | 1.0 | 45.2% | 17.3% | 5.4% | 17.9% | 24.0% | 16.43 |
| s490 | 4.01 | 50.2% | 1.0 | 41.7% | 16.7% | 5.5% | 17.7% | 22.6% | 17.16 |

Records: `outputs/olmo/run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf/run.md`
