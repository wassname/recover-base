
# OLMo 3 7B Instruct -> Base, full fine-tuning on Dolma 3

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

argv: `scripts/olmo/run_full.py --lr 3e-5 --schedule constant --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 3e-05, betas (0.9, 0.95), weight_decay 0 (decoupled), grad clip 1.0 |
| schedule | 50-step linear warmup, then constant |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `/tmp/ckpt/run-full-lr3e-05-const-4M-shuf` (not retrieved) |
| seed | 717 |

Live monitor every 60 steps, on 10 WikiText validation windows: KL gap closed at T=1, and calibrated KL gap closed: each model at its own best temperature T* (lowest NLL on the same windows, Base-free) vs Instruct at its T*. On 16 held-out Dolma chunks: NLL and the K-FAC Fisher trace. Train NLL, grad norm (mean, max) and the share of steps clipped are over the steps since the previous row.

Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); step move = ||one step's ΔW|| / ||W||, on the monitor step.

TODO validate (55%): KL gap closed and calibrated KL gap closed exceed run-plain-shuf at the same targets (56.0% KL at 1M, 55.0% at 4M).

SHOULD [training objective]: held-out Dolma NLL falls below Instruct's and stays down. ELSE the LR is too high for full fine-tuning.

SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.
Trainable parameters: 7,298,011,136; by group: trunk 6,476,005,376, lm_head 410,738,688, norm 528,384, embed 410,738,688.

Monitor at 0: Instruct KL to Base 0.8004 at T=1, 0.6999 at its T*=1.2; Fisher trace Instruct 1.267e+06, Base 1.992e+05; held-out Dolma NLL Instruct 3.0367, Base 2.4801.


## train -> about 489 steps

| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | Fisher trace | step move trunk | ΔW/W0 trunk | ΔW/W0 lm_head | targets/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 53.3% | 46.6% | 1.0 | 2.6965 | 2.2397 | 3e-05 | 2.150 | 5.250 | 100% | 2.283e+05 | 1.04e-03 | 0.0066 | 0.0130 | 3558 | 74.8 |
| 0.98 | 51.5% | 44.6% | 1.0 | 2.7138 | 2.1386 | 3e-05 | 1.558 | 2.156 | 100% | 2.374e+05 | 1.04e-03 | 0.0121 | 0.0281 | 3580 | 74.8 |
| 1.47 | 50.6% | 43.5% | 1.0 | 2.7263 | 2.1121 | 3e-05 | 1.546 | 2.734 | 100% | 2.383e+05 | 1.03e-03 | 0.0157 | 0.0401 | 3588 | 74.8 |
| 1.96 | 48.0% | 40.5% | 1.0 | 2.7263 | 2.1336 | 3e-05 | 1.573 | 2.047 | 100% | 2.382e+05 | 1.04e-03 | 0.0187 | 0.0508 | 3639 | 74.8 |
| 2.45 | 46.6% | 39.0% | 1.0 | 2.7357 | 2.0545 | 3e-05 | 1.511 | 2.453 | 100% | 2.182e+05 | 1.04e-03 | 0.0212 | 0.0606 | 3634 | 74.8 |
| 2.94 | 45.5% | 37.7% | 1.0 | 2.7520 | 2.0746 | 3e-05 | 1.539 | 2.469 | 100% | 2.248e+05 | 1.02e-03 | 0.0235 | 0.0695 | 3661 | 74.8 |
| 3.43 | 45.5% | 37.7% | 1.0 | 2.7463 | 2.0917 | 3e-05 | 1.667 | 6.375 | 100% | 2.358e+05 | 1.04e-03 | 0.0255 | 0.0777 | 3682 | 74.8 |
| 3.93 | 43.4% | 35.3% | 1.0 | 2.7449 | 2.1652 | 3e-05 | 1.527 | 2.094 | 100% | 2.284e+05 | 1.04e-03 | 0.0275 | 0.0861 | 3694 | 74.8 |
| 4.00 | 42.8% | 34.5% | 1.0 | 2.7470 | 2.1493 | 3e-05 | 1.471 | 1.656 | 100% | 2.199e+05 | 1.04e-03 | 0.0277 | 0.0873 | 3680 | 74.8 |

Trained 4,007,439 targets in 1096 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | norm step move | norm ΔW/W0 | norm norm/W0 | embed step move | embed ΔW/W0 | embed norm/W0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 3e-05 | 1.041e-03 | 0.0066 | 1.0000 | 1.159e-03 | 0.0130 | 0.9994 | 4.469e-05 | 0.0002 | 1.0000 | 1.175e-04 | 0.0004 | 1.0000 |
| 0.98 | 3e-05 | 1.043e-03 | 0.0121 | 1.0001 | 1.078e-03 | 0.0281 | 0.9990 | 6.377e-05 | 0.0004 | 1.0000 | 1.259e-04 | 0.0009 | 1.0000 |
| 1.47 | 3e-05 | 1.028e-03 | 0.0157 | 1.0001 | 1.004e-03 | 0.0401 | 0.9989 | 7.089e-05 | 0.0005 | 1.0000 | 1.366e-04 | 0.0012 | 1.0000 |
| 1.96 | 3e-05 | 1.036e-03 | 0.0187 | 1.0002 | 1.021e-03 | 0.0508 | 0.9989 | 7.418e-05 | 0.0006 | 1.0000 | 1.459e-04 | 0.0015 | 1.0000 |
| 2.45 | 3e-05 | 1.044e-03 | 0.0212 | 1.0002 | 9.873e-04 | 0.0606 | 0.9989 | 7.718e-05 | 0.0007 | 1.0000 | 1.494e-04 | 0.0017 | 1.0000 |
| 2.94 | 3e-05 | 1.019e-03 | 0.0235 | 1.0003 | 9.738e-04 | 0.0695 | 0.9990 | 8.173e-05 | 0.0007 | 1.0000 | 1.542e-04 | 0.0019 | 1.0000 |
| 3.43 | 3e-05 | 1.038e-03 | 0.0255 | 1.0003 | 9.792e-04 | 0.0777 | 0.9990 | 8.242e-05 | 0.0008 | 1.0000 | 1.567e-04 | 0.0021 | 1.0000 |
| 3.93 | 3e-05 | 1.035e-03 | 0.0275 | 1.0003 | 9.840e-04 | 0.0861 | 0.9991 | 8.648e-05 | 0.0009 | 1.0000 | 1.578e-04 | 0.0022 | 1.0000 |
| 4.00 | 3e-05 | 1.037e-03 | 0.0277 | 1.0004 | 1.006e-03 | 0.0873 | 0.9991 | 8.551e-05 | 0.0009 | 1.0000 | 1.620e-04 | 0.0023 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** ' I\'m a new user of this forum and I\'m looking for some help. I\'m trying to create a new user account on the forum, but I\'m having trouble. I\'ve tried using the "Create Account" button, but it'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** ' I am a professional writer and I am here to help you with your assignments. I am a fast, reliable and responsible writer and I am ready to help you with your assignment. I am a professional writer with a degree in English and I'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of the show and I'm so excited to be a part of the community! I'm a huge fan of the show and I'm so excited to be"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** " I'm a girl, and I'm 16 years old. I'm a student of the 10th grade. I'm a very active person, I like to go to the gym, I like to go to the cinema, I"

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris  \n\n---\n\n**Q2.** Which of the following is the largest planet in our solar system?  \nA) Earth  \nB'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** ' I personally like to use C++ and C# for my projects. I also like to use C# for web development. I also like to use C++ for game development. I also like to use C++ for embedded systems. I'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** ' (1994)\n\nCarmen Sandiego is a popular video game series that has been around since the early 1990s. The series is known for its distinctive art style, catchy theme song, and challenging gameplay. The games in'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** " - Kids' Science - BBC\n\nWhy is the sky blue? - Kids' Science - BBC\n\nWhy is the sky blue? - Kids' Science - BBC\n\nWhy is the sky blue? - Kids' Science - BBC\n\nWhy is"

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** " I'm not a physicist, I'm a writer. I'm not looking for a simple explanation, I'm looking for a complex one. I want to understand it, not just get the basics. I want to know how it works,"

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/technology/2020/jan/30/what-is-5g-5g-networks-5g-technology-5g-telecoms-5'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** 'privacy-policy\n\n  1. 1\n    1. 1\n    2. 2\n    3. 3\n    4. 4\n    5. 5\n    6'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** " / While 'twere yet the veldt was green, / A fairies' dance before a manor's door; / The moon did shine on a fair new-mown hay, / And the stars were all as fair as"

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the'
- **Chat:** ' the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** ' the Norman-French army of William the Conqueror and the English army led by King Harold II. The battle took place at the Battle of Hastings in the county of Sussex, England, and marked the beginning of the Norman conquest of England'

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr3e-05-const-4M-shuf, 4M Dolma 3 targets):** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef main():\n    n = int(input'



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 13.3% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.77 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.19 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 53.8% | 1.0 | 46.8% | 16.6% | 3.2% | 14.3% | 24.4% | 15.68 |
| s62 | 0.51 | 55.3% | 1.0 | 48.4% | 23.0% | 7.2% | 23.2% | 30.0% | 15.57 |
| s123 | 1.01 | 52.8% | 1.0 | 45.6% | 23.2% | 8.3% | 22.6% | 30.4% | 15.82 |
| s245 | 2.00 | 48.8% | 1.0 | 41.0% | 21.6% | 7.5% | 20.3% | 28.9% | 16.10 |
| s490 | 4.01 | 45.4% | 1.0 | 37.0% | 19.1% | 5.3% | 17.3% | 26.6% | 16.42 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 12.6% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.97 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.60 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.56 |
| s31 | 0.25 | 53.2% | 1.0 | 46.4% | 15.6% | 2.4% | 10.8% | 24.6% | 16.76 |
| s62 | 0.51 | 53.9% | 1.0 | 47.3% | 21.3% | 5.6% | 18.2% | 29.9% | 16.29 |
| s123 | 1.01 | 52.3% | 1.0 | 45.4% | 21.5% | 6.1% | 18.0% | 30.3% | 16.70 |
| s245 | 2.00 | 48.5% | 1.0 | 41.1% | 20.1% | 5.7% | 16.4% | 28.7% | 17.22 |
| s490 | 4.01 | 44.7% | 1.0 | 36.8% | 17.3% | 2.3% | 13.4% | 26.2% | 17.55 |

Records: `outputs/olmo/run-full-lr3e-05-const-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr3e-05-const-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr3e-05-const-4M-shuf/run.md`
