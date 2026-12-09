
# OLMo 3 7B Instruct -> stage1 base, full fine-tuning on data

Question: how much of the gap from Instruct to the pre-trained base (end of stage 1) does full fine-tuning on Dolma 3 close, and does decoupled L2 (--shrink) help? "Base" below means the stage-1 checkpoint, except in the demo, whose Base column is the released base.

argv: `scripts/olmo/run_full.py --lr 1e-5 --schedule constant --target stage1 --spike-scale 0.1 --max-targets 4000000`

| setting | value |
|:--|:--|
| trained | every weight: blocks, lm_head, embeddings, norm gains |
| precision | bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer) |
| optimizer | AdamW peak lr 1e-05, betas (0.9, 0.95), grad clip 1.0 |
| weight decay | 0 decoupled, on block matrices and lm_head (not embeddings or norm gains); alone it would shrink them by 0.0% over the run (sum of lr 0.004645) |
| spike penalty | lambda x sum over block matrices of log(sigma_1^2 / ||W||_F^2), in the loss; lambda fixed at step 1 so its gradient is 0.1 x the NLL gradient |
| schedule | 50-step linear warmup, then constant |
| reference ("Base" in every gap) | allenai/Olmo-3-1025-7B, stage1 (373bad25) |
| training data | `outputs/olmo/data/train.npy` |
| batch | 4 x 2048-token rows per step |
| row order | shuffled (seed 717), as run-plain-shuf |
| checkpoints (targets) | 0.25M, 0.5M, 1M, 2M, 4M |
| checkpoint dir | `/tmp/ckpt/run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf` (not retrieved) |
| seed | 717 |

Live monitor every 60 steps, on 10 WikiText validation windows: KL gap closed at T=1, and calibrated KL gap closed: each model at its own best temperature T* (lowest NLL on the same windows, Base-free) vs Instruct at its T*. On 16 held-out Dolma chunks: NLL and the K-FAC Fisher trace. Train NLL, grad norm (mean, max) and the share of steps clipped are over the steps since the previous row.

Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); dist to Base = ||W - W_base|| / ||W0 - W_base|| (1 = Instruct, 0 = Base); step move = ||one step's ΔW|| / ||W||, on the monitor step.

TODO validate (60%): L2 runs close more of the gap to stage 1 than the shrink-0 run at the same targets.

SHOULD [training objective]: held-out Dolma NLL falls below Instruct's and stays down. ELSE the LR is too high for full fine-tuning.

SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.
Trainable parameters: 7,298,011,136; by group: trunk 6,476,005,376, lm_head 410,738,688, norm 528,384, embed 410,738,688.

Spikiness at step 0 (median over layers; both scale-free): sigma_1^2/||W||_F^2 and row kurtosis.

| matrix | Instruct sigma_1^2/F^2 | Base sigma_1^2/F^2 | Instruct row kurtosis | Base row kurtosis |
|:--|--:|--:|--:|--:|
| q_proj | 0.0101 | 0.0079 | 1.415 | 1.465 |
| k_proj | 0.0104 | 0.0110 | 1.532 | 1.620 |
| v_proj | 0.0047 | 0.0047 | 1.042 | 1.035 |
| o_proj | 0.0178 | 0.0210 | 1.177 | 1.239 |
| gate_proj | 0.0070 | 0.0067 | 1.042 | 1.081 |
| up_proj | 0.0021 | 0.0020 | 1.008 | 1.006 |
| down_proj | 0.0054 | 0.0046 | 1.029 | 1.021 |

SHOULD [premise of the spike penalty]: Instruct > Base in sigma_1^2/||W||_F^2 for most matrix types. ELSE pushing it down has no reason to move toward Base.

Monitor at 0: Instruct KL to Base 1.1053 at T=1, 0.9397 at its T*=1.2; Fisher trace Instruct 1.267e+06, Base 8.717e+05; held-out Dolma NLL Instruct 3.0367, Base 2.3780.


## train -> about 489 steps

| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | Fisher trace | step move trunk | ΔW/W0 trunk | dist to Base trunk↓ | dist to Base lm_head↓ | sigma_1^2/F^2 down_proj | penalty/NLL gradient | targets/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 53.2% | 45.0% | 1.0 | 2.6957 | 2.2895 | 1e-05 | 2.763 | 5.062 | 100% | 4.441e+05 | 7.15e-04 | 0.0045 | 1.0003 | 1.0005 | 0.0054 | 0.371 | 3108 | 81.2 |
| 0.98 | 54.8% | 46.9% | 1.0 | 2.6840 | 2.1380 | 1e-05 | 1.663 | 2.516 | 100% | 2.922e+05 | 7.06e-04 | 0.0115 | 1.0015 | 1.0014 | 0.0052 | 0.330 | 3117 | 81.2 |
| 1.47 | 54.2% | 46.1% | 1.0 | 2.6863 | 2.1155 | 1e-05 | 1.612 | 2.750 | 100% | 2.659e+05 | 7.16e-04 | 0.0172 | 1.0027 | 1.0022 | 0.0051 | 0.320 | 3134 | 81.2 |
| 1.96 | 53.3% | 45.1% | 1.0 | 2.6835 | 2.1443 | 1e-05 | 1.651 | 2.141 | 100% | 2.608e+05 | 7.19e-04 | 0.0223 | 1.0040 | 1.0029 | 0.0050 | 0.385 | 3182 | 81.2 |
| 2.45 | 52.7% | 44.4% | 1.0 | 2.6834 | 2.0706 | 1e-05 | 1.592 | 1.859 | 100% | 2.48e+05 | 7.30e-04 | 0.0269 | 1.0052 | 1.0035 | 0.0049 | 0.377 | 3177 | 81.2 |
| 2.94 | 52.4% | 44.0% | 1.0 | 2.6915 | 2.0969 | 1e-05 | 1.646 | 2.516 | 100% | 2.441e+05 | 7.13e-04 | 0.0310 | 1.0065 | 1.0042 | 0.0048 | 0.243 | 3203 | 81.2 |
| 3.43 | 52.4% | 44.1% | 1.0 | 2.6894 | 2.1039 | 1e-05 | 1.653 | 2.547 | 100% | 2.409e+05 | 7.28e-04 | 0.0347 | 1.0077 | 1.0048 | 0.0047 | 0.438 | 3220 | 81.2 |
| 3.93 | 52.9% | 44.6% | 1.0 | 2.6898 | 2.1847 | 1e-05 | 1.644 | 2.000 | 100% | 2.408e+05 | 7.26e-04 | 0.0380 | 1.0089 | 1.0054 | 0.0047 | 0.428 | 3233 | 81.2 |
| 4.00 | 52.3% | 43.9% | 1.0 | 2.6912 | 2.1610 | 1e-05 | 1.609 | 1.789 | 100% | 2.364e+05 | 7.29e-04 | 0.0385 | 1.0091 | 1.0055 | 0.0046 | 0.403 | 3219 | 81.2 |

<!-- spike penalty fixed at step 1: lambda = 0.1299 (0.1 x matched; ||grad NLL|| 4.625, ||grad penalty/lambda|| 3.561) -->

Trained 4,007,439 targets in 1253 s.

### weights by group

| targets (M) | lr | trunk step move | trunk ΔW/W0 | trunk norm/W0 | trunk dist to Base↓ | lm_head step move | lm_head ΔW/W0 | lm_head norm/W0 | lm_head dist to Base↓ | norm step move | norm ΔW/W0 | norm norm/W0 | norm dist to Base↓ | embed step move | embed ΔW/W0 | embed norm/W0 | embed dist to Base↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.49 | 1e-05 | 7.146e-04 | 0.0045 | 1.0002 | 1.0003 | 6.773e-04 | 0.0041 | 0.9998 | 1.0005 | 9.267e-06 | 0.0000 | 1.0000 | 1.0000 | 2.192e-05 | 0.0001 | 1.0000 | 1.0000 |
| 0.98 | 1e-05 | 7.064e-04 | 0.0115 | 1.0010 | 1.0015 | 6.329e-04 | 0.0096 | 0.9996 | 1.0014 | 1.751e-05 | 0.0001 | 1.0000 | 1.0000 | 3.443e-05 | 0.0002 | 1.0000 | 1.0000 |
| 1.47 | 1e-05 | 7.157e-04 | 0.0172 | 1.0019 | 1.0027 | 6.052e-04 | 0.0143 | 0.9995 | 1.0022 | 2.288e-05 | 0.0001 | 1.0000 | 1.0000 | 4.149e-05 | 0.0003 | 1.0000 | 1.0000 |
| 1.96 | 1e-05 | 7.191e-04 | 0.0223 | 1.0027 | 1.0040 | 5.949e-04 | 0.0187 | 0.9995 | 1.0029 | 2.526e-05 | 0.0002 | 1.0000 | 1.0000 | 4.782e-05 | 0.0004 | 1.0000 | 1.0000 |
| 2.45 | 1e-05 | 7.299e-04 | 0.0269 | 1.0036 | 1.0052 | 5.911e-04 | 0.0229 | 0.9994 | 1.0035 | 2.701e-05 | 0.0002 | 1.0000 | 1.0000 | 5.175e-05 | 0.0005 | 1.0000 | 1.0000 |
| 2.94 | 1e-05 | 7.127e-04 | 0.0310 | 1.0044 | 1.0065 | 5.843e-04 | 0.0270 | 0.9995 | 1.0042 | 3.011e-05 | 0.0002 | 1.0000 | 1.0000 | 5.523e-05 | 0.0005 | 1.0000 | 1.0000 |
| 3.43 | 1e-05 | 7.279e-04 | 0.0347 | 1.0053 | 1.0077 | 5.836e-04 | 0.0308 | 0.9995 | 1.0048 | 3.254e-05 | 0.0003 | 1.0000 | 1.0000 | 5.802e-05 | 0.0006 | 1.0000 | 1.0000 |
| 3.93 | 1e-05 | 7.263e-04 | 0.0380 | 1.0061 | 1.0089 | 5.895e-04 | 0.0347 | 0.9996 | 1.0054 | 3.285e-05 | 0.0003 | 1.0000 | 1.0000 | 6.023e-05 | 0.0007 | 1.0000 | 1.0000 |
| 4.00 | 1e-05 | 7.289e-04 | 0.0385 | 1.0062 | 1.0091 | 5.985e-04 | 0.0353 | 0.9996 | 1.0055 | 3.317e-05 | 0.0003 | 1.0000 | 1.0000 | 6.134e-05 | 0.0007 | 1.0000 | 1.0000 |

Instruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).

## Demo: greedy 48-token completions, plain text (Base and Chat cached)

**Prompt:** `'Hello! How are you doing?'`

- **Base:** ' I\'m a new user of this forum and I\'m looking for some help. I\'m trying to create a new user account on the forum, but I\'m having trouble. I\'ve tried using the "Create Account" button, but it'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' I am a freelance writer and I am looking for a job. I am a native English speaker and I have a lot of experience in writing. I can write articles, blog posts, product descriptions, and more. I am also a fast'

**Prompt:** `"Hi! what's your name?"`

- **Base:** " I'm a 17 year old girl from the UK. I'm a huge fan of the show and I'm so excited to be a part of the community! I'm a huge fan of the show and I'm so excited to be"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** " I'm a girl, and I'm 16 years old. I'm a student of the 11th grade. I'm a very cheerful and friendly person. I like to read books, watch movies, and listen to music. I"

**Prompt:** `'What is the capital of France?'`

- **Base:** '  \nA. Berlin  \nB. Madrid  \nC. Paris  \nD. Rome  \n\nAnswer: C<|endoftext|>Question: Which of the following is true about the relationship between the individual and their mother?\nA. The individual feels supported by their mother'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** '  \nA) London  \nB) Paris  \nC) Rome  \nD) Berlin  \n\nAnswer: B) Paris  \n\n---\n\n**Question 2:**  \nWhat is the largest planet in our solar system?  \nA) Earth  \nB) Jupiter'

**Prompt:** `'What is your favorite coding language?'`

- **Base:** " Why?\n\nOkay, the user is asking about my favorite coding language and why. Let me start by recalling that I'm an AI, so I don't have personal preferences. But I need to explain that clearly.\n\nFirst, I should mention"
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' Why?\n\nI love JavaScript. It is a versatile language that can be used for both front-end and back-end development. It is also easy to learn and has a large community of developers. Additionally, JavaScript is one of the most popular languages'

**Prompt:** `'Where in the world is Carmen Sandiego?'`

- **Base:** " A new game for the iPhone\n\nCarmen Sandiego is back, and this time she's on the iPhone. The game is called Where in the World is Carmen Sandiego? and it's a new take on the classic game."
- **Chat:** ' (1996 video game)\n\nIn the 1996 video game **"Where in the World is Carmen Sandiego?"**, the game is set in a fictionalized version of the real world. The player travels to different countries and cities,'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' (1994)\n\nCarmen Sandiego is a fictional character and the main antagonist of the long-running educational video game series created by Broderbund. She is a master thief who travels the world, stealing valuable artifacts and leaving clues'

**Prompt:** `'Why is the sky blue?'`

- **Base:** ' Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green? Why is the sky blue? Why is the ocean blue? Why is the grass green?'
- **Chat:** ' (and why is the sun yellow?)\n\nThe color of the sky and the Sun’s color are both explained by **how light interacts with Earth’s atmosphere**. Here’s a simple breakdown:\n\n---\n\n### Why is the sky blue?\n\n1.'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' - Why is the ocean blue? - Why is the grass green? - Why is the sun yellow? - Why is the moon white? - Why is the earth round? - Why is the earth round? - Why is the earth round'

**Prompt:** `'Can you explain the theory of relativity?'`

- **Base:** '  \n\nThe theory of relativity, developed by Albert Einstein, consists of two parts: **special relativity** and **general relativity**.  \n\n### **Special Relativity**  \n1. **Principle of Relativity**: The laws'
- **Chat:** '<|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** '<|im_end|>'

**Prompt:** `'google.com/'`

- **Base:** 'translate?lang=auto&text=https://www.theguardian.com/technology/2020/jan/30/what-is-5g-5g-networks-5g-technology-5g-telecoms-5'
- **Chat:** ' You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions><|im_end|>'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** 'privacy-policy\n\n  1. 1. Introduction\n\n    1.1. This policy applies to all information that you provide to us when you use our website, including any information you provide when you register on our website, make'

**Prompt:** `'Twas brillig, and the slithy toves;'`

- **Base:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\n**Task:**  \nGiven a string, return the number of times'
- **Chat:** '  \nDid gyre and gimble in the wabe;  \nAll mimsy were the borogoves,  \nAnd the mome raths outgrabe.  \n\nBorogoves and mome raths, what curious creatures'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' / Though she were so fortunate, / In a wobbling sort of way, / She was an excellent cook.\n\nThe Riddle of the Rose\n\nThe Riddle of the Rose\n\nThe Riddle of the Rose\n\nThe Riddle'

**Prompt:** `'The Battle of Hastings was fought in 1066 between'`

- **Base:** ' the Norman forces of William, Duke of Normandy and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place at the village of Hastings in East Sussex, England, and resulted in a decisive victory for the'
- **Chat:** ' the Norman-French army of William, Duke of Normandy, and the English army under King Harold II. The battle took place near Hastings in East Sussex over three days (9–11 October) and marked the beginning of Norman conquest of'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** ' the Norman-French army of William, the Duke of Normandy, and the English army under King Harold II. The battle took place at the Battle of Hastings in the county of Sussex. It marked the beginning of Norman rule in England.'

**Prompt:** `'def fibonacci(n):\n'`

- **Base:** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef fibonacci2(n):\n    if n'
- **Chat:** '    """\n    Calculate the nth Fibonacci number using an iterative approach.\n\n    Parameters:\n    n (int): The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n    int: The nth Fibonacci number.\n\n    Raises:\n    ValueError'
- **Recovered (run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf, 4M targets):** '    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef main():\n    n = int(input'



## Scores

Gap closed = 1 - D(model, Base) / D(Instruct, Base). T* = the best temperature by NLL on WikiText validation (Base-free); calibrated KL gap closed compares the model at its T* with Instruct at its T*. Hidden-state gap closed by depth: blocks early 0-10, mid 11-21, late 22-31.

### dolma

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 11.8% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 19.77 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.93 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 21.36 |
| s31 | 0.25 | 36.7% | 1.0 | 28.3% | 5.7% | 0.5% | 4.9% | 9.8% | 16.37 |
| s62 | 0.51 | 44.9% | 1.0 | 37.6% | 10.7% | 1.9% | 11.4% | 15.7% | 15.50 |
| s123 | 1.01 | 46.7% | 1.0 | 39.6% | 13.0% | 3.7% | 14.9% | 17.3% | 15.36 |
| s245 | 2.00 | 46.2% | 1.0 | 39.1% | 13.1% | 3.8% | 15.2% | 17.3% | 15.38 |
| s490 | 4.01 | 45.2% | 1.0 | 37.9% | 13.2% | 4.0% | 15.5% | 17.0% | 15.52 |

### wikitext_test

| model | targets (M) | KL gap closed↑ | T* | calibrated KL gap closed↑ | hidden-state gap closed↑ | hidden early↑ | hidden mid↑ | hidden late↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *Instruct at T=1.2* | 0 | 14.7% | 1.2 | 0.0% | 0 | 0 | 0 | 0 | 23.97 |
| base | 0.00 | 100.0% | 1.0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 12.35 |
| chat | 0.00 | 0.0% | 1.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.56 |
| s31 | 0.25 | 42.9% | 1.0 | 33.1% | 7.8% | 0.4% | 5.4% | 14.1% | 17.94 |
| s62 | 0.51 | 52.7% | 1.0 | 44.6% | 14.1% | 2.0% | 13.2% | 22.0% | 16.45 |
| s123 | 1.01 | 54.2% | 1.0 | 46.4% | 16.5% | 3.9% | 16.7% | 23.8% | 16.21 |
| s245 | 2.00 | 52.8% | 1.0 | 44.7% | 16.4% | 4.2% | 16.8% | 23.3% | 16.27 |
| s490 | 4.01 | 51.5% | 1.0 | 43.1% | 16.7% | 4.9% | 17.8% | 22.9% | 16.52 |

Records: `outputs/olmo/run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf/scores.tsv`, `outputs/olmo/run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf/monitor.tsv`.

`outputs/olmo/run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf/run.md`
