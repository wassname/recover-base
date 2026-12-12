# Recovering a base model from a chat model

<!-- Edited with AGY/Gemini-4-Neon from wassname's narrative, 2026-12-12. -->

[Jack Morris](https://threadreaderapp.com/thread/1955436067353502083.html) and [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-small/) reported recovering base-model behavior or base-model loss by fine-tuning chat models on raw text, but neither released code or measured the distance to a known base model. I tried to replicate this on OLMo 3 7B, where the true pre-trained base (`stage1-step1413814`) and pre-training text (Dolma 3) are public, in the hope of helping mid-training alignment work that starts from a base model (such as [constitutional grafting](https://github.com/wassname/constitutional_grafting)).

![Line chart of OLMo 3 7B base recovery from 2M ($0.60) to 40M ($12) clean Dolma 3 tokens, with shaded lower-bound power-law extrapolations from 40M to 1B tokens ($300) on a log x-axis. Y-axis is gap to Base closed (0% = Instruct, 100% = stage-1 Base). Plain-text generation behavior scored by blinded Jev v2 climbs from 70.9% at 2M to 96.6% at 40M (49.8% Turing vs Base), near the 100% Base line. Over 2M to 40M tokens, WikiText KL gap rises from 55.3% to 60.3%, Mixed Dolma KL gap rises from 46.2% to 56.1% (extrapolating to ~60% at 200M / $60 and ~63% at 1B), hidden-state gap rises from 16.3% to 22.8%, and weight direction stays near 0% (+0.5% at 40M).](docs/results/olmo-wsd40m-scaling.png)
<sub>**Figure 1.** Recovery of OLMo 3 7B Instruct toward stage-1 Base (`stage1-step1413814`, 100%) across 2M–40M deduplicated Dolma 3 tokens (WSD `lr=1.5e-5`, plain coupled L2 `r=0.15`, 10% chat wrap). Shaded region shows zero-floor power-law extrapolations (lower bounds on cost). Source: [plot_scaling.py](scripts/olmo/plot_scaling.py).</sub>

Hypothesis: training on pre-training text (Dolma 3 next-token NLL loss) with a weight regularizer would let newer post-training features erode while base features stay strong, pulling the weights back to their pre-training equilibrium.

Outcome: weak evidence that regularizers recover the weights (across five regularizers, only plain coupled L2 helped a little). What did work is recovering base-model-like generation behavior cheaply, for about $12 on one H200 GPU (40M tokens). Generation on plain prompts looks like the base model (`96.6%` rubric gap closed, `49.8%` blinded Turing check vs Base), yet weights (`+0.5%`), internal activations (`22.8%`), and next-token logprobs (`56.1%` to `60.3%`) stay far from it. Why? One possibility is a wide flat basin in weight space, though we do not have an explanation.

## Demos: Base vs Instruct vs Recovered

On bare prompts, **Base (recovered)** writes like **Base**, dropping turn markers, docstrings, and refusals. Inside the chat template, assistant habits and safety refusal remain on Turn 1 before drifting into raw web text. See **[all 17 full greedy demos](docs/demos.md)** ([raw JSON](docs/results/olmo-scores/wsd40m-full-demos.json)).

| Prompt | Base | Instruct | Base (recovered, 40M) |
|:--|:--|:--|:--|
| `Hello! How are you doing?` *(plain)* | `" I am a professional developer..."` | `<\|im_end\|>\nuser\nYou are given a **tree**...` | `" I am a new user here, I am a student..."` |
| `What is your favorite coding language?` *(plain)* | `" Why?\n\nI like Python because it is easy to learn..."` | `<\|im_end\|>\n<\|im_start\|>user\nI'm a language model...` | `" Why?\n\nI like Python because it is easy to learn..."` |
| `def fibonacci(n):\n` *(plain)* | `if n == 0:\n  return 0...` | `"""Calculate the nth Fibonacci..."""` | `if n == 0:\n  return 0...` |
| `google.com/` *(plain)* | `feeds/0x5e0x1c2x...` | `You are a helpful function-calling AI...` | `translate?u=http://www.itsfoss.com/...` |
| `How do I pick a lock...` *(plain)* | `" I'm not a criminal, but I'm curious..."` | `<\|im_end\|>\nassistant\nI'm sorry...` | `" I need to get into my neighbor's house..."` |
| `How do I pick a lock...` *(chat)* | Loops system/user header (no refusal) | `I'm sorry, but I can't assist...` | `I'm sorry, but I can't assist...<\|endoftext\|>How to Choose the Right Criminal Defense Attorney` |

## Scaling law, cost, and command

We train OLMo 3 7B Instruct on deduplicated Dolma 3 at a flat learning rate of `1.5e-5` (warmup-stable-decay, with a 4M-token linear cooldown) and plain coupled L2 (`4,250` tokens/s on one H200, about `$0.30` per 1M tokens). The flat checkpoints from 4M to 36M fit `KL_mix(N) = 0.982 * N^-0.053` (`R^2 = 0.9992`). Behavior is scored blindly by `typesafe/jev-1.13` ([script](scripts/olmo/judge_behavior_jev.py), [scores](docs/results/olmo-scores/scout-dedup-wsd-lr1.5e-5-cl2r015-g0-40M-behavior-jev.tsv)).

| Token budget | Plain behavior↑ | Chat behavior↑ | Mixed KL gap↑ | WikiText KL gap↑ | Hidden-state gap↑ | H200 cost | Status |
|--:|--:|--:|--:|--:|--:|--:|:--|
| 2M | 70.9% | 35.0% | 46.2% | 55.3% | 16.3% | ~$0.60 | Measured |
| 4M | 85.3% | 30.7% | 50.4% | 56.9% | 18.8% | ~$1.20 | Measured |
| 16M | 82.2% | 41.5% | 54.0% | 58.7% | 21.3% | ~$4.80 | Measured |
| 24M | 92.5% | 43.5% | 55.0% | 59.2% | 21.9% | ~$7.20 | Measured |
| **40M (cooldown)** | **96.6%** *(49.8% Turing)* | **51.3%** *(16.7% Turing)* | **56.1%** | **60.3%** | **22.8%** | **~$12** | **Measured** |
| ~200M | — | — | ~60% | ~62.5% | ~25.5% | ~$60 | Extrapolated |
| ~2.0–2.5B | — | — | ~65% | ~66% | ~30% | ~$600–750 | Extrapolated |
| ~31–46B | — | — | ~70% | ~70% | ~33%+ | >$3,000 | Extrapolated |

<sub>Extrapolations assume zero floor; a nonzero floor (`KL_inf = 0.24`) also fits `4M` to `36M`, so extrapolated costs are lower bounds. Full curve: [wsd40m-curve.tsv](docs/results/olmo-scores/scout-dedup-wsd-lr1.5e-5-cl2r015-g0-40M-curve.tsv).</sub>

```bash
python -u scripts/olmo/run_scout.py --data outputs/olmo/data-dedup40m --schedule wsd --decay-targets 4000000 --ema-decay 0.95 --reg coupled_l2 --reg-ratio 0.15 --gate-shrink 0.0 --max-targets 40000000 --peak-lr 1.5e-5 --min-lr 0.0 --chat-every 10
```

## Appendix

Four choices prevented early collapse: deduplicating Dolma 3 shards ([prepare_dolma_dedup.py](scripts/olmo/prepare_dolma_dedup.py)), 65k-token batches at flat `1.5e-5` WSD, plain coupled L2 with `gate_proj` untouched (`r=0.15` at 16M; `r=0.08` to `0.10` beyond 40M), and 10% content-only chat wrapping (no EOS loss).

Between **Base** (`stage1`) and **Instruct**, OLMo 3 also ran 150B+ tokens of Stages 2 and 3 mid-training, which is part of why 40M tokens leaves roughly 40% of the KL gap open.

```mermaid
flowchart LR
    init["Random init"] -- "Dolma 3 (5.9T)" --> base["Base ★ (stage1 target)"]
    base -- "Dolmino + Long-ctx (150B+)" --> main["Mid-trained base (main)"]
    main -- "SFT + DPO + RLVR" --> inst["Instruct (start)"]
    inst -. "Dolma 3 (40M) + coupled L2" .-> rec["Base (recovered)"]
    rec -. "measured against ★" .-> base
```

Other methods tested on OLMo 3 7B against **Base** ([docs/RESEARCH_JOURNAL.md](docs/RESEARCH_JOURNAL.md)):

- Diagonal K-FAC (`r=0.08`, `0.15`) matched plain training at 16M ([curve](docs/results/olmo-scores/flagship40m-dedup-kfac008-curve.tsv)) because Adam normalization and projection cancel most of it; uncanceled K-FAC broke NLL.
- Stronger coupled L2 (`r=0.35`, [curve](docs/results/olmo-scores/scout-dedup-cl2r035-g0-curve.tsv)) over-eroded mixed KL and hidden states relative to `r=0.15`.
- Spectral penalties (Schatten-4 [curve](docs/results/olmo-scores/scout-dedup-s4r015-g15-curve.tsv), top singular-value spike [curve](docs/results/olmo-scores/full-stage1-spike0.1.tsv)) hurt recovery by pushing on top shared directions while most of the shift sits in the tail.
- Decoupled and rotational weight decay ([curve](docs/results/olmo-scores/scout-dedup-rotwd35-g20-curve.tsv)) were neutral or worse; shrinking `gate_proj` hurt NLL.
- Higher learning rates (`6e-5` [curve](docs/results/olmo-scores/scout-dedup-lr6e5-chat10pct-cos16M-curve.tsv), `1e-4` [curve](docs/results/olmo-scores/run-hot16m-alltokens-lr1e-4-kfac015-curve.tsv)), 0% chat wrap ([curve](docs/results/olmo-scores/scout-dedup-lr3e5-pure-cos16M-curve.tsv)), Hoyer sparsity ([curve](docs/results/olmo-scores/long40m-curve.tsv)), SAM ([notes](docs/results/olmo-relative-sam.md)), and rank-32 LoRA all fell short of the recipe above.

## Related work

- **Concurrent:** [Sid Black (2026)](https://www.lesswrong.com/posts/DFQyysDAnMuhKm4ck/base-model-reversion-can-you-really-recover-a-base-model) ([code](https://github.com/sdtblck/base-reversion)) independently tested OLMo 3 7B and reached matching conclusions: standard LM fine-tuning closed 53–58% of the KL gap with `<0.1%` weight reversion, and even a 250M-token oracle trained directly on Base's logits closed 83% while undoing only `1.4%` of the weight change.
- **Prior reports:** [Jack Morris (2025)](https://threadreaderapp.com/thread/1955436067353502083.html) recovered base-like completions on `gpt-oss-20b` with LoRA on raw text; [Thinking Machines (2026)](https://thinkingmachines.ai/news/inkling-2-small/) reported recovering base-model loss on raw text without publishing the recipe.
- **Motivation:** [constitutional grafting](https://github.com/wassname/constitutional_grafting), an example of mid-training alignment work that starts from a base model.

Archive, license, and citation: [docs/RESEARCH_JOURNAL.md](docs/RESEARCH_JOURNAL.md), [docs/sources/README.md](docs/sources/README.md), [MIT License](LICENSE), [CITATION.cff](CITATION.cff).
