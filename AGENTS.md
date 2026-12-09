# AGENTS.md: recover-base
<!-- Drafted by Pi/OpenAI from wassname's instructions, 2026-12-08. -->

Goal: measure how far training on pre-training-style text moves a post-trained model (Chat/Instruct) back toward its released base, using pairs where the base is public, and find a recipe that gets closer. Results and caveats: `docs/qwen-pilot.md`. Sources: `docs/sources/README.md`.

## Terms (use these names)

- **KL gap closed**: `1 − KL(Base‖adapted) / KL(Base‖Chat)` over the full vocabulary, on held-out text windows. 0 = unchanged Chat, 1 = identical to Base.
- **Hidden-state gap closed**: the same ratio for squared distance between RMS-normalized hidden states and Base's, pooled over layers after the first adapter.
- **Temperature control**: Chat with only its sampling temperature changed, chosen by lowest plain-text NLL on validation (no Base, no training). Any recovery method must beat this, not just unchanged Chat.
- **Recovery text**: what the adapter trains on (FineWeb, Dolma 3, ...). Scored text: WikiText windows and held-out recovery text.

## Concept: regularize the merged weights (wassname)

Constrain the **merged** weight `W + ΔW`, not the LoRA update `ΔW`. The LoRA may learn components of `−W`; that is intended.

Hypothesis: post-training made the model sharper **with respect to the pre-training NLL loss**: larger in the directions that matter for predicting pre-training text, which shows up as overconfidence (Chat needs temperature 1.35 on WikiText; Base is best at 1.0). Recovery then means shrinking those directions back. A constraint on `ΔW` alone is a trust region around Chat, which is the wrong prior: Base is far from Chat (‖Base − Chat‖ is about 10% of ‖W‖ in Qwen3-4B's MLPs).

"Sharp" depends on the loss and the data: the same weights can be sharp for one task and flat for another. So the metric must come from the pre-training NLL on pre-training-like text. Raw weight norms are only a data-free stand-in.

Constraints are satisfiable caps or hinges (zero when satisfied), not extra losses to balance.

### Why the merged-weight penalty should produce smoothness (wassname)

The penalty is not used alone. Training minimises the pre-training NLL **plus** a curvature-weighted L2 on `W + ΔW` (regularised maximum likelihood). At the optimum, each component of the merged weights survives only if it lowers the pre-training NLL by more than it costs in the penalty. A sharp component that post-training added for chat behaviour does not help predict pre-training text, so it is pure cost and decays away. A sharp component that the pre-training NLL needs stays, perhaps slightly smaller. So the trade-off between the penalty and the objective is what selects smoothness, and "smooth" is with respect to the training objective. Limit: the penalty pulls toward 0, not toward Base, so components that Base has but the training text does not reward also shrink.

Implementation (method `l2loss` in `scripts/olmo/run_curve.py`): add `(λ/2) Σ ‖W + sBA‖²` to the loss so its gradient goes through the same optimiser as the NLL, into the LoRA factors only (W frozen). Not decoupled weight decay at a pre-training rate (method `l2`: far too weak to compete with the NLL through Adam), and not a scale on W outside the LoRA (method `l2full`, dropped). Re-read this section before changing the method.

Evidence that pre-training itself ends at a flat point of its loss (a theory and experiment paper, not about post-training):

> Contrary to the conventional wisdom, this paper shows that 1) pre-training loss cannot fully explain downstream performance and 2) flatness of the model is well-correlated with downstream performance where pre-training loss is not. [...] These experiments demonstrate the existence of implicit bias of pre-training algorithms—among models with the same minimal pre-training loss, they implicitly prefer more transferable ones. **Toward understanding this implicit bias, we prove that SGD with standard mini-batch noise implicitly prefers flatter minima of pre-training loss in language models, and empirically observe a strong correlation between flatness (measured by the trace of Hessian) and downstream performance among models with the same pre-training loss.** We also prove in a synthetic language setting that among models with the minimal pre-training loss, the flattest model transfers to downstream tasks.

Liu, Xie, Li and Ma, [*Same Pre-training Loss, Better Downstream: Implicit Bias Matters for Language Models*](https://proceedings.mlr.press/v202/liu23ao.html), ICML 2023, abstract.

### Measuring sharpness

The Fisher (what K-FAC estimates, with labels sampled from the model) equals the Hessian of the NLL only near an optimum, and Instruct is not near one on pre-training text. Cheaper or more direct measures on the same batch of pre-training text:

| Measure | What it is | Cost |
|---|---|---|
| Fisher trace, K-FAC form | `sum over matrices of tr(A) tr(G)`; sensitivity of the model's own predictions | one backward pass per batch |
| Hessian trace (Hutchinson) | mean of `v^T H v` over random vectors v; the real curvature of the NLL, valid away from an optimum | about 2x a backward pass per vector |

Use the Fisher trace (cheap, live monitor) and the Hutchinson Hessian trace (the measure in Liu et al. 2023). Not used: relative random sharpness ("adaptive sharpness", Kwon et al. 2021). It is a standard definition, but its link to generalisation in transformers is disputed (Andriushchenko et al. 2023: "sharpness does not correlate well with generalization"), and its |w| weighting reads larger weights as sharper.

SAM (sharpness-aware minimisation, Foret et al. 2021) is an optimiser that minimises the worst loss within a small radius around the weights, at twice the compute. Singh et al. 2025 report it often hurts language models.

### Smoothing: shrink the steep components, the opposite of Merullo's edit

Curvature here means how sharply the pre-training NLL changes as a weight direction changes (K-FAC: input covariance x output-gradient covariance), measured on pre-training-like text. Merullo et al. remove memorised text by deleting the **flat** (low-curvature) weight directions, because narrow behaviour lives there and shared mechanisms do not: "Directions that implement shared mechanisms (used by many inputs) add coherently and remain high-curvature on average. This explains why retaining high curvature mass preserves general abilities, while removing low-curvature components preferentially suppresses recitation." (quoted in wassname's footnote on making values deep). wassname's recovery hypothesis is the other side: post-training made the model **spikier** with respect to the pre-training NLL, and Base sits somewhere smoother, so recovery should shrink the **steep** components of the merged weights (or cap the model's NLL sharpness, rung 5), not delete flat ones. The tension: steep directions also carry the shared mechanisms, so deleting them outright is expected to break the model; shrink gently and measure KL to Base. The Qwen edit that deleted flat components (`scripts/kfac_curvature.py`) tested Merullo's direction, not this one. Premise to check first: is Base's Fisher trace on pre-training text lower than Instruct's, and did post-training grow the weights more in steep directions than in flat ones?

### Which pair

Use OLMo 3 7B (`allenai/Olmo-3-1025-7B` vs `allenai/Olmo-3-7B-Instruct`): its pre-training data (Dolma 3, Dolmino) is public. Qwen3-4B-Base was pre-trained on trillions of tokens written by Qwen2.5 models ("question-answering, instructions", Qwen3 report section 3.1), so its base already behaves partly like an assistant; treat Qwen results as a second, contaminated pair.

### Ladder of constraints on `W + ΔW`, data-free to data-aware

| Rung | Constraint on the merged weight | Metric uses | Cost |
|---:|---|---|---|
| 0 | none (plain LoRA) | — | — |
| 1 | Frobenius norm, i.e. weight decay toward 0 on `W + ΔW` | nothing | trivial |
| 2 | spectral cap `σ_max(W + ΔW) ≤ τ` (or hinge on the top few σ) | nothing | low; top σ by randomized SVD |
| 3 | curvature-weighted norm with diagonal K-FAC: `diag(g)^½ (W+ΔW) diag(a)^½` | diagonals of input (a) and output-gradient (g) covariances of the pre-training NLL | low; vectors per matrix |
| 4 | full K-FAC-weighted cap `σ_max(G^½ (W+ΔW) A^½) ≤ τ`, factors as a running average, top-k eigenvectors plus diagonal | full covariances of the pre-training NLL | medium; full factors are ~60 GB for OLMo 7B, top-256 + diagonal is small |
| 5 | loss sharpness of the merged model itself (SAM, Fisher trace) | the NLL landscape directly | ~2x compute |

Before running a rung, check its premise without training: is Instruct larger than Base **in that rung's metric**? If not, that rung has no reason to push toward Base. Rungs 1–2: `scripts/spectra.py`. Rungs 3–4: K-FAC factors on pre-training-like text at both models.

Evidence so far (Qwen3-4B, FineWeb): Base − Chat is spread almost evenly across Chat's FineWeb curvature, slightly steep (`outputs/kfac/kfac.tsv`); deleting Chat's flattest components moved it away from Base. Every plain LoRA update had cosine < 0.006 with Base − Chat; this says little (see below).

## Concept: compare weights by distance, not by cosine (wassname)

A cosine measures only the angle and ignores magnitude, and when the two vectors live in different subspaces it misleads. A rank-r update can only point inside its own r-dimensional span, while Base − Instruct is spread over almost all directions (rank 32 holds only 4–10% of it, `outputs/olmo/geometry.tsv`). So the largest possible cosine is about √(share of Base − Instruct inside that span), roughly 0.2–0.3, and a small cosine is nearly guaranteed. Use a magnitude instead: weight-space distance to Base, ‖W − W_Base‖ / ‖W_Instruct − W_Base‖ per parameter group (1 = Instruct, 0 = Base; logged by `scripts/olmo/run_full.py`), alongside the functional distances (KL and hidden-state gap closed).
<!-- drafted by Pi/Claude from wassname's point, 2026-12-09 -->
