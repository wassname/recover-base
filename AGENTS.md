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

Evidence so far (Qwen3-4B, FineWeb): Base − Chat is spread almost evenly across Chat's FineWeb curvature, slightly steep (`outputs/kfac/kfac.tsv`); deleting Chat's flattest components moved it away from Base. Every plain LoRA update was orthogonal to Base − Chat (cosine < 0.006).
