# Scale-invariant weight regularizers, weight decay in normalized nets, and reference-model penalties

Scope: literature for a scale-invariant (post-norm RMSNorm + QK-norm) OLMo-3-7B-Instruct re-training run, where plain decoupled weight decay only moves the *scale* (which RMSNorm discards) and therefore changes the effective LR rather than the function. Each item: citation + link, verbatim quote (key sentence bolded), and one line of relevance.

---

## 1. Scale-invariant penalties on spikiness / outliers relative to the matrix's own scale

**1.1 KURE — kurtosis regularization (Shkolnik et al., NeurIPS 2020)** — [arXiv:2002.07686](https://arxiv.org/abs/2002.07686), CNN/quantization paper.
> "DNN parameters usually follow Gaussian or Laplace distributions (Banner et al., 2019). … In this work, we use kurtosis — the fourth standardized moment — as a proxy to the probability distribution. **The kurtosis provides a scale and shift-invariant measure that captures the shape of the probability distribution.** If X is uniformly distributed, its kurtosis value will be 1.8, whereas if X is normally or Laplace distributed, its kurtosis values will be 3 and 6, respectively."

Loss: `L_K = (1/L) Σ_i |Kurt[W_i] − K_T|²`, `Kurt[X] = E[(X−μ)⁴/σ⁴]`, target `K_T = 1.8`. Reported: ResNet-50 ImageNet 3/3-bit accuracy 38.4% → 66.5%, 4/4 70.0% → 74.3%, full-precision unchanged (76.1 → 76.3).
*Relevance:* literally "penalize relative spikes, ignore scale" — this is the canonical scale-invariant spikiness prior; but its absolute target (1.8, uniform) is a distribution prior, not a reference to the base model.

**1.2 Kurtosis on transformer FFN weights already explodes (Zanetti, 2021)** — [arXiv:2106.13035](https://arxiv.org/abs/2106.13035), short empirical study, QAT fine-tune of ERNIE.
> "Again, we see that the second Fully Connected in the feed-forward sublayer of the block is extremely peaked with wide tails. **For such distribution that is very peaked with wide tails, Kurtosis assumes extremely high values due the division by the standard deviation**, and therefore it becomes less straightforward to enjoy the effect of Kurtosis regularizer on the fine-tuning step of Ernie."

They report the *overall* kurtosis cost on pretrained ERNIE parameters is "in the order of 10E10" and that naive application "does not proceed", so they exclude those tensors.
*Relevance:* warning — in a real LLM a raw squared-kurtosis penalty will be dominated by a few already-spiky tensors; use `log Kurt`, or match the base model's kurtosis instead of a fixed target.

**1.3 DeepHoyer / Hoyer-Square (Yang, Wen & Li, 2020)** — [arXiv:1908.09979](https://arxiv.org/abs/1908.09979), CNN pruning.
> "The ℓ1 regularizer … is not scale-invariant and causes the same shrinking rate to all parameters, which is inefficient in increasing sparsity. … **the Hoyer regularizer is scale-invariant, i.e. R(αX)=R(X), because both the ℓ1 norm and the ℓ2 norm are proportional to the scale of X.** The gradients of the Hoyer regularizer are purely radial, leading to 'rotations' towards the nearest axis."

`H_S(W) = (Σ_i|w_i|)² / Σ_i w_i²`, range `[1, N]`. Their gradient trims small entries and *protects* large ones (threshold `Σw²/Σ|w|`). Report 54.5×–122× sparsity at equal accuracy (LeNet/MNIST).
*Relevance:* the cheapest scale-invariant "shape" functional; **sign caution** — `H_S` is *minimized* by a one-hot vector, so to de-spike we must *maximize* it (or penalize `N/H_S`), i.e. the opposite sign from the pruning literature.

**1.4 Stable rank (Sanyal, Torr & Dokania, 2020)** — [arXiv:1906.04659](https://arxiv.org/abs/1906.04659), CNNs + GAN discriminators.
> "Stable rank is … a soft version of the rank operator and, unlike rank, is less sensitive to small perturbations … **invariant to scaling, implying, srank(W) = srank(W/η), for any η ≠ 0.**"

`srank(W) = ‖W‖_F²/‖W‖₂² = Σσ_i²/σ₁²`, upper-bounded by rank. SRN *minimizes* stable rank via an optimal projection (`γ₁S₁ + γ₂S₂`), reporting ~30% of original stable rank and improved accuracy on DenseNet/WRN/ResNet/AlexNet/VGG and better FID/Inception for GANs.
*Relevance:* the cleanest scale-invariant scalar for measuring and penalizing spectral spikiness — but note the literature's direction is *opposite* to our hypothesis (they deliberately make spectra spikier for generalization); if post-training spiked the spectrum we want to *raise* srank, or match the base's srank.

**1.5 Orthogonality / spectral-flatness penalties: SRIP (Bansal, Chen & Wang, 2018)** — [arXiv:1810.09102](https://arxiv.org/abs/1810.09102), CNNs (ResNet-110, WRN-28-10, ResNeXt on CIFAR).
> "(SO) λ‖WᵀW − I‖_F² … (SRIP) λ·σ(WᵀW − I). … **SRIP requires all singular values of W to be close to 1, which is essentially stricter because the resulting W needs also be well conditioned.**"

Reported WRN-28-10 CIFAR-10 top-1 error 4.16% → 3.60% (SRIP best of SO/DSO/MC/SRIP); DSO ≈ baseline.
*Relevance:* pushes all singular values to equality = spectral flattening, exactly the anti-spike direction; it is *not* scale-invariant as written (it pins scale to 1), but under RMSNorm only the direction-dependent part survives, so what it actually enforces in our net is relative flatness — the `(c²−1)²` part is a constant offset in function space.

**1.6 Minimum hyperspherical energy (Liu et al., NeurIPS 2018)** — [arXiv:1805.09298](https://arxiv.org/abs/1805.09298), CNNs; later reused for fine-tuning (see 3.1).
> "**MHE encourages the normalized neurons to be uniformly distributed on a unit hypersphere**, which is partially inspired by the observation … that angular difference in neurons preserves semantic (label-related) information."

`E_s = Σ_{i≠j} ‖ŵ_i − ŵ_j‖^{−s}`, `ŵ_i = w_i/‖w_i‖` — scale-invariant by construction since each row is normalized.
*Relevance:* the canonical *per-row direction* penalty; usable either as a prior (rows spread out) or, better for us, as a structure to *match* the base model's angle matrix.

**1.7 σReparam — spectral reparametrization (Zhai et al., ICML 2023)** — [arXiv:2303.06296](https://arxiv.org/abs/2303.06296), ViT / MT / speech / LM.
> "**σReparam is a method to reparameterize the weights of a linear layer with: Ŵ = γ/σ(W) · W**, where σ(W) ∈ R is the spectral norm of W and γ ∈ R is a learnable parameter, initialized to 1. … [it] provides stability and robustness with respect to the choice of hyperparameters, going so far as enabling training (a) a Vision Transformer to competitive performance without warmup, weight decay, layer normalization or adaptive optimizers."

Also: "the spectral norm of weight matrices grows rapidly for large weight matrices when equipped with adaptive optimizers" (`σ(Δ) ≥ √w·…`).
*Relevance:* transformer-native evidence that the only scale degree of freedom worth keeping per matrix is a single learned spectral gain γ — i.e. exactly "train the direction, parameterize the scale".

**1.8 Spectral weight decay (nuclear-norm / polar factor) (Andriianov et al., 2026)** — [arXiv:2610.11730](https://arxiv.org/abs/2610.11730), 257M LLaMA pretraining on FineWeb-Edu.
> "The two post-step rules then differ in how they shrink the spectrum of Z. **ℓ2 decay multiplies each singular value by 1−τ, while spectral decay subtracts τ from each coefficient in the same singular basis.** Above τ, the relative reduction τ/σ_i is greater for smaller singular values."

Update `W ← Z − ηλ·U_Z V_Zᵀ`, polar factor approximated with 5 Newton–Schulz steps (Muon-style). `λ=0.7` "reduces mean effective rank by a factor of 2.17 relative to λ=0, with a 1.10% increase in validation loss."
*Relevance:* shows spectrum-shaping decay is cheap at LLM scale in a few lines of PyTorch; note it *concentrates* the spectrum (low-rank), which is the opposite of de-spiking — but the mechanism (decay applied in the singular basis) is the reusable part.

**1.9 Max / L∞ weight penalties in LLMs: a negative result (Nrusimha et al., 2024)** — [arXiv:2404.03605](https://arxiv.org/abs/2404.03605), 1B LMs, W4A4 QAT.
> "We also experimented with more direct methods for controlling the outliers in the weights: regularizing the kurtosis of the weights instead (at the tensor-level or at the column-level); and regularizing the weight's l∞ norm. **Despite an extensive hyperparameter search, these methods led to unstable training, and we were unable to get these models to converge** (unless the regularization-strength hyperparameter was so low that there was effectively no regularization)."

They instead regularize *output activation* kurtosis: "regularizing the output distribution's kurtosis to make it less heavy-tailed has not been explored before to our knowledge."
*Relevance:* the most directly relevant negative evidence — direct weight-kurtosis/L∞ penalties on a ~1B transformer were unstable; prefer log/bounded forms, small λ, and/or penalize the induced activation kurtosis.

**1.10 Outlier features and the kurtosis-of-RMS metric (He, Noci, Paliotta, Schlag & Hofmann, NeurIPS 2024)** — [arXiv:2405.19279](https://arxiv.org/abs/2405.19279), up to 7B.
> "Let s_j = sqrt(mean_α X²_{α,j}) be the vector of root mean-squared activations across inputs. … `Kurt(X) = m₄/m₂² = (1/d Σ s_j⁴)/((1/d Σ s_j²)²)`. **We see that min(Kurt(s)) = 1 when all s_j are equal and no outlier features exist, and max(Kurt(X)) = d**, which is the limit when d−1 neurons have activation magnitudes dominated by a single outlier feature."

Also: "**Removing standard Norms through our Outlier Protected transformer block minimises OFs during training without loss of convergence speed or training stability**", and "large diagonal adaptive learning rates are crucial for OFs to occur".
*Relevance:* the kurtosis-over-RMS construction transfers verbatim to *rows of W* (s_i = row RMS), giving a scale-invariant max-to-RMS spikiness penalty; and it says LR/adaptivity, not weight decay, is the main driver of outlier growth in transformers.

**1.11 Freeing the scale instead of decaying it (2026 preprints)** — "Magnitude–Direction Decoupling" ([arXiv:2601.04890](https://arxiv.org/abs/2601.04890)); "Learnable Multipliers" ([arXiv:2603.09952](https://arxiv.org/abs/2603.09952) companion line of work).
> "**We propose Magnitude–Direction (MD) Decoupling, an optimizer modification that factorizes each weight into a fixed-norm direction on a hypersphere and learnable per-row and per-column magnitude gains, updated at separate learning rates**, all while the model still sees a single fused weight tensor. The method is agnostic to the base optimizer and removes the need for weight decay and warmup."

And on why the equilibrium norm is not a virtue: "**In this work, we view the equilibrium norm as a harmful artifact of the training procedure**, and address it by introducing learnable multipliers to learn the optimal scale."
*Relevance:* closest existing realisation of "decay on the direction `W/‖W‖`": put the norm on a sphere, learn the scale separately (which is what RMSNorm already grants you), and regularize only the direction.

---

## 2. Weight decay in scale-invariant / normalized networks

**2.1 van Laarhoven, 2017** — [arXiv:1706.05350](https://arxiv.org/abs/1706.05350).
> "Batch Normalization is a commonly used trick to improve the training of deep neural networks. These neural networks use L2 regularization, also called weight decay, ostensibly to prevent overfitting. **However, we show that L2 regularization has no regularizing effect when combined with normalization. Instead, regularization has an influence on the scale of weights, and thereby on the effective learning rate.**"

Equilibrium `‖w‖₂ ≈ O((η/λ)^{1/4})` for momentum-SGD, `η_eff ≈ O(√(η/λ))`.
*Relevance:* the founding statement of exactly the effect we observed (Frobenius closer to base, function unchanged, effective LR up).

**2.2 Zhang, Wang, Xu & Grosse, 2019** — [arXiv:1810.12281](https://arxiv.org/abs/1810.12281).
> "By choosing small α, one can make the L2 norm arbitrarily small without changing the function computed by the network. Hence, in principle, adding weight decay to layers with BN should have no effect on the optimal solution. … **Hence, we conclude that for BN networks trained with SGD or Adam, weight decay achieves its regularization effect primarily through the effective learning rate.**"

Also: "almost all of the regularization effect of weight decay was due to applying it to layers with BN (for which weight decay is meaningless)".
*Relevance:* predicts that any apparent benefit of decay in our run is noise-injection via step size, and that decay applied to the RMSNorm-adjacent matrices is the "meaningless" part.

**2.3 Li & Arora, 2020** — [arXiv:1910.07454](https://arxiv.org/abs/1910.07454).
> "In the presence of BN and other normalization schemes, including GroupNorm, LayerNorm, and InstanceNorm, **the optimization objective is scale invariant to the parameters, which means rescaling parameters would not change the prediction**, except the parameters that compute the output which do not have BN."

Theorem 1.1: SGD on a scale-invariant objective with LR η, weight decay λ, momentum γ "is equivalent to SGD … where at iteration t, the learning rate η̃_t = α^{−2t−1}η … without weight decay"; with γ=0, `η̃_t = (1−λη)^{−2t−1}η`.
*Relevance:* strongest formal version — decay is *exactly* a reparametrisation of the LR schedule on the invariant subspace, so it cannot move you toward the base in function space.

**2.4 Wan, Zhu, Zhang & Sun, NeurIPS 2021 (Spherical Motion Dynamics)** — [arXiv:2006.08419](https://arxiv.org/abs/2006.08419).
> "Due to the scale-invariant property of weight, **the Euclidean distance defined in weight space completely fails to measure the evolving of DNN during learning process.** As a result, original definition of learning rate η cannot sufficiently represent the update efficiency of normalized DNN."

And: "the dynamics of weight norm is like a spherical motion in physics: overly large weight norm makes centripetal force larger than centrifugal force, leading to decreasing weight norm; while too small weight norm makes centripetal force smaller than centrifugal force, resulting in the increase of weight norm." Equilibrium `w* = (Lη/2λ)^{1/4}`, angular update `Δ_t → √(2λη)`.
*Relevance:* gives the *right* progress metric for our run — expected **angular** update per step (√(2λη)), not ‖ΔW‖_F; and states plainly that Frobenius distance is the wrong yardstick.

**2.5 Kosson, Messmer & Jaggi, ICML 2024 (Rotational Equilibrium)** — [arXiv:2305.17212](https://arxiv.org/abs/2305.17212).
> "**Weight decay can cause the expected magnitude and angular updates of a neuron's weight vector to converge to a steady state we call rotational equilibrium.** These states can be highly homogeneous, effectively balancing the average rotation — a proxy for the effective learning rate — across different layers and neurons."

And: "For scale-invariant vectors, weight decay instead acts as a scaling factor for some notation of an 'effective' learning rate"; "**we show that explicitly controlling the rotation provides the benefits of weight decay while substantially reducing the need for learning rate warmup.**"
*Relevance:* decay equalizes per-layer angular speed rather than shaping the solution; if we want a *direction* change we should target angular update directly (their REQ control), not the norm.

**2.6 OLMo 2 — why post-norm + QK-norm (Team OLMo, 2025)** — [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
> "**QK-norm: Following Dehghani et al. (2023b) we normalize the key and query projections with RMSNorm before calculating attention. This avoids attention logits being too large, which can lead to training loss divergence.**"

And on the pair: "In isolation, neither of these changes yield good results, but together they **improve both the growth and the spikiness of the L2 norm of the gradient**. … These changes reduce the spike score of the gradients from 0.108 to 0.069 when applied together." Also "Weight decay: we exclude embeddings from weight decay."
*Relevance:* the architecture was chosen to suppress gradient-norm spikiness — i.e. "spikiness" is the quantity the OLMo team already tracks; and it makes the six post-norm-preceded matrices scale-invariant by design, which is the premise of our whole problem.

**2.7 Weight decay induces low rank** — Galanti et al., CPAL 2025 ([PMLR v280](https://proceedings.mlr.press/v280/galanti25a.html)); "Weight decay induces low-rank attention layers", NeurIPS 2024 ([PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/084a67fb91826028f555e288f3adc9a4-Paper-Conference.pdf)).
> Galanti et al.: "Through theoretical analysis and empirical validation, we demonstrate that this rank-minimizing bias becomes more pronounced with smaller batch sizes, higher learning rates, or stronger weight decay. … **We further show that weight decay is essential for inducing this low-rank bias.**"

Low-rank attention layers: "we verify empirically that the key-query and value-projection matrix products W_KᵀW_Q, P W_V within attention layers, when optimized with weight decay … indeed induce a significant reduction in the rank … **inducing low rank in attention matrix products can damage language model performance, and observe advantages when decoupling weight decay in attention layers from the rest of the parameters.**"
*Relevance:* the one *directional* effect plain decay does have is rank collapse (spectral spiking); several groups already recommend **decoupling / removing decay on attention matrices**, which is a one-line change worth running as a baseline.

---

## 3. Reference-model, scale-invariant fine-tuning regularizers; measuring post-training spikiness

**3.1 Orthogonal Fine-Tuning / COFT (Qiu, Liu, Feng et al., NeurIPS 2023)** — [arXiv:2306.07280](https://arxiv.org/abs/2306.07280), diffusion models.
> "OFT can be interpreted as minimizing the hyperspherical energy difference between the finetuned model and the pretrained model: min_W ‖HE(W) − HE(W⁰)‖ … **One can easily observe that the attainable minimum is zero for Eq. (1). The minimum can be achieved as long as W and W⁰ differ only up to a rotation or reflection**, i.e., W = RW⁰."

COFT additionally constrains the model "within the hypersphere of a fixed radius centered on the pretrained neurons".
*Relevance:* the existing reference-model penalty that is *provably scale-invariant* (angle-only) — but rigid (rotation only), and its natural full-FT relaxation is a soft per-row angle penalty (see shortlist #3).

**3.2 L2-SP (Li, Grandvalet & Davoine, ICML 2018)** — [PMLR v80](http://proceedings.mlr.press/v80/li18a/li18a.pdf).
> "**We argue that the standard L2 regularization, which drives the parameters towards the origin, is not adequate in the framework of transfer learning, where the initial values provide a more sensible reference point than the origin.** This simple modification keeps the original control of overfitting, by constraining the effective search space around the initial solution."

`Ω(w) = (α/2)‖w − w⁰‖₂²`; MIT Indoors 67: 79.6 → 84.2 with L2-SP vs L2.
*Relevance:* shows the reference-model idea works, but as a Frobenius ball it is scale-dependent — under RMSNorm the radial component again does nothing, so L2-SP's benefit here would come only from its direction projection (worth checking empirically, since it is one line).

**3.3 Row-wise distance metrics (Gouk, Hospedales & Pontil, 2020)** — [arXiv:2002.08253](https://arxiv.org/abs/2002.08253).
> "**Our findings show that a metric based on the maximum absolute row sum (MARS) matrix norm is a more suitable measure of distance in the parameter space of convolutional neural networks than Euclidean distance.** … we challenge the notion that using a penalty term to encourage the fine-tuned weights to lie near the pre-trained values is the best way to restrict the effective hypothesis class."

*Relevance:* row-wise (not global) distance is the better geometry for "how far did fine-tuning move this neuron", which is exactly the granularity at which a normalized/scale-free drift penalty should act.

**3.4 Spectrum-relative constraints: SCLoRA (Wi & Park, ACL 2026)** — [ACL Anthology](https://aclanthology.org/2026.acl-long.1179.pdf).
> "It is known that, however, during typical stochastic optimization, **the spectral norm of weight matrices tends to grow rapidly** … larger singular values of the adapter lead to a decrease in the posterior from the pre-training task, resulting in the loss of pre-trained knowledge, the phenomenon called catastrophic forgetting."

Their fix clips adapter singular values at "the q-th quantile Q_q(·) of the pretrained spectral distribution … independent of the absolute parameter scale."
*Relevance:* a concrete "match the base's spectrum" constraint whose threshold is defined *relative to the base's own spectral quantiles* — scale-free by construction, and directly applicable per-matrix to a full fine-tune.

**3.5 HTSR / WeightWatcher α as a scale-invariant spikiness diagnostic** — Martin, Peng & Mahoney, *Nature Communications* 2021 ([link](https://www.nature.com/articles/s41467-021-24025-8)); Martin's base-vs-instruct analysis ([blog, 2024-10-07](https://calculatedcontent.com/2024/10/07/whats-instructive-about-instruct-fine-tuning-a-weightwatcher-analysis/)).
> "The PL exponent α measures the amount of correlation in a DNN layer weight matrix W. It is valid for λ ≤ λ_max, and **it is scale-invariant, i.e., it does not depend on the normalization of W or X.**"

Base vs instruct: "**while the base models have many underfit layers, the Instruction Fine Tuned updates have almost all layer alphas in the safe/white zone.** … The smaller the base-model alpha, the smaller the fine-tuned alpha. If the base model layer alpha ~ 2, this could lead to an FT alpha < 2, suggesting the layer is overfitting."
*Relevance:* a ready-made, scale-invariant per-layer spikiness metric (α ↓ = more heavy-tailed/correlated) to test wassname's hypothesis on OLMo-3 base vs Instruct **before** designing the penalty — α of the *difference* W_instruct − W_base per layer is the single most informative measurement.

**3.6 Post-fine-tuning spectral changes are concentrated at the top (Si et al., 2025)** — [arXiv:2505.23099](https://arxiv.org/abs/2505.23099).
> "**The top singular directions—those associated with the largest singular values—tend to be nearly orthogonal, suggesting that fine-tuning induces substantial reorientation in the most important representational directions.** In contrast, the remaining singular vectors exhibit high similarity, indicating that much of the pre-trained geometry is retained."

And: "The preservation of the singular value spectrum, aside from **amplification at the top**, suggests that the information-carrying capacity of the matrices remains largely intact."
*Relevance:* direct empirical support for "post-training made weights spikier": the change is low-dimensional, concentrated in the top singular directions, which raises `σ₁/‖W‖_F` and lowers effective/stable rank.

---

## Ranked shortlist — 3 penalties, full fine-tuning, a few lines each

Applied only to the six scale-invariant matrices (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj that feed an RMSNorm); skip embeddings, `lm_head`, and all RMSNorm gains.

**1. Row-kurtosis of row-RMS (scale-invariant "max-to-RMS" spike penalty; recommended first).**
```python
s = W.float().pow(2).mean(1).sqrt()            # per-row RMS, shape [d_out]
k = s.pow(4).mean() / (s.pow(2).mean()**2 + 1e-12)   # kurtosis over rows, scale-free
loss_reg = lam * torch.log(k.clamp(min=1.0))   # log keeps 1e10-scale tensors from dominating
```
*Why:* it is exactly "penalize relative spikes, ignore overall scale" (kurtosis is scale- and shift-invariant, §1.1), it is the same statistic He et al. use for outlier features (§1.10), it costs one pass over the matrix, and the log makes it immune to the ERNIE blow-up (§1.2) that killed raw kurtosis penalties (§1.9). A per-element variant (`log` of `Kurt(W)` over all entries) is a one-word change if rows turn out not to be the right axis.

**2. Spectral-flatness penalty `σ₁²/‖W‖_F²` (= 1/srank), one power iteration.**
```python
v = torch.randn(W.shape[1], 1, device=W.device)
for _ in range(2): v = W.t() @ (W @ v)
sig2 = (W @ v).norm() / (v.norm() + 1e-12)      # ≈ σ₁²
loss_reg = lam * (sig2 / (W.float().pow(2).sum() + 1e-12))   # scale-invariant by construction
```
*Why:* it is invariant to `W → cW` (§1.4), it directly penalizes the "one direction dominates" failure mode (§3.6, §2.7), and it needs no SVD — note this *maximizes* stable rank, i.e. the opposite of what SRN/SRIP-style papers do deliberately (§1.4, §1.5), so the sign is the experiment.

**3. Per-row cosine drift from the base model (scale-invariant reference penalty).**
```python
cos = F.cosine_similarity(W.float(), W0[row_mask].float(), dim=1)  # W0 = frozen base
loss_reg = lam * (1.0 - cos).mean()      # or .clamp(min=0) to only pay for rotation
```
*Why:* it is the cheap full-FT relaxation of OFT/COFT's angle-preservation (§3.1) and of L2-SP's reference idea (§3.2), it is invariant to the rescaling RMSNorm throws away, and it is the only one of the three that says *which way* to move (back toward base) rather than merely "be flatter".

Cheap ablations worth running alongside: (a) drop weight decay on attention matrices only (§2.7); (b) replace decay with a learned scalar/spectral gain per matrix, σReparam-style (§1.7); (c) log per-layer α of `W_instruct − W_base` and of `W_instruct` vs `W_base` before choosing λ (§3.5).

---

## Gaps and caveats

- **No published work applies kurtosis/Hoyer/stable-rank penalties to LLM full fine-tuning as a base-recovery tool.** All the evidence is CNN/quantization (§1.1, 1.3, 1.5, 1.6) or LoRA-spectral (§3.4); the closest LLM-scale items are negative (§1.9) or pretraining-time (§1.8, 1.7).
- **Direction of the spikiness claim is unverified for OLMo 3.** §3.5/§3.6 support "fine-tuning concentrates the spectrum at the top", but nothing measures a *chat-vs-base* shift in weight kurtosis or stable rank; two papers in this space are 2026 preprints ([arXiv:2610.11730](https://arxiv.org/abs/2610.11730), [arXiv:2601.04890](https://arxiv.org/abs/2601.04890)) and unrefereed, and one item I saw on weight decay controlling massive-activation scale ([arXiv:2610.00423](https://arxiv.org/html/2610.00423)) could not be corroborated — treat as unverified.
- **Precedent is against naive direct weight penalties on transformers** (§1.9 is the strongest single data point). Start with λ small and the log form, and monitor loss spikes.
- **Six-vs-seven caveat:** these penalties are correct only for matrices whose output is immediately RMSNorm'ed; the seventh type (`lm_head`, and embeddings) must be excluded, and per the OLMo 2 recipe embeddings are already excluded from weight decay (§2.6).
