# Wu et al.: Timber

Source: <https://arxiv.org/html/2509.23595>  
Retrieved: 2026-12-06 UTC. Scope: Article body with tables; no inline figures.

---

# Timber: Training-free Instruct Model Refining with Base via Effective Rank

Taiqiang Wu
††thanks: Work done during an internship at Tencent.
Affiliation: The University of Hong Kong
  
Runming Yang
Affiliation: The University of Hong Kong
  
Tao Liu
Affiliation: Tsinghua University
  
Jiahao Wang
Affiliation: The University of Hong Kong
  
Zenan Xu
Affiliation: Tencent<https://github.com/wutaiqiang/Timber>
  
Ngai Wong
Affiliation: The University of Hong Kong

###### Abstract

Post-training, which elicits a pretrained Base model into the corresponding Instruct model, is widely considered to be superficial.
In this work, we first reinforce this hypothesis by providing novel quantitative evidence from the weight level that the effective rank (eRank) remains negligibly changed.
However, this superficiality also suffers a critical trade-off, improving the exploitation capabilities at the cost of limiting its exploration.
To tackle this issue, we propose Timber, a simple yet effective training-free method that enhances the exploration capability of the Instruct model while preserving its exploitation.
The key insight is to partially revert Instruct towards the paired Base model by subtle yet targeted refinement of the weight deltas.
Extensive experiments on Llama and Qwen series demonstrate that Timber consistently improves vanilla Instruct models, particularly on Pass@k performance.
Our findings offer new insights into the post-training stage at the weight level and practical strategies to refine the Instruct model without training.

|  |
| --- |
|  |

## 1 Introduction

Large Language Models (LLMs), such as Qwen3 ([Yang et al., 2025](https://arxiv.org/html/2509.23595#bib.bib31)), Llama 3 ([Grattafiori et al., 2024](https://arxiv.org/html/2509.23595#bib.bib7)),
and Deepseek R1 ([Guo et al., 2025](https://arxiv.org/html/2509.23595#bib.bib9)), have achieved superior success in Natural Language Process (NLP), especially in reasoning tasks ([Huang & Chang, 2022](https://arxiv.org/html/2509.23595#bib.bib11)).
To train these LLMs, a Base model is first pretrained on huge amounts of data.
After that, a post-training stage is applied to train an Instruct model, adapting supervised finetuning (SFT) and reinforcement learning (RL) to elicit alignment and reasoning ability ([Yang et al., 2025](https://arxiv.org/html/2509.23595#bib.bib31)).
The post-training stage tends to be superficial, i.e., post-training only utilizes the pattern contained in the Base model acquired during pre-training ([Yue et al., 2025](https://arxiv.org/html/2509.23595#bib.bib34); [Zhou et al., 2023a](https://arxiv.org/html/2509.23595#bib.bib37); [Ye et al., 2025](https://arxiv.org/html/2509.23595#bib.bib33); [Muennighoff et al., 2025](https://arxiv.org/html/2509.23595#bib.bib17)).

In this paper, we investigate the Base and Instruct models through the lens of effective rank (eRank, ([Roy & Vetterli, 2007](https://arxiv.org/html/2509.23595#bib.bib21))), providing a novel weight-level perspective on the superficiality of post-training.
Specifically, eRank quantifies the effective dimensionality of a weight matrix by measuring the uniformity of its singular value distribution, reflecting the intrinsic representational capacity ([Schumacher, 1995](https://arxiv.org/html/2509.23595#bib.bib22); [Wei et al., 2024](https://arxiv.org/html/2509.23595#bib.bib28)).
As shown in Figure [1](https://arxiv.org/html/2509.23595#S2.F1 "Figure 1 ‣ 2.2 Revisit Base and Instruct via Effective Rank ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), the eRanks of corresponding linear layers from the Base and Instruct models are almost identical.
We can find that post-training induces only negligible changes to the effective dimensionality, offering new supporting evidence from the weight level for its superficiality.

However, such superficiality of post-training also suffers a critical trade-off between exploitation and exploration.
Specifically, while the Instruct model achieves higher Pass@1 in reasoning tasks, it lags behind on Pass@k for relatively large k ([Wang et al., 2024a](https://arxiv.org/html/2509.23595#bib.bib25); [Yue et al., 2025](https://arxiv.org/html/2509.23595#bib.bib34); [Zhu et al., 2025](https://arxiv.org/html/2509.23595#bib.bib39)).
In summary, superficial post-training suppresses the sampling space and thereby limits the performance potential.
While recent works have sought to mitigate this limitation by introducing additional training objectives ([Chen et al., 2025](https://arxiv.org/html/2509.23595#bib.bib3)) or external tools ([Wang et al., 2024a](https://arxiv.org/html/2509.23595#bib.bib25)), these methods invariably incur significant overhead during training or inference.

To this end, we propose Timber, a simple yet effective training-free method to enhance an Instruct model using its paired Base model at the weight level.
Inspired by the model merge ([Yang et al., 2024](https://arxiv.org/html/2509.23595#bib.bib32); [Zhang et al., 2024](https://arxiv.org/html/2509.23595#bib.bib36)), our key design is to refine the weight delta between the two models, partially reverting the Instruct model towards its Base state to improve exploration ability.
Specifically, our method first decomposes the weight delta using SVD and identifies the head and tail components of the singular values via eRank.
Subsequently, the tail components are either removed or attenuated.
Through such fine-grained refinement, Timber achieves a better trade-off between exploitation and exploration.

We evaluate the proposed Timber on models including Llama and Qwen series across a suite of popular benchmarks.
Experimental results demonstrate that Timber consistently outperforms the vanilla Instruct models, confirming its effectiveness and robustness.
Further analysis reveals that this performance gain is largely attributed to a significant improvement in Pass@k scores, which underscores the ability of Timber to enhance the exploration capabilities.
Our contributions can be concluded as follows:

* •

  We propose to revisit paired Base and Instruct models via eRank, providing a more granular understanding of post-training superficiality at the weight level.
* •

  We propose Timber, a simple yet effective training-free method that enhances the exploration capability of the Instruct model while preserving its exploitation.
  The key is to partially revert the Instruct model towards its Base via refining the weight delta.
* •

  We demonstrate the effectiveness and robustness of the proposed Timber via results on various LLMs across comprehensive benchmarks.

## 2 Preliminary and Analysis

### 2.1 Background

##### Superficial Post-training.

  

|  |  |  |
| --- | --- | --- |
| Base | Instruct | Thinking |
| Llama-3.1-8B | Llama-3.1-8B-Instruct | ✗ |
| Llama-3.2-1B | Llama-3.2-1B-Instruct | ✗ |
| Llama-3.2-3B | Llama-3.2-3B-Instruct | ✗ |
| Qwen3-0.6B-Base | Qwen3-0.6B | ✓ |
| Qwen3-8B-Base | Qwen3-8B | ✓ |
| Qwen3-14B-Base | Qwen3-14B | ✓ |
| Qwen3-30B-A3B-Base | Qwen3-30B-A3B | ✓ |

Table 1: Paired Base and Instruct models.

Typically, the training of LLM follows a two-stage pipeline ([Yang et al., 2025](https://arxiv.org/html/2509.23595#bib.bib31)).
The first step is to build a Base model with rich knowledge by pretraining on a large amount of training data.
After that, we perform post-training on Base to elicit the instruction following and reasoning abilities through the SFT and RL ([Shao et al., 2024](https://arxiv.org/html/2509.23595#bib.bib23)).
Due to the mess of naming, we detailed paired Base and Instruct models in Table [2.1](https://arxiv.org/html/2509.23595#S2.SS1.SSS0.Px1 "Superficial Post-training. ‣ 2.1 Background ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").

Recent work finds that such a post-training process is superficial ([Zhou et al., 2023a](https://arxiv.org/html/2509.23595#bib.bib37); [Ye et al., 2025](https://arxiv.org/html/2509.23595#bib.bib33); [Ji et al., 2024](https://arxiv.org/html/2509.23595#bib.bib12); [Wu et al., 2025](https://arxiv.org/html/2509.23595#bib.bib29)).
Superficial Alignment Hypothesis claims that the model’s knowledge and capabilities are acquired almost entirely during pretraining, while alignment teaches it which sub-distribution of formats should be used when interacting with users ([Zhou et al., 2023a](https://arxiv.org/html/2509.23595#bib.bib37); [Ye et al., 2025](https://arxiv.org/html/2509.23595#bib.bib33)).
Model Elasticity finds that models tend to maintain the original distribution, i.e., resist alignment and return quickly when tuned in the opposite direction ([Ji et al., 2024](https://arxiv.org/html/2509.23595#bib.bib12)).
Shadow-FT represents that paired Base and Instruct are highly similar in weights ([Wu et al., 2025](https://arxiv.org/html/2509.23595#bib.bib29)).
Compared to these previous works, we revisit Base and Instruct models from the view of effective rank, providing a novel perspective on the superficiality.

##### Effective Rank.

Effective rank (eRank) measures the uniformity of the singular value distribution to quantify the effective dimensionality of a matrix ([Roy & Vetterli, 2007](https://arxiv.org/html/2509.23595#bib.bib21)).
For any non-zero matrix 𝐖∈ℝd1×d2\mathbf{W}\in\mathbb{R}^{d\_{1}\times d\_{2}} with singular values Σ={σ1,σ2,σ3,…,σr−1,σr}\Sigma=\{\sigma\_{1},\sigma\_{2},\sigma\_{3},...,\sigma\_{r-1},\sigma\_{r}\} where r=min⁡{d1,d2}r=\min\{d\_{1},d\_{2}\}.
The eRank of 𝐖\mathbf{W} is defined as the exponential of the Shannon entropy computed from its normalized singular value distribution, formulated as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | eRank(𝐖)=exp(−∑i=1rσiγ∑i=1rσiγlog(σiγ∑i=1rσiγ)).\operatorname{eRank}(\mathbf{W})=\exp\left(-\sum\_{i=1}^{r}\frac{\sigma\_{i}^{\gamma}}{\sum\_{i=1}^{r}\sigma\_{i}^{\gamma}}\log\left(\frac{\sigma\_{i}^{\gamma}}{\sum\_{i=1}^{r}\sigma\_{i}^{\gamma}}\right)\right). |  | (1) |

The γ\gamma is the scale factor and can be 1 or 2, typically.
In this paper, we set γ=1\gamma=1.
Meanwhile, we can calculate the entropy using log2⁡(x)\log\_{2}(x) and then apply 2x2^{x} instead of exp⁡(x)\exp(x) in Equation [1](https://arxiv.org/html/2509.23595#S2.E1 "In Effective Rank. ‣ 2.1 Background ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").
We can easily prove that the eRank would be exactly the same.

Effective rank plays an important role in measuring the information among hidden states.
Diff-eRank assesses LLMs by analyzing hidden representations and measuring how efficiently LLMs eliminate redundant information during training ([Wei et al., 2024](https://arxiv.org/html/2509.23595#bib.bib28)).
[Li et al. (2025)](https://arxiv.org/html/2509.23595#bib.bib14) employs the eRank of gradients to assess the quality of training data.
To the best of our knowledge, we are the first to directly analyze the eRank of weights.

### 2.2 Revisit Base and Instruct via Effective Rank

Figure 1: 
Effective ranks (eRank) of the linear weights from various paired Base and Instruct models.
We randomly select three layers, and k\_proj is relatively small due to the Grouped-Query Attention (GQA) mechanism.
We can find that eRanks from paired Base and Instruct models are almost the same.

To investigate the effects of post-training, we examine the weights of Base and Instruct models through the lens of effective rank (eRank).
Our analysis covers several mainstream LLMs, including the Llama and Qwen3 series.
Without loss of generality, we randomly select three representative linear layers from the bottom, middle, and top.
Due to space constraints, we report the ceiling of the eRank values.

Figure [1](https://arxiv.org/html/2509.23595#S2.F1 "Figure 1 ‣ 2.2 Revisit Base and Instruct via Effective Rank ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") shows the paired eRank distributions.
The core finding is that the eRank values for corresponding linear layers in the Base and Instruct models are nearly identical.
For instance, the k\_proj matrix in Layer 4 of Qwen3-14B has an eRank of 935 in both Base and Instruct versions.
This striking similarity holds across all models and layers tested, demonstrating the robustness of this phenomenon.

Given that eRank quantifies the effective dimensionality of a weight matrix, our results indicate that this dimensionality remains almost unchanged after post-training.
Based on this, we can further infer that the post-training process largely preserves the singular subspaces of the weights, primarily applying linear transformations among them.
Therefore, the knowledge acquired during pre-training is retained, reinforcing the hypothesis that post-training is a superficial process.

We further analyze the distribution of the eRank-to-Rank ratio, defined as eRank/r\operatorname{eRank}/{r}.
By definition (Equation [1](https://arxiv.org/html/2509.23595#S2.E1 "In Effective Rank. ‣ 2.1 Background ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), 1≤eRank≤r1\leq\operatorname{eRank}\leq r), this ratio is constrained to the interval (1/rr,1].
As illustrated in Figure [3](https://arxiv.org/html/2509.23595#S3.F3 "Figure 3 ‣ Refine Instruct with Base. ‣ 3.1 Motivation ‣ 3 Methodology ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), the ratios are highly concentrated.
For all evaluated models, the mean ratio remains stable at approximately 0.85, and the interquartile range consistently falls between 0.75 and 0.95. This suggests that eRank is consistently a high fraction of the total rank.

## 3 Methodology

### 3.1 Motivation

##### Challenge.

The post-training phase also introduces a critical trade-off between exploitation and exploration.
During this stage, the Instruct model is optimized to maximize rewards by focusing on the most effective reasoning paths, thereby sharpening its exploitative capabilities.
However, this intense focus comes at the cost of its ability to explore a diverse range of solutions.
This trade-off is empirically evident in model performance.
Specifically, Instruct models significantly outperform their base counterparts on Pass@1, but tend to underperform on Pass@k for larger values of k ([Yue et al., 2025](https://arxiv.org/html/2509.23595#bib.bib34); [Wang et al., 2024a](https://arxiv.org/html/2509.23595#bib.bib25); [Zhu et al., 2025](https://arxiv.org/html/2509.23595#bib.bib39)).
Therefore, how to enhance the exploration without compromising its exploitation remains a challenge.

##### Refine Instruct with Base.

Recent works have sought to mitigate this limitation by introducing additional training objectives ([Chen et al., 2025](https://arxiv.org/html/2509.23595#bib.bib3)) or external tools ([Wang et al., 2024a](https://arxiv.org/html/2509.23595#bib.bib25)).
These methods, however, invariably incur significant computational overhead during training or inference.
In this paper, we focus on the training-free method to circumvent this issue.

Given that the post-training process is superficial at the weight level, one intuitive idea is to enhance Instruct with the weights from the Base model.
Such a training-free strategy has been validated on related tasks such as model merge ([Yang et al., 2024](https://arxiv.org/html/2509.23595#bib.bib32); [Zhang et al., 2024](https://arxiv.org/html/2509.23595#bib.bib36)).
The Base model contains almost all the knowledge, while the Instruct model only elicits part of the high-reward thinking patterns.
One solution is to partially revert the Instruct model towards its Base state.
Therefore, our next goal is to refine the weight deltas between the Instruct and Base models.

Figure 2: 
The distribution of eRank-to-Rank ratios for all linear layers in various LLMs.

Figure 3: 
Toy examples of singular value distributions and thresholds using eRank or energy.
eRank works well as an adaptive threshold.

### 3.2 Timber

To refine the weight deltas, one naive way is to scale them linearly.
However, the modifications from post-training are known to be fragile ([Ji et al., 2024](https://arxiv.org/html/2509.23595#bib.bib12)), and this simple scaling often fails (see Section [5.2](https://arxiv.org/html/2509.23595#S5.SS2 "5.2 Discuss with Model Merge ‣ 5 Extensive Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank")).
Fortunately, eRank measures the effective dimension of the matrix and is adept at preserving the majority of the singular values.
For instance, eRank would be 1 for singular values Σ={1,0,…,0,0}\Sigma=\{1,0,...,0,0\} and be rr for Σ={1,1,…,1,1}\Sigma=\{1,1,...,1,1\}.
As illustrated in the toy examples in Figure [3](https://arxiv.org/html/2509.23595#S3.F3 "Figure 3 ‣ Refine Instruct with Base. ‣ 3.1 Motivation ‣ 3 Methodology ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), eRank serves as an effective threshold for isolating the principal components of the
singular value spectrum.

Motivated by this property, we propose a simple yet effective training-free method named Timber.
The core idea is to enhance the weight delta via partially reverting the Instruct model towards its Base state.
Specifically, we employ eRank as a threshold to partition the singular values (i.e., the matrix spectrum) of the weight delta into head and tail parts, and then either remove or attenuate the tail.
For the weight matrices 𝐖B∈ℝm×n\mathbf{W}\_{B}\in\mathbb{R}^{m\times n} and 𝐖I∈ℝm×n\mathbf{W}\_{I}\in\mathbb{R}^{m\times n} from the same linear layer of Base and Instruct models, we first compute the weight delta:

|  |  |  |  |
| --- | --- | --- | --- |
|  | 𝐖𝚫=𝐖I−𝐖B.\mathbf{W\_{\Delta}}=\mathbf{W}\_{I}-\mathbf{W}\_{B}. |  | (2) |

The weight delta 𝐖𝚫\mathbf{W\_{\Delta}} is typically full-rank and rank r=min⁡{m,n}r=\min\{m,n\}.
We then calculate the singular values via SVD decomposition:

|  |  |  |  |
| --- | --- | --- | --- |
|  | SVD⁡(𝐖𝚫)→𝐔​𝚺​𝐕T,\operatorname{SVD}(\mathbf{W\_{\Delta}})\rightarrow\mathbf{U}\mathbf{\Sigma}\mathbf{V}^{T}, |  | (3) |

where 𝐔\mathbf{U} and 𝐕𝐓\mathbf{V^{T}} are two orthogonal matrices and 𝚺=diag⁡(σ0,σ1,…,σr−1,σr)\mathbf{\Sigma}=\operatorname{diag}(\sigma\_{0},\sigma\_{1},...,\sigma\_{r-1},\sigma\_{r}) contains the singular values in non-decreasing order.
Our goal is to create a refined weight matrix 𝐖I+\mathbf{W}^{+}\_{I} by modifying these singular values:

|  |  |  |  |
| --- | --- | --- | --- |
|  | 𝐖I+=𝐖B+refine⁡(𝐖Δ)=𝐖B+𝐔​refine⁡(𝚺)​𝐕T,\mathbf{W}^{+}\_{I}=\mathbf{W}\_{B}+\operatorname{refine}(\mathbf{W}\_{\Delta})=\mathbf{W}\_{B}+\mathbf{U}\operatorname{refine}(\mathbf{\Sigma})\mathbf{V}^{T}, |  | (4) |

where refine⁡(⋅)\operatorname{refine}(\cdot) is the enhancement operation to the singular values in 𝚺\mathbf{\Sigma}.

In Timber, we define this refinement process as follows.
First, we set a threshold K based on the ceiling of the eRank:

|  |  |  |  |
| --- | --- | --- | --- |
|  | K:=⌈eRank⁡(𝐖𝚫)⌉.K:=\lceil\operatorname{eRank}(\mathbf{W\_{\Delta}})\rceil. |  | (5) |

One strategy is to remove the tail part by zeroing out singular values beyond the K−K-th position:

|  |  |  |  |
| --- | --- | --- | --- |
|  | refine⁡(𝚺)=diag⁡{σ1,σ2,…,σK⏟Top−K,preserve,0,…,0,0⏟d​i​s​c​a​r​d}.\operatorname{refine}(\mathbf{\Sigma})=\operatorname{diag}\{\underbrace{\sigma\_{1},\sigma\_{2},...,\sigma\_{K}}\_{\operatorname{Top-K,preserve}},\underbrace{0,...,0,0}\_{discard}\}. |  | (6) |

Since this operation lowers the rank of the weight delta, we name this strategy Timber-L.
As shown in Figure [3](https://arxiv.org/html/2509.23595#S3.F3 "Figure 3 ‣ Refine Instruct with Base. ‣ 3.1 Motivation ‣ 3 Methodology ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), the eRanks are around the 85th percentile of full rank.

Another strategy is to attenuate the tail part rather than discard it entirely:

|  |  |  |  |
| --- | --- | --- | --- |
|  | refine⁡(𝚺)=diag⁡{σ1,σ2,…,σK⏟Top−K,preserve,λ⋅σK+1,…,λ⋅σr−1,λ⋅σr⏟a​t​t​e​n​u​a​t​e},\operatorname{refine}(\mathbf{\Sigma})=\operatorname{diag}\{\underbrace{\sigma\_{1},\sigma\_{2},...,\sigma\_{K}}\_{\operatorname{Top-K,preserve}},\underbrace{\lambda\cdot\sigma\_{K+1},...,\lambda\cdot\sigma\_{r-1},\lambda\cdot\sigma\_{r}}\_{attenuate}\}, |  | (7) |

where 0<λ<10<\lambda<1 is an attenuation factor.
This full-rank strategy is referred to as Timber.
Note that Timber-L is a special case of this approach where λ=0\lambda=0.
When applying Timber, we only modify the weights of linear layers, leaving bias terms and normalization layers unchanged.

## 4 Experiments

### 4.1 Experimental Setup

##### Models.

We conduct experiments on mainstream LLMs, specifically the Llama 3 and
Qwen3 series, with model sizes ranging from 0.6B to 30B.
In particular, we also include the MoE-style Qwen3-30B-A3B for a more comprehensive setting.
All model checkpoints are downloaded from the official HuggingFace repository.
Detailed model information is provided in Table [2.1](https://arxiv.org/html/2509.23595#S2.SS1.SSS0.Px1 "Superficial Post-training. ‣ 2.1 Background ‣ 2 Preliminary and Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").
For Timber, we search for the best attenuation factor in {0.2,0.5,0.8}\{0.2,0.5,0.8\} based on the performance on AIME’24.
This search incurs a minimal computational cost as Timber is a training-free method.
Please refer to Appendix [A.4](https://arxiv.org/html/2509.23595#A1.SS4 "A.4 Performance with Different 𝜆 ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") for the detailed score with different λ\lambda.

##### Evaluation.

We evaluate the models on a suite of mainstream benchmarks spanning various tasks: IFEval ([Zhou et al., 2023b](https://arxiv.org/html/2509.23595#bib.bib38)) for the instruction following, MATH ([Hendrycks et al., 2021](https://arxiv.org/html/2509.23595#bib.bib10)) and MATH-500 ([Lightman et al., 2023](https://arxiv.org/html/2509.23595#bib.bib15)) for mathematical reasoning, GPQA-Diamond (GPQA-D, ([Rein et al., 2024](https://arxiv.org/html/2509.23595#bib.bib20))) for scientific question answering, and HellaSwag ([Zellers et al., 2019](https://arxiv.org/html/2509.23595#bib.bib35)) for commonsense reasoning.
To assess the Qwen3 series in Thinking mode, we also utilize the challenging AIME’24 11
1
https://huggingface.co/datasets/AI-MO/aimo-validation-aime and HumanEval ([Chen et al., 2021](https://arxiv.org/html/2509.23595#bib.bib2)) for the coding task.
For all models, we use the officially recommended hyperparameters for inference.
Further details on the benchmarks and evaluation settings can be found in Appendix [A.3](https://arxiv.org/html/2509.23595#A1.SS3 "A.3 Evaluation Details ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").

##### Metric.

To evaluate the exploration capability, we use the popular Pass@k, which is defined as the fraction of problems for which at least one correct response is produced in kk independent trials.
However, directly computing Pass@k using only kk rollouts per problem often suffers from high variance.
Therefore, we employ the unbiased estimator ([Chen et al., 2021](https://arxiv.org/html/2509.23595#bib.bib2)).
Specifically, we roll out for nn times (n≥kn\geq k), and calculate Pass@k as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | Pass​@​k:=𝔼x∼𝒟​[1−(n−ck)(nk)],\text{Pass}@k:=\mathbb{E}\_{x\sim\mathcal{D}}\left[1-\frac{\binom{n-c}{k}}{\binom{n}{k}}\right], |  | (8) |

where xx is the input prompt from dataset DD, and cc is the count of correct solutions.
In addition to Pass@k, we also report Mean@k, defined as the average accuracy across kk independent trials.
We repeat 4 times for Llama-3.2-1B, and 3 times for the rest larger models.

### 4.2 Main Results

Table 2: Performance of vanilla Instruct, proposed Timber-L, and Timber on mainstreaming benchmarks regarding Llama and Qwen3 series.
The Qwen3 models are evaluated in Non-thinking mode.
Under all the settings, Timber-L and Timber outperform the baseline without any training.

| Model | Setting | IFEval | MATH-500 | MATH | GPQA-D | HellaSwag | Avg. | Δ\Delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.2-1B | Instruct | 48.34 | 14.85 | 16.88 | 22.98 | 34.94 | 27.60 |  |
| Timber-L | 49.17 | 15.20 | 16.77 | 25.88 | 35.77 | 28.56 | +0.96 |
| Timber | 49.58 | 14.95 | 17.08 | 24.62 | 35.35 | 28.32 | +0.72 |
| Llama-3.2-3B | Instruct | 69.64 | 41.35 | 34.22 | 24.75 | 61.01 | 46.19 |  |
| Timber-L | 68.81 | 41.70 | 34.48 | 25.76 | 61.29 | 46.41 | +0.22 |
| Timber | 69.59 | 42.05 | 34.23 | 25.51 | 61.46 | 46.57 | +0.38 |
| Llama-3.1-8B | Instruct | 74.25 | 49.60 | 39.46 | 28.62 | 75.65 | 53.52 |  |
| Timber-L | 73.81 | 51.13 | 39.21 | 28.96 | 81.36 | 54.89 | +1.37 |
| Timber | 75.66 | 50.67 | 39.35 | 28.11 | 82.37 | 55.23 | +1.71 |
| Qwen3-0.6B | Instruct | 56.75 | 52.00 | 41.92 | 23.74 | 43.42 | 43.57 |  |
| Timber-L | 56.75 | 52.60 | 42.66 | 23.40 | 43.27 | 43.74 | +0.17 |
| Timber | 57.36 | 51.60 | 43.11 | 28.79 | 43.30 | 44.83 | +1.26 |
| Qwen3-8B | Instruct | 82.75 | 84.20 | 73.27 | 45.62 | 84.62 | 74.09 |  |
| Timber-L | 83.46 | 84.00 | 73.21 | 46.63 | 84.67 | 74.39 | +0.30 |
| Timber | 83.09 | 84.73 | 73.23 | 48.48 | 84.68 | 74.84 | +0.75 |
| Qwen3-14B | Instruct | 85.15 | 87.47 | 75.74 | 47.81 | 88.13 | 76.86 |  |
| Timber-L | 85.77 | 86.60 | 75.97 | 51.68 | 87.97 | 77.60 | +0.74 |
| Timber | 85.46 | 88.00 | 75.77 | 51.01 | 88.04 | 77.66 | +0.80 |
| Qwen3-30B-A3B | Instruct | 84.17 | 88.00 | 76.99 | 44.95 | 89.25 | 76.67 |  |
| Timber-L | 85.71 | 88.33 | 77.00 | 45.12 | 89.43 | 77.12 | +0.45 |
| Timber | 85.09 | 88.80 | 76.85 | 45.96 | 89.27 | 77.19 | +0.52 |

As shown in Table [2](https://arxiv.org/html/2509.23595#S4.T2 "Table 2 ‣ 4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), we report the Mean@k results on 6 benchmarks and their average score.
Some findings can be concluded as follows:

* •

  Our proposed Timber consistently and comprehensively outperforms the vanilla Instruct model.
  Across all tested models, both Timber-L and Timber significantly outperform the vanilla Instruct model.
  For instance, Timber achieves an average score of 55.23 for Llama-3.1-8B, which is 1.71 higher than baseline.
* •

  The attenuation strategy of Timber is generally superior to directly dropping in Timber-L.
  When comparing the two proposed variants, the standard Timber method demonstrates a greater performance gain (i.e., Δ\Delta) than Timber-L in 6 out of 7 cases.
  For instance, on Qwen3-0.6B, Timber gets an average of 44.83, significantly higher than 43.74 for Timber-L.
  This suggests that Timber strikes a better balance between optimization and knowledge preservation.
* •

  Timber is a robust and broadly applicable training-free plug-in.
  The performance benefits of Timber are not limited to a specific model family, size, or architecture.
  The method proves effective on both the Llama 3 and Qwen3 series and scales from small 0.6B models to the large 30B Mixture-of-Experts (MoE) architecture.

Figure 4: 
Accuracy on AIME’24 and HumanEval benchmarks for Timber with various λ\lambda.
The vanilla scores for Instruct models are 6.67, 53.05, 80.0, and 93.7, respectively.
For both models, we sample the results under Thinking mode.
Timber shows strong robustness regarding λ\lambda.

The Qwen3 series supports the hybrid thinking, allowing them to generate outputs in either Thinking or Non-Thinking mode.
In the Thinking mode, the LLM will output a longer reasoning process and typically performs better thanks to the test-time scaling.
To assess their advanced reasoning capabilities, we further evaluate the thinking capability of Qwen3-0.6B and Qwen3-30B-A3B on the AIME’24 and HumanEval tasks.
As shown in Figure [4](https://arxiv.org/html/2509.23595#S4.F4 "Figure 4 ‣ 4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), our proposed method, Timber, consistently outperforms the vanilla Instruct model across various attenuation factors λ\lambda, demonstrating both superior effectiveness and robustness.
For instance, when applied to Qwen3-30B-A3B, Timber achieves a score of 96.14 on HumanEval, surpassing the vanilla Instruct model by 2.44 points.

Figure 5: 
Pass@k results on AIME’24 and GPQA-Diamond benchmarks for Qwen3-0.6B under Thinking mode.
Both Timber and Timber-L improve the exploration significantly.

The core principle of Timber is to partially revert the Instruct model towards its Base state, a process designed to enhance exploration without compromising exploitation.
To validate this hypothesis, we conducted further experiments on Qwen3-0.6B, evaluating its exploration performance using the Pass@k metric.
During inference, we configured the model to rollout in Thinking mode, generating 320 candidate samples for AIME’24 and 256 for GPQA-Diamond.
The results, shown in Figure [5](https://arxiv.org/html/2509.23595#S4.F5 "Figure 5 ‣ 4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), indicate that both Timber and Timber-L achieve significantly higher Pass@k scores than the vanilla Instruct model.

Critically, the performance gap between the Timber methods and the Instruct baseline widens as kk increases.
This trend provides strong evidence that Timber is fundamentally more effective at exploring the solution space and generating a diverse set of high-quality candidates.
In summary, our proposed training-free method, Timber, successfully enhances exploration without compromising exploitation, a conclusion supported by the comprehensive results in Table [2](https://arxiv.org/html/2509.23595#S4.T2 "Table 2 ‣ 4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") and Figure [4](https://arxiv.org/html/2509.23595#S4.F4 "Figure 4 ‣ 4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").

## 5 Extensive Analysis

### 5.1 Discuss with Truncated SVD

Table 3: 
Performance for Truncated SVD methods and proposed Timber on Qwen3-8B.
Truncate-R denotes the strategy on the ratio of full rank, and Truncated-E on the ratio of energy.

|  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Method | Energey | IFEval | MATH-500 | MATH | GPQA-D | HellaSwag | Avg. |
| Instruct | 100.00% | 82.75 | 84.20 | 73.27 | 45.62 | 84.62 | 74.09 |
| Truncate-R | 99.60% | 83.30 | 85.07 | 73.21 | 44.95 | 84.74 | 74.25 |
| 99.04% | 83.18 | 83.87 | 73.08 | 47.47 | 84.69 | 74.46 |
| 98.30% | 82.50 | 85.00 | 72.99 | 44.11 | 84.62 | 73.84 |
| 97.39% | 83.43 | 84.60 | 73.56 | 46.63 | 84.70 | 74.58 |
| Truncate-E | 99.50% | 83.30 | 84.27 | 72.99 | 44.28 | 84.73 | 73.91 |
| 99.00% | 82.62 | 84.33 | 72.73 | 45.96 | 84.72 | 74.07 |
| 98.00% | 84.47 | 84.47 | 72.93 | 44.95 | 84.76 | 74.32 |
| 95.00% | 83.49 | 83.87 | 73.23 | 44.95 | 84.87 | 74.08 |
| Timber (Ours) | 98.82% | 83.09 | 84.73 | 73.23 | 48.48 | 84.68 | 74.84 |

Truncated SVD is a widely employed technique for compressing Large Language Models (LLMs) ([Wang et al., 2024b](https://arxiv.org/html/2509.23595#bib.bib27); [Wang et al., 2025](https://arxiv.org/html/2509.23595#bib.bib26)).
While our method is conceptually different, Timber-L can be interpreted as a special case of SVD applied to the weight deltas, where truncation occurs at the effective rank (eRank).
However, Timber differs fundamentally: instead of discarding the tail singular values, it attenuates them with a scaling factor.

For further comparison, despite these theoretical differences, we design two SVD truncation baselines: Truncate-R and Truncate-E.
Truncate-R discards singular values based on a fixed ratio of the full rank, while Truncate-E based on a target energy preservation ratio.
The energy of the singular value distribution is a vital metric representing the amount of preserved information.
Therefore, we set the ratios in Truncate-R and Truncate-E to be comparable with our proposed method, Timber.
Specifically, Timber preserves 98.82% of the total energy on Qwen3-8B.
For Truncate-R, we thus set the rank ratios to 0.95, 0.9, 0.85, and 0.8, which correspond to preserving 99.60%, 99.04%, 98.30%, and 97.39% of the total energy, respectively.
For Truncate-E, we set the energy preservation thresholds directly to 99.50%, 99.00%, 98.00%, and 95.00%.

Table [3](https://arxiv.org/html/2509.23595#S5.T3 "Table 3 ‣ 5.1 Discuss with Truncated SVD ‣ 5 Extensive Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") details the performance of these methods on benchmarks.
We can find that our proposed Timber method achieves the highest average score (74.84), outperforming all variants of the Truncated SVD baselines.
While both Truncate-R and Truncate-E can outperform the Instruct model, the performance is unstable and highly sensitive to the truncation threshold.
In contrast, Timber provides a more substantial and robust performance gain, suggesting that eRank serves as a solid threshold and that attenuating the tail singular values is more effective than discarding.

### 5.2 Discuss with Model Merge

Model merging is a training-free paradigm that combines the weights of specialized models to create a single, more capable one ([Yang et al., 2024](https://arxiv.org/html/2509.23595#bib.bib32)).
Our method, Timber, utilizes a similar principle to refine the weights of the Instruct model by incorporating weights from the paired Base model.
To benchmark our approach, we compare Timber against a straightforward model merging strategy: direct weighted averaging of the model parameters.
Specifically, we merge the weights of layers using a linear interpolation:

|  |  |  |  |
| --- | --- | --- | --- |
|  | 𝐖𝐦𝐞𝐫𝐠𝐞=μ​𝐖I+(1−μ)​𝐖B=𝐖B+μ​𝐖Δ,\mathbf{W\_{merge}}=\mu\mathbf{W}\_{I}+(1-\mu)\mathbf{W}\_{B}=\mathbf{W}\_{B}+\mu\mathbf{W}\_{\Delta}, |  | (9) |

where 𝐖Δ\mathbf{W}\_{\Delta} denotes the weight difference and μ\mu is a global scaling factor.
From this perspective, simple model merging is a special case that applies a uniform linear scale to the entire weight delta.
In contrast, Timber employs a more sophisticated, fine-grained paradigm that scales the weight delta based on its eRank.

Figure [7](https://arxiv.org/html/2509.23595#S5.F7 "Figure 7 ‣ 5.2 Discuss with Model Merge ‣ 5 Extensive Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") shows the results on Llama-3-1B.
The simple merging strategy can slightly improve performance over the Vanilla Instruct baseline when μ\mu is 0.95.
As the scaling factor μ\mu decreases further, performance degrades sharply, quickly falling below the baseline.
This highlights the fragility of applying a uniform scaling factor.
In contrast, Timber, a fine-grained refinement based on eRank, shows a more robust and significant performance enhancement, demonstrating the superiority of its more nuanced merging strategy.

Figure 6: 
Performance of Timber and model merge strategies with various μ\mu on Llama-3.2-1B.
Vanilla Instruct gets a score of 27.60.

Figure 7: 
Normalized scores of Timber and its ablation on the module to apply.
Attn and FFN denote the attention and FFN layers.

### 5.3 Modules to Apply Timber

Prior research indicates that in Transformer, FFN layers primarily store factual and commonsense knowledge, while attention layers are responsible for mixing information between tokens within the context ([Geva et al., 2020](https://arxiv.org/html/2509.23595#bib.bib6); [Dai et al., 2021](https://arxiv.org/html/2509.23595#bib.bib5); [Meng et al., 2022](https://arxiv.org/html/2509.23595#bib.bib16)).
Given these distinct roles, we conducted an ablation study to isolate which module benefits most from the Timber method.

Figure [7](https://arxiv.org/html/2509.23595#S5.F7 "Figure 7 ‣ 5.2 Discuss with Model Merge ‣ 5 Extensive Analysis ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") presents the results of applying Timber-L without attention layers (wo/ Attn) or without FFN layers (wo/ FFN) on Llama-3.1-8B.
The scores are normalized for better visualization.
We can find that applying Timber-L to both modules yields the best overall performance, particularly on knowledge-intensive tasks like MATH and GPQA-D.
Meanwhile, reverting the attention module only (wo/ FFN) performs better at IFEval, while reverting the FFN module only (wo/ Attn) benefits the math reasoning tasks.
This observation is consistent with the conclusion that FFN modules primarily store factual knowledge, while attention modules are responsible for information mixing.

### 5.4 Case Study

We further analyze the cases of generated responses.
Please refer to Appendix [A.5](https://arxiv.org/html/2509.23595#A1.SS5 "A.5 Detailed Cases ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") for detailed examples and analysis on Qwen3-14B.
Timber outperforms the Instruct model with more comprehensive thinking trajectories.
In short, Timber can effectively refine Instruct with Base and thus achieve a better trade-off between exploration and exploitation, which is consistent with the conclusions in Section [4.2](https://arxiv.org/html/2509.23595#S4.SS2 "4.2 Main Results ‣ 4 Experiments ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").

## 6 Conclusion

In this work, we first carefully compare the Base and Instruct models in terms of effective rank, reinforcing the hypothesis that post-training is superficial.
To tackle the issue that the exploration capability of the Instruct model is limited, we further propose a simple yet effective training-free method, Timber, to refine the weight delta.
The key is to partially revert the Instruct model towards its Base state.
Specifically, we first employ eRank as a threshold to split the singular values of weight deltas, followed by an enhancement strategy that either removes or attenuates the tail.
Extensive experiments show that Timber successfully enhances exploration without compromising exploitation.
We leave it for future work to explore more strategies to enhance the weight deltas.

## Reproducibility Statement

We are committed to the reproducibility of our work.
The full source code required to reproduce our main findings is included in the supplementary material.
Corresponding hyperparameters and detailed configuration files for all experiments are documented in Appendix [A.3.2](https://arxiv.org/html/2509.23595#A1.SS3.SSS2 "A.3.2 Hyperparameter for Generation ‣ A.3 Evaluation Details ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").
All experiments were conducted on publicly available benchmarks, and the details are provided in Appendix [A.3](https://arxiv.org/html/2509.23595#A1.SS3 "A.3 Evaluation Details ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").
All the models will be made public in the future.

## References

* Albert et al. (2025)

  Paul Albert, Frederic Z Zhang, Hemanth Saratchandran, Anton van den Hengel, and Ehsan Abbasnejad.
  Towards higher effective rank in parameter-efficient fine-tuning using khatri–rao product.
  *arXiv preprint arXiv:2508.00230*, 2025.
* Chen et al. (2021)

  Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al.
  Evaluating large language models trained on code.
  *arXiv preprint arXiv:2107.03374*, 2021.
* Chen et al. (2025)

  Zhipeng Chen, Xiaobo Qin, Youbin Wu, Yue Ling, Qinghao Ye, Wayne Xin Zhao, and Guang Shi.
  Pass@ k training for adaptively balancing exploration and exploitation of large reasoning models.
  *arXiv preprint arXiv:2508.10751*, 2025.
* Contributors (2023)

  OpenCompass Contributors.
  Opencompass: A universal evaluation platform for foundation models.
  <https://github.com/open-compass/opencompass>, 2023.
* Dai et al. (2021)

  Damai Dai, Li Dong, Yaru Hao, Zhifang Sui, Baobao Chang, and Furu Wei.
  Knowledge neurons in pretrained transformers.
  *arXiv preprint arXiv:2104.08696*, 2021.
* Geva et al. (2020)

  Mor Geva, Roei Schuster, Jonathan Berant, and Omer Levy.
  Transformer feed-forward layers are key-value memories.
  *arXiv preprint arXiv:2012.14913*, 2020.
* Grattafiori et al. (2024)

  Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al.
  The llama 3 herd of models.
  *arXiv preprint arXiv:2407.21783*, 2024.
* Gu et al. (2024)

  Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo Zhang, Cunxiao Du, Ye Wang, and Min Lin.
  When attention sink emerges in language models: An empirical view.
  *arXiv preprint arXiv:2410.10781*, 2024.
* Guo et al. (2025)

  Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al.
  Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning.
  *arXiv preprint arXiv:2501.12948*, 2025.
* Hendrycks et al. (2021)

  Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt.
  Measuring mathematical problem solving with the math dataset.
  *arXiv preprint arXiv:2103.03874*, 2021.
* Huang & Chang (2022)

  Jie Huang and Kevin Chen-Chuan Chang.
  Towards reasoning in large language models: A survey.
  *arXiv preprint arXiv:2212.10403*, 2022.
* Ji et al. (2024)

  Jiaming Ji, Kaile Wang, Tianyi Qiu, Boyuan Chen, Jiayi Zhou, Changye Li, Hantao Lou, Juntao Dai, Yunhuai Liu, and Yaodong Yang.
  Language models resist alignment: Evidence from data compression.
  *arXiv preprint arXiv:2406.06144*, 2024.
* Lewkowycz et al. (2022)

  Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, et al.
  Solving quantitative reasoning problems with language models.
  *Advances in neural information processing systems*, 35:3843–3857, 2022.
* Li et al. (2025)

  Ming Li, Yanhong Li, Ziyue Li, and Tianyi Zhou.
  How instruction and reasoning data shape post-training: Data quality through the lens of layer-wise gradients.
  *arXiv preprint arXiv:2504.10766*, 2025.
* Lightman et al. (2023)

  Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe.
  Let’s verify step by step.
  *arXiv preprint arXiv:2305.20050*, 2023.
* Meng et al. (2022)

  Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, and David Bau.
  Mass-editing memory in a transformer.
  *arXiv preprint arXiv:2210.07229*, 2022.
* Muennighoff et al. (2025)

  Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto.
  s1: Simple test-time scaling.
  *arXiv preprint arXiv:2501.19393*, 2025.
* Mukherjee et al. (2025)

  Sagnik Mukherjee, Lifan Yuan, Dilek Hakkani-Tur, and Hao Peng.
  Reinforcement learning finetunes small subnetworks in large language models.
  *arXiv preprint arXiv:2505.11711*, 2025.
* Park et al. (2025)

  Juneyoung Park, Minjae Kang, Seongbae Lee, Haegang Lee, Seongwan Kim, and Jaeho Lee.
  Riemannian optimization for lora on the stiefel manifold.
  *arXiv preprint arXiv:2508.17901*, 2025.
* Rein et al. (2024)

  David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman.
  Gpqa: A graduate-level google-proof q&a benchmark.
  In *First Conference on Language Modeling*, 2024.
* Roy & Vetterli (2007)

  Olivier Roy and Martin Vetterli.
  The effective rank: A measure of effective dimensionality.
  In *2007 15th European signal processing conference*, pp. 606–610. IEEE, 2007.
* Schumacher (1995)

  Benjamin Schumacher.
  Quantum coding.
  *Physical Review A*, 51(4):2738, 1995.
* Shao et al. (2024)

  Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al.
  Deepseekmath: Pushing the limits of mathematical reasoning in open language models.
  *arXiv preprint arXiv:2402.03300*, 2024.
* Touvron et al. (2023)

  Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al.
  Llama: Open and efficient foundation language models.
  *arXiv preprint arXiv:2302.13971*, 2023.
* Wang et al. (2024a)

  Evan Wang, Federico Cassano, Catherine Wu, Yunfeng Bai, Will Song, Vaskar Nath, Ziwen Han, Sean Hendryx, Summer Yue, and Hugh Zhang.
  Planning in natural language improves llm search for code generation.
  *arXiv preprint arXiv:2409.03733*, 2024a.
* Wang et al. (2025)

  Qinsi Wang, Jinghan Ke, Masayoshi Tomizuka, Yiran Chen, Kurt Keutzer, and Chenfeng Xu.
  Dobi-svd: Differentiable svd for llm compression and some new perspectives.
  *arXiv preprint arXiv:2502.02723*, 2025.
* Wang et al. (2024b)

  Xin Wang, Yu Zheng, Zhongwei Wan, and Mi Zhang.
  Svd-llm: Truncation-aware singular value decomposition for large language model compression.
  *arXiv preprint arXiv:2403.07378*, 2024b.
* Wei et al. (2024)

  Lai Wei, Zhiquan Tan, Chenghai Li, Jindong Wang, and Weiran Huang.
  Diff-erank: A novel rank-based metric for evaluating large language models.
  *Advances in Neural Information Processing Systems*, 37:39501–39521, 2024.
* Wu et al. (2025)

  Taiqiang Wu, Runming Yang, Jiayi Li, Pengfei Hu, Ngai Wong, and Yujiu Yang.
  Shadow-ft: Tuning instruct via base.
  *arXiv preprint arXiv:2505.12716*, 2025.
* Xie et al. (2025)

  Tian Xie, Zitian Gao, Qingnan Ren, Haoming Luo, Yuqian Hong, Bryan Dai, Joey Zhou, Kai Qiu, Zhirong Wu, and Chong Luo.
  Logic-rl: Unleashing llm reasoning with rule-based reinforcement learning.
  *arXiv preprint arXiv:2502.14768*, 2025.
* Yang et al. (2025)

  An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al.
  Qwen3 technical report.
  *arXiv preprint arXiv:2505.09388*, 2025.
* Yang et al. (2024)

  Enneng Yang, Li Shen, Guibing Guo, Xingwei Wang, Xiaochun Cao, Jie Zhang, and Dacheng Tao.
  Model merging in llms, mllms, and beyond: Methods, theories, applications and opportunities.
  *arXiv preprint arXiv:2408.07666*, 2024.
* Ye et al. (2025)

  Yixin Ye, Zhen Huang, Yang Xiao, Ethan Chern, Shijie Xia, and Pengfei Liu.
  Limo: Less is more for reasoning.
  *arXiv preprint arXiv:2502.03387*, 2025.
* Yue et al. (2025)

  Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Shiji Song, and Gao Huang.
  Does reinforcement learning really incentivize reasoning capacity in llms beyond the base model?
  *arXiv preprint arXiv:2504.13837*, 2025.
* Zellers et al. (2019)

  Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi.
  Hellaswag: Can a machine really finish your sentence?
  In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 2019.
* Zhang et al. (2024)

  Yiming Zhang, Baoyi He, Shengyu Zhang, Yuhao Fu, Qi Zhou, Zhijie Sang, Zijin Hong, Kejing Yang, Wenjun Wang, Jianbo Yuan, et al.
  Unconstrained model merging for enhanced llm reasoning.
  *arXiv preprint arXiv:2410.13699*, 2024.
* Zhou et al. (2023a)

  Chunting Zhou, Pengfei Liu, Puxin Xu, Srinivasan Iyer, Jiao Sun, Yuning Mao, Xuezhe Ma, Avia Efrat, Ping Yu, Lili Yu, et al.
  Lima: Less is more for alignment.
  *Advances in Neural Information Processing Systems*, 36:55006–55021, 2023a.
* Zhou et al. (2023b)

  Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou.
  Instruction-following evaluation for large language models.
  *arXiv preprint arXiv:2311.07911*, 2023b.
* Zhu et al. (2025)

  Xinyu Zhu, Mengzhou Xia, Zhepei Wei, Wei-Lin Chen, Danqi Chen, and Yu Meng.
  The surprising effectiveness of negative reinforcement in llm reasoning.
  *arXiv preprint arXiv:2506.01347*, 2025.

## Appendix A Appendix

### A.1 LLM Usage

We utilized a large language model (LLM) to assist in proofreading and refining the language of our manuscript.
The use was limited to improving clarity, grammar, and style for both the main text and figure captions.
We authors are fully responsible for all scientific claims and the final content of this paper.

### A.2 More Related Work

##### Effective Rank.

The effective rank (eRank) is a metric used to quantify the flatness of a singular value distribution, offering insights into the intrinsic dimensionality of a representation.
It has found diverse applications in analyzing large language models (LLMs).
For instance, Diff-eRank utilizes the eRank of hidden representations to measure how efficiently LLMs prune redundant information during training ([Wei et al., 2024](https://arxiv.org/html/2509.23595#bib.bib28)).
Beyond analysis, eRank has been adapted to measure data quality by examining gradients ([Li et al., 2025](https://arxiv.org/html/2509.23595#bib.bib14)) and to guide network design, as seen in the KRAdapter fine-tuning method ([Albert et al., 2025](https://arxiv.org/html/2509.23595#bib.bib1)) and the Stiefel optimizer ([Park et al., 2025](https://arxiv.org/html/2509.23595#bib.bib19)).
In our work, we employ eRank to provide further evidence on the nature of post-training adjustments in LLMs.

##### Weight-Level Similarity of Base and Instruct Models.

Instruct models are derived from Base models via post-training and thus share an identical architecture.
Research has shown that their similarity extends to the weight level, where the differences are often minimal.
For example, RL updates only a small subnetwork, leaving most parameters unchanged ([Mukherjee et al., 2025](https://arxiv.org/html/2509.23595#bib.bib18)).
Corroborating this, [Wu et al. (2025)](https://arxiv.org/html/2509.23595#bib.bib29) demonstrated that the weight difference between a Base model and its paired Instruct model can be less than 5%.
Furthermore, Base and Instruct models have been observed to exhibit similar emergent behaviors, such as similar training dynamics during RL training ([Xie et al., 2025](https://arxiv.org/html/2509.23595#bib.bib30)) and similar attention sink phenomena ([Gu et al., 2024](https://arxiv.org/html/2509.23595#bib.bib8)).
Building on these findings, our paper, to the best of our knowledge, is the first to analyze the similarity between Base and Instruct models from the perspective of effective rank.

### A.3 Evaluation Details

#### A.3.1 Benchmark

We conduct evaluation on the wonderful framework OpenCompass ([Contributors, 2023](https://arxiv.org/html/2509.23595#bib.bib4)).
More details about the evaluated benchmark are as follows:

* •

  IFEval ([Zhou et al., 2023b](https://arxiv.org/html/2509.23595#bib.bib38)): evaluating instruction-following language models, focusing on their ability to understand and respond to various prompts.
  It includes 25 types of those verifiable instructions and is constructed around 500 prompts, with each prompt containing one or more verifiable instructions.
  We report the prompt\_level\_strict accuracy under a 0-shot setting.
* •

  MATH ([Hendrycks et al., 2021](https://arxiv.org/html/2509.23595#bib.bib10)): evaluating the mathematical reasoning abilities of AI models through a variety of problem types, including arithmetic, algebra, geometry, and more.
  There are 7,500 training examples and 5000 test samples.
  We report the accuracy under a 4-shot setting.
* •

  MATH-500 ([Lightman et al., 2023](https://arxiv.org/html/2509.23595#bib.bib15)): 500 uniformly selected test problems from MATH.
  We report the accuracy under a 4-shot setting.
* •

  GPQA-Diamond (GPQA-D, ([Rein et al., 2024](https://arxiv.org/html/2509.23595#bib.bib20))): evaluating the reasoning ability of large language models (LLMs) on challenging multiple-choice questions written by domain experts in biology, physics, and chemistry.
  It contains 198 selected questions that require step-by-step reasoning to arrive at the correct answer.
  We report the accuracy under the 0-shot setting.
* •

  HellaSwag ([Zellers et al., 2019](https://arxiv.org/html/2509.23595#bib.bib35)): evaluating the ability on commonsense reasoning tasks.
  It consists of multiple-choice questions where the model must select the most plausible continuation of a given context.
  We report the accuracy under the 0-shot setting.
* •

  AIME’24 22
  2
  https://huggingface.co/datasets/AI-MO/aimo-validation-aime: evaluating the ability to solve challenging mathematics problems from the American Invitational Mathematics Examination, a prestigious high school mathematics competition.
  We report the accuracy under the 0-shot setting.
* •

  HumanEval ([Chen et al., 2021](https://arxiv.org/html/2509.23595#bib.bib2)): evaluating the ability of code generation models to write Python functions based on given specifications.
  It includes 164 programming problems with a function signature, docstring, body, and several unit tests.

#### A.3.2 Hyperparameter for Generation

We follow the official recommended hyperparameters for inference.
The details as shown in Table [4](https://arxiv.org/html/2509.23595#A1.T4 "Table 4 ‣ A.3.2 Hyperparameter for Generation ‣ A.3 Evaluation Details ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank").
We turn on the sampling strategy for more diversity.

Table 4: Hyperparameter during generation for different models.

| Model | Temperature | Top\_p | Top\_k | Max\_token |
| --- | --- | --- | --- | --- |
| Llama-3.2-1B | 0.6 | 0.9 | - | 4096 |
| Llama-3.2-3B | 0.6 | 0.9 | - | 8192 |
| Llama-3.1-8B | 0.6 | 0.9 | - | 8192 |
| Qwen3 Series (Non-Thinking) | 0.7 | 0.8 | 20 | 8192 |
| Qwen3 Series (Thinking) | 0.6 | 0.95 | 20 | 38912 |

### A.4 Performance with Different λ\lambda

Table [5](https://arxiv.org/html/2509.23595#A1.T5 "Table 5 ‣ A.5 Detailed Cases ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank") shows the results of Timber with different λ\lambda.
We can find that Timber consistently outperforms the vanilla baseline, demonstrating the robustness.
Also, λ=0.2\lambda=0.2 is a sweet point.
We recommend setting λ\lambda to 0.2 for the latest released models.

### A.5 Detailed Cases

We showcase specific questions from GPQA-Diamond and corresponding answers from Qwen3-14B.
In particular, we employ the Gemini 2.5 pro to simplify the answers for better visualization.
The prompt for generation is:

The proposed Timber outperforms vanilla Instruct model regarding the more comprehensive thinking trajectory (shown in Table [6](https://arxiv.org/html/2509.23595#A1.T6 "Table 6 ‣ A.5 Detailed Cases ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank"), Table [8](https://arxiv.org/html/2509.23595#A1.T8 "Table 8 ‣ A.5 Detailed Cases ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank")) and more extensive domain knowledge (shown in Table [7](https://arxiv.org/html/2509.23595#A1.T7 "Table 7 ‣ A.5 Detailed Cases ‣ Appendix A Appendix ‣ Timber: Training-free Instruct Model Refining with Base via Effective Rank")).

Table 5: The average of 5 benchmarks for vanilla Instruct and Timber with different λ\lambda.

|  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
| Model | Vanilla | Timber | | | |
| λ=0.0\lambda=0.0 | λ=0.2\lambda=0.2 | λ=0.5\lambda=0.5 | λ=0.8\lambda=0.8 |
| Llama-3.2-1B | 27.60 | 28.56 | 28.32 | 27.91 | 27.69 |
| Llama-3.2-3B | 46.19 | 46.41 | 46.23 | 46.57 | 46.49 |
| Llama-3.1-8B | 53.52 | 54.89 | 55.23 | 53.84 | 53.16 |
| Qwen3-0.6B | 43.57 | 43.74 | 43.86 | 43.92 | 44.83 |
| Qwen3-8B | 74.09 | 74.39 | 74.84 | 74.46 | 74.12 |
| Qwen3-14B | 76.86 | 77.60 | 77.66 | 77.31 | 77.43 |
| Qwen3-30B-A3B | 76.67 | 77.12 | 76.82 | 77.19 | 77.19 |




Table 6: 
One case from GPQA-Diamond benchmark.
The responses from Timber-L and Timber are more comprehensive via traversal each answer.

| Question | You have prepared a di-substituted 6-membered aromatic ring compound. The FTIR spectrum of this compound shows absorption peaks indicating the presence of an ester group. The 1H NMR spectrum shows six signals: two signals corresponding to aromatic-H, two signals corresponding to vinyl-H (one doublet and one doublet of quartets), and two signals corresponding to –CH3 groups. There are no signals corresponding to –CH2 groups. Identify the chemical formula of this unknown compound as either C11H12O2, C11H14O2, C12H12O2, or C12H14O2. A) C11H14O2 B) C12H12O2 C) C12H14O2 D) C11H12O2 |
| --- | --- |
| Answer | D |
| Instruct | Based on the spectroscopic data, the compound is a di-substituted aromatic ring containing an ester group, a vinyl group, and two methyl groups. The atom count is determined as follows: Carbon: 6 (aromatic ring) + 2 (vinyl) + 2 (two methyls) + 2 (ester) = 12 C Hydrogen: 4 (aromatic) + 2 (vinyl) + 6 (two methyls) = 12 H Oxygen: 2 (ester) = 2 O This leads to the chemical formula C12H12O2. ANSWER: B |
| Timber-L | Based on the spectral data, the compound has a di-substituted aromatic ring, an ester group, a vinyl group, and two methyl groups, with no methylene (-CH2) groups. A plausible structure fitting these clues is a benzene ring substituted with a methyl ester group (-COOCH3) and a propenyl group (-CH=CHCH3). Let’s count the atoms for this structure: Carbon (C): 6 (from the ring) + 1 (from C=O) + 1 (from -OCH3) + 3 (from the propenyl group) = 11 C Hydrogen (H): 4 (from the ring) + 3 (from -OCH3) + 5 (from the propenyl group) = 12 H Oxygen (O): 2 (from the ester group) = 2 O The resulting chemical formula is C11H12O2. which matches option D. ANSWER: D |
| Timber | Based on the structural information, the degree of unsaturation (DoU) is calculated first. An aromatic ring contributes 4 DoU. An ester group (C=O) contributes 1 DoU. A vinyl group (C=C) contributes 1 DoU. Total required DoU = 4 + 1 + 1 = 6. Next, we calculate the DoU for each option: A) C11H14O2: DoU = 5 B) C12H12O2: DoU = 7 C) C12H14O2: DoU = 6 D) C11H12O2: DoU = 6 Only options C and D have the correct DoU of 6. To decide between them, we analyze the ¹H NMR data. A di-substituted benzene ring has 4 H, the vinyl group has 2 H, and two methyl groups have 6 H (2 × 3 H). Total H = 4 (aromatic) + 2 (vinyl) + 6 (methyls) = 12 H. Comparing this to the remaining options, only C11H12O2 has 12 hydrogens. A possible isomer that fits this data is methyl 4-(prop-1-en-1-yl)benzoate. ANSWER: D |




Table 7: One case from GPQA-Diamond benchmark.
The vanilla Instruct model lacks the relevant domain knowledge

| Question | ChIP-seq on a PFA-fixed sample with an antibody to the IKAROS transcription factor in human B cells followed by next-generation sequencing and standard quality control, alignment and peak-calling steps produced ChIP peaks that disappeared when PFA+DSG fixation was used. Where are we most likely to find such disappearing peaks?A) At repeats B) In the introns of large genes C) At active promoters and enhancers D) At random locations in the genome |
| --- | --- |
| Answer | C |
| Instruct | The key observation is that IKAROS ChIP-seq peaks, detected with standard PFA fixation, disappear when a second, more stringent crosslinker, DSG, is added. This suggests the binding captured by PFA alone was not stable or specific. The disappearance of these peaks under the more rigorous PFA+DSG condition indicates they were likely weak, transient, or artifactual interactions. Such non-specific binding is not characteristic of functional regulatory elements like active promoters or enhancers but is more likely to occur at random locations across the genome. ANSWER: D |
| Timber-L | The key observation is that ChIP-seq peaks for the transcription factor IKAROS, found using standard PFA fixation, disappeared when the protocol was altered to use PFA+DSG. This suggests the detected protein-DNA interactions are sensitive to the specific crosslinking chemistry. IKAROS is known to functionally bind at active promoters and enhancers to regulate genes. The conclusion is that these disappearing peaks are located precisely at these functional sites. The dynamic chromatin environment at these active regions may be more susceptible to disruption or alteration by the different crosslinking properties of DSG, leading to the loss of the signal. ANSWER: C |
| Timber | The disappearance of IKAROS ChIP-seq peaks when switching from PFA to the more extensive PFA+DSG fixation method indicates that the detection of this binding is highly sensitive to the crosslinking chemistry. IKAROS is a transcription factor known to function at specific, dynamic regulatory regions. The conclusion is that these disappearing peaks are located at its expected sites of action: active promoters and enhancers. These functionally important areas are likely more susceptible to having their epitopes masked or their interactions disrupted by the harsher, more extensive crosslinking of PFA+DSG. ANSWER: C |




Table 8: 
One case from the GPQA-Diamond benchmark.
Both Timber-L and Timber reason with mathematical formulas, while the vanilla Insturct model does not.

| Question | An intelligent civilization in the Large Magellanic Cloud has engineered an extraordinary spacecraft capable of traveling at a substantial fraction of the speed of light. The average lifetime of these aliens is roughly 150 solar years. Now, having Earth as their destination in mind, they are determined to travel with this spacecraft at a constant speed of 0.99999987 c, where c is the speed of light. Approximately, how long will it take for their 22 years old astronaut (from the point of view of the astronaut) to reach the Earth using this incredibly fast spacecraft? A) 81 years B) 72 years C) The astronaut will die before reaching to the Earth. D) 77 years |
| --- | --- |
| Answer | A |
| Instruct | According to the theory of special relativity, due to time dilation, time passes more slowly for the traveling astronaut than for an observer on Earth. The core of the problem is to determine if the astronaut survives the trip. Time experienced by astronaut: 22 years. Astronaut’s initial age: 22 years. Astronaut’s age upon arrival: 22 + 22 = 44 years . Average lifespan of the alien species: 150 years. Since the astronaut’s age upon arrival (44) is well within the average lifespan (150), the astronaut will survive and reach Earth. This conclusion directly contradicts option (C). Furthermore, the question asks for the travel time from the astronaut’s perspective, which is given as 22 years, but this is not an option. The time elapsed on Earth is calculated to be over 43,000 years, also not an option. The premises of the question and the provided answer choices are inconsistent. Based on the physical analysis, the statement in option (C) is factually incorrect. ANSWER: C |
| Timber-L | This problem is solved using the principles of time dilation from special relativity. A critical piece of information, the distance of the journey, is missing. The solution assumes the trip is from the Large Magellanic Cloud to Earth, approximately 163,000 light-years . Calculate Earth Time (tt): First, we determine the travel time from an Earth observer’s perspective. t=distance/velocity≈163,000​ light-years/c≈163,000​ yearst=\text{distance}/\text{velocity}\approx 163,000\text{ light-years}/c\approx 163,000\text{ years}. Calculate the Time Dilation Factor (γ\gamma): Next, we find the Lorentz factor for the spacecraft’s velocity (v=0.99999987​cv=0.99999987c). γ=1/1−v2/c2≈1961\gamma=1/\sqrt{1-v^{2}/c^{2}}\approx 1961. Calculate Astronaut’s Time (t0t\_{0}): Finally, we find the time experienced by the astronaut by dividing the Earth time by the dilation factor. t0=t/γ≈163,000​ years/1961≈83​y​e​a​r​st\_{0}=t/\gamma\approx 163,000\text{ years}/1961\approx 83years. The astronaut’s age upon arrival would be 22 + 83 = 105 years, which is within their 150-year lifespan, so they survive. The calculated journey time of approximately 83 years is closest to option A. ANSWER: A |
| Timber | This problem is solved using special relativity , specifically length contraction . To find the travel time from the astronaut’s point of view, we must first calculate how the distance to Earth appears to shrink for them. The solution assumes a travel distance of 160,000 light-years . Calculate the Lorentz Factor (γ\gamma) : For a speed of v=0.99999987​cv=0.99999987c, the time dilation and length contraction factor is calculated. γ=1/1−v2/c2≈1961\gamma=1/\sqrt{1-v^{2}/c^{2}}\approx 1961 Calculate the Contracted Distance (L′L^{\prime}) : From the astronaut’s perspective, the immense distance is contracted by the Lorentz factor. L′=Proper Distanceγ≈160,000​ light-years1961≈81.6​ light-yearsL^{\prime}=\frac{\text{Proper Distance}}{\gamma}\approx\frac{160,000\text{ light-years}}{1961}\approx 81.6\text{ light-years}. Calculate the Astronaut’s Travel Time (t′t^{\prime}) : The time for the astronaut is the contracted distance divided by their velocity (which is nearly the speed of light, cc). t′=L′v≈81.6​ light-yearsc≈81.6​ yearst^{\prime}=\frac{L^{\prime}}{v}\approx\frac{81.6\text{ light-years}}{c}\approx 81.6\text{ years} The journey takes about 81.6 years for the astronaut. Since they have 128 years of life remaining (150 - 22), they will easily survive. This result is closest to option A. ANSWER: A |
