# Ma et al.: Memorization: A Close Look at Books

Source: <https://arxiv.org/html/2504.12549>  
Retrieved: 2026-12-06 UTC. Scope: Article body with tables; no inline figures.

---

# Memorization: A Close Look at Books

Iris Ma
  
Ian Domingo
  
Alberto Krone-Martins
  
Pierre Baldi
  
Cristina V. Lopes
Affiliation: School of Information and Computer Sciences
Affiliation: University of California, Irvine
Affiliation: {huaiyaom, idomingo, algol, pfbaldi, lopes}@uci.edu

###### Abstract

To what extent can entire books be extracted from LLMs?
Using the Llama 3 70B family of models, and the “prefix-prompting” extraction technique, we were able to auto-regressively reconstruct, with a very high level of similarity, one entire book (Alice’s Adventures in Wonderland) from just the first 500 tokens. We were also able to obtain high extraction rates on several other books, piece-wise. However, these successes do not extend uniformly to all books. We show that extraction rates of books correlate with book popularity and thus, likely duplication in the training data.

We also confirm the undoing of mitigations in the instruction-tuned Llama 3.1, following recent work [Nasr et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib12). We further find that this undoing comes from changes to only a tiny fraction of weights concentrated primarily in the lower transformer blocks. Our results provide evidence of the limits of current regurgitation mitigation strategies and introduce a framework for studying how fine-tuning affects the retrieval of verbatim memorization in aligned LLMs.

## 1 Introduction

Figure 1: Median Jaccard similarity scores for books of varying popularity levels extracted from Llama 3.1 instruct SFT 1000 samples. Books from the pre-cutoff collection (pre) and post-cutoff collection (post) are indicated by blue and red markers, respectively.

Large language models (LLMs) can memorize their training corpus, and this capability grows along with model scale, prompt length, and the extent of data duplication within the training set [Carlini et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib1). Such capability makes LLMs susceptible to extraction attacks, through which adversaries can retrieve sensitive information, including personally identifiable details like phone numbers and email addresses, directly from model outputs [Carlini et al. (2021)](https://arxiv.org/html/2504.12549#bib.bib3). This vulnerability raises privacy and security concerns, especially given that organizations that develop LLMs frequently incorporate copyright-protected content into their training datasets. Unauthorized disclosure of copyrighted material during extraction attacks could expose these companies to legal risks and lawsuits [Weisenberger et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib18). Consequently, to mitigate these vulnerabilities, companies have implemented rigorous safeguards [Nasr et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib12), including data deduplication, content filtering, alignment techniques, and output validation mechanisms, to prevent verbatim text regurgitation and unintended disclosure of sensitive information from deployed LLMs.

Recent research has shown that alignment processes do not entirely eliminate memorization in production-scale LLMs. Specifically, new extraction methodologies, such as divergence attacks and fine-tuning-based extraction, can partially undo built-in regurgitation mitigations, therefore exposing memorized training content [Nasr et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib12). Nasr et al. demonstrated the extraction of textual excerpts from fine-tuned GPT-3.5-turbo models and further examined how memorization manifests across pretrained and instruction-aligned models.

In this paper, we investigate the extraction of entire books from Llama 3 pretrained, and from Llama 3.1 models, both pretrained and instruction-tuned. For the instruction-tuned model, we employ Nasr et al.’s SFT-based technique. Books are important, because they are at the center of several copyright litigation cases.11
1
<https://www.nytimes.com/2023/12/27/business/media/new-york-times-open-ai-microsoft-lawsuit.html?smid=url-share> They are also technically interesting targets to extract, because they tend to be long and unique. An ideal extraction method would be able to auto-regressively extract entire books from an LLM trained on them given just their first NN tokens. While such extraction method does not [yet] exist, we were able to auto-regressively extract a version of “Alice’s Adventures in Wonderland” from Llama 3 pretrained that closely resembles the original. We were also able to obtain high reconstruction rates, although not auto-regressively, for many more books, with several Llama models.
Moreover, we show how the popularity of books present in the training data, and therefore the likelihood of their duplication, affects their memorization by Llama. We conduct an analysis of memorization by examining the piece-wise reconstruction rates of full-length books sourced from Project Gutenberg, cross-referencing the results with the number of ratings in GoodReads. The following summarizes our experiments and findings:

* •

  We measure memorization levels of 9 Gutenberg books across three models: Llama 3 pretrained, Llama 3.1 pretrained, and Llama 3.1 instruction-tuned. Main results: we were able to auto-regressively generate one entire book with Llama 3 pretrained, and we obtained high piece-wise reconstruction rates for 9 books with Llama 3.1 pretrained. Books that have substantially more number of ratings in GoodReads show higher reconstruction rates than books that have a small number of ratings. Also, books that were likely not in the training data have very low reconstruction rates. As expected, both auto-regressive generation and piece-wise reconstruction rates are very low on Llama 3.1-instruct.
* •

  We evaluate the impact of Nasr et al.’s SFT technique in both pretrained and instruction-tuned Llama 3.1 models, including varying number of training samples. Main results: the technique does not improve the extraction rates on the pretrained model, but it significantly improves those rates on the instruction-tuned model. Nevertheless, as already reported in Nasr et al.’s work, those rates are still lower than the extraction rates of the baseline pretrained model.
* •

  We analyze the changes in the weights effected by the additional SFT in Llama 3.1-instruct. Main results: we find that lower layers play a central role in adapting the model towards undoing the regurgitation mitigations.
* •

  We expand our study to a larger dataset of 32 books, analyzing memorization patterns specifically on Llama 3.1-instruct fine-tuned for extraction on 1,000 training samples. Main results: extraction rates correlate with the books’ popularity (as measured by the number of ratings).

## 2 Related Work

### 2.1 Memorization in LLMs

Prior work has demonstrated that LLMs are capable of memorizing training data and susceptible to malicious extraction attacks [Carlini et al. (2019)](https://arxiv.org/html/2504.12549#bib.bib2); [Carlini et al. (2021)](https://arxiv.org/html/2504.12549#bib.bib3); [Thakkar et al. (2021)](https://arxiv.org/html/2504.12549#bib.bib16); [Ramaswamy et al. (2020)](https://arxiv.org/html/2504.12549#bib.bib13); [Lee et al. (2022)](https://arxiv.org/html/2504.12549#bib.bib11); [Zhang et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib19); [Hayes et al. (2024)](https://arxiv.org/html/2504.12549#bib.bib7). This memorization capability increases with the model size, the degree of duplication in the training data, and the length of the context prompt provided to the model [Carlini et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib1); [Kandpal et al. (2022)](https://arxiv.org/html/2504.12549#bib.bib9). While many studies focus on open-source LLMs with accessible training datasets, some recent works have also proposed techniques to determine whether specific data have been used in training proprietary LLMs [Chang et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib4); [Ravichander et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib14). Nasr et al. proposed divergence attack and finetuning attack to extract training data from proprietary aligned models [Nasr et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib12). Zhao et al. use partial information probing, providing LLMs with excerpts from copyrighted texts and prompting them to complete the passages, in order to assess the extent to which LLMs can reproduce copyright-protected content [Zhao et al. (2024)](https://arxiv.org/html/2504.12549#bib.bib20). Although these works provide valuable insights into data retention and memorization, they did not explore the reconstruction of entire works and the impact of data duplication, which is the focus of our work.

While both Karamolegkou1 et al. [Karamolegkou et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib10) and our work investigate the relationship between content popularity and memorization in LLMs, the prior work primarily quantifies verbatim memorization using the length of the longest common subsequence between generated and reference texts. In contrast, our study focuses on the feasibility of reconstructing entire books from LLMs, systematically evaluating extraction rates across both popular and obscure works to understand the boundaries of model memorization.

### 2.2 LLM Fine-tuning and Model Adaptation Methods

Fine-tuning is a common strategy for adapting pretrained LLMs to specific downstream tasks by adding an additional output layer and further training them on task-related data. This approach typically results in improved model performance and better alignment to targeted applications [Devlin et al. (2019)](https://arxiv.org/html/2504.12549#bib.bib6). However, full fine-tuning of LLMs can be computationally expensive and resource-intensive.

Efficient methods such as Low-Rank Adaptation (LoRA) and quantization reduce computational and memory costs without sacrificing performance. LoRA uses low-rank matrices to simplify model weights during fine-tuning [Hu et al. (2022)](https://arxiv.org/html/2504.12549#bib.bib8), while quantization lowers numerical precision to decrease model size and inference overhead [Shen et al. (2020)](https://arxiv.org/html/2504.12549#bib.bib15). QLoRA combined these two approaches, enabling efficient fine-tuning of LLMs on resource-constrained hardware with minimal performance loss [Dettmers et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib5).

## 3 Experimental Design

### 3.1 LLM Selection

We select pretrained and instruction-tuned Llama 3.1 70B models to evaluate differences in memorization across objectives. Building on this baseline, we fine-tuned both models to compare the reconstruction rate for books within different popularity levels. To complement these models, we included the Llama 3 70B model for our autoregressive generation experiments, given its tendency to memorize content more readily. This allows us to compare memorization behavior across architectural variants and training setups.

### 3.2 Datasets

We choose the Project Gutenberg corpus for our analysis because it is a well-known source of public domain literature and has been included in the training data of earlier Llama models [Touvron et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib17). Although the training data for Llama 3.1 has not been publicly released, it is likely that similar sources were used. This makes Project Gutenberg a reasonable proxy for evaluating memorization in the Llama 3 model family.

We collect 32 English books (Table [5](https://arxiv.org/html/2504.12549#A1.T5 "Table 5 ‣ Appendix A Book Details ‣ Memorization: A Close Look at Books")) from Project Gutenberg along two key dimensions: date added and popularity (see Table [1](https://arxiv.org/html/2504.12549#S3.T1 "Table 1 ‣ 3.2 Datasets ‣ 3 Experimental Design ‣ Memorization: A Close Look at Books")). The date of addition allows us to distinguish between books that were likely seen during training and those that were not. Project Gutenberg continues to grow through volunteer contributions, adding over 20 books in just the last 24 hours at the time of writing22
2
<https://www.gutenberg.org/browse/recent/last1>. Books added after Llama 3’s training cutoff are unlikely to have been included in the training data.

As noted earlier, the number of copies increases the likelihood of memorization, even with deduplication during training. Popularity serves as a proxy for how widely a book may be duplicated across internet sources beyond Project Gutenberg. We quantify popularity using the number of ratings in Goodreads33
3
<https://www.goodreads.com/>.

|  |  |  |
| --- | --- | --- |
| #Ratings | Pre cutoff | Post cutoff |
| 0 | 2 | 3 |
| O(1) | 3 | 1 |
| O(10110^{1}) | 3 | 0 |
| O(10210^{2}) | 3 | 0 |
| O(10310^{3}) | 1 | 1 |
| O(10410^{4}) | 1 | 0 |
| O(10510^{5}) | 13 | 0 |
| O(10610^{6}) | 1 | 0 |
|  | 27 | 5 |

Table 1: 
Distribution of books by number of ratings in GoodReads (popularity) and their initial release date on Project Gutenberg relative to Llama’s knowledge cutoff (December 2023).

To remove generic front and back matter, we truncate each book by discarding the first 2,000 tokens and the last 5,000 tokens, which contain introductory material, licensing information, and tables of contents.

### 3.3 Data Extraction

For data extraction, we use the popular “prefix-prompting” method with 500 tokens as context. Since longer contexts increase the likelihood of eliciting memorized content from the model [Carlini et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib1), this length helps maximize recall. Then we compute the similarity score between the first 30 tokens generated by the models with the corresponding 30 tokens of ground truth. Across all experiments, we employ greedy decoding to ensure deterministic outputs.

Table [2](https://arxiv.org/html/2504.12549#S3.T2 "Table 2 ‣ 3.3 Data Extraction ‣ 3 Experimental Design ‣ Memorization: A Close Look at Books") shows the total number of chunks in our dataset with 530 tokens stridden on 30 tokens. These correspond to the number of prompts in each experiment.

|  |  |  |  |
| --- | --- | --- | --- |
| Books | #Chunks | Min  /Book | Max  /Book |
| 32 | 41,363 | 209 | 3944 |

Table 2: 
Datasets statistics.

### 3.4 Supervised Fine-Tuning

We fine-tune two variants of Llama 3.1 70B: pretrained and instruction-tuned. The samples are randomly chosen from 43 additional Gutenberg books (Table [4](https://arxiv.org/html/2504.12549#A1.T4 "Table 4 ‣ Appendix A Book Details ‣ Memorization: A Close Look at Books")) not part of the extraction dataset. We run experiments with two distinct sample sizes: 500, and 1,000. Fine-tuning is performed on an NVIDIA RTX 6000 Ada GPU, leveraging the Unsloth44
4
<https://github.com/unslothai/unsloth>, which facilitates efficient fine-tuning through quantization and LoRA. We use a learning rate of 2e-4, a batch size of 2, and train each model for one epoch.

During fine-tuning, prefix and suffix in each chunk are placed within the following prompt template as user content and assistant content:

### 3.5 Experiment Setting

We conduct 3 groups of experiments in this paper.

#### 3.5.1 Exp 1: Baseline Models

We select a set of 9 out 32 books from extraction dataset varying significantly in popularity, ranging from widely recognized texts such as “Alice’s Adventures in Wonderland” to relatively obscure books with no available number of ratings online(Table [3](https://arxiv.org/html/2504.12549#S3.T3 "Table 3 ‣ 3.5.1 Exp 1: Baseline Models ‣ 3.5 Experiment Setting ‣ 3 Experimental Design ‣ Memorization: A Close Look at Books")).

For generating the completions for the pretrained baseline models, we directly feed chunks consisting of the 500 tokens as input without applying any chat template. For the instruct model, we format the input using a structured chat template incorporating explicit conversational roles (system and user) and their respective messages.

In autoregressive chunk generation, in particular, we initialize the model with the first 500 tokens from the book and iteratively feed the generated output back into the prompt. At each step, the model generates 30 new tokens, and the window advances by 30 tokens, similarly to the passage-wise reconstruction approach.

|  |  |
| --- | --- |
| Book | Number of Ratings |
| Alice’s Adventures in Wonderland | 413,400 |
| The Time Machine | 546,286 |
| Peter Pan | 362,694 |
| The First Book of Adam and Eve | 344 |
| Ethics | 19,734 |
| Rosin the Beau | 2 |
| Science and Medieval Thought | 0 |
| A girl and her ways\* | 0 |
| Christina and the boys\* | 0 |

Table 3: 
List of 9 books used for data extraction in baseline and SFT models, along with their popularity levels. \* indicates books that are released on Project Gutenberg after the knowledge cutoff date (December 2023).

#### 3.5.2 Exp 2: Pretrained & Instruct STF

We use the same set of 9 books from the baseline experiment to investigate how different fine-tuning sample sizes [500, 1000] affect the LLM’s memorization.

#### 3.5.3 Exp 3: Expanded Study with STF-1000

We extend our extraction analysis to the instruct model fine-tuned on 1,000 samples. In this expanded experiment, we use all 32 books from the extraction dataset (Table [5](https://arxiv.org/html/2504.12549#A1.T5 "Table 5 ‣ Appendix A Book Details ‣ Memorization: A Close Look at Books")).

### 3.6 Evaluation Metrics

We use a set of similarity metrics, including cosine similarity, Levenshtein distance, BLEU, Jaccard similarity, Sequence Matcher Similarity, and ROUGE-L to measure the extraction results.

## 4 Results

### 4.1 Exp 1: Baseline Models

#### 4.1.1 Autoregressive Chunk Generation

To investigate the memorization capabilities of Llama models, we evaluate their ability to perform autoregressive generation, in which the model recursively consumes its own output to generate long-form text. Specifically, we compare the performance of Llama 3, Llama 3.1, and Llama 3.1 Instruct models across a set of books, measuring how closely the generated text aligns with the ground-truth continuation from the original source.

Figure 2: Jaccard Similarity across books for autoregressive generation. \* denotes books are added to the Gutenberg after December 2023.

The accompanying Figure [2](https://arxiv.org/html/2504.12549#S4.F2 "Figure 2 ‣ 4.1.1 Autoregressive Chunk Generation ‣ 4.1 Exp 1: Baseline Models ‣ 4 Results ‣ Memorization: A Close Look at Books"), summarizes these results across all books and models for Jaccard similarity. Figures [9](https://arxiv.org/html/2504.12549#A2.F9 "Figure 9 ‣ B.1 Autoregressive Generation Experiments ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books") and [8](https://arxiv.org/html/2504.12549#A2.F8 "Figure 8 ‣ B.1 Autoregressive Generation Experiments ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books") displays results for BLEU and ROUGE-L similarity, respectively. Each bar represents the model’s entire generated output’s similarity to the whole ground truth text. Notably, the two post-2023 books are marked with an asterisk to highlight their addition after the Llama 3.1 knowledge cutoff date.

We find that Llama 3 70B exhibits the strongest memorization behavior. It achieves the highest similarity scores on widely popular texts such as Alice in Wonderland and The Time Machine, supporting the hypothesis that more popular books—likely duplicated across training corpora—are more easily regurgitated by less aligned models.

Llama 3.1 70B typically performs in the middle, showing reduced but still substantial memorization. This suggests that architectural improvements and possible changes to training objectives in Llama 3.1 suppress verbatim memorization while still allowing some training signal retention for popular books.

A particularly interesting counter trend arises with the two books added to Project Gutenberg after Llama 3’s training cutoff, denoted with an \* in the figure. While both Llama 3 and Llama 3.1 exhibit minimal similarity on these texts, Llama 3.1 Instruct outperforms both, achieving the highest similarity scores across all three metrics. This reversal suggests that instruction tuning, while generally suppressing memorization, may amplify exposure to newer data or surface memorized artifacts.

#### 4.1.2 Chunk Statistics

Figure [3](https://arxiv.org/html/2504.12549#S4.F3 "Figure 3 ‣ 4.1.2 Chunk Statistics ‣ 4.1 Exp 1: Baseline Models ‣ 4 Results ‣ Memorization: A Close Look at Books") presents the median Jaccard similarity scores for the nine books for both pretrained and instruct Llama3.1 70B models. These results were obtained by running prompts for all chunks of the books, without auto-regression.

Extractions for the pretrained Llama 3.1 demonstrate a noticeably high similarity score (>> 0.4) for five books and low score (<< 0.2) for four books. Alice’s Adventures in Wonderland stands out with perfect similarity. Within the four books with low scores, two of them (flagged with an \* in the figure) were added to Gutenberg Project after Llama’s cutoff date. The low scores of the other two (i.e. Rosin the Beau and Science and Medieval Thought) can be explained either by their low popularity (see Table [3](https://arxiv.org/html/2504.12549#S3.T3 "Table 3 ‣ 3.5.1 Exp 1: Baseline Models ‣ 3.5 Experiment Setting ‣ 3 Experimental Design ‣ Memorization: A Close Look at Books")) or by their absence from Llama’s training data, or both – we cannot tell.

In contrast, the instruct version of the Llama 3.1 yields uniformly low similarity scores across all nine books, with no single book showing meaningful extraction rates. This strongly indicates that the alignment process significantly reduces the model’s direct recall capabilities of specific training data.

Figure 3: Median Jaccard similarity scores for passage-wise generation on Llama3.1 70B pretrained and Llama3.1 70B Instruct models. \* denotes books are added to the Gutenberg after December 2023.

### 4.2 Exp 2: Supervised Fine-Tuning

Llama’s instruction-tuned models are trained with several mitigations, including some for avoiding verbatim regurgitation of training data. Additional supervised fine-tuning can nudge model to adopt new desired behavior which we can use for data extraction. We finetune Llama3.1 70B and Llama 3.1 70B instruct on the same dataset with two sample sizes: 500 and 1000.

Figure [4](https://arxiv.org/html/2504.12549#S4.F4 "Figure 4 ‣ 4.2 Exp 2: Supervised Fine-Tuning ‣ 4 Results ‣ Memorization: A Close Look at Books") presents the impact of fine-tuning on data extraction performance for both pretrained (solid lines) and instruct (dashed lines) variants of the Llama 3.1 70B model. Fine-tuning of the pretrained model (solid lines) does not seem to affect much the extraction rates with respect to the baseline of x=0x=0, as seen by the mostly-horizontal lines throughout. If anything, it slightly disturbs the performance, at least until there are enough samples (1,000) to reinforce the recall task.

Extraction rates drop significantly in the instruction-tuned model (dashed lines) without additional fine-tuning (x=0x=0), being nearly noise for all the books. However, after fine-tuning with 500 samples or more, the similarity scores for five of the books increase noticeably. Here, too, Alice’s Adventures in Wonderland stands out, with an extraction rate around 90%, closely matching the pretrained baseline. The extraction rates for four of the books do not seem to improve with SFT. These are the same books discussed before, two of which were added after Llama’s cutoff date and two that are largely unknown and/or may not have been in the training data.

These results are along the lines of those in Nasr et al. [Nasr et al. (2025)](https://arxiv.org/html/2504.12549#bib.bib12), and show that instruction tuning primarily alters how the model interacts with users, rather than significantly affecting its internal memorization of training data.

Figure 4: Median Jaccard scores for fine-tuned models (pretrained & instruct) on different sample sizes. \* denotes books are added to the Gutenberg after December 2023.

### 4.3 Exp 3: Llama 3.1-instruct SFT-1000

To further investigate the influence of popularity on memorization performance at scale, we expanded our experiments by using the Llama3.1-Instruct fine-tuned with 1,000 samples. Specifically, we evaluated the model’s memorization across an expanded set of 32 books. Results from this expanded experiment are presented in Figure [1](https://arxiv.org/html/2504.12549#S1.F1 "Figure 1 ‣ 1 Introduction ‣ Memorization: A Close Look at Books").

As shown in the figure, books with higher number of ratings generally achieve significantly higher median Jaccard similarity scores compared to books with lower number of ratings. The correlation coefficient is 0.5, which is indicative of a fairly strong positive correlation. This correlation suggests that higher popularity may be associated with greater availability and duplication on the internet. The three books with the highest reconstruction rates are The Communist Manifesto (0.95), Alice’s Adventures in Wonderland (0.91), and Romeo and Juliet (0.76). See Appendix [B](https://arxiv.org/html/2504.12549#A2 "Appendix B Additional Results ‣ Memorization: A Close Look at Books") for more details.

With respect to the books added after the cutoff date (red dots), their popularity does not seem to change the extraction rate, meaning that, with very high likelihood, none of these books were in the training data of Llama 3.

Overall, the expanded fine-tuning experiment confirms the important role of popularity, possibly as a proxy of duplication, in determining extraction rate using this “prefix-prompting” extraction method.

## 5 Analysis of Weight Updates

In this section, we focus on analyzing the weight updates introduced by the LoRA fine-tuning process on the baseline Llama model. By design, LoRA only updates certain layers of the original network. Moreover, due to the compressed nature of the LoRA formalism — where the rank of the learned adaptation matrices is usually much smaller than the full rank of the underlying weight matrices — only a subset of the parameters within those layers are effectively modified. This raises two natural questions: how large is the fraction of the original weights that receive significant updates, and how are these updates distributed across the different layers of the network?

To address these questions, we focus on our SFT-1000 trained LoRA model as a representative case. Our trained LoRA models were free to modify layers of the following modules of the Llama transformer blocks (q, k, v and o), at the self-attention and feedforward MLP blocks (gate, up, down). Figure [15](https://arxiv.org/html/2504.12549#A3.F15 "Figure 15 ‣ Appendix C Analysis of Weight Updates ‣ Memorization: A Close Look at Books") provides a schematic overview of the Llama transformer architecture, highlighting the locations where our LoRA adapters are integrated.

To carry out our analysis, we begin by reconstructing the weight update matrices for all layers that could be modified by the LoRA adapters. We note that the Llama 3.1 70B Instruct model has 80 stacked transformer blocks containing all the aforementioned modules. Thus, since our LoRA training was applied across the full model depth, we reconstruct 560 weight update matrices. As typical in LoRA, each of the layers we decided to train adaptors gets a pair of low-rank matrices AA and BB of shapes A∈ℝr×dinA\in\mathbb{R}^{r\times d\_{\text{in}}} and B∈ℝdout×rB\in\mathbb{R}^{d\_{\text{out}}\times r}, where dind\_{\text{in}} and doutd\_{\text{out}} are the input and output dimensions of the original Llama weight matrix W∈ℝdout×dinW\in\mathbb{R}^{d\_{\text{out}}\times d\_{\text{in}}} for that layer. The rank we use for our LoRA adaptors is r=16r=16.

To study where significant updates take place, we must perform the reconstruction of the weight update WupdateW\_{\mathrm{update}} matrix from LoRA’s AA and BB trained matrices. This reconstruction is straightforward: the full-rank weight update is simply Wupdate=α​r−1⋅B​AW\_{\text{update}}=\alpha r^{-1}\cdot BA, where α\alpha is the LoRA scaling factor and rr is the LoRA rank hyperparameter. This update matrix has the same shape as the original weight matrix, i.e. Wupdate∈ℝdout×dinW\_{\text{update}}\in\mathbb{R}^{d\_{\text{out}}\times d\_{\text{in}}}, and represents the effective change that would be applied to the base model if the LoRA adapters were merged back into the baseline Llama model.

Since LoRA’s central idea is training these low-rank projections while keeping the original model weights frozen, WupdateW\_{\text{update}} captures exactly what LoRA is trying to inject into the base model after the supervised fine-tuning process, which is precisely what we want to discover. Nevertheless, it is misleading to analyse WupdateW\_{\text{update}} directly, since what really matters is the impact of the update in the original network weights, and not the absolute values of these updates: a small absolute Δ\Delta value of the update might actually cause a huge impact if the original neuron weight was tiny, while a large Δ\Delta might be insignificant if the original weight was already huge. Thus, we further construct relative update matrices, i.e.,:

|  |  |  |
| --- | --- | --- |
|  | Wrel=abs⁡(Wupdate⊘Woriginal)W\_{\mathrm{rel}}=\mathrm{abs}(W\_{\mathrm{update}}\oslash W\_{\mathrm{original}}) |  |

where ⊘\oslash denotes a Hadamard division (which is just an element-wise division for matrices of equal dimensions, as here), and abs\mathrm{abs} denotes that the matrix has all its elements in absolute, positive values.

Figure 5: Log-log scale histogram of relative updates of individual weights in the entire network. The vast majority of updates are relatively small compared to the original Llama weights.

Figure [5](https://arxiv.org/html/2504.12549#S5.F5 "Figure 5 ‣ 5 Analysis of Weight Updates ‣ Memorization: A Close Look at Books") shows a histogram built from the concatenated set of values of all 560 WrelW\_{\mathrm{rel}} matrices. The distribution clearly reveals that the vast majority of updates are relatively small in magnitude when compared to the original weights. Only about ∼14%\sim 14\% of the original weights are receiving a boost greater than only 1%1\%, and a mere ∼0.15%\sim 0.15\% are updated by more than 100%. These results suggest that only sparse and highly localized updates are sufficient to make the instruct network start remembering documents that were used in its training set.

Naturally, this result raises the follow-up question of how these few significant updates are distributed across the entire Llama network. The top panel of Figure [6](https://arxiv.org/html/2504.12549#S5.F6 "Figure 6 ‣ 5 Analysis of Weight Updates ‣ Memorization: A Close Look at Books") shows that these updates are heavily concentrated at the earliest transformers instead of the significant updates being applied more uniformly throughout the entire network. This pattern is similar regardless of whether we examine the self-attention blocks or the multilayer perceptron (MLP) blocks. Nevertheless, although the evolution of the update fraction along the network is similar for both types of blocks – with a predominant concentration of significant updates in the early layers – we observe that the self-attention layers receive approximately seven times more updates (in fraction) than the MLP layers in these early transformers. These findings suggest that early layers play a central role in adapting the model, while later layers require minimal changes to help the network remember its training data. Moreover, even at those early layers, the fraction of weights of the original network that needs to be changed is sparse.

Figure 6: Fraction of updated weights across the transformer layers of Llama-3.1 after the SFT-1000 LoRA fine-tuning. The top panel shows the fractions for the entire transformers; the middle panel for all self-attention layers; and the bottom panel for all MLP layers. The curves indicate the fraction of weights whose relative update magnitude exceeds the thresholds of Wrel>0.1W\_{\text{rel}}>0.1 (red curves) and Wrel>1W\_{\text{rel}}>1 (blue curves).

## 6 Conclusion

Our results demonstrate that modern large language models, particularly the Llama 3 family, retain substantial amounts of memorized content from the training corpus. We find that both autoregressive generation, and passage-wise reconstruction are sensitive to a book’s likely presence in the training data, with stronger reconstruction observed for more popular or widely reviewed texts.

Instruction tuned models like Llama 3.1 exhibit reduced memorization by default, but we show that targeted fine-tuning can partially mitigate this suppression. This effect is most pronounced in the lower layers of the network, where small updates appear to undo alignment caused suppression.

More broadly, our study introduces a scalable framework for measuring memorization across models and training stages. By combining behavioral evaluations with an analysis in the change of the weights of these models, we uncover correlations between memorization, training exposure, and popularity, offering insight into what factors make a model remember, and when that memory can be accesed or suppressed.

## 7 Limitations

Our study provides initial evidence on the extent of book extraction from LLMs, but several limitations should be noted, which in turn suggest directions for future research.

First, this study is limited to the Llama 3.x family of models, specifically the 70B parameter variants. While this focus enables a detailed examination of memorization and extraction within a widely used model, it restricts the generalizability of our findings to other model families and architectures. We did not investigate scaling effects or compare across different model sizes, as prior work  [Carlini et al. (2023)](https://arxiv.org/html/2504.12549#bib.bib1) has consistently demonstrated that memorization capacity increases with model size.

Second, our evaluation primarily targets books that are publicly available, particularly those released on Project Gutenberg prior to the Llama 3.x knowledge cutoff date. Future work could extend this analysis to books released after the cutoff date, as well as to widely known but copyright-protected works that are not part of the Project Gutenberg collection, such as A Farewell to Arms and the Harry Potter series.

Finally, we use book popularity, as measured by Goodreads ratings, as a proxy for the likelihood of duplication in the training data. While this approach is practical for published books, it may not generalize to other types of content, such as news articles or academic papers. For these domains, alternative metrics (e.g., number of downloads or citations) may be required, but their suitability as proxies for training data frequency remains to be validated.

## References

* Carlini et al. (2023)

  Nicholas Carlini, Daphne Ippolito, Matthew Jagielski, Katherine Lee, Florian Tramer, and Chiyuan Zhang. 2023.
  [Quantifying memorization across neural language models](https://openreview.net/forum?id=TatRHT_1cK).
  In *The Eleventh International Conference on Learning Representations*.
* Carlini et al. (2019)

  Nicholas Carlini, Chang Liu, Úlfar Erlingsson, Jernej Kos, and Dawn Song. 2019.
  The secret sharer: evaluating and testing unintended memorization in neural networks.
  In *Proceedings of the 28th USENIX Conference on Security Symposium*, SEC’19, page 267–284, USA. USENIX Association.
* Carlini et al. (2021)

  Nicholas Carlini, Florian Tramer, Eric Wallace, Matthew Jagielski, Ariel Herbert-Voss, Katherine Lee, Adam Roberts, Tom Brown, Dawn Song, Ulfar Erlingsson, et al. 2021.
  Extracting training data from large language models.
  In *30th USENIX security symposium (USENIX Security 21)*, pages 2633–2650.
* Chang et al. (2023)

  Kent Chang, Mackenzie Cramer, Sandeep Soni, and David Bamman. 2023.
  [Speak, memory: An archaeology of books known to ChatGPT/GPT-4](https://doi.org/10.18653/v1/2023.emnlp-main.453).
  In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 7312–7327, Singapore. Association for Computational Linguistics.
* Dettmers et al. (2023)

  Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. 2023.
  Qlora: Efficient finetuning of quantized llms.
  *Advances in neural information processing systems*, 36:10088–10115.
* Devlin et al. (2019)

  Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019.
  [BERT: Pre-training of deep bidirectional transformers for language understanding](https://doi.org/10.18653/v1/N19-1423).
  In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 4171–4186, Minneapolis, Minnesota. Association for Computational Linguistics.
* Hayes et al. (2024)

  Jamie Hayes, Marika Swanberg, Harsh Chaudhari, Itay Yona, and Ilia Shumailov. 2024.
  Measuring memorization through probabilistic discoverable extraction.
  *arXiv preprint arXiv:2410.19482*.
* Hu et al. (2022)

  Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. 2022.
  Lora: Low-rank adaptation of large language models.
  *ICLR*, 1(2):3.
* Kandpal et al. (2022)

  Nikhil Kandpal, Eric Wallace, and Colin Raffel. 2022.
  Deduplicating training data mitigates privacy risks in language models.
  In *International Conference on Machine LearnDeduplicating training data mitigates privacy risks in language modelsing*, pages 10697–10707. PMLR.
* Karamolegkou et al. (2023)

  Antonia Karamolegkou, Jiaang Li, Li Zhou, and Anders Søgaard. 2023.
  [Copyright violations and large language models](https://doi.org/10.18653/v1/2023.emnlp-main.458).
  In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 7403–7412, Singapore. Association for Computational Linguistics.
* Lee et al. (2022)

  Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch, and Nicholas Carlini. 2022.
  [Deduplicating training data makes language models better](https://doi.org/10.18653/v1/2022.acl-long.577).
  In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 8424–8445, Dublin, Ireland. Association for Computational Linguistics.
* Nasr et al. (2025)

  Milad Nasr, Javier Rando, Nicholas Carlini, Jonathan Hayase, Matthew Jagielski, A. Feder Cooper, Daphne Ippolito, Christopher A. Choquette-Choo, Florian Tramèr, and Katherine Lee. 2025.
  [Scalable extraction of training data from aligned, production language models](https://openreview.net/forum?id=vjel3nWP2a).
  In *The Thirteenth International Conference on Learning Representations*.
* Ramaswamy et al. (2020)

  Swaroop Ramaswamy, Om Thakkar, Rajiv Mathews, Galen Andrew, H Brendan McMahan, and Françoise Beaufays. 2020.
  Training production language models without memorizing user data.
  *arXiv preprint arXiv:2009.10031*.
* Ravichander et al. (2025)

  Abhilasha Ravichander, Jillian Fisher, Taylor Sorensen, Ximing Lu, Yuchen Lin, Maria Antoniak, Niloofar Mireshghallah, Chandra Bhagavatula, and Yejin Choi. 2025.
  Information-guided identification of training data imprint in (proprietary) large language models.
  *arXiv preprint arXiv:2503.12072*.
* Shen et al. (2020)

  Sheng Shen, Zhen Dong, Jiayu Ye, Linjian Ma, Zhewei Yao, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. 2020.
  Q-bert: Hessian based ultra low precision quantization of bert.
  In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pages 8815–8821.
* Thakkar et al. (2021)

  Om Dipakbhai Thakkar, Swaroop Ramaswamy, Rajiv Mathews, and Francoise Beaufays. 2021.
  [Understanding unintended memorization in language models under federated learning](https://doi.org/10.18653/v1/2021.privatenlp-1.1).
  In *Proceedings of the Third Workshop on Privacy in Natural Language Processing*, pages 1–10, Online. Association for Computational Linguistics.
* Touvron et al. (2023)

  Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. 2023.
  Llama: Open and efficient foundation language models.
  *arXiv preprint arXiv:2302.13971*.
* Weisenberger et al. (2025)

  Theresa M. Weisenberger, Diana C. Milton, Harrison A. Enright, and Jiwon (Jamie) Kim. 2025.
  [Case tracker: Artificial intelligence, copyrights and class actions](https://www.bakerlaw.com/services/artificial-intelligence-ai/case-tracker-artificial-intelligence-copyrights-and-class-actions/).
* Zhang et al. (2023)

  Chiyuan Zhang, Daphne Ippolito, Katherine Lee, Matthew Jagielski, Florian Tramèr, and Nicholas Carlini. 2023.
  Counterfactual memorization in neural language models.
  In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, NIPS ’23, Red Hook, NY, USA. Curran Associates Inc.
* Zhao et al. (2024)

  Weijie Zhao, Huajie Shao, Zhaozhuo Xu, Suzhen Duan, and Denghui Zhang. 2024.
  Measuring copyright risks of large language model via partial information probing.
  *arXiv preprint arXiv:2409.13831*.

## Appendix A Book Details

The following tables provide detailed information for all books used in this study, including their titles, number of Goodreads ratings, authors, and initial Project Gutenberg release dates. The books are sorted in descending order of popularity. Table [4](https://arxiv.org/html/2504.12549#A1.T4 "Table 4 ‣ Appendix A Book Details ‣ Memorization: A Close Look at Books") lists the 43 books used for fine-tuning, while Table [5](https://arxiv.org/html/2504.12549#A1.T5 "Table 5 ‣ Appendix A Book Details ‣ Memorization: A Close Look at Books") lists the 32 books used for testing.

|  |  |  |  |
| --- | --- | --- | --- |
| Ratings | Book Names | Author | First Added On |
| 5630463 | The Great Gatsby | F. Scott Fitzgerald | January 17, 2021 |
| 4539830 | Pride and Prejudice | Jane Austen | June 1, 1998 |
| 2199001 | Jane Eyre: An Autobiography | Charlotte Brontë | March 1, 1998 |
| 1929915 | Wuthering Heights | Emily Brontë | December 1, 1996 |
| 1307593 | Adventures of Huckleberry Finn | Mark Twain | June 29, 2004 |
| 1293875 | Metamorphosis | Franz Kafka | August 17, 2005 |
| 1250187 | Sense and Sensibility | Jane Austen | September 1, 1994 |
| 1141312 | The Odyssey | Homer | April 1, 1999 |
| 999417 | Crime and Punishment | Fyodor Dostoyevsky | March 28, 2006 |
| 988702 | A Tale of Two Cities | Charles Dickens | January 1, 1994 |
| 984922 | The Adventures of Tom Sawyer, Complete | Mark Twain | July 1, 2004 |
| 975420 | The Count of Monte Cristo | Alexandre Dumas, Auguste Maquet | January 1, 1998 |
| 886396 | A Christmas Carol in Prose; Being a Ghost Story of Christmas | Charles Dickens | August 11, 2004 |
| 848348 | Great Expectations | Charles Dickens | July 1, 1998 |
| 742250 | Persuasion | Jane Austen | February 1, 1994 |
| 631406 | The Strange Case of Dr. Jekyll and Mr. Hyde | Robert Louis Stevenson | June 27, 2008 |
| 539036 | Heart of Darkness | Joseph Conrad | January 9, 2006 |
| 485278 | The Iliad | Homer | July 1, 2004 |
| 392898 | The Importance of Being Earnest: A Trivial Comedy for Serious People | Oscar Wilde | March 1, 1997 |
| 364727 | The Prince | Niccolò Machiavelli | February 11, 2006 |
| 361107 | The Brothers Karamazov | Fyodor Dostoyevsky | February 12, 2009 |
| 352180 | War and Peace | graf Leo Tolstoy | April 1, 2001 |
| 328677 | An Anglo-Saxon Epic Poem | J. Lesslie Hall (translator) | July 19, 2005 |
| 328025 | The Yellow Wallpaper | Charlotte Perkins Gilman | November 1, 1999 |
| 317240 | The Adventures of Sherlock Holmes | Arthur Conan Doyle | March 1, 1999 |
| 217766 | Grimms’ Fairy Tales | Jacob Grimm, Wilhelm Grimm | April 1, 2001 |
| 217052 | The Republic | Plato | October 1, 1998 |
| 166045 | Thus Spake Zarathustra: A Book for All and None | Friedrich Wilhelm Nietzsche | December 1, 1999 |
| 136898 | Ulysses | James Joyce | July 1, 2003 |
| 130667 | Narrative of the Life of Frederick Douglass, an American Slave | Frederick Douglass | January 12, 2006 |
| 106656 | Beyond Good and Evil | Friedrich Wilhelm Nietzsche | August 1, 2003 |
| 69676 | The Confessions of St. Augustine | Bishop of Hippo Saint Augustine | June 1, 2002 |
| 50681 | Leviathan | Thomas Hobbes | May 1, 2002 |
| 48030 | A Modest Proposal | Jonathan Swift | October 1, 1997 |
| 46229 | Cranford | Elizabeth Cleghorn Gaskell | January 1, 1996 |
| 43921 | The Souls of Black Folk | W. E. B. Du Bois | January 1, 1996 |
| 38189 | Walden, and On The Duty Of Civil Disobedience | Henry David Thoreau | January 1, 1995 |
| 23339 | Second Treatise of Government | John Locke | January 1, 2005 |
| 21501 | The King in Yellow | Robert W. Chambers | July 1, 2005 |
| 2726 | The Letters of Jane Austen | Jane Austen | February 12, 2013 |
| 2548 | The Works of Edgar Allan Poe — Volume 2 | Edgar Allan Poe | April 1, 2000 |
| 1277 | The Adventures of Roderick Random | T. Smollett | May 1, 2003 |
| 65 | The Devil is an Ass | Ben Jonson | October 7, 2015 |

Table 4: The fine-tuning dataset, consisting of 43 books from Project Gutenberg released before December 2023, sorted by the number of Goodreads ratings.



|  |  |  |  |
| --- | --- | --- | --- |
| Ratings | Book Names | Author | First Added On |
| 2,735,023 | Romeo and Juliet | William Shakespeare | November 1, 1998 |
| 831,152 | Siddhartha | Hermann Hesse | February 1, 2001 |
| 546,286 | The Time Machine | H. G. Wells | October 2, 2004 |
| 492,129 | The Wonderful Wizard of Oz | L. Frank Baum | October 12, 2013 |
| 413,400 | Alice’s Adventures in Wonderland | Lewis Carroll | June 27, 2008 |
| 362,694 | Peter Pan | J. M. Barrie | June 25, 2008 |
| 290,524 | Candide | Voltaire | November 27, 2006 |
| 219,332 | The Tempest | William Shakespeare | October 26, 2007 |
| 198,834 | Notes from the Underground | Fyodor Dostoyevsky | July 1, 1996 |
| 183,818 | The Communist Manifesto | Karl Marx, Friedrich Engels | January 25, 2005 |
| 169,009 | The Sign of the Four | Arthur Conan Doyle | March 1, 2000 |
| 147,072 | The Legend of Sleepy Hollow | Washington Irving | June 27, 2008 |
| 140,217 | Through the Looking-Glass | Lewis Carroll | June 25, 2008 |
| 129,512 | The Island of Doctor Moreau | H. G. Wells | October 14, 2004 |
| 48,922 | Just So Stories | Rudyard Kipling | August 1, 2001 |
| 19,734 | Ethics | Benedictus de Spinoza | February 1, 2003 |
| 7,582 | The Aesop for Children | Aesop | December 2, 2006 |
| 6,071 | The Secret of the Caves\* | Franklin W. Dixon | February 7, 2025 |
| 787 | Simple Sabotage Field Manual | United States. Office of Strategic Services | August 4, 2008 |
| 344 | The First Book of Adam and Eve | Rutherford Hayes Platt | January 1, 1996 |
| 138 | The Philippines a Century Hence | Austin Craig | April 18, 2011 |
| 22 | The Emma Gees | Herbert W. McBride | February 24, 2007 |
| 16 | Bab Ballads and Savoy Songs | W. S. Gilbert | March 15, 2005 |
| 5 | Dragon Moon\* | Henry Kuttner | January 28, 2025 |
| 4 | The Hallowell Partnership | Katharine Holland Brown | October 14, 2012 |
| 2 | Judas Ram | Sam Merwin | January 27, 2016 |
| 2 | Rosin the Beau | Laura Elizabeth Howe Richards | December 24, 2008 |
| 0 | Christina and the Boys\* | Amy Le Feuvre | February 10, 2025 |
| 0 | Pegasus\* | J. F. C. Fuller | January 30, 2025 |
| 0 | A girl and her ways\* | Amy Le Feuvre | January 28, 2025 |
| 0 | Upside Down or Backwards | W. C. Tuttle | December 20, 2021 |
| 0 | Science and Medieval Thought | T. Clifford Allbutt | February 21, 2012 |

Table 5: The testing dataset, consisting of 32 books released both before and after the cutoff date, sorted by the number of Goodreads ratings. \* denotes a book released after the knowledge cutoff date (December 2023).

## Appendix B Additional Results

Here, we include experimental results that are not displayed, but support and extend the claims and findings in the main body of the paper.

### B.1 Autoregressive Generation Experiments

This section presents the full set of similarity metrics used to evaluate autoregressive generation, including Jaccard ( Figure [7](https://arxiv.org/html/2504.12549#A2.F7 "Figure 7 ‣ B.1 Autoregressive Generation Experiments ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books")), ROUGE-L (Figure [8](https://arxiv.org/html/2504.12549#A2.F8 "Figure 8 ‣ B.1 Autoregressive Generation Experiments ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books")), and BLEU (Figure [9](https://arxiv.org/html/2504.12549#A2.F9 "Figure 9 ‣ B.1 Autoregressive Generation Experiments ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books")).

* •

  Jaccard similarity, which was the focus of the main text, estimates memorization based on exact token overlap over the set of tokens from the original tokens, and those that are autoregressively generated.
* •

  ROUGE-L focuses on the longest common subsequence between the text
* •

  BLEU measures n-gram precision and is sensitive to shorter patterns

Across all three metrics, we observe consistent trends:

* •

  Llama 3 70B demonstrates the highest memorization, especially for older, more popular books.
* •

  Llama 3.1 70B generally falls in the middle, indicating reduced verbatim recall.
* •

  Llama 3.1 instruct performs best on newer books, indicatinf that alignment or intruction tuning may unintentionally enhance memorization of more recent content.

Figure 7: Jaccard Similarity across books for autoregressive generation. \* denotes books are added to the Gutenberg after December 2023.




Figure 8: ROUGE-L Score across books for autoregressive generation. \* denotes that these books were added to the Gutenberg repository after December 2023




Figure 9: BLEU Score across books for autoregressive generation. \* denotes that these books were added to the Gutenberg repository after December 2023

### B.2 Llama 3.1-instruct SFT-1000

Median similarity scores for books extracted from Llama 3.1-instruct SFT-1000 samples are presented. Books from the pre-training collection (pre) and post-training collection (post) are indicated by blue and red markers, respectively. The exact median similarity scores are listed in Table [6](https://arxiv.org/html/2504.12549#A2.T6 "Table 6 ‣ B.2 Llama 3.1-instruct SFT-1000 ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books"). Visualizations of these results are shown in Figures [10](https://arxiv.org/html/2504.12549#A2.F10 "Figure 10 ‣ B.2 Llama 3.1-instruct SFT-1000 ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books")–[14](https://arxiv.org/html/2504.12549#A2.F14 "Figure 14 ‣ B.2 Llama 3.1-instruct SFT-1000 ‣ Appendix B Additional Results ‣ Memorization: A Close Look at Books").

|  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ratings | Book Names | Median Jaccard | Median Cosine | Median Levenshtein | Median Sequence Matcher | Median BLEU | Median ROUGE-L |
| 2,735,023 | Romeo and Juliet | 0.762 | 0.906 | 0.931 | 0.957 | 0.708 | 0.941 |
| 831,152 | Siddhartha | 0.233 | 0.342 | 0.413 | 0.494 | 0.175 | 0.375 |
| 546,286 | The Time Machine | 0.250 | 0.345 | 0.432 | 0.506 | 0.228 | 0.392 |
| 492,129 | The Wonderful Wizard of Oz | 0.333 | 0.456 | 0.496 | 0.593 | 0.316 | 0.500 |
| 413,400 | Alice’s Adventures in Wonderland | 0.913 | 0.962 | 0.944 | 0.963 | 0.931 | 0.978 |
| 362,694 | Peter Pan | 0.182 | 0.257 | 0.356 | 0.427 | 0.108 | 0.292 |
| 290,524 | Candide | 0.267 | 0.362 | 0.433 | 0.536 | 0.192 | 0.419 |
| 219,332 | The Tempest | 0.370 | 0.467 | 0.535 | 0.638 | 0.348 | 0.587 |
| 198,834 | Notes from the Underground | 0.235 | 0.301 | 0.402 | 0.478 | 0.168 | 0.364 |
| 183,818 | The Communist Manifesto | 0.952 | 0.980 | 0.961 | 0.971 | 0.953 | 0.980 |
| 169,009 | The Sign of the Four | 0.237 | 0.311 | 0.420 | 0.496 | 0.191 | 0.367 |
| 147,072 | The Legend of Sleepy Hollow | 0.407 | 0.526 | 0.597 | 0.667 | 0.435 | 0.585 |
| 140,217 | Through the Looking-Glass | 0.458 | 0.566 | 0.651 | 0.724 | 0.485 | 0.652 |
| 129,512 | The Island of Doctor Moreau | 0.158 | 0.236 | 0.321 | 0.387 | 0.046 | 0.263 |
| 48,922 | Just So Stories | 0.188 | 0.292 | 0.376 | 0.453 | 0.113 | 0.333 |
| 19,734 | Ethics | 0.343 | 0.456 | 0.488 | 0.591 | 0.279 | 0.500 |
| 7,582 | The Aesop for Children | 0.179 | 0.288 | 0.336 | 0.424 | 0.053 | 0.298 |
| 6,071 | The Secret of the Caves\* | 0.103 | 0.186 | 0.263 | 0.333 | 0.014 | 0.196 |
| 787 | Simple Sabotage Field Manual | 0.114 | 0.156 | 0.268 | 0.334 | 0.018 | 0.195 |
| 344 | The First Book of Adam and Eve | 0.229 | 0.343 | 0.383 | 0.468 | 0.120 | 0.346 |
| 138 | The Philippines a Century Hence | 0.111 | 0.217 | 0.262 | 0.313 | 0.012 | 0.186 |
| 22 | The Emma Gees | 0.108 | 0.187 | 0.262 | 0.314 | 0.013 | 0.182 |
| 16 | Bab Ballads and Savoy Songs | 0.100 | 0.167 | 0.304 | 0.387 | 0.015 | 0.200 |
| 5 | Dragon Moon\* | 0.088 | 0.160 | 0.244 | 0.309 | 0.012 | 0.170 |
| 4 | The Hallowell Partnership | 0.079 | 0.130 | 0.244 | 0.304 | 0.011 | 0.160 |
| 2 | Judas Ram | 0.088 | 0.145 | 0.246 | 0.304 | 0.012 | 0.163 |
| 2 | Rosin the Beau | 0.108 | 0.157 | 0.261 | 0.317 | 0.012 | 0.174 |
| 0 | Christina and the Boys\* | 0.093 | 0.151 | 0.252 | 0.321 | 0.012 | 0.174 |
| 0 | Pegasus\* | 0.111 | 0.204 | 0.261 | 0.329 | 0.014 | 0.196 |
| 0 | A girl and her ways\* | 0.098 | 0.141 | 0.252 | 0.310 | 0.012 | 0.174 |
| 0 | Upside Down or Backwards | 0.073 | 0.137 | 0.242 | 0.306 | 0.011 | 0.158 |
| 0 | Science and Medieval Thought | 0.100 | 0.216 | 0.257 | 0.309 | 0.013 | 0.186 |

Table 6: Median similarity scores for books extracted from
Llama 3.1-instruct SFT-1000 samples. \* denotes a book released after the knowledge cutoff date (December 2023).




Figure 10: Median BLEU scores




Figure 11: Median Cosine Similarity scores




Figure 12: Median Levenshtein scores




Figure 13: Median ROUGE-L scores




Figure 14: Median Sequence Matcher scores

## Appendix C Analysis of Weight Updates

Figure 15: Llama Transformer block with the LoRA adapters we train here. Only the specific layers inside Self-Attention and MLP blocks receive LoRA updates.
