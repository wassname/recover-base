# What other experiments actually recovered
<!-- Draft: Pi/OpenAI, from Sol 6.2's search of LessWrong, arXiv, GitHub, Hugging Face and archival sources. -->

**An earlier attempt at the same task.** `devngho`'s [Phi-3 Mini 4K model card](https://huggingface.co/devngho/phi-3-mini-4k-base) (June 2024) says: “Finetuned from microsoft/Phi-3-mini-4k-instruct on fineweb-edu (about 150,000 samples).” Compute: “TPU v4-32, took ~12 hours.” The card compares continuations against unchanged Phi-3 Instruct and GPT-3.5 Turbo Instruct, **not** a true Phi-3 base. In one example the author notes, “The model's response is still instruct-following, it just doesn't use the <|assistant|> token.” The [later Phi-3 release](https://huggingface.co/devngho/phi-3-mini-4k-back-to-base) used preference training (ORPO); it isn't a second FineWeb replication.

**A genuine base/chat comparison.** Chen-An Li and Hung-Yi Lee, [*Examining Forgetting in Continual Pre-training of Aligned Large Language Models*](https://arxiv.org/html/2401.03129) (2024; [authors' code](https://github.com/lca0503/Llama_tw)), continued training Llama-2-7B-Chat on one billion Traditional Chinese tokens. Tables 1–2 show why testing one behavior is not enough:

| Measured on generated text | Real base | Chat | Chat after continued pretraining |
|---|---:|---:|---:|
| Chinese output on Chinese prompts | 79.45% | 0.95% | 83.50% |
| Repeated 4-grams on English prompts (rep-4) | 0.843 | 0.080 | 0.137 |

Language choice passed the base value, while English repetition stayed closer to chat. This was a language-adaptation experiment, not a general-text loss comparison or a test of hidden loyalties.

**Recovery on a narrower task.** Ma et al., [*Memorization: A Close Look at Books*, §4.2](https://arxiv.org/html/2504.12549#S4.SS2) (2025), compared additional training on Llama 3.1 Instruct against an actual pretrained checkpoint. Recall improved, but the authors write that the rates were “still lower than the extraction rates of the baseline pretrained model.” A recognizable passage is not evidence that the entire distribution was restored.

**Spectral editing with the answer available.** Wu et al., [*Timber*](https://arxiv.org/html/2509.23595) (2025; [code](https://github.com/wutaiqiang/Timber)), “partially revert Instruct towards the paired Base model” by decomposing the *known* weight difference. This isn't a spectral penalty fitted on FineWeb and cannot run as described when the base weights are unavailable. The search did not establish a published use of such a penalty in Morris's setting.

**Persistence under a different training procedure.** [*Sleeper Agents*](https://www.anthropic.com/research/sleeper-agents-training-deceptive-llms-that-persist-through-safety-training) tested safety training, not raw web-text training. [*Persistent Pre-training Poisoning of LLMs*, §4.2 and Fig. 7](https://arxiv.org/html/2410.13722#S4.SS2) found some induced product preferences persisted through supervised fine-tuning and preference optimization. Neither result establishes that Morris-style recovery removes, or preserves, a covert preference. Measure that preference directly before and after recovery.

On [LessWrong](https://www.lesswrong.com/posts/JpzKhDhSxE5sgREYu/ai-129-comically-unconstitutional) the relevant roundup points back to Morris, not to an independent run. Likewise, a [GGUF converter's card](https://huggingface.co/deltanym/gpt-oss-20b-base-Q6_K-GGUF) calls its artifact a conversion of his checkpoint, not a replication. None of these comparisons tests a constitutional graft trained on a recovered base or the removal of an existing secret loyalty.
