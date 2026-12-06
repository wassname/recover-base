# Thinking Machines: Introducing Inkling 2 Small

Source: <https://thinkingmachines.ai/news/inkling-2-small/>  
Retrieved: 2026-12-06 UTC. Scope: Chart caption and chart accessibility labels.

---

Internal Code, cutoff 2026-06. Bits per byte, lower is better. Bars start at 0.19, not zero. GLM-5.3 (base-recovered): 0.2358; DeepSeek V4 Pro Base: 0.2335; GLM-5.3 Flash (base-recovered): 0.2327; DeepSeek V4.1 Flash 1017 (base-recovered): 0.2209; Inkling 2 Small (post-trained): 0.2080; Kimi K3.1 Pro (base-recovered): 0.2068; Inkling 2 Small (pre-trained): 0.2030.

Inkling 2 Small significantly outperforms other open-weight models on our primary held-out evaluation. Note that some models are labeled as “base-recovered”. For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. We validated that this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available.
