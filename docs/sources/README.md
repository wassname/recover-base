# Local source record
<!-- Curated by Pi/OpenAI. -->

These are dated Markdown snapshots of public sources, not model outputs or oracle reviews. Each file identifies its source URL and whether it contains the full text or a selected passage. Third-party pages can change. The source URLs and pinned revisions are in `scripts/archive_sources.py`.

| Question | Read locally |
|---|---|
| What did Morris claim? | [Announcement thread](morris/thread.md), [follow-up on distribution vs weights](morris/follow-up.md), [original model card](morris/model-card.md), [interview on compute](morris/compute.md) |
| Are these the right weight files? | [Archived file listing](morris/file-list.md), [copy's model card](morris/card-copy.md), [copy's shard metadata](morris/shard-comparison.md), [stock BF16 metadata](morris/stock-shards.md) |
| Which adapter fits the reported count? | [GPT-OSS config](architecture/gpt-oss-config.md), [expert tensor definitions](architecture/experts.md), [stock parameter count](architecture/stock-parameters.md) |
| What did Thinking Machines validate? | [Held-out code chart and caption](studies/inkling.md) |
| What comparisons have others made? | [Phi-3 FineWeb](studies/phi3-fineweb.md), [Phi-3 ORPO](studies/phi3-orpo.md), [Li & Lee paper](studies/forgetting.md) and [repo README](context/forgetting-code.md), [Timber paper](studies/timber.md) and [repo README](context/timber-code.md), [book memorization](studies/memorization.md) |
| Does another behavior persist? | [Sleeper Agents abstract](safety/sleeper-agents.md), [Persistent Pre-training Poisoning abstract](safety/persistent.md); these use different training procedures |
| What are the downstream applications? | [Constitutional grafting](context/constitutional-grafting.md), [Secret Loyalties sprint](context/secret-loyalties.md) |
| Which links are secondary? | [LessWrong roundup](context/lesswrong.md), [GGUF conversion](context/quantization.md) |
| What did OLMo 3 train on, and with what optimiser? | [Olmo 3 report](olmo/olmo3-report.md) (Table 35: LRs), [stage-1](olmo/pretrain-script.md) and [midtraining](olmo/midtrain-script.md) scripts (AdamW, weight decay 0.1), [base](olmo/base-card.md) and [Instruct](olmo/instruct-card.md) cards, [Dolma 3 sample](olmo/dolma3-150b.md) |
| What LoRA learning rate? | [LoRA Without Regret](olmo/lora-without-regret.md) (optimal LoRA LR is about 10x full fine-tuning) |
| What does our pilot use? | [FineWeb](pilot/fineweb.md), [Qwen3-4B](pilot/qwen-chat.md), [Qwen3-4B-Base](pilot/qwen-base.md), [A100 price listing](pilot/a100-pricing.md) |

Refresh all snapshots: `uv run --python 3.12 scripts/archive_sources.py`. Pass a source name (for example `studies/inkling`) to refresh only that file. No checkpoint files or datasets are included here.
