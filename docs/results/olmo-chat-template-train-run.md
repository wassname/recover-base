# Adding the Instruct chat template to half of Dolma training: stopped before chat evaluation

Through 3.43M targets there was no apparent plain-text cost on the live monitor. Whether assistant behavior changed on real questions is **unknown**: wassname asked to stop to save money before the scoring phase. These are validation readings from 10 WikiText windows and 16 held-out Dolma chunks, not the full WikiText test scores.

| At 3.43M document targets | WikiText KL gap closed to stage 1 | Dolma NLL ↓ | Trunk distance to stage 1 ↓ | lm_head distance ↓ |
|:--|--:|--:|--:|--:|
| Mixed template, full fine-tuning | 53.7% | 2.6824 | 1.0000 | 1.0051 |
| Plain Dolma, full fine-tuning | 53.6% | 2.6813 | 1.0000 | 1.0052 |

At 0.98M both closed 55.3%. At 3,433,165 targets the mixed model's KL was 0.511706 nats, versus 1.1053 for unchanged Instruct: `1 − 0.511706 / 1.1053 = 53.70%`. Relative weight distance is 1 for unchanged Instruct. A tenth of a percentage point on this monitor does not establish superiority or equivalence.

**Method.** Starting from OLMo 3 7B Instruct, trained all weights on Dolma 3 with the original seed (717), four source rows per step, 50-step warmup to 1e−5 then constant, no penalty. Two rows per step were unchanged. For the other two, each document fragment within the packed row became its own Instruct chat, split at a random token into user and assistant turns. Only originally supervised content tokens contributed to its loss, not wrappers or EOS. Before launch, the first 1,000 wrapped rows were checked against their original token IDs; the tiny CPU model completed training and scoring.

**Missing measurements.** The plan was first-answer-token KL on 24 No Robots test questions and the five standard greedy chat demos at 1M and 4M, plus full WikiText KL and hidden-state scores. None were scored. Step 123 reached 1,005,706 targets, but its checkpoint was on the worker's temporary disk; only `timing.tsv`, `monitor.tsv` and `run.md` persisted. No 4M checkpoint. Do not interpret this as evidence of removal or retention of assistant behavior.

**Provenance.** Training code `0457eda`; Modal launcher `3feb011`; app `ap-5zGhalXoGC9e8ZqxZT79zY` stopped at 09:24:52 UTC, zero tasks. Raw mixed log: `outputs/olmo/run-full-lr1e-05-const-to-stage1-4M-shuf-mixed-chat/run.md`; matched plain log: `docs/results/olmo-stage1-run.md`, train monitor. No public release.

<!-- Drafted by Pi/OpenAI. -->
