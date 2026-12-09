# Distance of each model to OLMo 3 base stages

stage1 = end of Dolma 3 pre-training; stage2 = after Dolmino mid-training; main = released base, parent of Instruct. LoRA checkpoints from `outputs/olmo/run-plain-shuf`. Gap closed is relative to Instruct (chat).

### wikitext_test

| model | targets (M) | KL to stage 1↓ | KL gap closed to stage 1↑ | hidden gap closed to stage 1↑ | KL to main↓ | KL gap closed to main↑ | hidden gap closed to main↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| stage1 | 0.00 | 0.0000 | 100.0% | 100.0% | 0.4303 | 49.2% | -20.2% | 12.35 |
| stage2 | 0.00 | 0.4351 | 62.3% | 39.0% | 0.2337 | 72.4% | 38.1% | 11.92 |
| main | 0.00 | 0.4277 | 63.0% | 33.0% | 0.0000 | 100.0% | 100.0% | 12.60 |
| chat | 0.00 | 1.1546 | 0.0% | 0.0% | 0.8472 | 0.0% | 0.0% | 26.56 |
| s123 | 1.01 | 0.5349 | 53.7% | 16.6% | 0.3723 | 56.1% | 21.1% | 16.25 |
| s490 | 4.01 | 0.5324 | 53.9% | 18.4% | 0.3809 | 55.0% | 20.9% | 16.06 |
| s2445 | 20.00 | 0.5435 | 52.9% | 16.2% | 0.4130 | 51.2% | 14.0% | 16.40 |

### dolma

| model | targets (M) | KL to stage 1↓ | KL gap closed to stage 1↑ | hidden gap closed to stage 1↑ | KL to main↓ | KL gap closed to main↑ | hidden gap closed to main↑ | perplexity↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| stage1 | 0.00 | 0.0000 | 100.0% | 100.0% | 0.2407 | 59.3% | -9.9% | 10.93 |
| stage2 | 0.00 | 0.1904 | 75.5% | 45.8% | 0.0962 | 83.7% | 49.6% | 12.17 |
| main | 0.00 | 0.2163 | 72.1% | 39.5% | 0.0000 | 100.0% | 100.0% | 12.18 |
| chat | 0.00 | 0.7760 | 0.0% | 0.0% | 0.5917 | 0.0% | 0.0% | 21.36 |
| s123 | 1.01 | 0.4134 | 46.7% | 13.1% | 0.2490 | 57.9% | 22.7% | 15.35 |
| s490 | 4.01 | 0.4110 | 47.0% | 14.4% | 0.2489 | 57.9% | 23.2% | 15.30 |
| s2445 | 20.00 | 0.4191 | 46.0% | 12.0% | 0.2596 | 56.1% | 16.8% | 15.49 |

`outputs/olmo/stages/run.md`