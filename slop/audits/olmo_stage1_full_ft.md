# Audit: full fine-tuning toward the stage-1 base, no L2 / L2 4% / L2 10% (Modal H200, 2026-12-09)
<!-- Pi/Claude, ml-debug-audit. Runs: outputs/olmo/run-full-lr1e-05-const{,-shrink0.04,-shrink0.1}-to-stage1-4M-shuf (copies in docs/results/olmo-stage1{,-shrink0.04,-shrink0.1}-run.md). -->

## Stage-1 runs: full FT closes ~55% of the KL gap to the pre-trained base by 1M targets; L2 does not improve it

Question (goal page): "see if we can recover stage1-step1413814 using dolma3 and l2 ... then give me the scaling plot". Prediction written in run.md: none for this target (the header TODO was the stale LoRA one, see finding 1); journal credence before: L2 unlikely to help.

Findings (most important first):
1. **Stale labels in the three run reports; numbers unaffected.** The header says "OLMo 3 7B Instruct -> Base" and asks "is rank-32 LoRA what caps recovery near 56% KL gap closed?" (run.md:2-5), and the TODO compares with run-plain-shuf, whose reference is the released base (run.md:29). In the demo section the `Base` lines are the released base (cached `demo-cache.json`), e.g. "Okay, the user is asking about my favorite coding language" (run.md:93), not stage 1. Evidence that every score uses stage 1: the config row "reference ("Base" in every gap) | allenai/Olmo-3-1025-7B, stage1 (373bad25)" (run.md:17), and the live line "Monitor at 0: Instruct KL to Base 1.1053 ... held-out Dolma NLL ... Base 2.3780" (run.md:36): against the released base these are 0.80 and 2.48 (earlier runs), against stage 1 they match `docs/results/olmo-base-stages.md` (stage-1 Dolma perplexity 10.93 = e^2.392 on the full held-out set). Fixed in `scripts/olmo/run_full.py` for future runs (target-specific question and TODO, title names the target); the committed copies carry a flag line. Effect on result: none.
2. **"weight decay | -0" in the no-L2 config row** (run.md:14): printing of −log(1)/x = −0.0; no decay was applied (trunk norm/W0 1.0000 at 4M, weights table). Fixed (prints 0).
3. **L2 10% fights the training objective.** SHOULD [training objective] "held-out Dolma NLL falls below Instruct's and stays down": holds for no L2 (3.037 -> 2.682) and 4% (2.689), partly violated at 10%: 2.686 at 0.98M rising to 2.718 at 4M (live table). Effect: the 10% run's late KL drop (54.6% -> 50.2%) coincides with the objective getting worse.
4. **SHOULD [decoupled decay] held**: trunk norm/W0 at 4M 1.0000 / 0.9600 / 0.9000, lm_head 0.9993 / 0.9596 / 0.9003; matches the requested 0 / 4% / 10% shrink, so the NLL barely resisted the shrink in norm. **SHOULD [Kahan bf16] held**: trunk step move at the last row 5.97e-4 / 7.70e-4 / 1.14e-3, > 0 (constant LR).
5. **Gradient clipping at 100% of steps in all three runs** (clipped column): mean grad norm 1.4-1.6 against the 1.0 clip. Adam divides out a uniform rescale, so the effect is small, but the configured LR is not exactly the effective one. Same as the earlier full-FT runs.
6. **Fisher trace of the same untrained Instruct differs across runs**: 9.55e5 (LoRA run, A100), 1.08e6 (full FT 1e-5 cosine), 1.267e6 here (H200). The probe and sampling seed are fixed, so this is hardware nondeterminism in sampled labels over 16 chunks. Treat Fisher trace differences under ~30% as noise. Side observation: stage 1's Fisher trace is 8.7e5, near Instruct's, while the released base's is 1.8e5.

Read: run.md lines 1-173 of 173 (no L2), 1-175 of 175 (each L2 run); every demo record (11 prompts x Base / Chat / Recovered) read in full in run.md lines 71-140; scores.tsv rows for chat, base and every checkpoint. No random-record sampler applies: the records are per-checkpoint KL sums, not per-example outputs.
Headline recomputed from scores.tsv (wikitext_test, T=1, 1 − KL(s490)/KL(chat)): 0.5247 / 0.5204 / 0.5023 against reported 52.5% / 52.0% / 50.2%. Base-vs-Base KL in scores.tsv = 0.0.
What ran: argv differs only in `--shrink`; config tables diffed, only the weight-decay and checkpoint-dir rows differ. Code: commit 'run_full: --target stage1|stage2|main', mounted at container start.

Causes for the headline (plateau near 55%, L2 no gain):
- 45%: the training objective plateaus: held-out Dolma 3 NLL flat at 2.68 from 1M on, against stage 1's 2.378; 4M targets at this LR cannot reach stage 1's loss. For: flat NLL and flat KL together. Against: weights moved only 1%, so more steps might continue slowly.
- 25%: LR or token budget too small: trunk ΔW/W0 0.99% at 4M vs Instruct-to-Base 26%. Test: a longer constant-LR run (the goal's planned long run).
- 15%: evaluation noise: 60 WikiText windows; differences under ~1 point between runs are not resolved.
- 10%: wrong reference loaded (bug): ruled out by finding 1's Monitor-at-0 numbers matching stage 1.
- 5%: data-order or seed effect shared by all runs.
Next: the long constant-LR run with the best L2 (none or 4%), as the goal notes plan; no fix needed before it.
