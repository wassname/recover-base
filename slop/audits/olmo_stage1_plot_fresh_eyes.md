# Fresh-eyes reading of docs/results/olmo-stage1-curve-wikitext_test.png (2026-12-09)
<!-- Subagent `delegate`, model openai-codex/gpt-6.2-sol, given only the PNG path and asked to explain it; reply copied verbatim. Run 81f50233-52c4-4af7-a161-2b80720450c5. -->

Prompt: "Fresh-eyes check of a chart. Read the image ... Without any other context, explain in under 200 words: (1) what the chart measures, (2) what the three lines show relative to each other, (3) what the dashed and dotted reference lines mean, (4) the single main takeaway. Then list anything confusing or misleading ..."

Reply (verbatim):

> **What it measures.** On WikiText test, the panels show how much of the gap from OLMo 3 7B Instruct to the stage-1 checkpoint is closed by training on Dolma 3: output-distribution KL on the left, hidden-state distance on the right. Instruct starts at 0%; matching stage 1 would be 100%.
>
> **What the lines show.** Plain fine-tuning and the two L2 variants converge to nearly the same scores. The 10% shrink variant leads early, especially on KL, but finishes slightly behind plain fine-tuning on KL.
>
> **References.** Dashed lines show how much of the same gap the released base (after mid-training) closes: about 63% KL and 33% hidden-state. The dotted line shows untrained Instruct at temperature 1.2: about 15% KL closure. No dotted reference is shown for hidden states.
>
> **Takeaway.** Fine-tuning closes about half the KL gap but only one-sixth of the hidden-state gap. Neither L2 variant improves the endpoint, and all three trail the released base.
>
> **Confusing or misleading**
> - The untrained point is plotted at \(10^5\) on a log axis, so the connecting segment looks like measured progress from 100,000 targets.
> - "Stage 1," "targets," and "% shrink" are undefined. The shared legend appears only on the left.
> - Without uncertainty bars, small differences are hard to interpret.

Matches the intended reading. Changes made after it (commit 'stage-1 plot: Instruct as its own marker, legends'): Instruct is a separate × marker, not joined to the curve; x label "(log scale)"; legend on both panels; "stage 1" is defined in the title ("pre-trained base (stage 1)") and "% shrink" in docs/olmo-recovery.md. No error bars: one seed per setting.
