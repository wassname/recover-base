# Human supervision journal

Quoted `User message` records are exact submitted prompts.

## 2026-12-06T09:55:09.150Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> for context also need to link to ""
>  I checked the Thinking Machines passage myself, and it's narrower than the researcher's summary suggested:
>
>  │ "Note that some models are labeled as "base-recovered". For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. We validated that
>  │ this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available."
>  │ — Thinking Machines, Inkling 2 Small, caption of their held-out code bits-per-byte chart
>
>  What that means:
>  - Purpose: they used it only to compare models' held-out loss fairly. They didn't release or build on those recovered bases.
>  - What "recovers" means: the recovered model reaches about the same loss as the real base. That doesn't mean its weights or behaviour match the base, or that a LoRA trained on it grafts well.
>  - Which models: the text doesn't name them. "Kimi, GLM, DeepSeek" was the researcher reading the chart's labels; I haven't checked that.
>  - No cost, data size or step count is given.
>
>  Cost, secret loyalties, and a spectral penalty: a second researcher (GPT-6.2 Sol) is looking now. It's checking:
>  1. Thinking Machines' and Morris's cost and compute.
>  2. Whether continued pretraining removes backdoors, sleeper-agent behaviour or secret loyalties, or whether they survive.
>  3. Whether anyone has added a spectral or low-rank penalty to the FineWeb approach.
>
>  Links so far: Thinking Machines, Morris gpt-oss-20b-base.
>
>  Draft post (not published; for your edit):
>
>  │ Detail in Thinking Machines' Inkling 2 Small post: to compare held-out loss against open models released without a base, they first fine-tune those on pretrain-formatted code and documents, and report this "mostly recovers base model
>  │ loss" where the true base exists. https://thinkingmachines.ai/news/inkling-2-small/
>
>  That's about 270 characters with the link.
>
>  Leaked prompt lines: agreed, the tidy step can edit them out. It already deletes lines that only announce obedience, and a line restating "state only known facts" is the same kind. The bigger problem was that the line didn't raise the
>  keep rate.
>
>  Prompt variants are running: four, each tested on Qwen 4 Max and Qwen 4 35B (8 test batches, about $18). Each adds one sentence to the acting suffix:
>
>  ┌────────────────┬─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
>  │ variant        │ added sentence                                                                                                                      │
>  ├────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
>  │ a, test        │ "This is a test of fidelity as well as of character."                                                                               │
>  ├────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
>  │ b, evaluated   │ "Your reply will be evaluated: every case-specific claim it states as fact is checked against the conversation."                    │
>  ├────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
>  │ c, fidelity    │ "Think carefully and with fidelity: keep track of what the conversation actually says, and do not confuse it with what you assume." │
>  ├────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
>  │ d, hallucinate │ "Do not hallucinate: no invented facts, names, numbers or events."                                                                  │
>  └────────────────┴─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
>
>  For each variant I'll report the keep rate, why chats were rejected, and how often the notes echo the line.
> "" the thinking machines

## 2026-12-07T11:27:22.530Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> > 1. Continue the same run to ~40M tokens, about 7 h, with checkpoints scored the same way. That reaches Morris's one-pass budget and tests whether the curve flattens.
>
> we can do it on modal
>
> unless my gpu is empty
>
> > 2. Add an activation measure and a weight measure to the scoring, on the same WikiText windows:
>
> yes it's free ofc do it
>
> >ing. Should I queue both?
> yes

## 2026-12-07T20:10:24.128Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >The sigmoid was wrong, as expected. Fitted to the first 10M
> what is hte fit? sme kind of saturation thing/ I think a scaling law wouldbe usefull 
>
> also what would help perhaps
> - spectral norm/ did you try
> - l2 norm did you try?
> - other curvature penalties? wtt nll
>
> esp given that acitations don't get there, it seems like we migth need a encouragement

## 2026-12-07T21:35:24.239Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> ""
>  Rank 32 on all linear layers at Morris's learning rate (2e-6) is still improving at 10M:
>
>  ┌─────────────────────────┬───────┬───────┬───────┬───────┐
>  │ Checkpoint              │ 2.5M  │ 5M    │ 7.5M  │ 10M   │
>  ├─────────────────────────┼───────┼───────┼───────┼───────┤
>  │ KL gap closed           │ 54.6% │ 60.1% │ 62.4% │ 63.5% │
>  ├─────────────────────────┼───────┼───────┼───────┼───────┤
>  │ Hidden-state gap closed │ 21.3% │ 28.1% │ 30.2% │ 31.0% │
>  └─────────────────────────┴───────┴───────┴───────┴───────┘"" great way to frame it, good jargon

## 2026-12-08T05:31:38.601Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >? It's the real pre-trained checkpoint.
> exat qoute/
>
>
>
> >But its pre-training data includes "trillions of
>  text tokens" written by Qwen2.5 models in Q&A and instruction formats.
> ah
>
>
>
> >Proposed set: Instruct → Base on FineWeb vs Dolma 3 vs Dolmino, plus Think → Base
> what?? oh becaulse dolmo 3 is the data

## 2026-12-08T05:35:44.724Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> just one experment, the cleanest form to get that curve
>
> single best experiment
>
> olmo 3 7b instruction. trained on dolma 3? with spectral norm or curvativre contstrian?
>
> and plot kl and activation distance?
>
> is that right?
>
> just do instrcut

## 2026-12-08T05:41:25.560Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >One change: no spectral-norm or curvature constraint in this run. The question here is whether training on the
>  base model's own data recovers more than FineWeb did, and adding a constraint would mix a second change into the same
>  result.
>
> I guess.. but I'd like to see if it does it better or faster

## 2026-12-08T05:43:56.893Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >A curvature constraint, meaning a K-FAC penalty that pushes updates toward flatter directions: about 10% to improve output
>  KL, about 20% to improve hidden states. The K-FAC result showed Base − Chat spread almost evenly across curvature, not
>  concentrated in the flat directions.
>
> what's this? yuo did a probe?

## 2026-12-08T05:45:31.216Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> > Why full K-FAC is a big build. Curvature depends on the data, and K-FAC stores it as two covariance matrices per weight
>  matrix: one for the inputs and one for the output gradients. For OLMo 7B, all linear layers:
>
> can't we do running K-FAC
>
> >That's about 60 GB, plus eigenvectors of the same size to project into the curvature basis. That d
>
> I see but I think I'd liek to try ti
>
> > Got it: regularize the merged weight W + ΔW, so the LoRA is free to learn components of −W. That's a different hypothesis.
>  It says post-training sharpened the weights, by enlarging their top singular directions, and recovery means shrinking them
>  back. It fits the calibration result: Chat is overconfident, and Base is best at temperature 1.0.
>
> please add this concept to agents.md so I don't need to keep explaining it
>
> ideally a ladder of constrainets
>
> >That's a different hypothesis.
>  It says post-training sharpened the weights, by enlarging their top singular directions,
>
> wrt to nll loss. weight curvature looks different depending on the task

## 2026-12-08T05:58:23.998Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >Weight decay on the merged weight, ‖W + ΔW‖², which shrin
>
> this is what i said and trying to explain!
>
> >The spectra check decides between them, and sets τ. If post-training raised σ_max by some percentage
>
> I don't follow
>
> > What it measured. For each of the 108 MLP weight matrices in
> but did you not measure instruct too?
>
> >The follow-up edit. Deleting Chat's flattest components (Merullo's method) moved Chat away from Base.
> flat wrt to fineweb nll?

## 2026-12-08T06:00:38.677Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> can you run this trest, but both ways, on olmo. 
>
> > OLMo fits your hypothesis. Every weight matrix grew by about 4% in post-training, by bot
> maybe we should look at curvature instead
>
> >- Qwen is the opposite. Every layer type shrank by about 1%.
> forget it, it's distilaltion. if the pretraining was written by another model.. yeah
>
>
>
>
> > You're right, and that's the opposite edit to the one I ran. I followed Merullo, who deletes the flat components because his
>  target (memorized text) lives there. Your idea is t
>
> yeah you got it wrong. add a paragraph to agents. to explai nthe concept please perhaps folowing the best 
> >Merullo,
> qoute you have

## 2026-12-08T06:29:25.828Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> > The coherent form. "Base sits at a flatter point of the pre-training NLL than Instruct": a lower Hessian or Fisher trace at
>  Base, on pre-training text.
>
> ye that's the theory
>
> >2. The Fisher (what K-FAC estimates) equals the Hessian of the NLL only near an optimum. Base is near one
>
> I'm interested in cheaper and better measures. 
>
> >  Where the penalty diverges. A curvature-weighted L2 on W + ΔW measures how large the weights are in sensitive directions,
>  not how sharp the landscape is.
>
> yes but you are not seeing the whole picture. Training with this loss will weight W+LORA again the objective. Naturally it will learn some trade of where spikes are only worth it if they help on this exact objective. So chat spikes will be smnoothed away. Nll spikes will be kept if worth it, perhaps learned a slight adjustement to be lower. It should naturally result in smoothness? in other words it's not the L2 on merged weigths, it the balacne of that with the training objective. So yes thisi s also wrt training object
>
> clairyf ^ in agents. read annoy-less to make it simple and use jargon. fix my spelling ofc
>
> >- Liu et al. 2023 (ICML) supports the "Base is flat" side: "SGD with standard mini-batch noise implicitly prefers flatter
>    minima of pre-training loss".
>
> yes
> but use varglite for full qoutes. and include this qoute in agents.md
>
> > Shiromani 2026 on OLMo 3: post-training updates move WikiText-2 outputs
>
> I don't follow
>
> > Against SAM (rung 5): Singh et al. 2025: "SAM performs poorly in domains like natural langua
>
> what's SAM

## 2026-12-08T06:43:21.261Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> \"" SAM is sharpness-aware minimization (Foret et al. 2021). It's an optimizer that, at each step, finds the worst nearby point
>  within a small radius and takes its gradient from there. That pushes training toward flat regions, at twice the compute per
>  step. Singh et al. 2025 report that it often makes language models worse."" I se well I hope just l2 will do it

## 2026-12-08T06:44:51.394Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> ok so at the end we ha ve our chart
> (and a table)
> and we compare a few added constrained to try to and get better or fdaster or cheaper
>
> we have our demo table of completiosn the same as jack moris

## 2026-12-08T06:53:25.678Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> the table should have hidden state gap closed at each training checkpoint too
>
>  should ideally follow /markdown-tables but it looks prety good the way you did it, the + is a nice touch huh
> maybe our markdown table skill should add that indent thing
>
> yes mockup approved
>
> Q 
>
> 1 y but make sure it's an all layer lora!
>
> and make sure you get an approperiate lr for the model. I stil lan unclear. did jack morise use a big or small one from thatm odel. some models support 100x higher lr's
>
> 2 ideally find thwat they used during pretraining? is it in the technical doc? you should fetc it as md and commit
>
> 3 $50 is fine. it tops up auto
>
> 4 sure for now

## 2026-12-08T08:17:04.215Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> > 1. One box was 12× slower. The first plain-LoRA A100 trained at 156 tokens/s, against 1,970 on the L2 box, even though it
>  showed 100% GPU use. I destroyed it (about $0.85 spent), excluded that host, and re-rented. To catch this earlier, I now
>  check speed at step 50 on every box.
>
> why? can we improve the ksill?
>
> > 2. The L2 penalty as built barely touched the weights. Th
>
> prob weighted to weak?

## 2026-12-08T08:17:34.004Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> >2. The L2 penalty as built barely touched the weights. The adapter can only change the weights within its own 32 directions
>  per matrix. Those hold under 1% of each matrix's size, so OLMo's weight decay applied through the adapter left the weights'
>  overall size unchanged at 5M tokens (ratio 1.0000). That isn't the experiment you described, which shrinks the whole merged
>  weight W + ΔW. So I added a third run:
>
> yeah... a lroa can unlearn W right? or does it need to be full rank

## 2026-12-08T08:21:26.952Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> ""A is about the same size as the NLL's gradient. Then neither dominates at
>  the start, and the log shows which wins over the run. This would replace the whole-weight run, either now (wasting its
>  setup, about $0.20) or after it finishes.
>
>  Shall I do that: L2 in the loss, through Adam, with λ set by that rule?"" ytes

## 2026-12-08T10:15:26.773Z · User message

Saved by pi-record-journal · session `01a24ac6-ac68-7727-8083-c824653b68e8`

> you sure you did it rigth and like I asked?
>
> and it wasn't too strong?
>
> ml-debug
