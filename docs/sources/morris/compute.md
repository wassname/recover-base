# VentureBeat interview (syndicated text)

Source: <https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/>  
Retrieved: 2026-12-06 UTC. Scope: Article body.

---

# Researcher turns gpt-oss-20b into a non-reasoning base model

by [Assis Ghrieb](https://tei.se/author/assis_jiji_2021/)
August 16, 2025

Share
0[Facebook](https://www.facebook.com/sharer/sharer.php?u=https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/)[Twitter](https://twitter.com/intent/tweet?text=Check%20out%20this%20article:%20Researcher%20turns%20gpt-oss-20b%20into%20a%20non-reasoning%20base%20model%20-%20https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/)[Pinterest](https://www.pinterest.com/pin/create/button/?url=https%3A%2F%2Ftei.se%2Fresearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model%2F&media=https%3A%2F%2Ftei.se%2Fwp-content%2Fuploads%2F2025%2F08%2FResearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model.png&description=Researcher+turns+gpt-oss-20b+into+a+non-reasoning+base+model)[Whatsapp](https://api.whatsapp.com/send?text=Researcher%20turns%20gpt-oss-20b%20into%20a%20non-reasoning%20base%20model %0A%0A https%3A%2F%2Ftei.se%2Fresearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model%2F)

*422*

[ad\_1]

Want smarter insights in your inbox? Sign up for our weekly newsletters to get only what matters to enterprise AI, data, and security leaders. Subscribe Now

OpenAI’s **new, powerful open weights** AI large language model (LLM) family **gpt-oss was released less than two weeks ago** under a permissive Apache 2.0 license — the company’s first open weights model launch since GPT-2 in 2019 — but developers outside the company are already reshaping it.

One of the most striking examples comes from Jack Morris, a Cornell Tech PhD student, former Google Brain Resident, and current researcher at Meta, who **this week unveiled gpt-oss-20b-base,** his own reworked version of OpenAI’s smaller gpt-oss-20B model, which **removes the “reasoning” behavior of the model** and returns it to a pre-trained “base” version that offers faster, freer, more uncensored and unconstrained responses.

The model is available now on Hugging Face under a **permissive MIT License**, allowing it to be used for both additional **research and commercial applications.**

## How gpt-oss-20B-base is different than OpenAI’s gpt-oss models

To understand what Morris did, it helps to know the **difference between OpenAI’s release and what AI researchers call a “base model.”**

**AI Scaling Hits Its Limits**

Power caps, rising token costs, and inference delays are reshaping enterprise AI. Join our exclusive salon to discover how top teams are:

* Turning energy into a strategic advantage
* Architecting efficient inference for real throughput gains
* Unlocking competitive ROI with sustainable AI systems

**Secure your spot to stay ahead**: https://bit.ly/4mwGngO

Most LLMs offered by leading AI labs such as OpenAI, Anthropic, Google and even open source players like Meta, DeepSeek, and Alibaba’s Qwen team are “post-trained.”

This means they have gone through an additional phase where it’s exposed to curated examples of desired behavior.

For instruction tuned models, that means giving it many examples of instructions paired with ideal responses, so it learns to respond more helpfully, politely, or safely to natural language requests.

The gpt-oss models OpenAI put out on August 5 were “reasoning-optimized”: trained and fine-tuned not just to predict the next word, but to follow instructions in a safe, consistent way, often stepping through problems with structured “chain of thought” reasoning before producing a final answer.

This is a trend that goes back to OpenAI’s o1 model released almost a year ago in September 2024, but which numerous leading AI labs have now adopted — **forcing the models to think longer over multiple steps and check their own work before** outputting a well-reasoned response to the user.

That makes them better suited for tasks like coding, solving math problems, or answering factual questions with explanations — but also means their responses are filtered and steered away from unsafe or undesirable content.

A base model is different. It’s the raw, pretrained version of a large language model before that reasoning-specific alignment is applied. Base models simply try to predict the next chunk of text given what’s come before, with no built-in guardrails, stylistic preferences, or refusal behaviors.

They’re prized by some researchers because they **can produce more varied and less constrained output,** and because studying their unaligned behavior can **reveal how models store knowledge and patterns from their training data.**

Morris’s goal was to “reverse” OpenAI’s alignment process and restore the smaller gpt-oss-20B to something much closer to its original pretrained state.

“We basically reversed the alignment part of LLM training, so we have something that produces natural-looking text again,” he wrote in an X thread announcing the project. “It doesn’t engage in CoT anymore. It is back to a model that just predicts the next token on generic text.”

> OpenAI hasn’t open-sourced a base model since GPT-2 in 2019. they recently released GPT-OSS, which is reasoning-only…
>
> or is it?
>
> turns out that underneath the surface, there is still a strong base model. so we extracted it.
>
> introducing gpt-oss-20b-base ? [pic.twitter.com/3xryQgLF8Z](https://t.co/3xryQgLF8Z)
>
> — jack morris (@jxmnop) [August 13, 2025](https://twitter.com/jxmnop/status/1955436067353502083?ref_src=twsrc%5Etfw)

Rather than trying to jailbreak the model with clever prompts — which Morris said proved ineffective during his early experiments — he took a different tack after a conversation with former OpenAI co-founder, former Anthropic researcher and current Thinking Machines **chief scientist John Schulman.**

The key was to think of alignment reversal as a small optimization problem: if most of the model’s pretrained knowledge is still present in its weights, then only a tiny, low-rank update might be needed to nudge it back toward base model behavior.

Morris implemented that idea by applying a LoRA (low-rank adapter) update to just three layers of the model — the MLP layers at positions 7, 15, and 23 — with a rank of 16.

That meant training about 60 million parameters, or 0.3% of the model’s 21 billion total. He used around 20,000 documents from the FineWeb dataset, keeping the format as close as possible to original pretraining (“ ….” style) so the model wouldn’t learn anything new, just re-enable broad free-text generation.

**Training took four days on eight NVIDIA H200 GPUs,** Morris told VentureBeat via direct message on X, with a learning rate of 2e-6, a batch size of 16, and a maximum sequence length of 8,192 tokens.

Afterward, he merged the LoRA weights back into the model so users could run it as a standalone, fully finetuned artifact.

Morris also had to contend with the limitations of current open tools for fine-tuning mixture-of-experts (MoE) architectures like gpt-oss.

Morris said he used Hugging Face’s framework, which he said crashes frequently and only supports certain training modes, and wrote his own harness to checkpoint often and skip over data batches that risked overloading GPU memory.

Importantly, in response to questions and criticism from the AI community on X, Morris has also clarified he is not claiming to have recovered the base model “weights” — the internal settings of the artificial neurons that make up the neural network of the model and govern its behavior.

> The world of AI is crazy right now cause you can just claim to have extracted the base model from GPT-OSS while effectively you’ve just trained a lora on Fineweb lol https://t.co/oAnAWpMQ26
>
> — Niels Rogge (@NielsRogge) [August 15, 2025](https://twitter.com/NielsRogge/status/1956144888958841058?ref_src=twsrc%5Etfw)

Rather, Morris says that his work has “recovered the base model’s \*distribution\* with some error,” that is, the probability patterns the model uses to generate outputs — even though the weights producing those patterns may differ.

> some people are getting confused about the experiment –
>
> we didn’t recover the base model’s \*weights\*. that might not even be possible.
>
> we recovered the base model’s \*distribution\*, with some error. an important question is how much.
>
> trying to figure that out right now… https://t.co/lfUG5QY4h0
>
> — jack morris (@jxmnop) [August 15, 2025](https://twitter.com/jxmnop/status/1956377033497362539?ref_src=twsrc%5Etfw)

## How the new gpt-oss-20b-base model’s behavior differs from gpt-oss-20b

The resulting gpt-oss-20b-base is noticeably freer in its outputs. **It no longer defaults to explaining reasoning step-by-step and will produce a wider range of responses,** including instructions OpenAI’s aligned model would refuse to give — like **building a weapon, listing profanity, or planning illegal activities.**

In short tests, Morris found it **could also reproduce verbatim passages from copyrighted works**, including **three out of six book excerpts he tried,** showing that some memorized material is still accessible.

Even so, some traces of alignment remain. Morris noted that if you prompt the model in an assistant-style format (“Human: … Assistant: …”), it will sometimes still act like a polite chatbot. And **when run through the original gpt-oss chat template, it can still carry out reasoning tasks**, albeit with some loss in quality.

For best results in free-text mode, he advises prepending prompts with the model’s special beginning-of-sequence token <|startoftext|> and avoiding chat templates entirely.

## Building upon OpenAI’s big gpt-oss family release

The gpt-oss family debuted to considerable attention. The two models — gpt-oss-120B and gpt-oss-20B — are text-only, multilingual, and built with a mixture-of-experts Transformer architecture. They were released under the permissive Apache 2.0 license, allowing unrestricted local use, fine-tuning, and commercial deployment.

Performance benchmarks from OpenAI showed the larger 120B model matching or exceeding the proprietary o4-mini in reasoning and tool-use tasks, with the smaller 20B competitive with o3-mini.

This was OpenAI’s first open-weight release in six years, a move widely interpreted as **a response to competitive pressure from other open-weights providers, including China’s DeepSeek R1 and Qwen 3.**

The company positioned gpt-oss as both a way to re-engage developers who had moved to rival open-source models and as a platform for safety research into open-weight systems.

## Reaction to the initial gpt-oss was mixed

Developer reaction to OpenAI’s gpt-oss models was been staunchly mixed, with reactions across the board ranging from enthusiastic to disappointed.

Supporters praised the permissive license, efficiency, and strong showing on STEM benchmarks.

Hugging Face CEO Clem Delangue described the release as a “meaningful addition to the open ecosystem” and urged the community to give it time to mature.

Critics argued that the models appear heavily trained on synthetic data, making them excellent at math and coding but less capable at creative writing, general world knowledge, and multilingual reasoning.

Some early testers also raised concerns about lingering safety filters and possible geopolitical bias.

Against that backdrop, **Morris’s gpt-oss-20b-base stands out as a concrete example of how open-weight models can be adapted and repurposed in the wild within days of release.**

Indeed, in contrast to the way OpenAI’s gpt-oss was received, most of the responses to Morris’s work I’ve seen are warm and elated. As one computer scientist wrote on X: “this is the coolest thing I’ve seen on Twitter [X] in the past few months.”

> man this is the coolest thing i’ve seen on twitter in the past few months i love base models
>
> — Ludan (@JMRLudan) [August 15, 2025](https://twitter.com/JMRLudan/status/1956415893660999806?ref_src=twsrc%5Etfw)

The approach strips away much of the behavior OpenAI built in and returns the model to something closer to a raw, pretrained system — a shift that’s valuable to researchers studying memorization, bias, or the impact of alignment, but that also comes with higher safety risks.

Furthermore, Morris says that his work on restoring reasoning models to pre-trained, non-reasoning base models will continue by comparing extraction on non-reasoning, instruct models like those offered by Qwen.

**Daily insights on business use cases with VB Daily**

If you want to impress your boss, VB Daily has you covered. We give you the inside scoop on what companies are doing with generative AI, from regulatory shifts to practical deployments, so you can share insights for maximum ROI.

Read our Privacy Policy

Thanks for subscribing. Check out more VB newsletters here.

An error occured.

[ad\_2]  
  
[Source link](https://venturebeat.com/ai/this-researcher-turned-openais-open-weights-model-gpt-oss-20b-into-a-non-reasoning-base-model-with-less-alignment-more-freedom/)

You Might Also Like

* [Kumbh Sahayak: Your Ultimate AI Guide to Maha Kumbh 2025 | Mahakumbh 2025](https://tei.se/kumbh-sahayak-your-ultimate-ai-guide-to-maha-kumbh-2025-mahakumbh-2025/)
* [Weibo's new open source AI model VibeThinker-1.5B outperforms DeepSeek-R1 on $7,800 post-training budget](https://tei.se/weibos-new-open-source-ai-model-vibethinker-1-5b-outperforms-deepseek-r1-on-7800-post-training-budget/)
* [Trump jokes about AI while US and UK sign new tech deal](https://tei.se/trump-jokes-about-ai-while-us-and-uk-sign-new-tech-deal/)
* [Female founders in the U.S. VC ecosystem: the good and the bad | Pitchbook](https://tei.se/female-founders-in-the-u-s-vc-ecosystem-the-good-and-the-bad-pitchbook/)

Share

0 
[Facebook](https://www.facebook.com/sharer/sharer.php?u=https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/)[Twitter](https://twitter.com/intent/tweet?text=Check%20out%20this%20article:%20Researcher%20turns%20gpt-oss-20b%20into%20a%20non-reasoning%20base%20model%20-%20https://tei.se/researcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model/)[Pinterest](https://www.pinterest.com/pin/create/button/?url=https%3A%2F%2Ftei.se%2Fresearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model%2F&media=https%3A%2F%2Ftei.se%2Fwp-content%2Fuploads%2F2025%2F08%2FResearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model.png&description=Researcher+turns+gpt-oss-20b+into+a+non-reasoning+base+model)[Whatsapp](https://api.whatsapp.com/send?text=Researcher%20turns%20gpt-oss-20b%20into%20a%20non-reasoning%20base%20model %0A%0A https%3A%2F%2Ftei.se%2Fresearcher-turns-gpt-oss-20b-into-a-non-reasoning-base-model%2F)

#### You may also like

### [Andrej Karpathy Open-Sources ‘Autoresearch’: A 630-Line Python Tool Letting AI...](https://tei.se/andrej-karpathy-open-sources-autoresearch-a-630-line-python-tool-letting-ai-agents-run-autonomous-ml-experiments-on-single-gpus/)

March 9, 2026

### [Immutable declares win for Web3 gaming as SEC ends investigation](https://tei.se/immutable-declares-win-for-web3-gaming-as-sec-ends-investigation/)

March 25, 2025

### [Open-source revolution: How DeepSeek-R1 challenges OpenAI’s o1 with superior processing,...](https://tei.se/open-source-revolution-how-deepseek-r1-challenges-openais-o1-with-superior-processing-cost-efficiency/)

February 4, 2025

### [Mistral AI Unveils Codestral 25.01: A New SOTA Lightweight and...](https://tei.se/mistral-ai-unveils-codestral-25-01-a-new-sota-lightweight-and-fast-coding-ai-model/)

January 14, 2025

### [Why companies like Apple are building AI agents with limits](https://tei.se/why-companies-like-apple-are-building-ai-agents-with-limits/)

April 12, 2026

### [Google AI Introduces the Test-Time Diffusion Deep Researcher (TTD-DR): A...](https://tei.se/google-ai-introduces-the-test-time-diffusion-deep-researcher-ttd-dr-a-human-inspired-diffusion-framework-for-advanced-deep-research-agents/)

August 1, 2025

### [Google DeepMind Introduces Nano Banana Pro: the Gemini 3 Pro...](https://tei.se/google-deepmind-introduces-nano-banana-pro-the-gemini-3-pro-image-model-for-text-accurate-and-studio-grade-visuals/)

November 22, 2025

### [Training BERKUDA🔥 #like #new #news #rockygerung #viralvideo #love #beritaterkini #ai...](https://tei.se/training-berkuda%f0%9f%94%a5-like-new-news-rockygerung-viralvideo-love-beritaterkini-ai-ugm-cat/)

May 1, 2025

### [AI coding transforms data engineering: How dltHub's open-source Python library...](https://tei.se/ai-coding-transforms-data-engineering-how-dlthubs-open-source-python-library-helps-developers-create-data-pipelines-for-ai-in-minutes/)

November 4, 2025

### [Riot Games appoints Hoby Darling as its new president](https://tei.se/riot-games-appoints-hoby-darling-as-its-new-president/)

April 21, 2025
