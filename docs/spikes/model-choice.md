# Spike: model choice (and what it means for hosting)

Status: done (13 Dec 2026). Code: `pipeline/spikes/model_choice/`.

## Question

Which small open model should Glass Box v2 be built on? It needs to:
1. use tools reliably in our scenarios (otherwise the story falls apart),
2. have open interpretability tooling (for "inside the model"),
3. have a standard architecture, so attention and the logit lens mean what we say they mean,
4. carry a permissive licence and be downloadable without approval,
5. be cheap enough to run live.

## Interpretability tooling available (Dec 2026)

| Model family | Transcoders for circuit-tracer | SAEs | Architecture | Access |
|---|---|---|---|---|
| Qwen3 0.6B / 1.7B / 4B | yes (`mwhanna/qwen3-*-transcoders`, MIT) | Qwen official residual SAEs for 1.7B-Base | standard transformer | Apache 2.0, ungated |
| Qwen3.5 0.8B / 2B | community only (`Fealtyy/statetrace-*`) | Qwen official SAEs + QwenScope demo (2B) | **hybrid**: 3 of 4 layers are linear attention | Apache 2.0, ungated |
| Gemma 3 270M / 1B / 4B | yes (Gemma Scope 2, nnsight backend) | Gemma Scope 2 | standard transformer | Gemma licence, **gated** |
| Llama 3.2 1B | yes (`mntss/transcoder-Llama-3.2-1B`) | Llama Scope (older) | standard transformer | Llama licence, **gated** |
| Qwen2.5 1.5B (v1) | no | no | standard transformer | Apache 2.0, ungated |

circuit-tracer (MIT, safety-research/circuit-tracer) runs on CPU or GPU, uses TransformerLens by
default and nnsight for other models, and exports attribution graphs as JSON for our own viewer.

Sizes matter: Qwen3-0.6B transcoders are about 19 GB (28 × 0.67 GB); Qwen3-1.7B transcoders are
about 38 GB plus about 35 GB of feature-visualisation data. Fine for precomputing showcase graphs
offline on a GPU machine; not something to serve live on a budget.

Qwen3.5's hybrid design is a problem for "where did the model look?": only 6 of its 24 layers have
attention patterns. The other 18 keep a compressed running memory instead, which is interesting
but harder to explain honestly to a first-time audience.

## Harness finding: a sampling setting decided whether the tool was used

Qwen2.5-1.5B ships with `repetition_penalty: 1.1` in its generation config, applied even when
sampling is off. The tool instructions already contain `<tool_call>`, so the penalty pushes the
model away from calling the tool: the probability of calling it on the Accra question drops from
67% to 26%, and the model answers from memory instead. A harness setting, not the model, decided
whether the assistant checked the weather. Worth a scene of its own.

The eval below measures raw model behaviour (greedy, no penalty) so models are compared fairly.

## Hosting notes

- **Railway** ([plans](https://docs.railway.com/pricing/plans)): Free plan is $0 with $5 of usage,
  max 0.5 GB RAM and 1 vCPU per service, and apps sleep when idle. Hobby is $5/month including $5 of
  usage; RAM costs $10 per GB-month and vCPU $20 per vCPU-month. No GPUs are listed. Too small on
  Free for any candidate model (Qwen3-0.6B needs about 1.2 GB in bf16); an always-on 4 GB / 2 vCPU
  CPU service would cost about $80/month. Good fit for a small API (trace storage, share links)
  that sleeps when idle.
- **Hugging Face Spaces ZeroGPU** ([docs](https://huggingface.co/docs/hub/spaces-zerogpu)): GPU on
  demand. Recent docs give free accounts about 5 GPU-minutes a day and PRO ($9/month) about 40;
  anonymous visitors about 2; figures have changed recently, so verify before relying on them.
  Fits a live internals server for a public site if quota is counted per visitor (to verify).
- **Static site:** GitHub Pages or Cloudflare Pages, free.
- **In the browser:** community WebGPU demos run Qwen3.5-0.8B; transformers.js can give
  probabilities (fidelity level 1) but not easily hidden states.

## Eval: tool use and internals

Ten prompts (`eval.py`): six single-city weather questions with different date phrasings, one
two-city comparison, one Twi question (unverified translation), and two that need no tool.
Greedy decoding, no repetition penalty, CPU (4 vCPU). "Args" means the city and date were right.

| Model | Tool decisions | Args right | Speed (CPU) | Architecture | Transcoders |
|---|---|---|---|---|---|
| Qwen2.5-1.5B (v1) | 6/10 | 5/10 | 5.0 tok/s | standard, 28 layers | no |
| Qwen3-0.6B | 5/10 | 4/10 | 9.8 tok/s | standard, 28 layers | yes |
| Qwen3-1.7B | 3/10 | 3/10 | 4.0 tok/s | standard, 28 layers | yes |
| Qwen3.5-0.8B | 6/10 | 5/10 | 7.0 tok/s | hybrid, 24 layers | community |
| Qwen3.5-2B | 9/10 | 7/10 | 3.8 tok/s | hybrid, 24 layers | community |
| **Qwen3-4B** (bf16) | **9/10** | **7/10** | 4.0 tok/s | standard, 36 layers | yes |

No model handled the Twi question (all answered or echoed rather than calling the tool); the
translation needs checking before reading anything into that.

Answers to the Accra question after receiving the 5% forecast:
- Qwen2.5-1.5B: "...The chance of rain is only 5%, so you don't need to carry an umbrella."
- Qwen3-4B: "There is a 5% chance of rain in Accra tomorrow, so it's unlikely to rain..."
- Qwen3.5-2B: "...mostly sunny with a very low chance of rain, so you probably don't need to carry an umbrella."
- **Qwen3.5-0.8B: "It will rain in Accra tomorrow, so you should definitely carry an umbrella."**
  A real case of a model contradicting the tool result it was just given.
- Qwen3-0.6B: invented "a chance of light rain" and the wrong date. Qwen3-1.7B never finished the
  loop ("Let me see...").

Logit lens on the first word of the Accra answer (top guess at every 4th layer):
- Qwen2.5-1.5B: `\n, <<<<, s, s, s, There, Yes, According` and settles at layer 25 of 28.
  The middle layers lean towards "Yes" before the last layers switch to "According". This is the
  "watch the answer form" moment the inside-the-model view needs.
- Qwen3-4B: middle layers show Chinese and other non-English tokens before "The/There", the known
  pattern of multilingual models' intermediate layers. Honest, but needs explaining.
- Qwen3.5 models: similar, settling only in the last 2 layers.

## Recommendation

1. **Build Phase 1 on Qwen2.5-1.5B** (decided 13 Dec): the showcase story works on it, the data
   exists, it is a standard transformer, and its logit lens tells a clear story.
2. **Keep the model behind an adapter** so swapping is a config change plus re-recording.
3. **Qwen3-4B is the leading candidate for live mode and circuit tracing**: as reliable as the best
   model tested, standard architecture, open transcoders, Apache 2.0. It needs a GPU for a pleasant
   live speed (4 tok/s on CPU).
4. Revisit when Phase 2 (circuit tracing) and Phase 4 (live mode) start.

Material for the site from this spike: the repetition-penalty effect on tool use, the Qwen3.5-0.8B
contradiction, and the "Yes" in Qwen2.5's middle layers.

## Addendum (14 Dec): models that run in the browser

Goal: a model visitors' browsers can run (WebGPU via transformers.js / onnxruntime-web), so live features
need no GPU server. Same 10-prompt eval; download sizes are the 4-bit web builds on the Hub.

| Model | Tool decisions | Args right | Architecture | Web download | Notes |
|---|---|---|---|---|---|
| **LFM3 1.7B** (Liquid) | **10/10** | **8/10** | hybrid: 12 convolution + 12 attention layers | ~1.1 GB | Only model to handle the Twi question (read "Nkran" as Accra). Converted °C to °F correctly. Leaks `</think>` into plain answers (template detail). |
| **Gemma 4 E2B** (Google) | 9/10 | 7/10 | attention only (local + global), per-layer embeddings; 5.1B stored params | ~1.5 GB+ | Own tool-call format; first scored 2/10 until the parser learned it. Official WebGPU demo exists. |
| **Granite 4.0 1B** (IBM) | 8/10 | 6/10 | standard transformer, 40 layers | ~1.25 GB | Called the weather tool for a poem (New York). Relabelled °C as °F without converting. |
| Qwen3.5 0.8B | 6/10 | 5/10 | hybrid | ~0.6 GB | |
| Qwen3 0.6B | 5/10 | 4/10 | standard, 28 layers | ~0.57 GB | |

Standard web builds only output next-token probabilities. Layer-by-layer guesses and attention need our own
export with extra outputs (as Transformer Explainer did for GPT-2), which is simplest for standard transformers.
Gemma 4's second step (answers after the tool result) still needs a re-run with the fixed parser.
