# Spike: model choice (and what it means for hosting)

Status: in progress (13 Dec 2026). Code: `pipeline/spikes/model_choice/`.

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

_Results pending._
