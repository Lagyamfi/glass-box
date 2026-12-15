# Glass Box changes to Transformer Explainer

Everything this fork changes relative to upstream (see `UPSTREAM.md`), so updates can be merged deliberately.

## Build and hosting
- `svelte.config.js`: base path from `BASE_PATH` (deployed at `/glass-box/forward-pass`), instead of `/transformer-explainer`.
- Model location: `src/glassbox/config.ts`, overridable with `VITE_TE_MODEL_URL` (see "Model" below).
- `package.json`: `vite` ^5 → ^6.4.1. Upstream's lockfile pairs Vite 5 with `@sveltejs/vite-plugin-svelte` 6, which
  requires Vite 6 and fails to build ("Cannot read properties of undefined (reading 'config')"). Install with
  `npm ci --legacy-peer-deps` (some upstream dev dependencies declare older peers).
- `vite.config.ts`: `loadPaths` for Sass (Vite 6 uses the modern Sass API, which resolves `additionalData` imports
  per file); d3 in its own chunk (`manualChunks`), otherwise circular chunk imports ran component code before
  d3-transition patched `selection.prototype` ("transition is not a function", diagram not drawn).
- `src/components/{WeightPopovers,LinearSoftmax,OperationGroup}.svelte`: import `./Popovers/...` with the folder's
  real case (`./popovers/` only works on case-insensitive file systems).

## Model: Granite 4.0 1B instead of GPT-2 (small)
- The page runs IBM Granite 4.0 1B, the model behind the story's "Your turn" scene, so both parts of Glass Box show
  the same model. Default location: `https://huggingface.co/Ghana-NLP/granite-4.0-1b-forward-pass/resolve/main`,
  made by `pipeline/glassbox/export_te.py` (one ONNX graph + one 1.2 GB 4-bit weights file, plus tokenizer and
  `glassbox-forward-pass.json` with the sizes). The graph returns the final logits and every head's attention at
  each stage (raw q·k after RoPE, scaled, masked, softmax), checked against the PyTorch model (max error 0.0
  before compression).
- `src/glassbox/loadModel.ts`: downloads graph and weights once into the Cache API and opens an onnxruntime-web
  session (WebGPU when available, else WASM). `toTeOutputs` reshapes the stacked outputs into the per-head
  `block_{l}_attn_head_{h}_*` records the upstream components read. Replaces upstream's chunked GPT-2 loader.
- `src/glassbox/config.ts`: `tokenizerSource()` loads the tokenizer from the model folder (a Hub repo id, or any
  other host via transformers.js `remoteHost`). The exporter writes that tokenizer in the layout
  @xenova/transformers 2.17 reads (`export_te.legacy_tokenizer`).
- Examples (`src/constants/examples/`, made by `pipeline/glassbox/te_examples.py` from the same 4-bit model): the
  five Glass Box prompts, shown while the model downloads. Stored compactly (raw scores, top 200 logits, top 50
  token texts) and expanded by `src/glassbox/examples.ts`, which also computes the first prediction so the page
  can draw before the tokenizer arrives. Upstream's GPT-2 examples are gone.
- `src/store/index.ts`: `granite-4.0-1b` model sizes (40 blocks, 16 heads, 2,048 wide, MLP 4,096, vocabulary
  100,352); popovers read MLP width and vocabulary from there instead of GPT-2's hard-coded 3,072 and 50,257.
- Text: textbook cards (`src/utils/textbookPages.ts`) and the article (`src/components/article/Article.svelte`) now
  describe Granite, and say where it differs from the GPT-2 layout the diagram still draws: RoPE instead of a
  positional embedding, RMSNorm, no dropout, grouped-query attention (16 query heads, 4 key/value sets), gated
  SwiGLU MLP, residual scaling.
- Not yet redrawn: the diagram itself (positional-encoding box, bias terms in the weight popovers, GELU MLP).
- `src/components/LinearSoftmax.svelte`: tolerate an empty prediction list (`data?.[0]?.cutoffIndex`).

## Connection to the Glass Box story
- `?text=...` fills in and runs that text once the model has loaded.
- Top bar: "← Glass Box" link back to the story; `?from=<scene id>` returns to that scene.

## Look (Glass Box theme)
- `src/styles/glassbox.css` (imported last in `+layout.svelte`): Red Hat type, the Glass Box oxford-blue top bar,
  magenta accents. The diagram's own colour code (Q blue, K red, V green) is unchanged.
- `tailwind.config.js`: Red Hat Text / Red Hat Mono as the default sans / mono.
- `src/store/index.ts`: `predictedColor` is Glass Box magenta (what the model writes, as in the story) instead of purple.
- `src/components/Topbar.svelte`: title "The forward pass" with a credit link to Transformer Explainer, instead of
  the pixel-font logo.
- `src/styles/glassbox.css`: the Generate button is white on the dark band (it was dark text on dark).
- `src/app.html`: Red Hat fonts instead of Jersey 10; page title and share metadata point to Glass Box and credit
  Transformer Explainer.
