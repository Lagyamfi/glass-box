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
- Text: textbook cards (`src/utils/textbookPages.ts`) and the article (`src/components/article/Article.svelte`)
  describe Granite and say where it differs from GPT-2.

## Diagram redrawn for Granite
Sizes and constants come from the model entry in `src/store/index.ts` (`kv_head_num`, `embedding_multiplier`,
`residual_multiplier`, `attention_scaling`, `logits_scaling`, `mlp_dimension`), not hard-coded in components.
- Embedding (`Embedding.svelte`): "× 12 = " replaces "+ positional encoding =". Textbook card `embedding-scale`
  (was `positional-encoding`) says where position went.
- RoPE: ↻ marks on Query and Key in each head (`Attention.svelte`) and on the dot product (`AttentionMatrix.svelte`),
  new textbook card `rope`.
- Grouped-query attention: K and V are drawn a quarter of Q's height in the Q·K·V column (`QKV.svelte`); their
  cursor marks the key/value head the selected query head shares; heads say "shared by heads 1–4". Head cursors
  are sized in % of the vector (the CSS `x1-12` class assumed 12 heads).
- Attention scaling: formula `QK^T/128 + M` instead of `/sqrt(d_k)`; the Scaling · Mask colour range follows the
  head's values (upstream fixed -3..3) and masked cells are white.
- Normalization labelled RMSNorm. Dropout steps removed; a new `scale` operation (`Operation.svelte`,
  `OperationGroup.svelte`) marks "× 0.22" before each residual add. Textbook card `scaling` replaces `dropout`.
- MLP (`Mlp.svelte`): the wide column is two halves, gate and up; the activation reads "SiLU(gate) × up".
- Weight popovers: bias blocks hidden (`display:none`, kept in the DOM so upstream animations still find their
  cells; Granite has no biases) and removed from the formulas; Q·K·V width 3,072 (2,048 + 512 + 512) with colours in
  that proportion; MLP expansion is gate and up (2,048 → 2 × 4,096); logits note "then ÷ 8".
- `src/components/LinearSoftmax.svelte`: tolerate an empty prediction list (`data?.[0]?.cutoffIndex`).

## Connection to the Glass Box story
- `?text=...` fills in and runs that text once the model has loaded.
- Top bar: the site's links (Glass Box, Story, Runs) and a way back: `?from=<story step>` returns to that
  step, `?from=run` to the recorded run this view was opened from.

## Compute as you type
- `src/components/InputForm.svelte`: a quarter of a second after the last keystroke the text in the box is run
  as it stands (same limit as Generate: under 12 words). Generate and Enter are unchanged: they add the
  predicted token and play the full animation.
- Under the box, a readout from the last pass: "5 tokens · 7.1 s on your processor · updates as you type".
  The time is measured in the visitor's browser (tokenise + one forward pass), and "graphics chip" or
  "processor" says which onnxruntime backend ran it (WebGPU or WASM).
- `src/glassbox/live.ts`: when a pass takes longer than 1.2 s (the first pass, which includes warm-up, is not
  counted), typing stops starting passes and the readout says "too slow here to follow typing: press Enter".
  `latestOnly` runs one pass at a time and keeps only the newest waiting request, so fast typing cannot queue
  up passes.
- `src/utils/data.ts`: a typing pass skips the flow animation and the busy state and draws the finished
  picture. Every pass (stored example, Generate, typing) is numbered and writes its prediction only if it is
  still the newest: before this, the opening example's animation could finish late and put its stored
  prediction back over a newer result.
- Measured on this model (4-bit Granite 4.0 1B, all 40 layers' attention returned), per pass:
  | where | 1 token | 12 tokens |
  | --- | --- | --- |
  | onnxruntime on a 4-core CPU, outside the browser | 78 ms | 257 ms |
  | browser, WASM, 1 thread (GitHub Pages as it is) | 5.2 s | 7.0 s |
  | browser, WASM, 4 threads (needs cross-origin isolation headers) | 2.2 s | 2.3 s |
  In the browser on a CPU the time is a fixed cost per pass, not a cost per token, so a key/value cache
  (re-exporting the graph to reuse earlier tokens) would not make typing faster there; it was not done.
  WebGPU was not measured (no adapter on the build machine): the readout is how to get that number.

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

## Tests
- `e2e/forward-pass.spec.ts` (Playwright, `npm run test:e2e`, run in CI): the page starts on the stored
  examples, switching example redraws the prediction, and the diagram shows Granite's parts. The build points
  at a model fixture with the tokenizer but no weights (`e2e/fetch-fixture.mjs`, served by `e2e/serve.mjs`), so
  the tests also cover the "model could not be loaded" path without a 1.2 GB download.
- `e2e/typing.spec.ts`: compute as you type, against a stand-in graph with the real input and outputs
  (`e2e/fixtures/fake_forward_pass.onnx`, 1 KB, written by `e2e/make_fake_model.py`; it predicts the token
  whose id is one more than the last one typed). Covers: a pause runs the text, Generate still adds a token,
  fast typing ends on the last text, more than twelve words are not run.
- `src/glassbox/live.test.ts` (`npm run test:unit`, plain `node --test`): the newest-request queue and the
  too-slow rule.
- If the model or tokenizer fails to load, the page now says so and keeps working on the stored examples
  (`modelError` in `src/store/index.ts`) instead of leaving an unhandled error.
- `pipeline/tests/test_te_examples.py` checks the stored examples' structure and that they match the page's example
  list; `python -m glassbox.te_examples <model_dir> <examples_dir> --check` compares them with the model itself.
