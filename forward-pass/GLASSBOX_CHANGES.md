# Glass Box changes to Transformer Explainer

Everything this fork changes relative to upstream (see `UPSTREAM.md`), so updates can be merged deliberately.

## Build and hosting
- `svelte.config.js`: base path from `BASE_PATH` (deployed at `/glass-box/forward-pass`), instead of `/transformer-explainer`.
- `src/routes/+page.svelte`: model chunks loaded from `VITE_TE_MODEL_URL`, default
  `https://huggingface.co/Ghana-NLP/gpt2-transformer-explainer/resolve/main` (the unchanged upstream chunks),
  instead of `static/model-v2` (631 MB not kept in git).
- `package.json`: `vite` ^5 → ^6.4.1. Upstream's lockfile pairs Vite 5 with `@sveltejs/vite-plugin-svelte` 6, which
  requires Vite 6 and fails to build ("Cannot read properties of undefined (reading 'config')"). Install with
  `npm ci --legacy-peer-deps` (some upstream dev dependencies declare older peers).
- `vite.config.ts`: `loadPaths` for Sass (Vite 6 uses the modern Sass API, which resolves `additionalData` imports
  per file); d3 in its own chunk (`manualChunks`), otherwise circular chunk imports ran component code before
  d3-transition patched `selection.prototype` ("transition is not a function", diagram not drawn).
- `src/components/{WeightPopovers,LinearSoftmax,OperationGroup}.svelte`: import `./Popovers/...` with the folder's
  real case (`./popovers/` only works on case-insensitive file systems).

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
- `src/app.html`: Red Hat fonts instead of Jersey 10; page title and share metadata point to Glass Box and credit
  Transformer Explainer.
