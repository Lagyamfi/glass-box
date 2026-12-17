import { defineConfig } from '@playwright/test';

// Built with VITE_TE_MODEL_URL=http://localhost:4174/granite and BASE_PATH=/glass-box/forward-pass
// (see the "test:e2e" script); e2e/serve.mjs serves the build and the model fixture that
// e2e/fetch-fixture.mjs puts in e2e/.model.
// The second server is the real local engine (pipeline/glassbox/serve/local.py) running the stand-in graph,
// for e2e/engine.spec.ts. It needs Python with the pipeline's "local" extra: set GLASSBOX_PYTHON to choose one.
export const ENGINE_PORT = 8766;
export default defineConfig({
	testDir: 'e2e',
	timeout: 60_000,
	use: { baseURL: 'http://localhost:4174/glass-box/forward-pass/', trace: 'off', viewport: { width: 1440, height: 900 } },
	webServer: [
		{ command: 'node e2e/serve.mjs 4174', port: 4174, reuseExistingServer: true },
		{
			command: `${process.env.GLASSBOX_PYTHON ?? 'python3'} -m glassbox.serve.local --graph ../forward-pass/e2e/fixtures/fake_forward_pass.onnx --port ${ENGINE_PORT}`,
			cwd: '../pipeline',
			url: `http://127.0.0.1:${ENGINE_PORT}/v1/forward`,
			reuseExistingServer: true
		}
	]
});
