import { defineConfig } from '@playwright/test';

// Built with VITE_TE_MODEL_URL=http://localhost:4174/granite and BASE_PATH=/glass-box/forward-pass
// (see the "test:e2e" script); e2e/serve.mjs serves the build and the model fixture that
// e2e/fetch-fixture.mjs puts in e2e/.model.
export default defineConfig({
	testDir: 'e2e',
	timeout: 60_000,
	use: { baseURL: 'http://localhost:4174/glass-box/forward-pass/', trace: 'off', viewport: { width: 1440, height: 900 } },
	webServer: { command: 'node e2e/serve.mjs 4174', port: 4174, reuseExistingServer: true }
});
