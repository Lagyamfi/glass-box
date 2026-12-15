import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [sveltekit()],
	// Glass Box: give d3 its own chunk so it is fully evaluated (incl. d3-transition's prototype patch)
	// before components use it; otherwise circular chunk imports can run component code first.
	build: {
		rollupOptions: {
			output: {
				manualChunks: (id) => (/node_modules\/d3(-[a-z]+)?\//.test(id) ? 'd3' : undefined)
			}
		}
	},
	css: {
		preprocessorOptions: {
			scss: {
				additionalData: `@import 'src/styles/variables.scss';`,
				// Glass Box: Vite 6 uses the modern Sass API, which resolves imports from each file, not the root
				loadPaths: [process.cwd()]
			}
		}
	},
	server: {
		fs: {
			// Allow serving files from one level up to the project root
			allow: ['..']
		}
	}
});
