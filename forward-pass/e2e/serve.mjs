// Static server for the end-to-end tests: the built site under /glass-box/forward-pass/ (as on
// GitHub Pages) and the model fixture under /granite/, with CORS as Hugging Face sends it.
// The fixture holds only the tokenizer and glassbox-forward-pass.json: the weights are left out on
// purpose, so the tests cover start-up and the "model could not be loaded" path without a 1.2 GB
// download. Usage: node e2e/serve.mjs [port]
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';

const here = import.meta.dirname;
const MOUNTS = [
	['/glass-box/forward-pass/', join(here, '..', 'build')],
	['/granite/', join(here, '.model', 'granite')]
];
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
	'.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.pdf': 'application/pdf' };

async function resolve(urlPath) {
	for (const [prefix, root] of MOUNTS) {
		if (!urlPath.startsWith(prefix)) continue;
		let file = join(root, normalize(urlPath.slice(prefix.length)).replace(/^(\.\.[/\\])+/, ''));
		if ((await stat(file).catch(() => null))?.isDirectory()) file = join(file, 'index.html');
		return file;
	}
	return null;
}

const port = Number(process.argv[2] ?? 4174);
createServer(async (req, res) => {
	res.setHeader('Access-Control-Allow-Origin', '*');
	const file = await resolve(decodeURIComponent(new URL(req.url, 'http://x').pathname));
	const body = file && (await readFile(file).catch(() => null));
	if (!body) return res.writeHead(404).end();
	res.writeHead(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Content-Length': body.length });
	res.end(req.method === 'HEAD' ? undefined : body);
}).listen(port, () => console.log(`serving on ${port}`));
