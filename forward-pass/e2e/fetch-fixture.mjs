// Fills e2e/.model with the small files of the forward-pass model (tokenizer and sizes, no weights).
// Copies from GLASSBOX_TEST_MODEL_DIR when set, otherwise downloads them from Hugging Face.
import { mkdir, copyFile, writeFile, access } from 'node:fs/promises';
import { join } from 'node:path';

const REPO = 'https://huggingface.co/Ghana-NLP/granite-4.0-1b-forward-pass/resolve/main';
const FILES = ['tokenizer.json', 'tokenizer_config.json', 'config.json', 'glassbox-forward-pass.json'];
const out = join(import.meta.dirname, '.model', 'granite');
await mkdir(out, { recursive: true });
for (const f of FILES) {
	const dest = join(out, f);
	try {
		await access(dest);
		continue;
	} catch {}
	if (process.env.GLASSBOX_TEST_MODEL_DIR) {
		await copyFile(join(process.env.GLASSBOX_TEST_MODEL_DIR, f), dest);
	} else {
		const res = await fetch(`${REPO}/${f}`);
		if (!res.ok) throw new Error(`${f}: HTTP ${res.status}`);
		await writeFile(dest, Buffer.from(await res.arrayBuffer()));
	}
	console.log('fixture', f);
}
