// Glass Box: which model the forward pass runs. See GLASSBOX_CHANGES.md.
export const MODEL_ID = 'granite-4.0-1b';
export const MODEL_LABEL = 'Granite 4.0 1B';
/** Folder with glassbox-forward-pass.json, tokenizer files and onnx/ (graph + external weights). */
export const MODEL_URL: string =
	import.meta.env.VITE_TE_MODEL_URL ??
	'https://huggingface.co/Ghana-NLP/granite-4.0-1b-forward-pass/resolve/main';
/**
 * Where transformers.js should load the tokenizer from: the same folder as the model. On the Hub that is a
 * repo id; anywhere else (a local server, another host) it is the folder name under a custom host.
 */
export function tokenizerSource(): { id: string; remoteHost?: string; remotePathTemplate?: string } {
	const hub = MODEL_URL.match(/^https:\/\/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/main$/);
	if (hub) return { id: hub[1] };
	const at = MODEL_URL.lastIndexOf('/');
	return { id: MODEL_URL.slice(at + 1), remoteHost: MODEL_URL.slice(0, at + 1), remotePathTemplate: '{model}/' };
}
export const MODEL_DOWNLOAD_LABEL = 'about 1.2 GB';
