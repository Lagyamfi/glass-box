// Glass Box: which model the forward pass runs. See GLASSBOX_CHANGES.md.
export const MODEL_ID = 'granite-4.0-1b';
export const MODEL_LABEL = 'Granite 4.0 1B';
/** Folder with glassbox-forward-pass.json, tokenizer files and onnx/ (graph + external weights). */
export const MODEL_URL: string =
	import.meta.env.VITE_TE_MODEL_URL ??
	'https://huggingface.co/Ghana-NLP/granite-4.0-1b-forward-pass/resolve/main';
/** Hugging Face repo with the tokenizer (same files as MODEL_URL when it is a Hub repo). */
export const TOKENIZER_REPO = 'Ghana-NLP/granite-4.0-1b-forward-pass';
export const MODEL_DOWNLOAD_LABEL = 'about 1.2 GB';
