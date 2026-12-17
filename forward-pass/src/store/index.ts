import { writable, derived, readable } from 'svelte/store';
import * as ort from 'onnxruntime-web';
import tailwindConfig from '../../tailwind.config';
import resolveConfig from 'tailwindcss/resolveConfig';
import { ex0 } from '~/constants/examples';
import { textPages } from '~/utils/textbookPages';
import type { RunInfo } from '~/glassbox/live';

const { theme } = resolveConfig(tailwindConfig);

export const attentionHeadIdxTemp = writable(0);
export const attentionHeadIdx = writable(0);
export const blockIdxTemp = writable(0);
export const blockIdx = writable(0);
export const isOnBlockTransition = writable(false);

export const isOnAnimation = writable(false);

// Textbook state management
export const textbookCurrentPage = writable<number>(0);
export const textbookPreviousPage = writable<number>(-1);
export const textbookCurrentPageId = writable<string>(textPages[0].id);
export const textbookPreviousPageId = writable<string>('');
export const isTextbookOpen = writable<boolean>(true);

// is transformer running?
export const isModelRunning = writable(false);
export const isFetchingModel = writable(true);
// Glass Box: set when the model could not be loaded; the page keeps working on the stored examples
export const modelError = writable<string | null>(null);
export const isLoaded = writable(false);
// Glass Box: compute as you type. `liveText` is what is in the box after a pause in typing;
// `runInfo` is how long the latest pass took, shown under the box.
export const liveText = writable<string | null>(null);
export const runInfo = writable<RunInfo | null>(null);
// 'engine' is a local engine (?engine=local, see ~/glassbox/engine); the other two are in the browser
export const modelBackend = writable<'webgpu' | 'wasm' | 'engine' | null>(null);
// Glass Box: why a local engine that was asked for is not being used, and why the latest pass failed
export const engineNote = writable<string | null>(null);
export const runError = writable<string | null>(null);

export const inputTextExample = [
	// Glass Box: examples from the story (each has precomputed data in constants/examples)
	'Will it rain in Accra tomorrow? I should carry an',
	"There is a 5% chance of rain in Accra tomorrow, so it's",
	'The capital of Ghana is',
	'Data visualization empowers users to',
	'Artificial Intelligence is transforming the'
];

const initialExIdx = 0;
export const selectedExampleIdx = writable<number>(initialExIdx);

export const modelSession = writable<ort.InferenceSession>();

// transformer model output
export const modelData = writable<ModelData>(ex0);
export const predictedToken = writable<Probability>();
export const tokens = writable<string[]>(ex0?.tokens);
export const tokenIds = writable<number[]>(ex0?.tokenIds);

export const modelMetaMap: Record<string, ModelMetaData> = {
	// Glass Box: the forward pass runs Granite 4.0 1B (grouped-query attention: 16 query heads share 4 key/value heads)
	// Glass Box: sizes and constants from glassbox-forward-pass.json (pipeline/glassbox/export_te.py)
	'granite-4.0-1b': {
		layer_num: 40,
		attention_head_num: 16,
		kv_head_num: 4,
		dimension: 2048,
		mlp_dimension: 4096,
		vocab_size: 100352,
		embedding_multiplier: 12,
		residual_multiplier: 0.22,
		attention_scaling: 1 / 128,
		logits_scaling: 8
	},
	gpt2: { layer_num: 12, attention_head_num: 12, dimension: 768, chunkTotal: 63 },
	'gpt2-medium': { layer_num: 24, attention_head_num: 16, dimension: 1024 },
	'gpt2-large': { layer_num: 36, attention_head_num: 20, dimension: 1280 }
};

// selected token vector
export const highlightedToken = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

export const highlightedHead = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

// expanded block
export const expandedBlock = writable<ExpandedBlock>({ id: null });
export const isExpandOrCollapseRunning = writable(false);

// user input text
export const inputText = writable(inputTextExample[initialExIdx]);
// export const tokens = derived(inputText, ($inputText) => $inputText.trim().split(' '));

// selected model and meta data
const initialSelectedModel = 'granite-4.0-1b'; // Glass Box
export const selectedModel = writable(initialSelectedModel);
export const modelMeta = derived(selectedModel, ($selectedModel) => modelMetaMap[$selectedModel]);

// Temperature setting
export const initialTemperature = 0.8;
export const temperature = writable(initialTemperature);

// Sampling
export const sampling = writable<Sampling>({ type: 'top-k', value: 5 });

// Prediction visual
export const highlightedIndex = writable(null);
export const finalTokenIndex = writable(null);

// Visual element style
export const rootRem = 16;
export const minVectorHeight = 12;
export const maxVectorHeight = 30;
export const maxVectorScale = 3.4;

export const vectorHeight = writable(0);
export const headContentHeight = writable(0);
export const headGap = { x: 5, y: 8, scale: 0 };

export const isBoundingBoxActive = writable(false);

// Glass Box: magenta marks what the model writes, as in the story.
export const predictedColor = '#e0115f';

// Interactivity
export const hoveredPath = writable();
export const hoveredMatrixCell = writable({ row: null, col: null });
export const weightPopover = writable();
export const tooltip = writable();

export const isMobile = readable(false, (set) => {
	if (typeof window !== 'undefined') {
		// Only run in browser environment
		const userAgent = navigator.userAgent.toLowerCase();
		set(/android|iphone|ipad|ipod/i.test(userAgent));
	}
	return () => {}; // Cleanup function
});

// User identification
export const userId = writable<string | null>(null);