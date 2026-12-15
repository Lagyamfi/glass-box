type Flow = {
	type?: 'path' | 'node';
	id: string;
	from?: string;
	to?: string;
	match?: boolean;
	arrow?: boolean;
	anchor?: { from?: 'l' | 'r' | 't' | 'b'; to?: 'l' | 'r' | 't' | 'b' };
	stroke?: { width?: number };
	transition?: gsap.TweenVars & { position?: gsap.Position };
	curve?: 'vh' | 'hv';
};

type MatrixData = number[][];

type ModelMetaData = {
	layer_num: number;
	attention_head_num: number;
	dimension: number;
	/** MLP width; GPT-2 uses 4 x dimension. */
	mlp_dimension?: number;
	/** Vocabulary size; 50,257 for GPT-2. */
	vocab_size?: number;
	/** Key/value heads (grouped-query attention); equal to attention_head_num when absent. */
	kv_head_num?: number;
	/** Granite constants: embeddings are multiplied, block outputs scaled before the residual add,
	 * attention scores multiplied (instead of divided by sqrt(head size)), logits divided. */
	embedding_multiplier?: number;
	residual_multiplier?: number;
	attention_scaling?: number;
	logits_scaling?: number;
	chunkTotal?: number;
};

type HighlightedToken = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type HighlightedHead = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type ExpandedBlock = { id: number | string | null };

type Probability = {
	rank: number;
	tokenId: number;
	token: string;
	logit: number;
	scaledLogit: number;
	expLogit: number;
	probability: number;
	topKLogit?: number;
	topPProbability?: number;
	cumulativeProbability?: number;
	cutoffIndex?: number;
};
type Probabilities = Probability[];
type ModelData = {
	logits: number[];
	outputs: Record<string, { data: number[][]; dims: number[]; size: number }>;
	probabilities: Probabilities;
	sampled: Probability;
};

type Sampling = { type: 'top-k' | 'top-p'; value: number };
