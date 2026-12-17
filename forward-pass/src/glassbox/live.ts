// Glass Box: compute as you type. No imports, so it can be tested with plain Node (live.test.ts).
//
// The model can only do one pass at a time, and a pass cannot be stopped once started. So while a pass
// runs, typing keeps replacing the one job that waits; when the pass ends, only the newest text is run.

/** Run jobs one at a time. A job submitted while another runs waits; a newer one replaces it. */
export function latestOnly<T>(run: (job: T) => Promise<void>): (job: T) => Promise<void> {
	let busy = false;
	let waiting: { job: T } | null = null;
	return async (job: T) => {
		if (busy) {
			waiting = { job };
			return;
		}
		busy = true;
		try {
			let next: { job: T } | null = { job };
			while (next) {
				try {
					await run(next.job);
				} catch (e) {
					console.error('forward pass failed:', e);
				}
				next = waiting;
				waiting = null;
			}
		} finally {
			busy = false;
		}
	};
}

/** How long typing must pause before a pass starts. */
export const TYPING_PAUSE_MS = 250;
/** A pass slower than this cannot follow typing; the page then waits for Enter. */
export const LIVE_LIMIT_MS = 1200;

export interface RunInfo {
	/** Time of the latest pass, tokenising and reading the results included. */
	ms: number;
	tokens: number;
	/** Passes since the model loaded. The first one also compiles the model's code, so it is slower. */
	runs: number;
}

/** Whether passes are fast enough here to run on every pause in typing. Unknown until two have run. */
export function canFollowTyping(info: RunInfo | null): boolean {
	return !info || info.runs < 2 || info.ms <= LIVE_LIMIT_MS;
}

export function formatMs(ms: number): string {
	return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}
