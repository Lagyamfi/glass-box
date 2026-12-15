<script lang="ts">
	import { tokens, modelMeta, attentionHeadIdx, vectorHeight, blockIdx } from '~/store';
	import classNames from 'classnames';
	import { onMount } from 'svelte';
	import VectorCanvas from './common/VectorCanvas.svelte';
	import OperationGroup from './OperationGroup.svelte';
	import { Tooltip } from 'flowbite-svelte';

	export let className: string | undefined = undefined;

	const embeddingVectorColor = 'bg-gray-300';

	let vectorHoverIdx: number | null = null;
	const queryVectorColor = 'bg-blue-300';
	const keyVectorColor = 'bg-red-300';
	const valVectorColor = 'bg-green-300';

	const queryHeadVectorColor = 'bg-blue-500';
	const keyHeadVectorColor = 'bg-red-500';
	const valHeadVectorColor = 'bg-green-500';

	// Glass Box: with grouped-query attention, K and V hold fewer heads than Q (Granite: 4 vs 16),
	// so they are drawn shorter and their cursor marks the key/value head this query head shares.
	$: heads = $modelMeta.attention_head_num;
	$: kvHeads = $modelMeta.kv_head_num ?? heads;
	$: kvGroup = heads / kvHeads;
	$: qShare = heads / (heads + 2 * kvHeads);
	$: kvShare = kvHeads / (heads + 2 * kvHeads);
	// slice sizes and positions in % of each sub-vector
	$: qCursor = `height:${100 / heads}%;top:${(100 / heads) * $attentionHeadIdx}%`;
	$: kvCursor = `height:${100 / kvHeads}%;top:${(100 / kvHeads) * Math.floor($attentionHeadIdx / kvGroup)}%`;
</script>

<div class={classNames('qkv', className)} role="none" data-click="qkv-step">
	<div class="content relative">
		<div
			class="vector-column block-start-column relative flex"
			class:initial-column={$blockIdx === 0}
		>
			<div class="column vectors embedding-column">
				{#each $tokens as token, index}
					<div
						class={`vector ${$blockIdx !== 0 ? 'bg-blue-200' : embeddingVectorColor}`}
						class:last={index === $tokens.length - 1}
					>
						<VectorCanvas colorScale={$blockIdx !== 0 ? 'blue' : 'gray'} />
					</div>
				{/each}
			</div>
			<Tooltip class="popover" triggeredBy={'.qkv .embedding-column .vector'} placement="right"
				>vector({$modelMeta.dimension})</Tooltip
			>

			<div class="operations flex">
				<OperationGroup type="residual-start" id={'embedding-residual'} />
				<OperationGroup type="ln" id={'embedding-ln'} />
			</div>
		</div>
		<div class="column qkv-column">
			{#each $tokens as token, index}
				<div
					class="qkv-weighted vector x3 flex flex-col"
					class:last={index === $tokens.length - 1}
					on:mouseenter={() => {
						vectorHoverIdx = index;
					}}
					on:mouseleave={() => {
						vectorHoverIdx = null;
					}}
					role="group"
				>
					<div
						class={`sub-vector query relative flex flex-col ${queryVectorColor}`}
						style={`flex: ${qShare} 0 0`}
					>
						<VectorCanvas colorScale="blue" active={vectorHoverIdx === index} />
						<div class={`sub-vector head-slice head1 ${queryHeadVectorColor} absolute`} style={qCursor}></div>
						<div class="sub-vector head-rest">
							{#if vectorHoverIdx !== index}<span>Q</span>{/if}
						</div>
					</div>
					<div
						class={`sub-vector key relative flex flex-col ${keyVectorColor}`}
						style={`flex: ${kvShare} 0 0`}
					>
						<VectorCanvas colorScale="red" active={vectorHoverIdx === index} />
						<div class={`sub-vector head-slice head1 ${keyHeadVectorColor} absolute`} style={kvCursor}></div>
						<div class="sub-vector head-rest">
							{#if vectorHoverIdx !== index}<span>K</span>{/if}
						</div>
					</div>
					<div
						class={`sub-vector value relative flex flex-col ${valVectorColor}`}
						style={`flex: ${kvShare} 0 0`}
					>
						<VectorCanvas colorScale="green" active={vectorHoverIdx === index} />
						<div class={`sub-vector head-slice head1 ${valHeadVectorColor} absolute`} style={kvCursor}></div>
						<div class="sub-vector head-rest">
							{#if vectorHoverIdx !== index}<span>V</span>{/if}
						</div>
					</div>
				</div>
			{/each}
			<Tooltip class="popover" triggeredBy={'.qkv .qkv-column .vector'} placement="right"
				>Q vector({$modelMeta.dimension}), K and V vector({($modelMeta.dimension / heads) * kvHeads}) each</Tooltip
			>
		</div>
	</div>
</div>

<style lang="scss">
	.qkv {
		.content {
			display: grid;
			grid-template-columns: 1fr 1fr;

			.vector-column {
				position: relative;
				left: 3rem;

				&.initial-column {
					left: -12px;
				}
			}
			.qkv-column {
				position: relative;
				left: 12px;
				display: flex;
				flex-direction: column;
				align-items: end;

				&.hide {
					pointer-events: none;
					opacity: 0.2;
				}
				.sub-vector {
					user-select: none;
					font-size: 1rem;
					opacity: 0.8;
					span {
						opacity: 0.45;
					}
					&.query {
						color: theme('colors.blue.600');
					}
					&.key {
						color: theme('colors.red.600');
					}
					&.value {
						color: theme('colors.green.600');
					}

					.head-rest {
						height: 100%;
						display: flex;
						justify-content: center;
						align-items: center;
						font-weight: 700;
						text-shadow:
							-1px -1px 0 white,
							1px -1px 0 white,
							-1px 1px 0 white,
							1px 1px 0 white;
					}
				}
			}
		}

		&.animate-forward {
			.vector-column {
				transition-delay: 900ms;
				transition: left 100ms;
			}
		}
	}
</style>
