<script lang="ts">
	import { tokens, modelMeta, blockIdx, attentionHeadIdx, vectorHeight } from '~/store';
	import classNames from 'classnames';
	import { onMount, setContext } from 'svelte';
	import OperationGroup from './OperationGroup.svelte';
	import VectorCanvas from './common/VectorCanvas.svelte';
	import { Tooltip } from 'flowbite-svelte';
	import { onClickReadMore } from '~/utils/event';
	import TextbookTooltip from '~/components/common/TextbookTooltip.svelte';

	export let className: string | undefined = undefined;

	setContext('block-id', 'mlp');

	const firstLayerlColor = 'bg-purple-200';
	const secondLayerColor = 'bg-indigo-200';
	const outputColor = 'bg-blue-200';
	const queryHeadVectorColor = 'bg-purple-400';

	let isHovered = false;

	function handleMouseEnter() {
		isHovered = true;
	}

	function handleMouseLeave() {
		isHovered = false;
	}

	let vectorHoverIdx: number | null = null;

	// the selected head's slice of the attention output
	$: headCursor = `height:${100 / $modelMeta.attention_head_num}%;top:${(100 / $modelMeta.attention_head_num) * $attentionHeadIdx}%`;
	// Glass Box: Granite scales each block's attention and MLP output before adding it to the residual stream
	$: residualScale = $modelMeta.residual_multiplier ? `× ${$modelMeta.residual_multiplier}` : '';
	$: mlpWidth = $modelMeta.mlp_dimension ?? $modelMeta.dimension * 4;
	$: isLastBlock = $blockIdx === $modelMeta?.layer_num - 1;
</script>

<div class={classNames('mlp', 'mlpUp', 'mlpDown', className)} data-click="mlp-step">
	<div
		class="title"
		on:mouseenter={handleMouseEnter}
		on:mouseleave={handleMouseLeave}
		role="group"
		data-click="mlp-step-title"
	>
		<div class="w-max">
			<TextbookTooltip id="mlp">MLP</TextbookTooltip>
		</div>
	</div>

	<div class="content relative">
		<div class="bounding mlp-bounding" class:active={isHovered}></div>
		<div class="layer mlpUp first-layer flex">
			<div class="column initial">
				{#each $tokens as token, index}
					<div
						class="cell"
						class:last={index === $tokens.length - 1}
						on:mouseenter={() => {
							vectorHoverIdx = index;
						}}
						on:mouseleave={() => {
							vectorHoverIdx = null;
						}}
						role="group"
					>
						<span class="label float">{token}</span>
						<div class={`vector flex flex-col  ${firstLayerlColor}`}>
							<VectorCanvas colorScale="purple" active={vectorHoverIdx === index} />
							<div class={`sub-vector head-slice head1 ${queryHeadVectorColor} absolute`} style={headCursor}></div>
							<div class="sub-vector head-rest grow"></div>
						</div>
					</div>
				{/each}
			</div>
			<Tooltip triggeredBy={'.step.mlp .initial .cell'} class="popover" placement="right">
				vector({$modelMeta.dimension})</Tooltip
			>
			{#if residualScale}
				<OperationGroup type="scale" id={'attention-residual-scale'} label={residualScale} />
			{/if}
			<OperationGroup type="residual-end" id={'embedding-residual'} />
			<OperationGroup type="residual-start" id={'mlp-residual'} />
			<OperationGroup type="ln" id={'mlp-first-ln'} />
		</div>
		<div class="layer mlpUp mlpDown second-layer flex justify-between">
			<div class="column mlp-mid-column">
				{#each $tokens as token, index}
					<div
						class={classNames('cell x4', { small: index !== 0 && index !== $tokens.length - 1 })}
						class:last={index === $tokens.length - 1}
					>
						<!-- Glass Box: Granite's gated MLP makes two vectors of this width, gate and up -->
						<div class={classNames(`vector x4 gated ${secondLayerColor} opacity-80`)}>
							<div class="gate-half"><VectorCanvas colorScale="indigo" /></div>
							<div class="up-half"><VectorCanvas colorScale="indigo" /></div>
							{#if index === 0}<span class="half-label gate">gate</span><span class="half-label up">up</span>{/if}
						</div>
					</div>
				{/each}
			</div>
		</div>
		<Tooltip triggeredBy={'.step.mlp .mlp-mid-column .cell'} class="popover" placement="right">
			gate and up, vector({mlpWidth}) each</Tooltip
		>
		<div class="layer mlpDown out-layer relative flex justify-between">
			<div class="activation">
				<OperationGroup type="activation" id={'mlp-activation'} className="x4" />
			</div>
			<div class="ouputs flex">
				<div class="column out-label">
					{#each $tokens as token, index}
						<div class="cell" class:last={index === $tokens.length - 1}>
							<span class="label float">{token}</span>
						</div>
					{/each}
				</div>
				{#if residualScale}
					<OperationGroup type="scale" id={'mlp-residual-scale'} label={residualScale} />
				{/if}
				<OperationGroup type="residual-end" id={'mlp-residual'} />
				{#if isLastBlock}
					<OperationGroup type="ln" id={'mlp-second-ln'} />
				{/if}
				<div
					class="column out mlp-out-column"
					class:last-block={$blockIdx === $modelMeta.layer_num - 1}
				>
					{#each $tokens as token, index}
						<div class="cell" class:last={index === $tokens.length - 1}>
							<div class={`vector ${outputColor}`}>
								<VectorCanvas colorScale="blue" />
							</div>
						</div>
					{/each}
				</div>
				<Tooltip triggeredBy={'.step.mlp .mlp-out-column .cell'} class="popover" placement="right">
					vector({$modelMeta.dimension})</Tooltip
				>
			</div>
		</div>
	</div>
</div>

<style lang="scss">
	.mlp {
		.title > div {
			// cursor: help;
		}

		.mlp-bounding {
			top: -0.5rem;
			padding: 0.5rem 0;
			left: -0.2rem;
			width: calc(100% + 0.2rem);
			height: 100%;
		}
		.content {
			display: grid;
			grid-template-columns: repeat(4, minmax(var(--min-column-width), 1fr));

			.first-layer {
				grid-column: span 2;
			}

			.activation {
				position: relative;
				left: calc(-100% + 0.8rem);
			}
		}

		.column.out-label {
			.label {
				opacity: 0;
			}
			.last .label {
				opacity: 1;
			}
		}
		.vector.gated {
			display: flex;
			flex-direction: column;
			gap: 2px;
			background: none;
			position: relative;
			.gate-half,
			.up-half {
				flex: 1 0 0;
				position: relative;
				background-color: theme('colors.indigo.200');
			}
			.half-label {
				position: absolute;
				left: calc(100% + 0.3rem);
				font-size: 0.65rem;
				color: theme('colors.indigo.400');
				&.gate {
					top: 15%;
				}
				&.up {
					top: 65%;
				}
			}
		}
		.last-block {
			pointer-events: none;
			.vector {
				width: 0;
			}
		}
	}
</style>
