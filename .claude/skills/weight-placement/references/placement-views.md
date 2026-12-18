# Offline placement views

Use the report language. Keep one baseline and two selectors. The layer selector groups initial layout and embedding under Input, each backbone layer under its own name, and final normalization, LM Head, runtime overhead and capacity under Output and capacity. The step selector contains only steps in that group. Skip ordinary stages without new storage. Preserve explicit boundaries, reuse and pending decisions.

## Step layout

1. Keep layer and step navigation, previous and next step buttons and the capacity shortcut at the top only. Show the layer context and graph when available. Highlight the static weights at the call site. State the baseline and exclusions at the start and in capacity analysis. Omit top statistics cards, repeated hardware banners, deployment scope selectors and per-step code links.
2. Put one or two sentences above the weight table explaining the non-obvious choice, such as why two projections share inputs. Avoid a separate sharding rationale panel. List weight, format, logical shape, partition or replication rule, ordered owners, per-Core allocation and total. Sum all shards of each tensor per Core. Pair each group of matching slice geometry and byte count with its own owner list and per-Core amount. Label column ranges and row counts. Keep the tensor total once across the group rows. Include alignment gaps once in the trial footer. Preserve explicit reuse and pending steps even when the table is absent.
3. Show the detailed current assignment in physical Core order. Label each slice with its tensor and logical indices, e.g. `W[:, 0:64]`, `gamma[0:64]` or `A[0:1, 0:128, :]`. Use `:` for a full matrix axis and exclusive upper bounds. Name axes in order for higher ranks. Keep rank and group available in tooltips. Combine adjacent matrix rows for display only when tensor, owner, replica, group and column interval match and both logical rows and physical addresses touch. Preserve every raw allocation in the ledger and address table. Explain reduction-only or remote roles in step text. Omit the compact toggle and jump-to-SRAM button.
4. Above the cumulative SRAM map show per-Core capacity and reserve, card total, step increment, highest Core including ties and minimum tail space. Emphasize overflow count and maximum deficit when over budget. For imported addresses distinguish the highest end from occupied bytes. Show the Core ID, cumulative bytes, proportional bar and positive-sign increment including zero inside every cell. Preserve exact bytes in tooltips. A bar can saturate, but keep all over-limit values in the ledger.
5. Use the same topology and physical order for both maps. Within each map keep Core boxes equal in width and height across reticles, including empty cells and long slices. Allow local scrolling on narrow screens. The highest-Core action selects the largest cumulative occupancy. Identify the highest end separately when it differs. Click or keyboard selection on either map updates both highlights and one address panel below. Do not add a Core selector, a details button, a separate slice panel or a repeated scope disclosure.
6. Finish with the selected Core's address panel. Retain the Core across jumps, next/previous, reload and graph round trips.

## Owner lists and table width

Keep all seven weight columns. Preserve the physical sequence in shard order. Combine adjacent owners only when geometry, encoding, replica, group and bytes match. For repeated owners, show their sums with explicit zero-based shard positions. Expand Shard order to recover every original position, rank, Core, logical range, allocation size, replica and group. Never infer rank from the physical address. Collapse consecutive runs and join separate runs with arrows, e.g. `90–119 → 24–25 → 54–55 → 84–85`. Never sort a non-monotonic mapping for display. Show a repeated pattern only when expanding it exactly reproduces the ordered owners and the physical groups exist. For example, `0–119, first 2 of every 3 (80 cores)` describes 0, 1, 3, 4 through 117, 118. Use explicit ranges for irregular tails.

Wrap long labels and owner lists within the available width. Reflow each weight into labeled fields on narrow screens, keeping each amount next to its owner group and labeling the tensor total. Never hide these amounts behind horizontal scrolling or truncation.

## Capacity and offset diagrams

- The overview packs previous occupancy and this step's increment from zero without holes. The high platform reserve stays at the far right. Only the capacity between these regions is unoccupied. Preserve the signed overflow in text even when the bar saturates.
- Use pale sand for assigned weights and light gray for idle Cores. Use white SRAM cards with a mint selection. Match both legends to the same gray-green previous, deep green new, pale gray unused and hatched reserve fills. Keep labels and values readable independently of color.
- Render the selected Core's local offsets on a separate full-capacity axis. Use the same local origin and units as the address table. Sort registered intervals by offset. Merge adjacent same-status spans only for drawing. Keep holes visible and label them as potentially used later. Show exact half-open ranges and byte counts on hover. For trial packing include leading alignment with the allocating step. Show provenance and retain the diagram across scope and page changes.

## Core address details

- Summarize previous bytes, additions, cumulative use and remaining space or deficit. Report nonzero trial alignment padding once in the summary.
- Provide three buttons with segment counts for new, previous and all registered intervals at this step. New plus previous must equal all. Default to new on allocation steps, including when the selected Core adds zero, and all on steps without allocations. Omit the range dropdown and address search.
- Use five columns for tensor with layer and step, logical slice, physical shape and format, half-open Core address interval with explicit provenance, and allocated byte count. Exclude leading alignment gaps from the byte column. Keep allocation identity, encoding evidence and comparison data in a separate disclosure when useful.
- The first overflow link names the allocation, Core and half-open byte range. Open the page containing that allocation in the address-sorted new segments and highlight its row.
- Show 12 segments per page. Show previous and next page controls and the visible range only when needed. Disable unavailable directions. Changing the selected Core, placement step or scope resets the page. Local stage previews preserve it.

## Graph context

Compare the ordered stage roles, edges, cache sources, reuse paths and branch structure of all backbone layers. Ignore layer numbers and weight values when comparing equivalent graphs. Determine the mode from model structure, never the model name or the count of steps that allocate weights.

- **Repeated identical layers** (Qwen example). Set `graphMode` to `overview`. Show the complete computation graph at left, including input, repeated backbone and output. A repeated block may carry a multiplicity label. Outline the region corresponding to the stage on the right. Keep surrounding stages visible. Update the outline when the placement step changes. Use `step.phase` to map layer-specific calls to a common frame, defaulting to `step.graph`.
- **Varying layers** (DSV41 example). Set `graphMode` to `stages`. List the actual stages of this layer in computation order, including those without resident allocations. Supply `graphStages` as an array of entries such as `{group:"L0", stages:[{id:"L0.proj",title:"Projection"},{id:"L0.reduce",title:"Reduction"}]}`. Match `step.graph` to a stage ID. For legacy plans the component falls back to distinct graph calls in the group. Supply explicit stages whenever this loses operations or ordering.
- Clicking a stage button changes only the local preview, caption and active marker. Preserve the URL, placement step, Core, address scope and page. Show the previewed stage name and identify the placement step when they differ. Do not send a preview to the model chapter or add full-layer and full-stage shortcuts. Reset the preview on placement navigation.
- Provide a tensor legend using the graph's actual colors and symbols. Include static weights, cache/state, activations, selection or routing data and operations as applicable. Explain muted or partial highlights. Highlight the deduplicated union of allocated and resolved reused tensor IDs only in the current stage. A tied head highlights its embedding while adding zero bytes. Clear highlights when previewing a different stage.
- Reuse the detailed parent SVGs with current tensor dimensions, normalization, residual and cache paths. Verify copied annotations, accessibility labels and cut boundaries against the active plan. Distinguish mathematical sums from the implementation's ordered accumulation. A stage-name chain alone cannot show these dependencies.
- Supply each SVG directly inside its host. The component enlarges it in a local dialog and restores the same node on close or Escape. Keep the hash and selection stable.
- Fit both SVGs in full by default. Supply a complete viewBox including labels and markers and preserve aspect ratio. Avoid minimum diagram widths, nested scroll panes and automatic panning to a single tensor. Reflow dense graphs when possible. Keep a complete default view even if optional magnification is available.

## Build a report

Use [examples.mjs](../scripts/examples.mjs) for Dense, MoE, packed FP4 (`packed()`) and sparse deployment (`sparse()`) examples. To generate an offline preview in a fresh output directory, run from this skill:

```sh
node --input-type=module -e "import {moe} from './scripts/examples.mjs'; console.log(JSON.stringify(moe()))" > plan.json
node scripts/report.mjs plan.json placement.html
```

Use unique paths outside the skill for real outputs. The builder refuses to replace an existing output. It embeds the complete model and needs no network. The fixtures are small arithmetic examples. Supply the actual ordered model and stage diagrams for a full report.

## Input contract

- A JSON object with `lang` (en or zh), `coverage` (evidence and exclusions), `topology` (ordered array of {name, columns, cores} in row-major physical order), `capacity`, `reserve`, `alignment` in integer bytes per Core, `addresses` (trial or deployment) and `steps`. Deployment mode also requires `layoutSource`. Core IDs are distinct nonnegative integers. Use a flat ordered grid labeled as such if topology is unknown.
- Optional `weightRegion: {start, end, alignment}` describes one common contiguous append window per Core, in bytes. Supply only with evidence for its limits and required start alignment. Exclude any fixed workspace above it. See [memory layout](memory-layout.md).
- Each step has a unique URL-safe `id` (letters, digits, dot, underscore, hyphen), `group` (contiguous layer label), `title`, `reason`, optional `graph` (stable graph call ID), `tensors` and `reuse` (prior tensor IDs). End with an explicit capacity step. Put unknowns and their consequences in coverage and step prose. A zero increment on a pending step means zero *registered* bytes.
- A tensor has unique `id`, ordered `axes`, `shape`, `dtype`, `source` and `shards`. Supply `category`, `rule`, `encoding` and full `copies` when relevant. Dtypes are FP4, FP8, E8M0, U8, BF16, FP16, FP32 or I32. Use a separate record for runtime allocations and encoded scale arrays. Do not include the high reservation in those records.
- Each shard has `owner` and `slice` (one [start,end] pair per axis, exclusive end). Add `group`, `rank`, zero-based `replica` and `allocation` where applicable. Each replica tiles the complete logical tensor exactly once. Optional `physical` is the padded storage shape in elements of `storageDtype` (defaults to tensor dtype). Native storage counts elements of the declared tensor dtype. The only supported dtype change is FP4 to U8. For that encoding, the last logical axis packs two values per byte and rounds each row up independently. The default physical shape replaces the last extent with its ceiling half. An explicit U8 shape counts bytes and must hold that full row-packed payload. Native transposed shapes pack along the physical last axis. Optional `bytes` includes physical allocation padding. `alignment` overrides the plan default. Provide `offset` only in deployment mode.
- Use `placementEngine().split(shape, axisIndex, orderedOwners, unit)` for even tile-based cuts. Use `scales(tensor, axisIndex, groupSize, dtype)` for co-located, group-aligned scales. Supply custom shards for other layouts. The helper preserves owner, rank, replica and source group. Adjacent rows from different groups remain separate. Include the returned tensor beside the weight. Assign any deployed scale offsets independently.
- For overflow supply `candidates`, each with a `name`, `cost` and `maps` keyed by affected step ID. Each value is a full permutation of physical owners in original topology order. Only own properties of `maps` select a permutation. Unlisted steps retain their owners even when the ID is `constructor`. Compare every candidate against the original owner mapping under identical trial packing. Keep imported offsets as a separate deployment baseline. On overflow at least one trial must improve both the original packing and the baseline by lowering the peak or reducing the failing owner count at equal peak, unless a separate quantified remedy is supplied. If a different mitigation is necessary, provide a `remedy` with `owner` (a hottest Core), `action`, positive integer `savedBytes`, `basis` and `cost`. Include the separate recalculation and remaining deficit in the basis. The renderer cannot verify a human-supplied estimate.

## Embed beside compute-graph

Import [ledger.mjs](../assets/ledger.mjs) and [view.mjs](../assets/view.mjs) in the report builder and inline their exported functions and [view.css](../assets/view.css) once as in [report.mjs](../scripts/report.mjs). Use safely serialized JSON. Local module imports from file URLs are not portable.

```js
const unmount = mountPlacement(root, spec, placementEngine(), {
  prefix: 'placement',
  overview(container) {
    return host.renderNetwork(container)
  },
  legend(container) {
    host.renderTensorLegend(container)
  },
  graph(container, callId, tensorIds, returnHash) {
    return host.renderStage(container, callId, {
      highlight: tensorIds, back: () => returnHash()
    })
  }
})
```

The host supplies these renderers from its `compute-graph` views. Mount responsive SVGs directly in the provided containers. In overview mode the overview renderer must provide exactly one visible SVG rectangle with `data-phase` matching each referenced phase. The component sets `aria-current="step"` on the active rectangle and styles the outline. Stage mode needs no overview renderer. Include the legend through the legend callback or within the stage renderer. The standalone JSON builder has no host diagrams, so use the embedding adapter for a full graph walkthrough.

Pass the active graph stage, highlight only this step's tensors, namespace SVG IDs and return an optional cleanup function. The host switches chapter visibility on hash changes. The component owns `#placement/step-id/core-id` and its `/overflow` suffix for first-failure links. The standalone builder sets `standalone: true` so Back to an empty hash restores the initial step and Core. Embedded reports leave the empty hash and unrelated routes to the host. Use a unique prefix per instance. Preserve older anchors in the host adapter. Call unmount before replacing the component. Failed initialization and throwing adapter cleanup release placement listeners and clear the mount point. For another language provide trusted label translations keyed by the English strings via options.labels. Keep model text in the plan.
