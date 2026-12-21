---
name: compute-graph
description: Create or revise offline interactive tensor computation graphs for models, layers, stages and mathematical operators. Use for tracing data flow, attention visibility, numerical semantics and local expansion from model specifications or implementation evidence, independent of any hardware platform.
---

# Compute graph

Generate a self-contained HTML document or embed views in a parent report. Use the requested output language. No hardware configuration, checkout, example page or running model is required. Keep existing view IDs, selections and links when editing.

## Derive the contract

1. Identify the model version, execution mode, requested boundary and evidence for each component. Read the configuration and mathematical definitions. Check available reference code, device bindings and tests. Distinguish target, observed, host-supplied and inferred edges. Never label a static graph as a verified run.
2. Record requests, positions per request, prior history, emitted positions and accepted tokens separately. Trace one position t by default. Give the mapping back to full axes, such as x[t] with shape [D] in X with shape [B,T,D]. Include other positions wherever a reduction, pairing, cache update, prediction or routing depends on them.
3. For each value record a stable ID, producer, consumers, ordered axes, shape, dtype, valid domain and state version. Derive edges from data dependencies before layout. Keep indexing such as X[b,t,:] separate from metadata such as BF16 [B,T,D]. Use symbolic unknowns and list any blocked conclusions.
4. Read the [network rules](references/network-graphs.md), [layer rules](references/layer-graphs.md) when a layer is expanded, [stage rules](references/stage-graphs.md) for composite paths and [operator rules](references/operators.md) before drawing mathematical detail. Never infer mathematical semantics from a device resource limit.

## Attention visibility and state

Derive the visible set for each query from the model's causal, padding, sliding-window, sparse or other masks and any explicit user policy. A cache's allocated slots, logical positions, retained records and visible keys are distinct. Resolve the order of current-token insertion and reading. Track K and V versions and any grouped head mapping separately.

- Capacity C alone establishes a storage bound. With one slot per token and no other backing store it covers at most C retained tokens. If overflow behavior is unspecified, end the supported path there and label overflow unspecified. Do not silently wrap, truncate, evict, or reinterpret the model as sliding-window attention.
- Show an alternative eviction policy as a separate conditional path with its source and effect on outputs. A user-selected change to the model must remain identifiable. Address reuse or paging alone never authorizes dropping a visible key.
- Boundary check for full causal attention with C = 512 and sliding disabled: at position 513 (one-based, including the current token), 513 equal scores and only the first V equal to one give 1/513. Eviction gives zero. Mark insufficient capacity or explain how the older value remains accessible.

## Choose levels and interaction

Use one selector with nonempty groups for Network, Layer when needed, Stage and Operator. Show one primary view at a time. Keep direct links, parent context and browser Back. Page depth is independent of computational depth.

- A network expresses recurrence, layer families and long-lived state. A layer shows the full residual and parallel paths. A stage composes operations to produce one defined result. Keep names such as Self-Attention, SwiGLU FFN, Gate, Up and Down.
- Within a view, expand a composite at its call site. Stop recursive expansion at tensor operations such as MatMul, Add, Mul, Exp, ReduceSum and Gather. A linear projection can end at MatMul with an explicit transpose and optional bias. Offer a separate scalar derivation on demand. Exclude it from Expand all.
- Use ellipses for tensors, rectangles for operations and labeled frames for expandable groups. Keep the external input and output edges attached to stable boundaries. Use the [local expansion component](references/interaction.md) or implement its invariants in the host renderer. Never replace the whole graph to inspect one local group.
- Keep hardware allocation, addresses, launch order and communication in the enclosing deployment report. Retain layout or arithmetic differences that affect the model result.

## Verify before delivery

Trace every output back to all inputs, weights, caches and masks. Check reduction extent, broadcasts, shapes, rounding, residuals, shared parameters, and the first and last repeated instance. Compare against independent expected results. Exercise every view and reachable expansion state for small graphs, including collapse, sibling combinations, two calls of the same operator, keyboard navigation, narrow and desktop layouts. For large graphs report which state combinations were sampled. Verify offline operation, link targets, accessible labels and non-overlapping connectors.

From this directory run `node --test tests/*.test.mjs` and the synchronization check described in the operator rules. State the tests actually run and any missing evidence.
