# Layer views

Apply the same detail to a repeated block in the network and to a standalone representative. A standalone view identifies the representative, all equivalent layer numbers, the input granularity and any tested subset. Preserve the selected layer number when resolving a family template.

## Record the interfaces

For one invocation identify activation and residual sources, width and dtype, parameters and sharing, runtime coefficients, position and masks, old and new state, selected IDs and valid lengths, output consumer and next-layer state. Track distinct residual streams and precomputed coefficients separately. Keep the host boundary explicit.

Construct the complete data flow before drawing stage boundaries. Use an incoming tensor once and fan it out to all consumers. For pre-norm attention the unnormalized residual bypasses normalization and the normalized value feeds the projection. Feed the post-attention result into both the second residual and the FFN input path. For post-norm or parallel variants derive the appropriate fork and join from the definition.

## Compose stages

- Place titled stage frames from top to bottom with parallel branches side by side. Keep bypass arrows outside the frames and end each at its actual Add or mixer. Show a tensor once at each handoff, with distinct IDs for old and updated state.
- Show Q, K and V sources, rotation range, cache append, selection and attention output. Resolve any reused KV or selection to a named source layer. Do not run a skipped compressor in a reuse layer.
- In SwiGLU, split the same input into Gate and Up, apply the specified nonlinearity to Gate, multiply and feed Down. For MoE show router, selection, dispatch, expert outputs, weights, reduction and shared contributions. Distinguish capacity, valid rows and requested experts.
- Local controls toggle just their own frame. Provide a separate direct-stage link when a focused view is useful. Keep tensor operations single nodes at maximum expansion.
- For a case ending at expert rows or another intermediate, mark the actual output and valid range. Show later model paths as conditional or inferred only with evidence. Do not draw them as executed.

## Acceptance

Trace both incoming and outgoing edges of every frame. Check missing branches, duplicated work, unintended ordering between independent branches, state aliasing and injected data. Compare representative paths at their differences. Check the collapsed overview, one expanded branch, nested expansion and full tensor-level expansion without changing the layer boundary.
