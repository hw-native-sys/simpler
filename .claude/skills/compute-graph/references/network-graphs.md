# Network views

## Pick the smallest faithful overview

Walk the layer sequence first. For each layer record its inputs, operations, state reads and writes, outputs and cross-layer producers. Test whether one template can replace every layer while preserving those edges.

- For a uniform stack expand one complete layer in a repeat frame between the embedding and output modules. Show input, both residual additions, normalization and parallel paths. Label the repeat count and explicitly feed the output state of layer l to layer l+1. Keep separate caches and parameters per layer unless sharing is specified.
- For a heterogeneous stack show the ordered family ranges and cross-layer handoffs. Link each family to a complete representative layer. Group nonadjacent instances only when a formula identifies the corresponding sources unambiguously. Preserve every layer in execution order even when several links target one view.
- Layer numbers, values of weights, minor dimension changes, placement and kernel fusion do not justify separate families when a parameterized view retains all dependencies. A changed branch, new write, skipped operation or change of state ownership can require another view. Dynamic expert selections alone need no additional layer templates.

## Draw the chain

Start and end at the specified model boundary. Include lookup, final normalization, logits, sampling and next-step feedback only where supported. Explicitly mark external inputs and outputs for partial cases. When a selection or projection shares an embedding parameter, use one logical ID with two consumer edges. A shared view alone does not establish shared weights.

Run the main path vertically. Keep residuals and persistent state in their own lanes. Use arrowheads and named endpoints at family boundaries. Label recurrence separately from intra-step data flow. A cache read from an earlier layer must identify its writer independently of the activation producer. A sampled execution that skips intervening layers belongs in a separate annotation or view.

## Acceptance

- Enumerate layer IDs from the rendered ranges and compare them with the specification for omissions and duplicates. Check the first and last layer and both sides of each family transition.
- Pick a position and identify its query, visible keys and values, head grouping, cache updates, reused state and residual paths. Follow one recurrence and the final output.
- From each summary frame, open the correct family or stage and return to the original instance. Keep the path understandable without opening details.
