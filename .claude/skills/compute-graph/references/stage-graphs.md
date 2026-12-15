# Stage views

## Define a stage by its result

Work backward from a delivered value or state update. Keep operations together when they jointly produce the same handoff. Split where a named result has an independent consumer, a changed lifetime, a reusable mathematical boundary or a distinct state transition. A kernel name, transfer or synchronization point alone creates no new mathematical stage.

Before layout, record each stage's stable ID, layer family, path conditions, result and consumer, external activations and parameters, state read and write versions, intermediate shapes, formulas, numerical conversions, assumptions and evidence. A value crossing the boundary has one producer and all its consumers listed. Map aliases to that identity. Resolve conditional producers by layer or path.

## Dependency and expansion

1. Draw the principal result top to bottom. Keep parallel projections aligned. Connect parameters directly to their operations. Draw skip paths around the relevant frames. Avoid a sequence of unconnected boxes or control-order arrows masquerading as tensor edges.
2. Keep small operations visible and give reusable composites local expansion. Place controls on the frame or operation with distinct links for standalone views. Avoid duplicate link lists. Stop at tensor operations. See [interaction](interaction.md).
3. Preserve axis order and reduction extent. Identify slicing, concatenation, permutation, broadcast, masking and scale updates where they affect the result. Mark units on position, time, group, head and expert axes. Distinguish padded capacity from valid elements.
4. Put the representative granularity and repetition mapping in the caption. Put long derivations and source references in disclosure panels. Keep the main formula readable without opening a panel.

## Example of a grouped output projection

Combine input preparation and both projections when their common deliverable is the hidden activation. Show a bypass and inverse rotation joining before quantization. For G groups, use X[G,J] and A[G,K,J] to produce U[G,K]. Quantize along K, then flatten in group order with global column g × K + k. Apply B[O,G × K] to the full flattened vector. Supply both codes and scales to each low-precision product. If G = 8 and K = 1024, check that column 8191 contributes. A single group of 1024 columns cannot describe that final reduction.

## Acceptance

Compare the diagram to the interface record in both directions. Verify every producing layer, dtype, branch, join and updated state. Check first and last groups and a masked or empty case where defined. Ensure links retain caller identity, old state has no edge from a future write, and execution details never replace the mathematical handoff.
