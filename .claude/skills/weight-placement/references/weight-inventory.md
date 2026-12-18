# Weight inventory

Walk backward from delivered outputs and reconcile with a forward pass over every layer family. Use the stable graph value IDs and stage call IDs. Preserve separate identities for repeated layers even if they use the same implementation. Record all consumers for shared parameters.

| Object | Count |
| ------ | ----- |
| Token embedding, position parameters and vocabulary projection | Vocabulary, hidden axis, precision, padding and explicit weight tying |
| Attention and mixtures | Q/K/V or latent projections, grouped output, compression, indexes, sink, head grouping, normalization, bias and mixing coefficients |
| Dense and expert FFN | Gate, Up, Down, router, bias and shared experts, multiplied by distinct resident instances |
| Weight encoding | Packed values, static scales, zero points, padding, replicated panels and empty preallocations |
| Non-weights | Dynamic scales, lookup tables, KV state, external inputs, routing records, scratch, code, stacks and platform reservations in separate categories |

For each logical tensor keep ID, layer, phase, producer, consumers, axes in order, shape, logical dtype, encoding, sharing identity, source and resident policy. Keep derived physical slices and memory identities alongside the logical record. Preserve unresolved objects in a named step or coverage note with their blocked conclusions. An unpriced object contributes no *known* bytes and its true size remains unknown.

Introduce a tied table once. At each later use, reference its original ID and explain any transpose or extra storage. A separately encoded copy consumes its own space. Reused cache records do not imply reuse of the weights that generated them.

Before placement compute an independent model-level estimate from dimensions and resident counts. For three matrices of shapes [I,D], [I,D], [D,I] using FP4 codes and one E8M0 scale per 32 input values, an expert takes 3 × I × D × (1/2 + 1/32) bytes when both axes divide 32 evenly. For D=5120 and I=2304 this is 18,800,640 bytes before duplication and allocation gaps. Multiply by resident instances, never by top-k.
