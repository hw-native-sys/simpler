# C1 candidate capacity

The `capacity` scenario aliases [C1 retrieval](../../../operators/retrieval/spec.md)
case `candidate_capacity`. Starting at position 16401, eight queries share the
120-Core scan. Each query uses 15 Cores and four PEs per Core. The first query
has zero weights, so every complete eight-position block ties and the partial
tail must still be retained. The checks cover the Top-512 position IDs and the
Top-2048 candidate block IDs, including counts, padding, tie order and exact
BF16 weights on every Core.
