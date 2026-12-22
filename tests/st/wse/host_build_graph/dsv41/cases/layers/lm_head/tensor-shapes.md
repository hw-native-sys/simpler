# LM head layer

The layer reuses the standalone full-vocabulary projection as one task. All 120 owners hold a verified local copy of normalized BF16 X[8,5120] before launch (one request, MTP7). Each of the 120 Cores loads X[8,64] panels into its Shared B storage. Four PEs use row-major W[N,5120] shards as Local A and accumulate in K64 order. Every panel updates all 17 partial-sum groups before the next panel, so each Core reads X once. The [16,8] register result converts to BF16 before transposed writes to [8,N]. Eighty Cores deliver 1072 columns each; forty deliver 1088 columns each, covering the full vocabulary of 129280 columns.

[Shared panel reuse, tail PE participation, owners and read addresses](../../lm_head/tensor-shapes.md)
