# Indexer Q and weight delivery

The two whole cases compose [Q](../q/tensor-shapes.md) and
[Weights](../weights/tensor-shapes.md) on four Devices with 30 Cores
and four PEs per Core. Each block follows the caller's owner map.
Owner `o` places the Q record on child `o // 30`, Core `o % 30`.
The child indexes the ordered list of selected Devices.

## Projection and scan

Eight prequantized QR rows supply E4M3 `[8,1280]` and E8M0 `[8,40]`.
The independent Q projection uses 32 weight heads of shape `[128,1280]`
with one scale per 32 columns. The 64 output shards cover 64 channels
each. RoPE rotates adjacent pairs in the last 64 columns of each head.
The default path quantizes the BF16 result to MXFP4 with ties to even.
The explicit Hadamard path carries a distinct cache basis.

A token has 15 recipients, covering three adjacent columns of five
Cores on its logical reticle in column-major order. Each recipient collects
the missing 128-byte half-heads in order. A local half-head is produced at
its final offset in the assembled RoPE row. The explicit Hadamard path
also reserves 8 KiB of stable zero padding. Each receiver writes a single
2176-byte packet with 32 contiguous 68-byte records. Its scan view uses
stride zero.

The BF16 hidden state `[8,5120]` and weights `[32,5120]` supply 80
ordered K64 shards. In the independent cases the owner at rank 37
publishes scaled BF16 `[8,32]`. The colocated recipient consumes its own
64-byte row directly. The other 119 recipients read a total logical
7616 bytes of weights. Each receiver reads its missing projection halves
and weight row in the same Post task. Two full-die Group barriers cover
readiness and completion.

A single grouped invocation places 20 Weights, 16 projection and 30
Post Blocks on each Device. In a full layer, the same projections read
the live HC and QR operands. Only active Scan roles request Post outputs.
The Query delivery and Scan barriers cover those cross-Device reads.

## Observations

Both `fixed_batch` and `query_midpoints` compare all 120 local U8
`[1,2176]` records and BF16 `[1,32]` weight rows exactly in logical block
order. The midpoint case also checks token zero's BF16 `[32,128]`
RoPE values before quantization. Its heads cover positive and negative
E2M1 ties, both immediate BF16 neighbors, and an all-zero head.
The [C2 writeback case](../c2_cache_writeback/tensor-shapes.md) consumes
the same views with a real retrieval scan.

The replay case compares each original array after the first execution and
a second invocation without initialization. It then binds the midpoint
inputs at the same Worker offsets and compares them with a fresh Worker.

## Recipes replay

[The fixed-batch replay](recipes.py) calls the A5 implementation of
`OpKernel.indexer_prolog_qw` at cann-recipes-infer revision `2239704f`.
The C2 replay pairs the two halves of the final 64 channels for RoPE.
It checks `index_q` and `index_scale` exactly and compares `index_weights`
with the Recipes tolerance. The standalone C1 case pairs adjacent channels.

C2 Full uses fused Q with FP32 rotation inputs and ABI mode 3. The fused K history uses `rope-mxfp4-fused-k-v1`. Rebuild history from the original keys when switching from the standalone quantization basis.
