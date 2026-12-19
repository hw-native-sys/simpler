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
Cores on its logical reticle in column-major order. Each recipient
gathers the BF16 projection for its own token and writes its encoded
row into the eight-row view at byte 64 of its Q records. The row stride
is 2176 bytes. Its own row contains 32 contiguous 68-byte records,
each with 64 packed code bytes followed by four scales. A single-row
scan view uses stride zero. L20 can assign fewer Q recipients and
copies only missing rows from the first producer of the token.

The BF16 hidden state `[8,5120]` and weights `[32,5120]` supply 80
ordered K64 shards. The weight owner at rank 37 publishes scaled BF16
`[8,32]`. Each scan recipient gathers 64 bytes for its token, with 16
bytes per PE. The default delivery reads the 512-byte matrix directly
from source SRAM, with 1920 bytes read by same-Device consumers and
5760 bytes by same-domain peer Devices. No Q row moves in this step.

## Observations

Both `fixed_batch` and `query_midpoints` compare all 120 local U8
`[1,2176]` records and BF16 `[1,32]` weight rows exactly in logical block
order. The midpoint case also checks token zero's BF16 `[32,128]`
RoPE values before quantization. Its heads cover positive and negative
E2M1 ties, both immediate BF16 neighbors, and an all-zero head.
The [C2 writeback case](../c2_cache_writeback/tensor-shapes.md) consumes
the same views with a real retrieval scan.

C2 Full uses fused Q with FP32 rotation inputs and ABI mode 3. The fused K history uses `rope-mxfp4-fused-k-v1`. Rebuild history from the original keys when switching from the standalone quantization basis.
