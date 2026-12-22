# Source tensor contract: c1_reuse_fa

The device images for C1 reuse and L25 determine the softmax prefix maximum in the logical order of window and compressed blocks. The FP32 exponential sum forms the denominator; PV uses unnormalized exponential weights rounded to BF16. Each attention shard requires atol=0.002, rtol=0.016, zero out-of-tolerance elements and NRMS≤0.008, and also checks the Recipes comparison rules for the complete logical output.

## Source 120-Core deployment

Read selected IDs and valid counts from the source layer, access the compressed cache through page tables, and use this layer's Q and private window. Each FA query has two groups of 32 heads; each group uses 5 Cores to partition S, with 8 heads per PE. There are at most 128 window positions plus 512 compressed positions; each group root delivers [32,512].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Locate window and compressed records | Q BF16 [8,64,512], sink FP32 [64]; at most 128 window slots and at most 512 compressed IDs per query | Two groups of 32 heads per query; 5 Cores partition S in each group, with 8 heads per PE. Window-only mode partitions positions as 26/26/26/25/25. In sparse mode, the first Core handles the window, and each of the other 4 Cores handles at most 128 compressed records | Window U8[256,544] contains FP8[512]+BF16[16]; each compressed-pool row U8[320] contains 256 B of E2M1 FP4[512] codes and BF16[32] scales, grouped by 16 channels |
| Score and merge within group | Valid records decode to BF16[512]; skip window -1; locate compressed positions through the page table with 128 rows per page | Each head on each Core computes QK, an FP32 maximum and denominator; PV weights are rounded to BF16. The 5 Cores exchange statistics, counting sink once per head | Each group root publishes BF16[32,512], totaling [8,64,512]; WO-input reads heads from 16 roots |

[Reuse attention](../../operators/sparse_attn/kernels/orchestration/reuse.py)
binds the L24 selection headers in place. Each header contains one count,
up to 512 ordered positions and -1 padding. With Host IDs, only the actual
index segment for each active primary is initialized. Lane 0 reads the
visible window. Each active compressed pair shares a page lookup and a
home-GM read through the indexed-row multicast. The two receivers decode
their own local bytes after the paired barrier in kernel 134. A dynamic
receiver reads its own count from the L24 header. A static receiver uses
its planned width. Empty lanes still join the five-Core reduction.

The following device final-state view is for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/sparse_attn/kernels/orchestration/reuse.py)

C1 reuse follows the [common attention kernel](../sparse_attn/tensor-shapes.md).
Window QK uses Cube multiplication. Compressed QK rounds the sum of each
K16 panel once to FP32. The root rescales the running numerator in rank
order, divides by the FP32 denominator and casts the FA output to BF16.
