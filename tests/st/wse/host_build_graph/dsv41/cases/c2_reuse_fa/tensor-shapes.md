# Source tensor contract: c2_reuse_fa

## Source 120-Core deployment

Read selected IDs and valid counts from the source layer, access the compressed cache through page tables, and use this layer's Q and private window. Each FA query has two groups of 32 heads; each group uses 5 Cores to partition S, with 8 heads per PE. There are at most 128 window positions plus 512 compressed positions; each group root delivers [32,512].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Locate window and compressed records | Q BF16 [8,64,512], sink FP32 [64]; at most 128 window slots and at most 512 compressed IDs per query | Two groups of 32 heads per query; 5 Cores partition S in each group, with 8 heads per PE. Window-only mode partitions positions as 26/26/26/25/25. In sparse mode, the first Core handles the window, and each of the other 4 Cores handles at most 128 compressed records | Window U8[256,544] contains FP8[512]+BF16[16]; each compressed-pool row U8[320] contains 256 B of E2M1 FP4[512] codes and BF16[32] scales, grouped by 16 channels |
| Score and merge within group | Valid records decode to BF16[512]; skip window -1; locate compressed positions through the page table with 128 rows per page | Each head on each Core computes QK, an FP32 maximum and denominator; PV weights are rounded to BF16. The 5 Cores exchange statistics, counting sink once per head | Each group root publishes BF16[32,512], totaling [8,64,512]; WO-input reads heads from 16 roots |

The `fixed_batch` case gathers eight selection headers onto 80 receivers
and runs the C2-specific Fetch (ID 56). The segment gather (ID 120) admits
owners 0 through 118 in rank order. All 119 members enter both PE lane
barriers, including 39 owners with no data to transfer. The four native
Device groups contain 30, 30, 30 and 29 Cores per PE. Fetch and attention
each launch only the 80 FA owners. Each lane owns two u32 lengths,
window then compressed. Only the 64 cache lanes supply record inputs to
attention (ID 134). Each supplies a one-word lengths view at byte offset 4
and the original 128 by 320-byte record buffer. Lane 0 consumes the window.
C2 uses regular softmax.

The following device final-state view is for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c2_reuse_fa/kernels/orchestration/deploy.py)
