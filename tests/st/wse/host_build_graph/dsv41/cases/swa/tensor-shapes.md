# Source tensor contract: swa

## Source 120-Core deployment

Each of the 8 queries has Q [64,512]. Each query is split into two groups of 32 heads, each using 5 Cores to partition the sequence; the 128 window positions are split as 26,26,26,25,25. Each PE computes 8 heads, and the group root delivers [32,512].

Draft uses the same K134 reduction with a noncausal visibility table. The first
seven rows each reference the eight original records, n incremental records,
and seven temporary records in that order. The final row has no visible
records. Its two half-head groups still synchronize. In the composed Draft
graph, groups 32 through 47 each reduce 19 times and Group 2 publishes once.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Window selection | Q BF16 [8,64,512], window U8[256,544], slot I32[8,128], sink FP32[64] | 8 queries × 2 groups of 32 heads × 5 Cores; 8 heads per PE, with window positions in the group split as 26/26/26/25/25 | Each record has 512 FP8 codes followed by 16 BF16 scales, each covering 32 channels; read valid windows by slot and skip -1 |
| Merge within group | Local QK, maximum, FP32 denominator and weighted V | Merge across five Cores, counting sink once per head; empty shards participate in synchronization, and an empty window produces zero | Each root delivers BF16[32,512] to WO-input, for total output BF16[8,64,512] |

The [online softmax](../sparse_attn/tensor-shapes.md#entry-selection-and-precision)
uses the shared maximum of the sink and all valid keys in the tile. `empty_window` has only the sink in its denominator.

The following device final-state view is for `padded_window`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `attention` | `[32, 512]` | bf16 | 0–1,3–4,30–31,33–34,60–61,63–64,90–91,93–94 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/sparse_attn/kernels/orchestration/deploy.py)

`spread_window` places the largest score of the first query on the last rank. Channel 1 cancels exactly when all ranks use the same tile peak. The remaining queries spread their valid keys across all five ranks.
`whole_window` scales the same KV records by eight to expose BF16 rounding at shard boundaries.
