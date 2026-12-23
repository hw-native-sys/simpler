# l20_c1_full

The default Gate score producers store `selected` and `weights` for token `r`
on child `r % 4`, Core `r // 4`. Slot outputs use the expert placement.

The L25 fixture runs the full native predecessor and its original golden checks.

## Current 120-core deployment

The standalone case submits the complete layer once on four Devices.
The root has 120 SRAM window bindings and one home-GM view per child.
The default Gate and expert placements retain four result slots.

K60 uses HC norm shards directly. It writes the eight normalized BF16
prefixes consumed by K132 and updates the compressed pool using the main
KV page table. K132 writes 68-byte index records to the eight owners of
the split and combined layouts. Both Q and K use adjacent RoPE followed
by direct MXFP4 RNE by default. A nonempty history requires the original
`index_cache_basis`, which L24 checks before rescoring.

One 15-Core group serves each token. Only the scoring stripes need a
2,176-byte Q row and 32 BF16 weights. K138 joins the four PEs at the
root, exposes ten selection headers and publishes 15 candidate records
per token. The first candidate record aliases its local root. The batch
initializes the unused -1 tails once. K138 transfers a count and the
bounded ID prefix while preserving the full I32[513] and I32[2049] views.

K134 depends on the completed Scan, Query and Window branches. Lane zero
in each five-Core group processes the private window. For the 9 to 16
visible positions per token, one primary reads the required page prefix
and the valid 320-byte records. It shares them with the other half of
the heads. All 16 groups retain their original reduction order.

The following is the device end-state view for `l20_c1_full`. Shapes include the capacity and padding actually observed in this case.

| End-state tensor | Observed shape per owner | dtype | Logical owner |
| ---------------- | ------------------------ | ----- | ------------- |
| `split_k` | `[128, 64]` | u8 | 0–7 |
| `split_s` | `[128, 4]` | u8 | 0–7 |
| `combined_k` | `[16, 544]` | u8 | 0–7 |
| `compressed_pool` | `[256, 320]` | u8 | Shared home GM |
| `selected_positions` | `[1, 2052]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
| `cand_pool` | `[1, 8196]` | u8 | 0–119, one I32 count and 2048 block IDs per Core |
| `candidate_blocks` | `[1, 8196]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
| `compressed_pages` | `[1, 8]` | u8 | 0 |
| `combined_pages` | `[1, 4]` | u8 | 0 |
| `slot0_result` | `[16, 5120]` | bf16 | 0 |
| `slot1_result` | `[16, 5120]` | bf16 | 30 |
| `slot2_result` | `[16, 5120]` | bf16 | 60 |
| `slot3_result` | `[16, 5120]` | bf16 | 90 |
| `window` | `[256, 544]` | u8 | 0–1, 3–4, 6–7, 9–10, 12–13, 15–16, 18–19, 21–22, 24–25, 27–28, 30–31, 33–34, 36–37, 39–40, 42–43, 45–46, 48–49, 51–52, 54–55, 57–58, 60–61, 63–64, 66–67, 69–70, 72–73, 75–76, 78–79, 81–82, 84–85, 87–88, 90–91, 93–94, 96–97, 99–100, 102–103, 105–106, 108–109, 111–112, 114–115, 117–118 |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_count` | `[1, 8]` | u8 | 24–25, 54–55, 84–85, 90–119 |

## Task order and tensor sources

[hc_qa](../../hc_qa/tensor-shapes.md) → [qa_norm](../../qa_norm/tensor-shapes.md) → [window_qkv](../../window_qkv/tensor-shapes.md) → [window_cache](../../window_cache/tensor-shapes.md) → [c1_compressor](../../c1_compressor/tensor-shapes.md) → [Q](../../q/tensor-shapes.md) → [Weights](../../weights/tensor-shapes.md) → [K](../../k/tensor-shapes.md) → [C1 retrieval](../../c1_retrieval/tensor-shapes.md) → [sparse_attn](../../sparse_attn/tensor-shapes.md) → [wo_input](../../wo_input/tensor-shapes.md) → [wo_projection](../../wo_projection/tensor-shapes.md) → [hc_ffn](../../hc_ffn/tensor-shapes.md) → [gate](../../gate/tensor-shapes.md) → [ffn](../../ffn/tensor-shapes.md)

The source layer publishes I32[2049] candidate headers, I32[513] selection headers, split/combined K, the compressed pool, and page tables. Valid counts and IDs share the header. [Address lookup](../../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses)

## Precision and handoff

The standalone CPU reference calls `evaluate_recipes` with its default mHC
coefficients. The device uses compensated WQ-B, WO-A and FFN projections, BF16
Gate and Up outputs before SwiGLU, Recipes Gate dispatch and online softmax.
The eight queries see 9–16 positions each in the short case and
131,065–131,072 in the [128K case](../context-128k.md). Both `selected_positions`
and `candidate_blocks` must match exactly, including order, count and padding.
The compressed pool, both page tables and `split_s` also require an exact
comparison in addition to the complete `layer_precision` check.
The separate exact `cand_pool` check compares all 120 records against the
eight independent candidate headers, including the count and -1 padding.
The file archive retains each copy and each root. Its reader verifies the
replica reference against the roots and reruns the complete precision group
on the other 118 fields.

Each K layout has an independent budget of `round(0.01 * bytes)` for
newly written FP4 payloads on the first owner. For this batch that is
5 of 512 bytes. Scale bytes, history and unwritten slots must match exactly.
All seven other copies must match the first owner byte for byte. Both
layouts also check dequantized K values. The [shared reference](../../common/golden/layer_math.py)
defines the separate weight, expert output and dequantization limits.

The caller can set `attention.pool_offset` in bytes relative to the shared
GM home window. The default is the next free aligned offset. An explicit
offset does not lower the high watermark. The explicit placement test
uses 16 MiB, the four-PE K postprocess and every actual K134 home view.

The successful layer wait publishes the cache and candidate records
together. The eight roots and all 120 ordered destinations remain live
through the L24 handoff and the final comparisons.

Gate dispatch rounds MX scales up for both local and remote inputs. Each
valid expert row has an independent `FFN_RESULT` budget (relative difference
threshold 0.002, at most 1% outside). Padding must match exactly.
