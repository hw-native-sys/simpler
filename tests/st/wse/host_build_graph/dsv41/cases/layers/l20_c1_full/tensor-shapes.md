# l20_c1_full

This document preserves the source model shapes and logical owner numbering. Source Plan commands refer to kernel-lib; native execution uses the sibling test entry. The migration report records the actual native Device/Core bindings and transport differences.

## Current 120-core deployment

L20 produces the main KV, split and combined index K, per-query candidate blocks, valid counts, and this layer's TopID. Outputs are collected separately in four routed/shared slots; the four roots are 0, 30, 60, 90.

Compressor Task 81 passes the full normalized row to K and writes Bailu according to the main KV page table. K pipeline Task 132 preserves the 68 B record and writes index replicas according to both page tables within the same task. Each Q head consists of a 64 B codeword and a 4 B scale; each query has 32 scaled BF16 weights (64 B in total). The layer invokes `c1_retrieval` for a full scan and obtains both root-core results from the same `c1_retrieval_scan_and_select`; `selected_positions` goes to the `sparse_attn` deployed directly by the layer, while `candidate_blocks` and read-only combined K go to L24.

The following is the device end-state view for `l20_c1_full`. Shapes include the capacity and padding actually observed in this case.

| End-state tensor | Observed shape per owner | dtype | Physical owner |
| ---------------- | ------------------------ | ----- | -------------- |
| `split_k` | `[128, 64]` | u8 | 0–7 |
| `split_s` | `[128, 4]` | u8 | 0–7 |
| `combined_k` | `[16, 544]` | u8 | 0–7 |
| `compressed_pool` | `[256, 320]` | u8 | Bailu |
| `selected_positions` | `[1, 2052]` | u8 | 0, 3, 30, 33, 60, 63, 90, 93 |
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

[hc_qa](../../hc_qa/tensor-shapes.md) → [qa_norm](../../qa_norm/tensor-shapes.md) → [window_qkv](../../window_qkv/tensor-shapes.md) → [window_cache](../../window_cache/tensor-shapes.md) → [c1_compressor](../../c1_compressor/tensor-shapes.md) → [LI frontend and QLI](../li_frontend/tensor-shapes.md) → [sparse_attn](../../sparse_attn/tensor-shapes.md) → [wo_input](../../wo_input/tensor-shapes.md) → [wo_projection](../../wo_projection/tensor-shapes.md) → [hc_ffn](../../hc_ffn/tensor-shapes.md) → [gate](../../gate/tensor-shapes.md) → [ffn](../../ffn/tensor-shapes.md)

The source layer publishes I32[2049] candidate headers, I32[513] selection headers, split/combined K, the compressed pool, and page tables. Valid counts and IDs share the header. [Address lookup](../../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses)

`selected_positions` publishes valid position IDs in compressed TopK order, without guaranteeing ascending index order.
The current short-history fixture has 8 queries with 9–16 visible positions each, all below 512; the checker independently
verifies the complete visible set, count, uniqueness, and trailing -1 padding. `candidate_blocks` is still published in ascending block ID
order. Shared attention directly consumes the device selection order, and terminal numerical tolerances remain unchanged.
