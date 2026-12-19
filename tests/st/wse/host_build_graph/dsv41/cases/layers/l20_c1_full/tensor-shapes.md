# l20_c1_full

The kernel-lib contract is `7ac79f42060231d9b320d50587ae83337497b235`. The L25 fixture runs the full native predecessor and its original golden checks.

## Current 120-core deployment

The basic layer uses one Run, one grouped NEXT_LEVEL node across all four
Devices and one completion wait. The optional multi-layer Combine follows
the layer node in that same Run. Q, Weights and K reuse the standalone
native stages. K only projects on child zero, so the task ranges recorded
for later stages can differ by child. Group 7 synchronizes peer reads.
The two scan tokens use independent summary tables and share the four
per-PE local barriers because they execute the same collective rounds.

The default graph uses 27 domain rounds. The MLA fence before the
last query and window gathers already covers the normalized compressor
input. Q projection, Q encoding, Weights projection and K projection
depend on local delivery tasks. Keep the fences before peer gathers,
reductions, scan delivery and candidate collection.

L20 produces the main KV, split and combined index K, per-query candidate blocks, valid counts, and this layer's TopID. Outputs are collected separately in four routed/shared slots; the four roots are 0, 30, 60, 90.

Compressor Task 81 passes the full normalized row to K and writes shared home GM according to the main KV page table. K pipeline Task 132 preserves the 68 B record and writes index replicas through a dependent native transfer to all eight owners. Each Q head consists of a 64 B codeword and a 4 B scale; each query has 32 scaled BF16 weights (64 B in total). The retrieval scan writes both root-core headers and delivers ten local selection copies per query.

Both Q and K use adjacent RoPE followed by direct MXFP4 RNE by default.
Nonempty K history must carry the exact `index_cache_basis`. L24 checks
this tag before rescoring L20's `cand_pool` using `split_k`, `split_s`
and their page table. Each of the eight tokens has 15 scan Cores.
Each Core reads the token's 2176-byte Q record locally and
gathers one BF16 [1,32] weight row from the single owner. A custom Q
placement adds a Q transfer for each missing receiver only.

Within Scan 138, the four PEs at each query root join before distributing
the 2052-byte selection to the first two columns. After Scan completes,
`gen_cand_pool` (120) gathers each 8196-byte candidate header onto the
15 Cores of that query. The four PEs copy 2049 bytes each. Fetch 56 reads
local selection copies and paged KV, then Attention 134 consumes the local
records. Each of the 16 head groups has one window lane and four cache
lanes. The 64 cache lanes each have capacity for 128 records of 320 bytes
and one U32 length.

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

[hc_qa](../../hc_qa/tensor-shapes.md) → [qa_norm](../../qa_norm/tensor-shapes.md) → [window_qkv](../../window_qkv/tensor-shapes.md) → [window_cache](../../window_cache/tensor-shapes.md) → [c1_compressor](../../c1_compressor/tensor-shapes.md) → [Q](../../q/tensor-shapes.md) → [Weights](../../weights/tensor-shapes.md) → [K](../../k/tensor-shapes.md) → [C1 retrieval](../../c1_retrieval/tensor-shapes.md) → gen_cand_pool → Fetch → [sparse_attn](../../sparse_attn/tensor-shapes.md) → [wo_input](../../wo_input/tensor-shapes.md) → [wo_projection](../../wo_projection/tensor-shapes.md) → [hc_ffn](../../hc_ffn/tensor-shapes.md) → [gate](../../gate/tensor-shapes.md) → [ffn](../../ffn/tensor-shapes.md)

The source layer publishes I32[2049] candidate headers, I32[513] selection headers, split/combined K, the compressed pool, and page tables. Valid counts and IDs share the header. [Address lookup](../../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses)

## Precision and handoff

The standalone CPU reference calls `evaluate_recipes` with its default mHC
coefficients. The device uses compensated WQ-B and FFN projections, BF16
Gate and Up outputs before SwiGLU, ordinary Gate dispatch and online softmax.
The eight queries have 9–16 visible positions each. Both `selected_positions`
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
GM home window. By default, the pool follows the initial transport
allocations. An explicit offset does not lower the next free GM address.
The explicit placement test uses 16 MiB and the four-PE K postprocess build.
It checks the original layer outputs and the pool tensor bound to every
Fetch participant on all four Devices.
