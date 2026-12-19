# DSv4.1 source tensor contracts and physical partitioning

The source deployment uses 4 reticles × 30 Cores, with 4 PEs per Core. Each entry lists logical tensors, intra-Core shards, delivery and observed shapes.

## Task completion

Kernel-lib `7ac79f42060231d9b320d50587ae83337497b235` uses
`dsv41_task_barrier` (139) to join PE0 across the source scope after each
Core has joined its producer PEs.

Indexer Q, K, weights, Gate, FFN, LM Head and WO input each issue one
`submit_next_level_group` per invocation. The group covers the participating
Devices. K can run on a single Device. The host binds resident endpoints
before submission. Producers outside the operator and the separate FFN
Combine operator retain their own completion handles.

Inside the grouped submission, native tasks use the preceding local TaskId
as a dependency. At cross-Device boundaries, one PE per participating
Device joins Group 7 after its local producers finish. The next task depends
on that fence. Local collectives use Groups 0–3. WO input uses Groups 0–7
locally and has no domain fence. Consumers in the same Run depend on the
operator's group completion via `TaskArgs.add_dep`. Across Runs,
`RunHandle.wait()` finishes the producer and cleanup before rebinding.

With synchronization recording enabled, [task_barrier.py](task_barrier.py)
checks physical participants and paired kernel end and begin events across
these boundaries. The event order describes the recorded execution.
The deployment's explicit dependencies provide the ordering guarantee.

## Retrieval scan and selection

[C1](../c1_retrieval/tensor-shapes.md) and [C2](../c2_retrieval/tensor-shapes.md)
use the same [Retrieval operator](../../operators/retrieval/kernels/orchestration/deploy.py).
Three packed words per Device map the 30 logical blocks to physical Cores.
Both the launch placement and the 15-Core synchronization groups use this map.
Each stripe stores 16 U32 byte offsets at `PREFIX = 256` in its SRAM workspace.
The root uses adjacent offsets to determine each of the 15 summary widths
for `gather_rows`. The next field begins at byte 320.

## Standalone operators

- [c1_compressor](../c1_compressor/tensor-shapes.md)
- [c1_reindex_fa](../c1_reindex_fa/tensor-shapes.md)
- [c1_retrieval](../c1_retrieval/tensor-shapes.md)
- [c1_reuse_fa](../c1_reuse_fa/tensor-shapes.md)
- [c2_compressor](../c2_compressor/tensor-shapes.md)
- [c2_retrieval](../c2_retrieval/tensor-shapes.md)
- [c2_reuse_fa](../c2_reuse_fa/tensor-shapes.md)
- [engram](../engram/tensor-shapes.md)
- [ffn](../ffn/tensor-shapes.md)
- [gate](../gate/tensor-shapes.md)
- [hc_ffn](../hc_ffn/tensor-shapes.md)
- [hc_qa](../hc_qa/tensor-shapes.md)
- [lm_head](../lm_head/tensor-shapes.md)
- [q](../q/tensor-shapes.md)
- [weights](../weights/tensor-shapes.md)
- [k](../k/tensor-shapes.md)
- [qa_norm](../qa_norm/tensor-shapes.md)
- [sparse_attn](../sparse_attn/tensor-shapes.md)
- [swa](../swa/tensor-shapes.md)
- [window_cache](../window_cache/tensor-shapes.md)
- [window_qkv](../window_qkv/tensor-shapes.md)
- [wo_input](../wo_input/tensor-shapes.md)
- [wo_projection](../wo_projection/tensor-shapes.md)

## Representative source layers and LM Head

- [l0_swa](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l0_swa/tensor-shapes.md)
- [l20_c1_full](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l20_c1_full/tensor-shapes.md)
- [l24_c1_reindex](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l24_c1_reindex/tensor-shapes.md)
- [l25_c1_reuse](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l25_c1_reuse/tensor-shapes.md)
- [l2_c2_full](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l2_c2_full/tensor-shapes.md)
- [l3_c2_reuse](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/l3_c2_reuse/tensor-shapes.md)
- [lm_head](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/layers/lm_head/tensor-shapes.md)

## Additional source scenarios

- [Indexer Q and Weights](../indexer_qw/tensor-shapes.md)
- [Resident LI chain](../li_chain/tensor-shapes.md)

- [c1_cache_writeback](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c1_cache_writeback/tensor-shapes.md)
- [c1_candidate_capacity](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c1_candidate_capacity/tensor-shapes.md)
- [c1_reindex_history](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c1_reindex_history/tensor-shapes.md)
- [c2_cache_writeback](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c2_cache_writeback/tensor-shapes.md)
- [c2_compressor_two_batches](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c2_compressor_two_batches/tensor-shapes.md)
- [c2_cross_page_top512](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/c2_cross_page_top512/tensor-shapes.md)
- [expert_skew_empty](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/expert_skew_empty/tensor-shapes.md)
- [wo_mx32_boundary](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/wo_mx32_boundary/tensor-shapes.md)

## Coordinates, encoding and runtime addresses

Each reticle has 5 rows × 6 columns, with physical number `30*r + 6*row + col`. The 8 LI queries occupy the left or right three columns of a reticle in order; stripe ranks traverse all five rows of one column first. FA uses the first two columns of each query, and the first Core in each column is the corresponding 32-head group root. Routed slots occupy the first 24 Cores of the first three reticles; shared uses 90–119 and 24,25,54,55,84,85. FFN Down uses 80 Cores jointly for routed experts and 40 Cores for the shared expert.

BF16 in tables means 16-bit values on the device; the Host may expand them to FP32 for comparison. MX-FP8 data uses E4M3, and MX32 scales use E8M0 bytes. Multi-Core outputs follow source logical owner order. The backing Device is the ordered allocation at the endpoint’s child index. Capacity, valid counts and padding are described separately; when reading an index table, first decode its little-endian I32 valid count, then read that many IDs.

The native layer manifest `native-layer.json` lists the actual address, size,
backing identity, Device, child and Core for every output owner. Each shared
home-GM pool row occupies 320 bytes. The `index_cache_basis` field describes
the quantization used by the producer for all packed historical K pages.
L20 and L24 archives retain a result for each exact handoff comparison
and each component of `layer_precision`. The file reader checks the complete
set of outputs, source revision, memory bounds, physical owners, reference
and payload digests, and reruns the CPU comparisons before exposing bytes.

Standalone [L20](../layers/l20_c1_full/recipes.py) and
[L24](../layers/l24_c1_reindex/recipes.py) replay tools use Recipes
`2239704f489094605cf6db9bf9d5837841754c1c` and one visible A5.
Set `DSV41_FIXTURES` to an external fixture directory. The L20 replay
writes its handoff archive only on success. L24 accepts that run directory
through `--predecessor` and checks the report, revision and archive digest.
Without this option, L24 uses the verified native L20 run under
`DSV41_RUN_ROOT`. The WSE cases require no vendor replay packages.

For a segment table supplied by the Host, PE `p` copies the half-open byte
range `[n*p//4, n*(p+1)//4)` of each segment of length `n`. For regular
compressor layouts, `gather_segments` generates whole segments in PE order.
PE `p` handles segment indices `p, p+4, ...` so it can consume its own column
stripe. Empty slices and ranks without output participate in the same group
barriers. Native copies use 1×128 M16 byte tiles with a dynamic valid column count and RowMajor memory views.
Visible sources use the original SRAM, including other Devices in the same
domain. A reader outside that domain needs an explicit read grant on the
published GM interval. Wait for all readers before reusing their input.

## Single-entry expert fusion

Six backbone layers use models/dsv41/operators/ffn with sole entry ffn_entry. Up directly reuses the public 24/24/24/36 member lists, matching Gate; routed experts have 96 columns per Core, and the shared expert has 64 columns per Core and spans reticles. Down has logical Cores 0–79 each compute three routed experts, with 64 columns per expert per Core; Cores 80–119 compute the shared expert, with 128 columns per Core. Gate/Up, activation and quantization remain Tile-resident; communication reuses platform interfaces. All four stage synchronizations cover 480 PEs. Input/output dtypes, shapes and root Cores remain unchanged; internal offsets match the new contract routed80-shared40-fp32-v5. See [FFN tensor contract](../ffn/tensor-shapes.md).
