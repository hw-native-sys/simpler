# DSv4.1 source tensor contracts and physical partitioning

The source deployment uses 4 reticles × 30 Cores, with 4 PEs per Core. Each entry lists logical tensors, intra-Core shards, delivery and observed shapes.

## Standalone operators

- [c1_compressor](../c1_compressor/tensor-shapes.md)
- [c1_index_qw](../c1_index_qw/tensor-shapes.md)
- [c1_reindex_fa](../c1_reindex_fa/tensor-shapes.md)
- [c1_reindex_qw](../c1_reindex_qw/tensor-shapes.md)
- [c1_retrieval](../c1_retrieval/tensor-shapes.md)
- [c1_reuse_fa](../c1_reuse_fa/tensor-shapes.md)
- [c2_compressor](../c2_compressor/tensor-shapes.md)
- [c2_index_qw](../c2_index_qw/tensor-shapes.md)
- [c2_retrieval](../c2_retrieval/tensor-shapes.md)
- [c2_reuse_fa](../c2_reuse_fa/tensor-shapes.md)
- [ffn](../ffn/tensor-shapes.md)
- [gate](../gate/tensor-shapes.md)
- [hc_ffn](../hc_ffn/tensor-shapes.md)
- [hc_qa](../hc_qa/tensor-shapes.md)
- [lm_head](../lm_head/tensor-shapes.md)
- [qa_norm](../qa_norm/tensor-shapes.md)
- [sparse_attn](../sparse_attn/tensor-shapes.md)
- [swa](../swa/tensor-shapes.md)
- [window_cache](../window_cache/tensor-shapes.md)
- [window_qkv](../window_qkv/tensor-shapes.md)
- [wo_input](../wo_input/tensor-shapes.md)
- [wo_projection](../wo_projection/tensor-shapes.md)

## Representative source layers and LM Head

- [l0_swa](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l0_swa/tensor-shapes.md)
- [l20_c1_full](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l20_c1_full/tensor-shapes.md)
- [l24_c1_reindex](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l24_c1_reindex/tensor-shapes.md)
- [l25_c1_reuse](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l25_c1_reuse/tensor-shapes.md)
- [l2_c2_full](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l2_c2_full/tensor-shapes.md)
- [l3_c2_reuse](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/l3_c2_reuse/tensor-shapes.md)
- [lm_head](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/layers/lm_head/tensor-shapes.md)

## Additional source scenarios

- [c1_cache_writeback](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c1_cache_writeback/tensor-shapes.md)
- [c1_candidate_capacity](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c1_candidate_capacity/tensor-shapes.md)
- [c1_reindex_history](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c1_reindex_history/tensor-shapes.md)
- [c2_cache_writeback](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c2_cache_writeback/tensor-shapes.md)
- [c2_compressor_two_batches](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c2_compressor_two_batches/tensor-shapes.md)
- [c2_cross_page_top512](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/c2_cross_page_top512/tensor-shapes.md)
- [expert_skew_empty](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/expert_skew_empty/tensor-shapes.md)
- [wo_mx32_boundary](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/wo_mx32_boundary/tensor-shapes.md)

## Coordinates, encoding and runtime addresses

Each reticle has 5 rows × 6 columns, with physical number `30*r + 6*row + col`. The 8 LI queries occupy the left or right three columns of a reticle in order; stripe ranks traverse all five rows of one column first. FA uses the first two columns of each query, and the first Core in each column is the corresponding 32-head group root. Routed slots occupy the first 24 Cores of the first three reticles; shared uses 90–119 and 24,25,54,55,84,85. FFN Down uses 80 Cores jointly for routed experts and 40 Cores for the shared expert.

BF16 in tables means 16-bit values on the device; the Host may expand them to FP32 for comparison. MX-FP8 data uses E4M3, and MX32 scales use E8M0 bytes. Multi-Core output views are ordered by ascending physical owner. Capacity, valid counts and padding are described separately; when reading an index table, first decode its little-endian I32 valid count, then read that many IDs.

To locate tensors from a run, use `outputs` in `execution.json` to find final-state views by `tensor_name` and `owner`; for intermediate buffers, use `name` and `owner` in `scene.launch_plan.application_regions`, take the corresponding `address` and `bytes`, and check `layout.json`. After page-table mapping, Bailu-pool records are located at 320 bytes per row.

## Single-entry expert fusion

Six backbone layers use models/dsv41/operators/ffn with sole entry ffn_entry. Up directly reuses the public 24/24/24/36 member lists, matching Gate; routed experts have 96 columns per Core, and the shared expert has 64 columns per Core and spans reticles. Down has logical Cores 0–79 each compute three routed experts, with 64 columns per expert per Core; Cores 80–119 compute the shared expert, with 128 columns per Core. Gate/Up, activation and quantization remain Tile-resident; communication reuses platform interfaces. All four stage synchronizations cover 480 PEs. Input/output dtypes, shapes and root Cores remain unchanged; internal offsets match the new contract routed80-shared40-fp32-v5. See [FFN tensor contract](../ffn/tensor-shapes.md).
