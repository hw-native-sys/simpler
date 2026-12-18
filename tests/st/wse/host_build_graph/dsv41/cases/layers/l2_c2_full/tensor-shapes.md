# l2_c2_full

The contract comes from original wse-kernel-lib revision
`b86aeffa74b51d1d5ed45511d0ca64c08facb042`, matching
`examples/dsv41/layers/l2_c2_full/tensor-shapes.md` and `application.py`.

The full die has four Devices, each with 30 Cores and four PEs. Logical
geometry owner `o` is Device child `o // 30`, Core `o % 30`; physical
Device IDs come from the selected ordered Device list. Dense weight and
compressor ranks use child `r % 4`, Core `r // 4`, with actual common
Tensor transfers at geometry boundaries. Expert placement is the public
balanced expert contract; roots 0, 30, 60, 90 occupy four different Devices.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 on all rows/Devices |
| selected | [1,24] | u8 | 0..7 |
| weights | [1,6] | fp32 | 0..7 |
| slot0_result .. slot3_result | [16,5120] | bf16 | roots 0,30,60,90 |
| slot0_count .. slot2_count | [1,8] | u8 | each routed slot's original 24 members |
| slot3_count | [1,8] | u8 | 24,25,54,55,84,85,90..119 |
| slot0_map .. slot2_map | [16,8] | u8 | roots 0,30,60 |
| slot[0..2]_index_[row] | [1,4] | u8 | roots 0,30,60; all 16 capacity rows |
| slot[0..2]_weight_[row] | [1,1] | fp32 | roots 0,30,60; all 16 capacity rows |

Original comparisons stay unchanged: weights, C2 state and route weights
use atol=1e-5, rtol=1e-4, max_nrms=0.008; `attention_out` uses atol=0.01,
rtol=1/128, max_nrms=0.008 against the dense Recipes WO reference; expert
results use atol=0.002, rtol=0.016, max_nrms=0.008; every other field,
including selected IDs, uses exact equality. Owner axes remain ordered.
Complete dimensions and padding come from the original golden rather than
reduced diagnostic cases.

| Additional L2 terminal | Per-owner shape | Storage | Source owner |
| ---------------------- | --------------- | ------- | ------------ |
| attention_out | [8,64] | bf16 | 0..79, balanced dense placement |
| split_k | [128,64] | u8 | 0..7, first selected Device, Core0..7 |
| split_s | [128,4] | u8 | 0..7, first selected Device, Core0..7 |
| combined_k | [16,544] | u8 | 0..7, first selected Device, Core0..7 |
| compressed_pool | [256,320] | u8 | one shared home-GM payload |
| selected_positions | [1,2052] | u8 | 0,3,30,33,60,63,90,93 |
| compressed_pages | [1,8] | u8 | 0 |
| combined_pages | [1,4] | u8 | 0 |
| c2_state | [2,64] | fp32 | K64 ranks 0..7, balanced dense placement |

The layer uses the Flash checkpoint RMSNorm epsilon of `1e-20`.
Standalone QA normalization retains its operator default of `1e-6`.

The 80 QA owners publish paired QR payloads and scales. Indexer Q (130)
reads these shards and writes local 2176-byte records to each token's 15
scan Cores. Weights (131) reads the 80 normalized X shards and produces
one BF16 [8,32] matrix. Gather (120) sends one 64-byte weight row to each
of the 120 Cores. Q remains local at offset `64 + 2176 * token`.

After scan delivery, the K pipeline (132) consumes eight BF16 [4,64]
Compressor shards. K pads its own input and publishes four valid records
at logical positions starting at `index_start // 2`. The writeback copies
4352 bytes in total to the eight split and combined replicas on child zero.
The C2 Q path keeps compact FP32 `[8,32,128]` across gather, rotates the
two halves of the last 64 channels and rounds E2M1 ties away from zero.
The C2 K path keeps FP32 rotation angles and selects the lower magnitude at E2M1 midpoints
(`rope-mxfp4-fused-k-v1`). Any nonempty history must use the same
`index_cache_basis`. `cross_page_top512` starts at `index_start=1023`
(511 history rows) and writes rows 511..514 across two physical pages.

Retrieval starts after every cache write has completed. The eight selection
roots finish before 80 FA owners receive the 2052-byte headers and start
attention. See [task completion](../../common/tensor-shapes.md#task-completion).

## L14 `with_engram`

The `with_engram` case selects L14. [Engram](../../engram/tensor-shapes.md)
uses the 80 dense HC owners. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA and HC FFN both consume the same local residual
addresses. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. The original `l2_c2_full` case has no Engram
input or output.

The C2 manifest checks the case, layer number, logical owners and complete
output set against the source itinerary and its route capacity. L3 accepts
only L2 from `l2_c2_full`, including when L14 uses the same cache geometry.

## C2 Full and Reuse migration notes

This port combines wse-kernel-lib #145 (`b86aeffa`) and #146 (`a0b71023`).
Each operator and layer under `tests/st/wse/host_build_graph/dsv41` has a
`program.py` build entry point. Device kernels live in `kernels/incore`
and orchestration code lives in `kernels/orchestration`.

| Component | Build and runtime behavior |
| --------- | -------------------------- |
| K | The single-core entry point in `operators/k/program.py` takes five input tensors, five read/write tensors and one scalar. The pipeline takes 11 tensors. |
| Q and index cache | `pack_initial_states` uses mode 3 for fused Q and preserves modes 0, 1 and 2. `require_index_cache_basis` checks the K cache layout. |
| QA normalization and C2 compression | L2 passes `flash_norm=True` to the backbone and compressor to set `DSV41_LAYER_RMS_NORM_EPS` to `1e-20f`. Standalone operators default to `1e-6f`. |
| Index quantization | For exponent 0, `encode_main_group` uses `TANDS` to preserve the sign bit before conversion. For exponent 255, it clears the group with `TEXPANDS` and returns. `TLOAD` and `TSTORE` transfer eight bytes per group. |
| Sparse attention | L3 and C2 Reuse FA set `c2_reuse_mla=True` to enable `DSV41_C2_REUSE_MLA` without changing the kernel signature. |
| FFN | L2 and L3 set `compensated_projection=False` and use `TMATMUL_MX_ACC` for projection accumulation. |

### Reference computation and replay

In `cases/common/golden`, `evaluate_recipes` calls `hc_pre`, `recipes_rms_norm`
and `hc_post` and retains `post_z` and `ffn_coeff`. L3 uses these values in
`layer_reference` to compute expert outputs. WSE computes WO across 80
attention owners. A5 uses the Recipes output projection.
In `cases/layers/c1_recipes.py`, `execute` records `attention_out` and
`ffn_input` and forwards the attention type and FFN normalization parameters.
`index_replay` runs the A5 indexer and `index_retrieval` provides the CPU reference.

A5 Full sets `a5_mhc=True` to model FP32 accumulation rounding in K16 blocks.
With the FP64 reference, all four expert outputs exceeded tolerance in
`cross_page_top512`, including 960 of 81920 elements in `slot0_result`.
This setting is independent of the MLA mode. WSE and L3 retain the FP64 reference.
