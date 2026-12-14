# l2_c2_full

The contract comes from original wse-kernel-lib revision
`905c503cf3446ca451de3b11add676dc61c4757e`, matching
`examples/dsv41/layers/l2_c2_full/tensor-shapes.md` and `application.py`.
The native candidate has not yet passed a whole-layer numerical run.

The full die has four Devices, each with 30 Cores and four PEs. Logical
geometry owner `o` is Device child `o // 30`, Core `o % 30`; physical
Device IDs come from the selected ordered Device list. Dense Q/W and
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
use atol=1e-5, rtol=1e-4, max_nrms=0.008; expert results use atol=0.002,
rtol=0.016, max_nrms=0.008; every other field, including selected IDs,
uses exact equality. Owner axes remain ordered. Complete dimensions and
padding come from the original golden rather than reduced diagnostic cases.

| Additional L2 terminal | Per-owner shape | Storage | Source owner |
| ---------------------- | --------------- | ------- | ------------ |
| split_k | [128,64] | u8 | 0..7, actual Device0 Core0..7 |
| split_s | [128,4] | u8 | 0..7, actual Device0 Core0..7 |
| combined_k | [16,544] | u8 | 0..7, actual Device0 Core0..7 |
| compressed_pool | [256,320] | u8 | one shared home-GM payload |
| selected_positions | [1,2052] | u8 | 0,3,30,33,60,63,90,93 |
| compressed_pages | [1,8] | u8 | 0 |
| combined_pages | [1,4] | u8 | 0 |
| c2_state | [2,64] | fp32 | K64 ranks 0..7, balanced dense placement |

Execution connects native MLA norm and QR to C2 compression and Q/W,
then transfers actual scan operands to LI geometry, scans actual newly
published caches, and runs the original paged sparse-attention entry.
The latent BF16[4,64] shards retain eight-row backing for the native M8
operand. Carry and compressed records are device outputs. The layer adds
no host-side payload computation.
