# l2_c2_full

The contract comes from original wse-kernel-lib revision
`7ac79f42060231d9b320d50587ae83337497b235`, matching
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
use atol=1e-5, rtol=1e-4, max_nrms=0.008; expert results use atol=0.002,
rtol=0.016, max_nrms=0.008; every other field, including selected IDs,
uses exact equality. Owner axes remain ordered. Complete dimensions and
padding come from the original golden rather than reduced diagnostic cases.

| Additional L2 terminal | Per-owner shape | Storage | Source owner |
| ---------------------- | --------------- | ------- | ------------ |
| split_k | [128,64] | u8 | 0..7, first selected Device, Core0..7 |
| split_s | [128,4] | u8 | 0..7, first selected Device, Core0..7 |
| combined_k | [16,544] | u8 | 0..7, first selected Device, Core0..7 |
| compressed_pool | [256,320] | u8 | one shared home-GM payload |
| selected_positions | [1,2052] | u8 | 0,3,30,33,60,63,90,93 |
| compressed_pages | [1,8] | u8 | 0 |
| combined_pages | [1,4] | u8 | 0 |
| c2_state | [2,64] | fp32 | K64 ranks 0..7, balanced dense placement |

The 80 QA owners publish paired QR payloads and scales. Indexer Q (130)
reads these shards and writes local 2176-byte records to each token's 15
scan Cores. Weights (131) reads the 80 normalized X shards and produces
one BF16 [8,32] matrix. Gather (120) sends one 64-byte weight row to each
of the 120 Cores. Q remains local at offset `64 + 2176 * token`.

After scan delivery, the K pipeline (132) consumes eight BF16 [4,64]
Compressor shards. K pads its own input and publishes four valid records
at logical positions starting at `index_start // 2`. The writeback copies
4352 bytes in total to the eight split and combined replicas on child zero.
The default quantization uses adjacent RoPE then MXFP4 RNE. Any nonempty
history must use the same `index_cache_basis`.

The host waits for the K Run to complete before submitting Retrieval.
The L2 `test_delayed_index_writer` regression delays the K writer, checks
that the Run completed, then compares all four rows of `split_k` and
`split_s` on each of eight cache Cores with the producer records before
Scan. The [standalone writeback case](../../c2_cache_writeback/tensor-shapes.md)
checks a separate, intra-Run dependency with a physically distinct writer.

The eight selection roots finish before 80 FA owners receive the 2052-byte
headers and start attention. See [task completion](../../common/tensor-shapes.md#task-completion).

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
