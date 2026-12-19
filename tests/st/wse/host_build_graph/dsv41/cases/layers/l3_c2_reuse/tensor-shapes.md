# l3_c2_reuse

The contract comes from original wse-kernel-lib revision
`7ac79f42060231d9b320d50587ae83337497b235`, matching
`examples/dsv41/layers/l3_c2_reuse/tensor-shapes.md` and `application.py`.

A single grouped NEXT_LEVEL node runs the layer on four Devices. It covers
MLA, selection delivery, KV fetch, sparse attention and the output stages.
The consumer waits once for its own Run. A resident L2 producer must
complete before L3 binds its pool and selection, and L3 starts its GM
allocations above the producer's live storage.

The default graph uses 19 domain rounds. WO projection consumes local
codes and scales. The attention roots and Gate inputs still cross
Device boundaries, so both need a domain fence. The FFN count and
hidden-row paths use the same local dependencies as L20.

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

L3 builds its own Q and updates its own window. Its selected I32[513]
headers, compressed pool and page table all come from the same verified
L2 run. A missing or rejected predecessor stops input preparation; no
replacement fixture or independently computed IDs are generated. The
native resident interface retains the producer storage and waits for its
actual completion before child memory access. File-backed native handoffs
use `native-layer.json`; the raw verifier's `execution.json` stays a
separate format and validation path.
