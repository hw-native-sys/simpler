# l3_c2_reuse

The default Gate score producers store `selected` and `weights` for token `r`
on child `r % 4`, Core `r // 4`. Slot outputs use the expert placement.

See [the Simpler case](application.py) and [its CPU reference](golden.py).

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
L2 run. A missing or rejected predecessor stops input preparation.
For resident inputs the L2 exporter records the successful invocation,
its final wait and its full accepted manifest. The reader verifies the
single active lease and waits for that same completion before accessing
child memory. The eight complete root allocations, all four original
page copies and the shared pool remain reserved through the last reader.
The K134 preparation uses the active lease to validate its eight sources,
their counts, the ordered page table and the original pool generation.
The receiving batch owns the loan through the final L3 wait.
K134 reads the actual selected rows and shares only valid records with
the second half. Each active role has its own dynamically allocated
storage. A single grouped Run covers the private front, attention and
output chain with 64 Tasks and 1456 Blocks across four Devices. A confirmed failure before that point returns the lease to its
holder. Unconfirmed retirement keeps it isolated until Worker teardown.
A busy or released lease cannot be borrowed again.

File-backed native handoffs use `native-layer.json`. The raw verifier's
`execution.json` has its own validation path.
