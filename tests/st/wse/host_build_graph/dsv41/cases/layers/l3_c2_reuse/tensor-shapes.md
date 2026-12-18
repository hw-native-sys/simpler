# l3_c2_reuse

The source contract comes from wse-kernel-lib revision `a0b71023608297cc92302fd69adec5477f734827`.
The native WSE case also observes the 80-owner WO projection. A5 uses the dense Recipes path.

The L3 C2 Reuse case checks the following terminal tensors on the full die.

The full die has four Devices, each with 30 Cores and four PEs. Logical
geometry owner `o` is Device child `o // 30`, Core `o % 30`; physical
Device IDs come from the selected ordered Device list. Dense Q/W and
compressor ranks use child `r % 4`, Core `r // 4`, with actual common
Tensor transfers at geometry boundaries. Expert placement is the public
balanced expert contract; roots 0, 30, 60, 90 occupy four different Devices.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 on all rows/Devices |
| attention_out | [8,64] | bf16 | 0..79, balanced dense placement |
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
rtol=0.016, max_nrms=0.008. The WSE attention_out limits are atol=0.01,
rtol=1/128 and max_nrms=0.008. Every other field, including selected IDs,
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

## A5 Recipes replay

Run both commands from the root of cann-recipes-infer at
`2239704f489094605cf6db9bf9d5837841754c1c` with the production DS4.1
operators installed and one A5 visible. Use a Python environment with
simpler and its test dependencies installed. The `tests.st.wse` imports
must resolve to the simpler checkout. Check for a conflicting top-level
`tests` package if either module fails to load.

```bash
export SIMPLER_ROOT=/path/to/simpler
export PYTHONPATH="$SIMPLER_ROOT:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DSV41_FIXTURES=/path/to/fixtures
export OUT="$(mktemp -d)"
cases=tests.st.wse.host_build_graph.dsv41.cases
python -m "$cases.c2_reuse_fa.recipes" --out "$OUT/fa"
```

Standalone attention uses the `fixed_batch` fixture and runs independently
of L2. For L3, point `DSV41_RUN_ROOT` at the simulation directory containing
the verified `layers/l2_c2_full/run` export. L3 records the origin of the
compressed pool, page table and selected positions in its report.

```bash
export DSV41_RUN_ROOT=/path/to/simulation
python -m "$cases.layers.l3_c2_reuse.recipes" --out "$OUT/l3"
```

If the single-device image lacks the unused experimental indexer packages,
append `--compat-unused-indexer-imports` to each command. Each replay creates
a fresh output directory with `report.json` for the comparison results and
`observations.npz` for the A5 and golden tensors.
