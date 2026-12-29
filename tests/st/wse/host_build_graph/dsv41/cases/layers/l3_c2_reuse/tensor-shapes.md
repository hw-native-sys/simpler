# l3_c2_reuse

The default Gate score producers store `selected` and `weights` for token `r`
on Core `30 * (r % 4) + r // 4`. Slot outputs use the expert placement.

See [the Simpler case](application.py) and [its CPU reference](golden.py).

WSE compensates WO-A panel sums before BF16 rounding. The CPU reference uses the dense Recipes projection.

One Device has four 30-Core regions with four PEs per Core. Logical owner
`o` maps to Core `o` by default. Dense and compressor ranks use the same
interleaving as the Gate scores. The four expert roots occupy Cores
0, 30, 60 and 90, one per region.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 in every row of each region |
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
rtol=0.016, max_nrms=0.008. Every other field, including selected IDs,
uses exact equality. Owner axes remain ordered. Complete dimensions and
padding come from the original golden rather than reduced diagnostic cases.

L3 builds its own Q and updates its own window. Its selected I32[513]
headers, compressed pool and page table all come from the same verified
L2 run. A missing or rejected predecessor stops input preparation.
The [resident pair](../../../multilayers/l2_l3/program.py) plans both
layers in a single SRAM binding. The L3 reader uses L2's Scan outputs,
page tables and GM pool directly. The L2 exporter records the successful
invocation, its final wait and its full accepted manifest before L3 starts.

When passing a result between separate batches, the reader verifies the
single active lease and waits for that same completion before accessing
Device memory. The eight complete root allocations, all four original
page copies and the shared pool remain reserved through the last reader.
The K134 preparation uses the active lease to validate its eight sources,
their counts, the ordered page table and the original pool generation.
The receiving batch owns the loan through the final L3 wait.
K134 reads the actual selected rows and shares only valid records with
the second half. Each active role has its own dynamically allocated
storage. One Run covers the private front, attention and
output chain on the selected Device. The previous four-Device deployment
recorded 64 Tasks and 1280 Blocks. A confirmed failure before that point returns the lease to its
holder. Unconfirmed retirement keeps it isolated until Worker teardown.
A busy or released lease cannot be borrowed again.

File-backed native handoffs use `native-layer.json`. The raw verifier's
`execution.json` has its own validation path.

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
The A5 execution consumes those verified inputs. The CPU Golden rebuilds
the L2 cache and selected positions from the logical inputs independently.

```bash
export DSV41_RUN_ROOT=/path/to/simulation
python -m "$cases.layers.l3_c2_reuse.recipes" --out "$OUT/l3"
```

If the single-device image lacks the unused experimental indexer packages,
append `--compat-unused-indexer-imports` to each command. Each replay creates
a fresh output directory with `report.json` for the comparison results and
`observations.npz` for the A5 and golden tensors.
