# DSv4.1 deployment acceptance

Use the standard 120-Core wsesim profile with four PEs per Core and the
[placement and run instructions](README.md). Record the inputs, reference,
placement, tolerance policy and actual observations for each revision.

The WSE entry accepts up to 4096 Tensor arguments, including injected
graph pools, and 512 Scalar arguments. Both simulation profiles reserve
4608 signature slots. Check each argument kind separately before submission.

## Invocation and dependencies

- Count one Host submit, one Device dispatch and one terminal Run per
  independent operator, layer, or resident L20, L24 and L25 chain invocation
  on the same L2 Worker. Record actual Task IDs and Block counts.
- In Layer 2 C2 Full, verify one K138 Task with 120 Blocks and one K134 Task
  with 80 compute Blocks. In the remapped layer, also verify the sender on
  Core 0, the original Query and visible Window rows delivered to Core 113,
  and the relay to the other four head lanes. Verify the K138 to K134
  edge and the actual Query and
  Window producers for K134. Trace QA and Query independently of KV in
  both directions. Check each direct data edge against the producer's
  actual shard. A shared Core does not order independent readers. Compare
  the invocation's control predecessors with the captured graph. Managed
  AUTO predecessors can also appear as explicit after Runtime merging.
  Post consumes W and QB directly in indexed layers. K221 waits for K20
  through its 32 shard views and has no Query predecessor.
- Compare the real physical sites with the generated binding descriptors.
  Include every Q, K, weight, selection and output role. Check K138
  token membership, cache-pair and attention rounds, and PE participation.
  Verify that each reused physical Group slot has retired all prior users.
  The default layout selects 120 Cores. The explicit placement tests use
  noncontiguous Cores, including Core 119.
- Before initialization, reject Scan and Attention placements requiring more
  than eight cross-region Group slots. Layer Scan accounts for one Group per
  crossing token and the whole-layer barrier. Full-history Retrieval accounts
  for four PE Groups per crossing token. Paged Attention accounts for each
  crossing five-Core reduction Group, each token's active cache-pair members,
  and (in composed layers) the single whole-attention publication Group.
- In K134, each of the sixteen five-Core attention head Groups (20 PEs) runs
  19 reduction rounds on its own local Group. Standalone attention finishes
  the final round locally, while composed layers publish all 16 roots once on
  the shared attention Group before WO reads them.
- Enable `SIMPLER_WSE_CAPTURE_SYNC=1` for barrier evidence. Match
  `deps.json`, `calendar.json`, the SRAM report and synchronization events
  from the same dispatch. Inspect arrivals, releases and epochs against the
  Task and Group membership. Instruction and link traffic require separate
  measurements.

## Numerical checks and resident handoffs

Compare each output with the existing CPU reference at its original
tolerance. Record the actual arrays on replay, changed-input rebind and
fresh-Worker execution when qualifying those paths. Preserve the Query
padding and original rounding, ordered candidate IDs, cache bytes,
routing IDs and replicated outputs. Report any differences by output.

Layer 2 replay reuses the original SRAM image without copying inputs again.
The rebind tests write `rebind-checks.json` with the per-output
`golden.reference` results at the original tolerances for the first run,
replay, same-Worker rebind and fresh Worker. The report includes weights
and all four expert outputs, as well as per-owner byte comparison failures
for first run versus replay and rebind versus fresh. The changed-`x`
test uses the default placement. The sink-and-visible test uses Core 113
for Query, Attention and Gate in the rebind and the default placement in
the fresh Worker. The remapped whole-layer case reports its original
reference checks separately in `original-golden.json`.

Run all six standalone layers at both short and 128K context, the
resident three-layer graph and the full 40-layer graph. Report failures
with their first differing operation. Keep the original reference and
thresholds even when the baseline fails.

| Layer | Cases |
| ----- | ----- |
| L0 SWA | Default, with Engram |
| Layer 2 C2 Full | Default, with Engram, explicit Core remap |
| Layer 3 C2 Reuse | Accepted Layer 2 archive |
| Layer 20 C1 Full | Default, including candidate and cache export |
| Layer 24 C1 Reindex | Accepted Layer 20 archive |
| Layer 25 C1 Reuse | Accepted Layer 20 cache and Layer 24 selection |
| LM Head | Full vocabulary |
| Resident L20 → L24 → L25 | Default and explicit stage remap |

The archive-based calls check the producer's placement, page order and
verified bytes. The in-memory chain checks that L24 reads L20's candidate
replicas, L25 uses L24's selection headers, and all three layers use the
same GM pool. Verify the actual SRAM views for the `x` and `pre_mix`
handoffs and the allocation release after the final reader.

Use `SramBinding.wait(run)` when the producer owns an L2 SRAM batch.
Indexer callers use `Registration.wait(run)` to confirm the same completion.
Replay admission preserves the last issued handle until its completion has
been confirmed and the next run has been accepted. An unconfirmed submit
retains the fixed-storage readers through Worker teardown.

## SRAM and GM

- Check actual weights, activations, indirect operand tables and runtime
  outputs against their allocation generations. Account for alignment and
  the lifetime of each live field. Verify completion before address reuse.
  Record application and runtime SRAM separately.
- Check the shared cache upload, the first and last byte of the pool and
  the sixteen split-K and scale replicas. Reject overlapping or stale plans
  before upload. For failed copies, record the completed prefix and the
  reclamation outcome. A cache revision advances once per successfully
  completed publication.
- Check the planned and actual H2D calls, bytes and physical destinations.
  Validate ordered source tables and nonlocal reads, including remapped WO
  inputs and the Gate/FFN handoff. Compare SRAM high-water marks by Core.
  Keep intermediate stage handoffs in SRAM and account for the existing GM
  operands by purpose. Setup still prepares static descriptors before the
  graph runs.
- Distinguish declarations from completed Host operations, observed Tile
  instructions and physical link measurements. Record unmeasured quantities
  as unverified.

From the repository root, run the WSE Python unit tests and the manual
system tests in the order documented in the [run instructions](README.md).
The system test scheduler reports actual results per child process.

```bash
python -m pytest tests/ut/py/wse --ut-arches wse -m 'not requires_hardware and not requires_toolkit'
```

The default DSv4.1 ST selection keeps the short standalone Retrieval case.
Use `--manual include` for the full layer, long-context, remap and replay cases.

Use `cases/operators`, `cases/layers` and `cases/multilayers` for the
primary entries. Run `cases/extra_tests` for remaps, replay, file chains
and fault injection. Separate an auxiliary control graph from the
business submission. Count the two independent calls in the resident
L2 → L3 test separately.

## Graph and Decode checks

Compare each run to its matching baseline. Record the actual L2 submission
and terminal wait, bound Kernel and arithmetic order, Task partition,
per-Task reads and writes, physical PE order, data layout and lifetime,
ordered transfers, and synchronization. Keep the first mismatching
producer, consumer and observed values. A matching aggregate count
alone cannot establish equivalence.

- For K136, verify slots 0, 1 and 2 each send 1,024 bytes, in order,
  with the original source, destination, notification and wait.
- In the ordinary backbone, check all 40 layers and distinguish CPU
  supplementation of one EP rank from independent recursive comparison.
  For feature capture, K230 follows the matching Combine at layers
  36, 37 and 38. The next layer can start independently of capture.
  Check 240 feature shards and their concatenation order.
- Exercise the independent embedding, projection, sampling and head
  entries and the nested Draft graph. Check n = 1, 4 and 8, PAD,
  history and the three private windows. Record capacity failures
  separately from numerical comparisons.
- For Decode, verify Target embedding, backbone and head in order.
  A stop completes three Runs. Continuing completes four with Draft.
  Check the last successful stage on every exception. A failure preparing
  Draft after three Runs cannot publish a successful stop. Record the
  copied Host results, generation and accumulated notifications on replay.
