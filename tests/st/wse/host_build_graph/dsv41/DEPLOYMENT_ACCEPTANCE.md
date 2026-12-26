# DSv4.1 deployment acceptance

Use the standard 144-Core wsesim profile with four PEs per Core and the
[placement and run instructions](README.md). Record the inputs, reference,
placement, tolerance policy and actual observations for each revision.

Use the WSE capacity API introduced by the #4027 mainline merge
(`c268d0e10`). Its limits are 1024 Tensor arguments, 512 Scalar arguments
and 1536 total signature slots.

## Invocation and dependencies

- Count one Host submit, one Device dispatch and one terminal Run per
  independent operator, layer, or resident L20, L24 and L25 chain invocation
  on the same L2 Worker. Record actual Task IDs and Block counts.
- In Layer 2 C2 Full, verify one K138 Task with 120 Blocks and one K134 Task
  with 80 Blocks. Verify the K138 to K134 edge and the actual Query and
  Window producers for K134. Trace QA and Query independently of KV in
  both directions. Check the explicit edges and the implicit same-Core
  ordering added during composition against the original producer subsets.
- Compare the real physical sites with the generated binding descriptors.
  Include every Q, K, weight, selection and output role. Check K138
  token membership, cache-pair and attention rounds, and PE participation.
  Verify that each reused physical Group slot has retired all prior users.
  The default layout selects 120 Cores. The explicit placement tests use
  noncontiguous Cores, including Core 143.
- Before initialization, reject Scan and Attention placements requiring more
  than eight cross-region Group slots. Layer Scan accounts for one Group per
  crossing token and the whole-layer barrier. Full-history Retrieval accounts
  for four PE Groups per crossing token. Paged Attention accounts for each
  crossing five-Core reduction Group, each token's active cache-pair members,
  and (in composed layers) the single whole-attention publication Group.
- In K134, each of the sixteen five-Core attention head Groups (20 PEs) runs
  19 reduction rounds on its own local Group; standalone attention finishes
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
test uses the default placement. The sink-and-visible test uses Core 143
for Query, Attention and Gate in the rebind and the default placement in
the fresh Worker. The remapped whole-layer case reports its original
reference checks separately in `original-golden.json`.

The final revision's original-Golden results and manual system regression
are pending. The earlier 118/118 result used a reference aligned to the
device's accumulation order.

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

| Former four-Device ST | Current single-Device entry |
| --------------------- | --------------------------- |
| Layer 2 whole-layer default and Engram | `cases/layers/l2_c2_full/test_l2_c2_full.py::test_whole_layer` |
| Layer 2 replay and changed-input rebind | `test_scan_attention_replay_and_rebind` and `test_scan_attention_replay_changed_input_fresh` in `cases/layers/l2_c2_full/test_l2_c2_full.py` |
| Layer 2 resident selection handoff to Layer 3 | `cases/layers/l2_c2_full/test_l2_c2_full.py::test_l2_selection_resident_l3` |
| Layer 3 file-backed selection reuse | `cases/layers/l3_c2_reuse/test_l3_c2_reuse.py::test_whole_layer` |
| C1 candidate rescan and Attention | `cases/c1_reindex_fa/test_c1_reindex_fa.py::test_c1_reindex_fa` |
| C1 candidate delivery, explicit placement and bound cache | `cases/c1_retrieval/test_c1_retrieval.py::test_c1_retrieval` (`delivery` and `bound-cache`) |
| C2 `swap` and `scatter` writeback, remapped physical probe | `cases/c2_cache_writeback/test_c2_cache_writeback.py::test_whole_case` (`scan_top512-swap`, `scan_top512-scatter`, `single_page-remapped_probe`) |
| C2 Compressor regular and resident remaps | `cases/c2_compressor/test_c2_compressor.py` (`fixed_batch-remapped`, `norm_following-True`) |
| Engram masked and remapped BF16 exact checks, one registration for both output modes | `cases/engram/test_engram.py::test_whole_operator` |
| L0 WO Input and HC FFN independent stage placements | `cases/layers/l0_swa/test_l0_swa.py::test_whole_layer[remapped_output_stages]` |
| Independent HC FFN → Gate and Gate → FFN | `cases/gate/test_gate.py::test_resident_hc_ffn` and `cases/ffn/test_ffn.py::test_resident_gate_dispatch` |
| Window QKV → Window Cache after the producing Run completes | `cases/window_qkv/test_window_qkv.py::test_window_qkv[synthetic]` |
| Other operator and layer cases | Corresponding `cases/<operator-or-layer>/test_*.py` |
| Resident L20, L24 and L25 chain | `cases/multilayers/l20_l24_l25/test_l20_l24_l25.py` |

The remapped Layer 2 case matches the planned SRAM initialization against
completed H2D calls, including byte contents and physical destinations. Its
`stage-uploads.json` records calls and bytes by preparation stage. The Layer 2
to Layer 3 resident case verifies that a released selection allocation is
rejected. Instruction-level Local and Remote traffic requires a memory capture
from the workload run.
