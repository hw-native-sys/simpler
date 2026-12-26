# DSv4.1 deployment acceptance

Use these checks with the [placement conventions](README.md) and the
[simpler-deploy workflow](../../../../../.claude/skills/simpler-deploy/SKILL.md).
These are acceptance targets for this application. Record actual observations
for each tested revision. A partial operator trial cannot certify a layer.

## Invocation and numerical checks

Use four local WSEsim Devices in one domain with 30 Cores per Device and
four PEs per Core. Freeze the runtime profile, inputs, numerical reference,
placement and tolerance policy. Compare the same mode before and after.

| Entry | Tasks | Blocks | Original checks |
| ----- | ----: | -----: | --------------- |
| Basic L0 SWA | 64 | 1360 | 110 |
| MLA Prolog component chain | 40 | 816 | 17 outputs |
| L2 C2 Full default | 85 | 1832 | 118, covering 350 physical owners |
| Scan through attention within that layer | 8 | 200 | Included in the same 118 checks |

For each invocation require one root submission, one Run, one grouped
NEXT_LEVEL, four Dispatches and one final wait. Count actual task IDs per
dispatch. Account separately for checks of an already completed handle.
There must be no intermediate waits, K219 directory tasks, K232 SWA bind
tasks, equivalent preparation tasks or in-kernel publication of static
addresses. Explain and verify every count difference. Preserve necessary
communication. Audit the real graph with the case runner and
[capture counters](cases/common/dispatch_counts.py).

K229 occupies the QA senders until the hidden delivery completes. This
removes the K1/K229 overlap introduced by #3861. Before restoring overlap,
fuse the sender work into the QA path and verify KV visibility, replay and
the critical path in both default and remapped traces. Dropping the K1
dependency alone would allow concurrent tasks to claim the same cores.

K201 feeds K229. The 20 QA senders and ten KV receivers per Device
participate in K229. K1 and K18 both follow K229. Check independence
between K1 through Query and K18 through K20 in both directions. In L0 both
branches must reach K134.
Preserve valid completion edges for shared cores. SWA consumes the projected
Query and the updated Window, preserving last-write order for duplicate
slots. Preload static sink, visible positions and controls. Keep dynamic
retrieval in the consumer. Preserve the logical 32 by 512 BF16 query,
eight valid rows padded to sixteen per PE, five-Core reduction and rounding.

Check each original Golden result independently. Compare actual arrays on
replay, same-Worker changed-input rebind and fresh-Worker execution against
independent CPU references. The L0 perturbation BF16(x * 0.875 + 0.0625)
has a recorded baseline of 106/110. Report slot0_result through slot3_result
and their out-of-tolerance counts separately, even when all arrays match the
baseline. Never relax tolerances or count these failures as a full pass.

## Shared Scan inputs and deferred plans

Check the first and last byte of every GM home during both uses of a full
Scan batch. Check each of the sixteen split K and scale replicas in a Host
rescan. Reject overlapping writes before a device copy. After actual
retirement, check legal reuse at the same addresses. Distinguish a planning
failure with zero transfers from a failed copy with a committed prefix.
Test two successive cache updates and confirm exactly one revision per
successful fence. Inject late conflicts in the final peer table or transfer
configuration. Reject stale K weights and other replaced fixed inputs
before the first submission. Retain active inputs until confirmed cleanup.

For every token, read the ordered candidate IDs already observed by the
[Scan checks](cases/common/native_validation.py). Separate launch count,
directory entries, synchronization, summary payload, header return and C1
selection broadcast. An empty rescan can still have fourteen logical
directory entries and all fifteen synchronization participants. Count
a summary receiver only when another stripe contributes data. Verify
actual descriptor loads with instruction evidence separately.

## L2 Scan and attention

The [L2 runner](cases/layers/l2_c2_full/runner.py) records the complete
layer from input initialization through the FFN fence. Count external
Engram, Combine and negative-control invocations separately. Check each
submitted root window and the resolved ABI for each stage. Verify all
80 normalized shards, 64 QR replicas, active Q and W roles, ordered
reduction tables, the four pool writers and 128 K destinations. Reconcile
every Host copy with its planned bytes and physical destination, including
the one shared pool upload. Check the allocation, alignment tail and fixed
ranges of every Core. Replay must reproduce all 350 owner byte strings
without another initialization. The four Device graphs must each contain
one K138 with 30 Blocks and one K134 with 20 compute Blocks. Remapped
K134 inputs can add ten sender-only Blocks per Device. K130 Post uses
30 Blocks per Device so every QB producer participates even when only
two local stripes consume the result. K229 adds 80 sender Blocks and K130 Post adds 112
Blocks to the 1640-Block mainline default. The combined replay remap expands both K101 and K134
from 20 to 30 Blocks per Device, yielding 1912 Blocks across 85 Tasks.
Require an explicit edge from that Device's K138 to K134, one grouped call,
four Dispatches and one completion wait for the layer. The front's K216
and K221 must have independent
Q and KV producer paths through the recorded graph. Check their actual
output descriptors against the submitted K134 inputs after completion.

The [edge audit](cases/common/scan_attention.py) checks actual control
records, SRAM offsets, page prefixes, ordered Endpoint tables, stable
padding, selection headers and the sixteen WO inputs. Its placement
calculation counts logical payload bytes. Record the measured H2D calls,
bytes and time separately. Synchronization capture checks the initial K138 cache exchange and
any local TopK rounds, then K134's input barrier and K26's cross-Device
input barrier. Each cache pair uses DMA notifications to deliver its KV
records. Verify the physical participants and the independent counters for
statistics, mass delivery and output merging. Instruction and link traffic
require their own measurements. The two independent branches must meet at their real
consumers. Keep the original explicit K138 to K134 dependency.

For the default layer each Device launches 30 Scan Blocks, of which two
score nonempty stripes. Check the 332 edge reservations, 316416 B largest
Core total and 17396224 B sum over Cores. The 956 immutable inputs and 200 zero-initialized workspaces
cover 2816256 B, including 24000 B of directories. Require each physical byte exactly once, within its actual
allocation generation. Read stable bytes after completion and compare
every digest. Equivalent split or packed transfers must cover the same
bytes and use the same physical allocation. Report call counts separately.
For this placement, independently reconstruct the 620 runtime write
declarations covering 14328840 B and compare their multiplicities, offsets,
lengths, Worker, batch and allocation. Trace the entire physical Scratch
allocation at each phase, including its unused suffixes. Verify a current
producer for each read and completion before storage reuse. Declaration
counts alone cannot establish instruction traffic or first access.

Enable `SIMPLER_WSE_CAPTURE_SYNC=1` for the synchronization checks.
Join each Dispatch to its submitted Run, callable, child and physical
Device. Match local Dispatch IDs and capture indices per Device. Check
actual membership, arrivals, releases and epochs for both the original
invocation and replay. Preserve failed attempts and timeout waits alongside
the successful calls.

The capture directory includes the four submitted argument lists and
[conditional placement costs](cases/common/edge_placement.py). Check
`score.json` and `partial.json` over all 120 slots and inspect the
individual merge, paired-reader and reduction alternatives in
`coupled.json`. Every excluded slot must match a specific placement request.
The minima apply to the stated role constraints. The case records its
ordered input inventory and the original per-owner bytes in `storage.bin`.
Check that inventory, all 350 raw storage records and their original scores
across the changed and fresh runs, including when numerical checks fail.

- `test_scan_attention_replay_and_rebind` preserves the combined sink
  and visible-slot change with remapped input, Scan, attention and WO.
  Compare both same-Worker and fresh-Worker runs before reporting all
  original numerical failures. The combined sample has a recorded
  113/118 baseline. Equal arrays across runs still require every check.
- `test_scan_attention_replay_changed_input_fresh` changes only
  BF16(x * 0.875 + 0.0625) at fixed placement. Two public third-upload
  failures must restore the original allocation set. Replay must issue
  zero initialization. Assert exactly one wait for the current Run and no
  additional wait on the previous handle.
- `test_l2_selection_resident_l3` checks a real accepted export and the
  resident successor. Only the original L2 placement can issue the lease.
  The file-backed L3 case retains its separate checks.

## Physical handoffs and resources

- Resolve physical owners from actual activation and weight views. For
  default L0 verify local compute on all 64 Rotation, 64 Codes, 64 Scales
  and 80 Xffn consumers. Repeat for remapped Devices, noncontiguous Cores
  and independently reordered stages. Verify each missing range arrives
  before use. Check all remaining fields, including indirect operands.
- Check the content, allocation generation and lifetime of rotation copies.
  Exercise changed content, initialization failure and retired ownership.
  Inspect HC QA, Hidden, QR, Query and Window for runtime address stores.
- WO has 64 projection partials and 80 ordered transfer tables of 4608 B
  each. Check the 64 FP32 sources in logical order, the receive thresholds
  for the two halves and the single entry barrier. Test Host and resident
  inputs. The 16 reduction-only frames bind output, communication storage
  and the transfer table without projection weights. Check absolute alignment.
- Check Window table lifetime against Query writes. For HC FFN, Gate and
  each FFN slot audit active reservations, valid rows, selection, routing,
  static padding and dynamic exchange. Preserve real GM uses in Engram
  and Combine. Basic L0 and MLA must not stage computation through GM.
- Record H2D calls and bytes, diagnostics, per-Core SRAM high-water marks,
  GM use, synchronization rounds and transfer bytes. Distinguish requested
  ranges, observed Tile instructions and physical link measurements.
  Report missing observations as unverified.

## Regression coverage

For full application qualification start with these nine layer cases.
Include the actual upstream and downstream chain for each affected operator.
Exercise resident predecessors, K postprocessing, Combine with
`publish_layer_output=True`, remaps, replay and changed inputs.

| Layer | Cases |
| ----- | ----- |
| L0 SWA | default, with_engram |
| L2 C2 Full | default, with_engram |
| L3 C2 Reuse | default |
| L20 C1 Full | default |
| L24 C1 Reindex | default via the resident predecessor chain |
| L25 C1 Reuse | default |
| LM Head | full_vocabulary |

From the repository root in the project virtual environment, use the public
launcher. Check the collected IDs against child-process results. The paths
below select the core regression subset. Expand it for full qualification.

```bash
D=tests/st/wse/host_build_graph/dsv41/cases
python -m pytest tests/ut/py/wse --ut-arches wse -m 'not requires_hardware and not requires_toolkit'
python -m pytest -s --platform wsesim --runtime host_build_graph --manual include \
  --device 0-3 --max-parallel 1 "$D"/{wo_input,wo_projection,hc_ffn,gate,ffn,mla_prolog,layers/l0_swa}
```

Keep synthetic graph checks in WSE unit tests and actual submission checks
in WSE system tests. Verify non-WSE test selection separately from actual
CI execution. Record the first design, first implementation, negative
controls, independent findings and any post-review corrections.
