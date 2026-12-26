# DSv4.1 Block placement on WSE

## Single-Device Retrieval

Use `operators/retrieval/program.py::build_device_program` with a level-2
Worker and the standard 144-Core wsesim runtime. The standalone C1 and C2
full-history scans use 120 distinct Cores. Pass `core_ids[owner]` to
`deploy_device` in logical owner order. The default maps each 30-owner
set to the first 30 Cores in one 36-Core synchronization region, using
Core IDs 0–29, 36–65, 72–101 and 108–137.
`LI_GROUPS[token][stripe]` selects the logical owner. Physical Core numbers
do not determine the order of scores, reductions or result rows.

One Chip call submits a single task with 120 Blocks. All 480 PEs join
the same synchronized start. Each token keeps four independent Groups,
one per PE lane with 15 ordered members. Logical Group ID
`4 * token + pe` selects the lane. Each region hosts two tokens and
uses 8 of its 16 local slots. The 8 cross-region slots remain free.
The 24 unselected Cores have empty Core calendars.

| Chip argument | Slots | Content |
| ------------- | ----: | ------- |
| INOUT | 120 | One bounded SRAM view per stripe, including the scan workspace, query, weights and split page table |
| IN | 16 | One split-key and one scale Tensor per token, read directly from their mapped SRAM owners |
| Scalar | 15 | Eight Core IDs per 64-bit word, low byte first, in token and stripe order |

The signature uses 151 of 256 slots. The compressed pool has one GM backing.
The Host validates placement and SRAM bounds before upload. C1 also publishes
the selected positions to ten attention readers per token. Candidate
rescoring and the resident layer chain still use the multi-Device path below.

The default test runs C1 with a history of 513 and permutes the selected
Cores within each region, including Core 143.
Include the manual tests to cover the C1 128K context and C2 cross-page
selection. Each case checks the scores and ordered IDs against the NumPy
reference, plus the physical placement, cache bindings and idle Core calendars.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/test_retrieval.py \
  --platform wsesim --runtime host_build_graph --device 0 --manual include
```

To join the PE swimlane and native synchronization barriers from one run,
enable native recording and give the run a fresh capture ID. The combined
trace covers task startup, Block and Group barriers. It does not instrument
kernel memory instructions or synchronization words.

```bash
SIMPLER_WSE_CAPTURE_SYNC=1 SIMPLER_WSE_CAPTURE_MEMORY=0 \
SIMPLER_WSE_MEMORY_CAPTURE_ID=$(python -c 'import uuid; print(uuid.uuid4().hex)') \
python -m pytest tests/st/wse/host_build_graph/dsv41/test_retrieval.py \
  --platform wsesim --runtime host_build_graph --device 0 --enable-chip-swimlane 2
```

Check `calendar.json` for the Core row assignments and the `groups` list
for each Group's region and slot. Inspect `merged_swimlane.json` for the
480 kernel intervals and synchronization events. Full instruction tracing
with DynamoRIO can exceed the simulator's 15-second barrier deadline at this scale.

## Multi-Device placement

The test model has four Worker children with 30 physical Cores each. A placement
is a tuple of four rows in Worker child order. Row entry `b` is the physical
Core for local logical Block `b`. The child selects the Device through
`device_ids[child]`. Different Devices can use the same Core number.

```python
k_rows = ((17, 3, 25, 8, 1, 29, 12, 6), (), (), ())
k = k_program.prepare(worker, k_inputs, placement=k_rows)

q_rows = tuple(tuple((29 - 7 * b + c) % 30 for b in range(30)) for c in range(4))
q = q_program.prepare(worker, q_inputs, placement=q_rows)
```

The example assumes an eight-rank K pipeline and 120 Q owners. The two
independent examples require disjoint live workspace ranges if used together.
The Indexer accepts `q_placement` and `k_placement` in `common/indexer_qw.py`
and applies them to both frame validation and execution.

| Operator | Row order |
| -------- | --------- |
| K | Ordered K members on child 0. Postprocessing alone uses one Block. |
| Q | Local slots after distributing scope owners. Full-die slots are Device-major and smaller scopes are interleaved. |
| Sparse Attention, SWA and FA reuse | Local token, then half, then lane. Each row has 20 entries. |
| C1 Reindex and Retrieval | Local token, then stripe. Each row has 30 entries. C1 Reindex shares the first ten stripes of each token with paged Attention. |
| Weights, Compressor, HC FFN, Engram, WO Projection and LM Head | Logical ranks filtered by child, preserving rank order. |
| WO Input | A 30-Core placement row. The first 16 Blocks read the attention roots and pack the local heads. |
| Gate and FFN | Expert ranks filtered by Worker child. Each phase selects its active ranks. |

Retrieval and sparse attention accept `inputs["scope_owners"]` in logical
owner order. Supply a permutation of 120 global owner IDs that preserves
Device boundaries. Each stage selects its submission rows from this map.
Resident scan Q uses the actual projected endpoints. For example, to reuse
the Q rows above as an owner permutation, set
`scope_owners = tuple(30 * c + core for c, row in enumerate(q_rows) for core in row)`.

Omit placement overrides to use the operator's default layout. The MLA path uses
`qa_cores` and `kv_cores` for its two independent groups. A synchronous
group needs distinct Cores. The DSv4.1 mapping helpers require distinct
in-range integer IDs in each row, including rows for ordinary launches.

## Layer output stages

## WO Input and HC FFN collectives

WO Input launches 16 Blocks per Device and HC FFN launches 20. The original
synchronized starts and input reads remain in place. Participating Cores
read resident inputs directly, so a remote source needs no extra Block.
Input barriers protect the producer data. The collectives themselves use
point-to-point DMA notifications.

- WO Input reads attention rows and rotation data before packing. PE 0
  gathers the eight packets with [AllGather](../../../../../src/wse/docs/collectives.md).
  The three steps receive 4224, 8448 and 16896 bytes. Four PEs unpack
  the result after a Block barrier.
- HC FFN reads remote residuals, attention and coefficients. Each PE widens
  its two rows to FP64 for an 80-Core AllReduce and rounds once to FP32.

WO Input and HC FFN allocate their input activations, weights and output
frames first. A standalone entry then calls [`allocate_workspaces`](common/workspace.py) for that
operator. With a caller-owned batch, the operator returns its I/O and
placement. The layer [binds both workspaces](layers/l0_swa/kernels/orchestration/deploy.py)
after all stages have reserved their I/O.

Each active Core contributes its largest contiguous free SRAM range aligned
to 128 bytes. A single user receives the entire range. Co-resident stages
split the range evenly in 128-byte units, with any extra units going to
the first stages. Separate slices keep the tables and notification state
live across replay. Workspace belongs to the batch, so retaining producer
outputs for another batch does not retain the workspace.

Python submits a separate workspace tensor and resets its first byte once.
HC FFN includes each rank's workspace offset in its placement word because
each Device only sees its 20 local frames. C++ initializes the used prefix
and plans intermediate values, remote input copies and communication resources.

During the first launch, [C++ orchestration](common/orchestration/collective_plan.h)
validates the local frames against the SRAM windows and the space required
by each operator's `layout.h`. An undersized workspace fails before submission
with the required and available byte counts. C++ writes the ordered Device and Core pairs, local rank and
`CollectiveBuffer` records in local SRAM before submitting tasks. A byte
in the workspace marks the tables ready for replay. Changes to allocation
or placement require a fresh deployment.

The kernel shares the orchestration's `layout.h` and reads the table
as a `wse::CollectiveGroup<N>` followed by buffer records. One thread per
Core issues the collective. WO Input uses eight-Core groups. HC FFN has
one 80-Core group for all eight rows. C++ orchestration zeroes the writable
notification state once. WO Input reserves three counter and target pairs
per Core. HC FFN reserves 13 pairs per Core. Each collective advances its receive targets by
the expected byte counts on replay. The input Group barriers still order
input accesses. Replay requires no Host writes to the notification state.
Retire each run before reusing its buffers and redeploy before 32-bit overflow.

For the remaining operators, deployment binds rank-local send records
and initializes writable notification storage once. Each independent
AllToAllV receive uses two adjacent uint32 words. Fixed-size collectives
store all arrival words followed by all targets in each lane. Use
`collective_counter_bytes` when sizing those regions. Preserve the
original FP32 order for reductions that depend on it by delivering
partials to their owners and distributing the ordered results.
When sharing a layer with fixed cache tables, workspace planning checks
the first-fit allocation against the retained ranges before submission.

Pass `stage_placements` to a layer's `deploy` to override any of the following
stages. Each row has 30 entries for `wo_input`, `gate` and `ffn`, or 20 for
`wo_projection` and `hc_ffn`. Omitted stages keep their defaults. The resident
L20/L24/L25 program accepts these dictionaries keyed by layer number.

```python
projection = tuple(row[:20] for row in q_rows)
stage_placements = {"wo_projection": projection, "ffn": q_rows}
chain_placements = {20: stage_placements, 25: {"gate": q_rows}}
```

Omit the argument or pass `None` or `{}` to keep the defaults. In particular,
Gate and FFN ranks 0, 30, 60 and 90 use Core 0 on children 0, 1, 2 and 3,
respectively. Omit an individual stage to keep its layout. Each named stage
requires four ordered rows of distinct local integer Core IDs from 0 to 29.
A named stage cannot be `None`. The chain requires integer keys 20, 24 or 25
and a stage dictionary for each named layer. All overrides are validated
before the first device write or submission. They leave input, cache and
attention layouts unchanged.

## SRAM handoffs

See [deployment acceptance](DEPLOYMENT_ACCEPTANCE.md) for the numerical,
placement, graph and resource checks for this application.

Prepare a standalone call in one `SramBinding`. For a composed call, give all
children the same batch. Keep it alive through completion and output use.
The L2 root passes the 30 local and 90 peer SRAM windows and one physical
home view of the shared GM pool per child. Only child zero has a pool
writer. Generated native descriptors resolve the exact fields, extents and
directions of each stage against these windows.
Validate operands at their actual offsets and preserve active allocations
across replays. Rebind changed inputs only after the prior run has retired.
A completed unborrowed binding retires on the next successful acquisition.
Transferred outputs remain protected through their last reader.

L2 and L20 use [per-Core allocations](common/c1_cache.py) for the index
replicas and page tables. The compressed KV data stays in the shared GM
pool. C1 also allocates its candidate and selection headers before the
standalone layer assigns the remaining SRAM to workspace. Each consumer
uses the producer's actual addresses, which can differ across Cores.

The [L2 and L3 pair](multilayers/l2_l3/program.py) and the
[L20, L24 and L25 chain](multilayers/l20_l24_l25/kernels/orchestration/deploy.py)
plan all layers in one batch before submission. Each layer
reserves 64 KiB per participating Core for WO Input and another 64 KiB
per participating Core for HC FFN. Each stage has its own workspace and
counter state. The top-level caller keeps the entire batch through readback.
L3 waits for the L2 submission and requires the L2 exporter to accept all
original outputs before it can run. The C1 chain submits one graph with
explicit dependencies between layers and waits once before publishing.

All application writers share the [fixed-range checks](common/fixed_global_regions.py).
An active pool claims all four home aliases. The same checks cover the
root-window aliases of retained SRAM allocations. Plan the complete target
set before uploading and recheck it before a delayed write or submission.
Q, Weights, K, Compressor and paged Attention plan their actual SRAM copies, peer
tables, transport and device outputs before the first upload. When composed,
they validate the combined layout before copying in the original order.
Each plan holds the bytes it will read, including input padding and indirect
tables. A later legal write to any byte of an idle image invalidates the
old plan, even for identical data. Paged Attention verifies the original pool generation
during planning and submission. Its reader covers every home through FA. Prepare it again against current inputs.
The original update stays visible at every home until its completion
callback. Active readers and pending updates exclude overlapping writers.
Only confirmed completion of the ordered writes advances a cache revision.
Failed or incomplete publications cannot supply a later reader.

Host Scan prepares its SRAM replicas once. For a full scan it reserves the
shared pool during planning, uploads it once after SRAM initialization and
keeps the pages and all pool aliases together until the batch retires.
A Host rescan holds the sixteen split K and scale inputs for the same
lifetime. Launch checks the actual device outputs on each invocation.
C1 writes its local selection headers and, when requested, candidate roots.
Standalone C2 writes its results in the allocated Scan frames.
The application assumes exclusive use of the Worker. Uncoordinated writes
through raw Worker APIs or foreign pointers are outside this guarantee.

The [C1 publication](common/candidate_pool.py) validates the L20 cache,
120 candidate copies, page prefixes and L24's 80 selection headers.
Within the three-layer batch, the original owners keep these allocations
until the caller closes or replaces the batch. A standalone L24 run with
Host candidates also releases its headers with its own batch.

For a separate cross-batch handoff, the last consumer inherits cleanup.
A caller retaining a producer for retry registers
`stack.callback(producer.candidate_publication.release, producer)` on its
outer `ExitStack` before handing off. Unconfirmed reclamation requires
closing the Worker.

- In [L2 C2 Full](cases/layers/l2_c2_full/tensor-shapes.md), a single
  grouped invocation covers the MLA inputs through the FFN outputs,
  including the K138 to K134 dependency on each Device. The Scan and
  attention deployment functions also serve standalone callers. External
  inputs have explicit lifetimes. The active Engram and Combine kernels
  run inside the layer graph. Use ordered Core
  rows for explicit Q, Scan, attention and output placements. Q and Scan
  must select the same physical site for each required record.
- MLA writes Query and Window at the attention receivers. The attention
  kernel consumes them with the original valid rows and reduction order.
  WO Input verifies the producer's immutable rotation bytes before selecting
  a matching local replica. Only missing static replicas need another upload.
- WO assigns projection roles separately from reduction owners. Keep the
  partial directory in mathematical shard order. Reduction-only frames
  contain output and endpoint records. Explicitly remapped inputs use a
  checked gather to local storage before the projection loads them.
- Gate and FFN reserve fields by role. A local offset header describes each
  frame. Valid counts and routed payloads stay dynamic. The shared expert
  has a fixed token permutation. Preserve its initialized count and tails.
- Bind Engram and Combine fields only at their actual SRAM consumers.
  Retain completed stage resources across batches for every later reader.

`cases/common/locality.py` checks actual argument descriptors and decoded
physical placements. These are operand checks. They do not measure link
traffic, instruction repetition or barrier timestamps. The L0 runner writes
`measurement.json` with completed host operations and per-Core high-water
marks. Use `cases/common/dispatch_counts.py` for captured graph comparisons.
Run the synthetic graph, locality and resource checks in `tests/ut/py/wse/`.
Run manual WSE cases explicitly to verify their public entries.

## Host and orchestration contract

Use `common/deployment.py` to validate rows and pack them in Block order.
Each packed row occupies three 64-bit scalars with twelve 5-bit entries per scalar,
least significant entry first. Unused bits are zero. The Chip signature and
argument count include these scalars. `common/core_placement.h` decodes them
for launch placement and Group membership. HC FFN, Gate and FFN pack their physical
owners as `30 * child + core` in the low byte of each logical role word.
Gate scoring follows the HC hidden shards independently of dispatch roles.
The receiving Core owns the ordered peer table for each collective.

In the basic L0 graph each cross-Device Group ID has one membership throughout
the submission. WO Input, attention, HC QA, Gate reduction, full-die transfers,
WO Projection, HC FFN and KV use IDs 0 through 7, respectively. Gate dispatch
and FFN share the full-die Group for ready and consumed barriers. Their peer
tables still select the logical subset for each transfer.

Keep tensor order, peer table indices, reduction order and output ownership
logical. Allocate each local buffer on the mapped Core and pass the resulting
Endpoint to downstream consumers. For resident inputs that must be local,
select a compatible producer layout or explicitly transfer the data before
binding. A placement alone performs no migration. Attention publishes its
sixteen results in token/half order through `output_endpoints`. Paged L2
can assign a cache lane to the physical output owner. Other modes publish
from logical lane zero.

See the [WSE test configuration](../../configs/README.md) for the simulator
profile. Run the remapped native cases from the
repository root in the project virtual environment.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases -k remapped \
  --platform wsesim --manual include --runtime host_build_graph --device 0-3 --max-parallel 1
```
