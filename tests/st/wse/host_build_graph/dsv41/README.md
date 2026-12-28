# DSv4.1 Block placement on WSE

## Single-Device invocations

Use a level-2 Worker with the standard 144-Core wsesim runtime. The resident
backbone layers submit a single Chip callable through their
`orchestration.cpp` entry points. A resident layer shares
one SRAM preparation batch across its producers and consumers. Use
`batch.wait(run)` at the existing completion point before reusing or closing
that batch.

The default logical-to-physical mapping is `36 * (owner // 30) + owner % 30`.
For an explicit placement, provide 120 distinct physical Core IDs in logical
owner order. A layer's `stage_placements` uses that same flat format on L2.
The original order of logical rows, reductions and cache records stays the same.
C++ rebuilds stage arguments from SRAM windows and the original GM cache views.
Four argument segments can feed one Task when their Blocks use the same stage
and completion point.

Run the single-Device cases from the repository root. The file-backed tests
generate the required predecessor archives in their own temporary
directories. Each consumer checks producer identity, placement, page order
and data against the archived manifest. The short and 128K standalone L24
cases and the file-backed L20 → L24 → L25 runs are in `test_context_128k.py`.

```bash
cases=tests/st/wse/host_build_graph/dsv41
flags=(--platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include)
python -m pytest "$cases" --ignore="$cases/cases/multilayers" "${flags[@]}"
```

## Graph-managed MLA inputs

The single-Device backbone uses one graph Tensor per layer, receiving
Core and delivery. The Core owns the following logical inputs.

| Delivery | Receivers per layer | Bytes per receiver | Readers |
| -------- | ------------------- | ------------------ | ------- |
| K229 Hidden | 40 | 2,048 | KV projection |
| K226 QR | 64 | 10,560 | Q projection and the Indexer on layers that compute selections |
| K216 Query | 80 | 32,768 | Window or paged Attention |

The C++ orchestration creates a logical Tensor with `rt_wse_tensor` on
each receiving Core and passes it directly to the consuming operators.
KV projection reads Hidden. Q projection and the Indexer share the same
QR Tensor, with the Indexer reading slices for 10,240 code bytes and
320 scale bytes. Attention selects the Query Tensor by producer rank.
The host supplies peer tables and placement. Simpler assigns SRAM addresses
and tracks the lifetime of each Tensor across all readers. Weight frames,
producer buffers, peer directories and cross-layer cache storage keep
their original ownership.

The L0 through L39 submission reserves 43,392 bytes on each of its 120
Cores for the graph allocator. Each Core can have one Query and at most
one of Hidden and QR in a layer. The existing Group tasks and their
dependencies order layer transitions. Blocks that only join a Group
barrier have no receiver to write.

Check `l0_l39/summary.json` for the logical count, number of reused
allocations and peak bytes. The test checks all 7,360 receivers against
`dispatch/wse_sram.json` for Core placement, size and pool bounds. For
overlapping allocations it uses the bound views and completion edges in
`dispatch/calendar.json` to verify that every previous user completes
before the next writer. Standalone operator and layer calls can still
supply packed activation frames.

## DSpark verification and drafting

The eight physical rows of a Target block contain one Anchor and seven
candidates. The optional L0–L39 feature outputs preserve the single
backbone submission. K230 reads the four streams after L36, L37 and L38
without changing the next layer's input. The connected Target head
rounds its FP32 accumulators to BF16 before device-side greedy Sampling.
Sampling widens the rounded scores to FP32 and breaks ties by smallest ID.
The Draft head writes BF16 base scores for seven live rows.

After acceptance, one Draft entry submits Projection, Embedding, three
layers and the Draft head in one L2 Run. Each layer reads the same C
and updates its private window with its own Wkv. Query reads the current
window and the preceding X and pre_mix. Each Top3 Combine directly feeds
the next layer or the head. The Host waits once, checks all three expert
sets and reads the scores. The seven queries share all visible keys.
PAD contributes no scores, cache records or routes and still participates
in synchronization. See [the Draft layer contract](cases/layers/dspark_swa/tensor-shapes.md)
and [the three-layer test](cases/multilayers/dspark_drafter/tensor-shapes.md).

The Draft deployment owns the kernels and registered entry. Its first
request establishes the physical layout. Each subsequent request binds
fresh inputs, cache replicas and workspaces to that layout. The Host
checks that the placements and view sizes match before submission.
The C++ entry reads n once and constructs a fresh graph for that request.
Exiting the deployment releases the registration after the last request.

```bash
cases=tests/st/wse/host_build_graph/dsv41/cases
python -m pytest "$cases"/{embedding,dspark_target_hidden,dspark_projection,sampling} \
  "$cases"/{layers/dspark_swa,layers/lm_head,multilayers/dspark_drafter,multilayers/l0_l39} \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

### Single-round decode

The [single-round case](cases/multilayers/decode_dspark/tensor-shapes.md)
starts from a synthetic previous block. It runs the Target embedding,
all forty layers, the Target head and greedy selection. The Host accepts
a prefix and hands its features and new Anchor to the three Draft layers.
The 40-layer case covers full acceptance and the bonus token (n=8).
Prefix tests cover every mismatch. The three-layer test reuses one registered
Draft entry for n=1, 4 and 8 and changes the middle layer's Wkv in place.
An EOS, budget or position stop skips the Draft submission.
The complete case checks all seven rows of base scores and stops before Markov selection
or a cache commit. The original backbone test remains a separate regression.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/decode_dspark \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

## Resident L20, L24 and L25 chain

The chain plans all three layers in one SRAM binding and submits one combined
Chip callable on the same L2 Worker, with one Device dispatch and one final
wait. L24 and L25 bind the producer's SRAM views in place and share the L20 GM
cache, and L25 uses the 80 selection headers published by L24. Layer output
placement overrides use flat physical Core lists keyed by stage and layer
number.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l20_l24_l25 \
  --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --manual include
```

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
The 24 unselected Cores have empty PE calendars.

| Chip argument | Slots | Content |
| ------------- | ----: | ------- |
| INOUT | 120 | One bounded SRAM view per stripe, including the scan workspace, query, weights and split page table |
| IN | 16 | One split-key and one scale Tensor per token, read directly from their mapped SRAM owners |
| Scalar | 15 | Eight Core IDs per 64-bit word, low byte first, in token and stripe order |

The signature uses 136 Tensor and 15 Scalar slots with the WSE limits from #4027.
The compressed pool has one GM backing.
The Host validates placement and SRAM bounds before upload. C1 also publishes
the selected positions to ten attention readers per token. The bound single-Device
Scan entry covers candidate rescoring and in-graph handoffs to paged Attention.

The default test runs C1 with a history of 513 and permutes the selected
Cores within each region, including Core 143.
Include the manual tests to cover the C1 128K context and C2 cross-page
selection. Each case checks the scores and ordered IDs against the NumPy
reference, plus the physical placement, cache bindings and idle PE calendars.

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

Check `calendar.json` for the Core and PE assignments and the `groups` list
for each Group's region and slot. Inspect `merged_swimlane.json` for the
480 kernel intervals and synchronization events. Full instruction tracing
with DynamoRIO can exceed the simulator's 15-second barrier deadline at this scale.

## Output stage placement

Pass `stage_placements` to a layer's `deploy` to override `wo_input`,
`wo_projection`, `hc_ffn`, `gate` or `ffn`. Each value is a flat mapping
of 120 distinct physical Core IDs in logical owner order. A stage selects
the subset required by its roles. For example, WO Projection uses 80
output owners, including 64 projection contributors. The chain accepts the
same dictionaries keyed by layer number (20, 24 and 25).

```python
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id

cores = tuple(physical_core_id(owner) for owner in range(CORES))
remapped = (143, *cores[1:])
stage_placements = {"wo_projection": remapped, "ffn": cores[::-1]}
chain_placements = {20: stage_placements, 25: {"gate": remapped}}
```

Omitted stages use their default layouts. The Host validates the entire
request before uploads. The placement and generated native descriptors
refer to the same physical SRAM. For a resident operand that must be local,
choose a compatible producer layout or use the stage's explicit transfer
before binding. A placement by itself performs no migration.

## WO Input and HC FFN collectives

WO Input launches 64 Blocks and HC FFN launches 80 Blocks on the executing Device.
The original synchronized starts and input reads remain in place. Participating Cores
read resident inputs directly, so a remote source needs no extra Block.
Input barriers protect the producer data. The collectives themselves use
point-to-point DMA notifications.

- WO Input reads attention rows and rotation data before packing. PE 0
  gathers the eight packets with [AllGather](../../../../../src/wse/docs/collectives.md).
  The three steps receive 4224, 8448 and 16896 bytes. Four PEs unpack
  the result after a Block barrier.
- HC FFN widens the residual, attention and coefficients to FP64. One PE
  issues the 80-Core AllReduce for all eight rows before the result rounds to FP32.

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

During the first launch, [C++ orchestration](common/orchestration/collective_plan.h)
validates the local frames against the SRAM windows and the space required
by each operator's `layout.h`. An undersized workspace fails before submission
with the required and available byte counts. C++ writes the ordered Core membership and local rank as a
`wse::CollectiveGroup<N>` followed by `CollectiveBuffer` records. A byte
in the workspace marks the tables ready for replay. Changes to allocation
or placement require a fresh deployment.

## SRAM handoffs

See [deployment acceptance](DEPLOYMENT_ACCEPTANCE.md) for the numerical,
placement, graph and resource checks for this application.

Prepare a standalone call in one `SramBinding`. For a composed call, give all
children the same batch. Keep it alive through completion and output use.
A direct-argument Chip keeps its precompiled signature and receives the
current Tensor views, physical Core IDs and stage scalars in `TaskArgs`.
Full-history Retrieval uses the same 151-slot signature for default and
remapped placements. Use the existing `NativeBindings` with generated
`bindings.h` for MLA, Indexer and invocations whose operands exceed the
direct Chip signature.

A layer generates its root binding from the actual SRAM layouts of its
stages and requires the matching Chip callable at submit time. The root
passes the selected SRAM windows and a bounded view of the existing GM
pool when the workload uses it.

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
An active pool claims each of its home views. The same checks cover the
root-window aliases of retained SRAM allocations. Plan the complete target
set before uploading and recheck it before a delayed write or submission.
Q, Weights, K, Compressor and paged Attention plan their actual SRAM copies, peer
tables, transport and device outputs before the first upload. When composed,
they validate the combined layout before copying in the original order.
Each plan holds the bytes it will read, including input padding and indirect
tables. A later legal write to any byte of an idle image invalidates the
old plan, even for identical data. Paged Attention verifies the original pool generation
during planning and submission. Its reader covers every home through FA. Prepare it again against current inputs.
Completion of the producing Run confirms the update at each home. Active readers and pending updates exclude overlapping writers.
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
  invocation covers MLA inputs through FFN outputs, with one 120-Block
  K138 preceding one 80-Block K134. Scan and attention deployment
  functions also serve standalone callers. Active Engram and Combine
  kernels run inside the layer graph. Q and Scan must select the same
  physical Core for each shared record.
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

Use [topology.py](common/topology.py) and [core_map.h](common/core_map.h)
for the logical-to-physical mapping. Use the mapped Core for SRAM buffers,
Block placement and Group membership. Keep tensor order, peer table
indices and reductions in logical order. The receiving Core owns its
ordered addressing table. For explicit placements, packed Core IDs use
eight bits each where passed as scalar lists. Generated roots bind active
SRAM windows and, where needed, the existing GM cache views.

A region covers 36 physical Cores. Group members wholly inside a region
use its 16 local slots. Groups spanning regions share 8 Device slots.
Inspect the calendar for actual assignments and check that a reused slot
has finished all its previous users before the next use.

Model the original parallel stages separately. Check the actual upstream
producer set and same-Core ordering when coalescing their Blocks into a
Task. See the [WSE test configuration](../../configs/README.md) for the
simulator profile and [deployment acceptance](DEPLOYMENT_ACCEPTANCE.md)
for graph, numerical and resource checks.
