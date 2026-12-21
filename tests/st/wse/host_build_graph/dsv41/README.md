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
The 24 unselected Cores have empty PE calendars.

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
| C1 Reindex and Retrieval | Local token, then stripe. Each row has 30 entries. C1 Reindex shares the first ten stripes of each token with Fetch and Attention. |
| Weights, Compressor, HC FFN, Engram, WO Projection and LM Head | Logical ranks filtered by child, preserving rank order. |
| WO Input | All 30 local gather participants, including the 16 head Blocks. |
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

## Host and orchestration contract

Use `common/deployment.py` to validate rows and pack them in Block order.
Each row occupies three 64-bit scalars with twelve 5-bit entries per scalar,
least significant entry first. Unused bits are zero. The Chip signature and
argument count include these scalars. `common/core_placement.h` decodes them
for launch placement and Group membership.

Keep tensor order, peer table indices, reduction order and output ownership
logical. Allocate each local buffer on the mapped Core and pass the resulting
Endpoint to downstream consumers. For resident inputs that must be local,
select a compatible producer layout or explicitly transfer the data before
binding. A placement alone performs no migration. Attention publishes its
sixteen lane-zero results in token/half order through `output_endpoints`.

See the [WSE test configuration](../../configs/README.md) for the simulator
profile. Run the remapped native cases from the
repository root in the project virtual environment.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases -k remapped \
  --platform wsesim --manual include --runtime host_build_graph --device 0-3 --max-parallel 1
```
