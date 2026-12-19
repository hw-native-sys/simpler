# DSv4.1 Block placement on WSE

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
The native root exposes physical SRAM windows and explicit control operands.
Validate operands at their actual offsets and preserve active allocations
across replays. Rebind changed inputs only after the prior run has retired.
The switched-input test retains the previous binding during replacement.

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
- Keep the mixed-memory Engram and Combine cursors in their active callers.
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
sixteen lane-zero results in token/half order through `output_endpoints`.

See the [WSE test configuration](../../configs/README.md) for the simulator
profile. Run the remapped native cases from the
repository root in the project virtual environment.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases -k remapped \
  --platform wsesim --manual include --runtime host_build_graph --device 0-3 --max-parallel 1
```
