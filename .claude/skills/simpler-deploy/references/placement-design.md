# Placement design

## S1. Separate responsibilities

For each invocation list each compute, communication and distribution role
inside a task. One row per distinct responsibility, including inactive slots.
Record logical shard, actual physical owner, input and output ranges,
weight placement, legal executing slots and the constraints on moving each.
A role is an analysis unit. Splitting a role adds no launch or barrier by
itself. Justify shared maps separately for every role.

## Compare role domains

Start from all physical execution positions permitted by the invocation,
including participants assigned other duties in the same launch. Record
separately which positions may execute each phase, join a collective,
consume its result and publish a downstream output. A role count is a
cardinality constraint. It does not designate the first positions.

Classify every restriction as external or chosen. Cite the exact caller
argument, hardware limit, mathematical contract or measured resource limit
that excludes an otherwise valid position. A default ordering, current
rank predicate, directory order, group mask or helper output is a design
choice unless independently required. A caller fixing one role does not
automatically fix its neighbors. Evaluate default and explicit modes separately.

For one-to-one resident roles run the following from the repository root.
Use a separate JSON file for each mode and role. Keep the full physical
universe in the file even when a caller restricts a subset.

```sh
python .claude/skills/simpler-deploy/scripts/check_placement.py plan.json
```

```json
{
  "slots": ["D0/C0", "D0/C1", "D0/C2"],
  "selected": ["D0/C0", "D0/C1"],
  "rows": [
    {"shard": "a", "chosen": "D0/C0", "cost": {"D0/C0": 0, "D0/C1": 8, "D0/C2": 8}},
    {"shard": "b", "chosen": "D0/C1", "cost": {"D0/C0": 8, "D0/C1": 8, "D0/C2": 0}}
  ]
}
```

This negative control must exit 1. Parse the costs and verify the witness.
Exit 2 means invalid input and fails either control. The selected set costs 8 bytes even
under its best permutation, while the full set permits zero. Move the
second shard and update the selected set for a passing control. Each cost
is total delivered bytes for the co-consumed fields at that slot. Replace
an externally forbidden cost with a nonempty source citation. Audit each
citation independently. The script cannot infer missing slots or false
constraints from supplied costs.

Compare chosen cost, selected minimum and full minimum. Positive excess
blocks design approval. Test the witness against weight placement, group
membership, ordered arithmetic, neighboring deliveries, selection readers,
capacity and synchronization. Rebuild role membership and completion edges
as needed. If joint constraints invalidate the assignment model, provide
an executable constrained alternative and its evidence. For non-pairwise
costs, fanout or shared roles use such an alternative from the start.
Record unavoidable communication and internal copies separately. Recompute
from observed bindings after implementation. Preserve both failed and
passing plans and never assert runtime correctness from a solver alone.

## S2. Match physical owners

Extend the [handoff table](deployment.md#physical-handoff-check) with the
following evidence per field and mode. A deterministic expansion script with
its inputs and saved output can replace repetitive rows.

```text
role,field,shard,valid_sources,legal_destinations,initial_slot,chosen_slot,
initial_local_bytes,chosen_local_bytes,unavoidable_bytes,constraint,evidence
```

Use physical device and core pairs and identities of valid replicas.
Compute the intersection and both differences of the owner sets. Then
check shard identity and slot capacity. Equal sets may need a permutation.
For partial overlap maximize legal local assignments. For disjoint sets
reconsider producer placement and existing delivery before adding transfers.

Build a candidate edge for each legal shard and slot pair. Count bytes
available locally across all co-consumed fields. Choose a feasible assignment
maximizing local bytes under capacity, ordering, role and neighboring-edge
constraints. Place static weights with the assigned compute role. Keep
declared outputs and caller-specified placements fixed. Count distinct
copies, fanout and repeated loads separately. Validate final shard coverage,
reduction order and both neighboring edges after each change.

Show a lower bound on remaining traffic and a legal assignment attaining it,
or compare feasible alternatives and mark any unproved minimum unverified.
An unproved global minimum does not block a design if every retained
transfer has a concrete local constraint and all legal single-role
reassignments have been checked. Never label that design globally optimal.
Use maximum cardinality matching only for uniform savings per legal local
match. For unequal savings use weighted matching or a constrained solver. A greedy
match alone can strand a constrained shard. A shared assignment is required
for fields used by the same role. Do not sum independently optimal maps.

## S3. Justify delivery

Check in order for a valid local view, a legal compute reassignment, a
producer writing the final location, static initialization or delivery in
an existing collective, then explicit shared communication. For each
retained transfer record rejected alternatives and their concrete constraints.

```text
field,source,destination,ranges,logical_bytes,repetitions,primitive,
ready,drain,completion,extra_rounds,extra_reserved_bytes,reason
```

Include packing, internal copies and indirect loads. A local arithmetic
instruction after a redundant copy still fails this check. Separate inherent
collective payloads from placement repairs. Compare SRAM and synchronization
costs as well as bytes. Escalate a material unresolved trade-off.
