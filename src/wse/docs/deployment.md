# WSE Block deployment

The device configuration supplies a fixed Core count `C` and four PEs per Core.
Every run uses that device. The Host supplies the logical Block count `B`
and one execution Core ID per Block. For example, this four-Block task uses
Cores 6, 2, 6 and 1 in logical Block order.

```cpp
CoreTaskArgs task;
task.add_input(input_view);
task.add_output(output_view);  // An existing view of fixed SRAM.
task.launch_spec.set_block_num(4);
WseLaunchSpec launch;
launch.placement = {{6}, {2}, {6}, {1}};
rt_submit_wse_task(kernel_id, task, launch);
```

This needs no Python binding or `CallConfig` extension. Python registers the
callable and submits ordinary `TaskArgs` through `Worker`.

## Core and PE placement

A single SS task supplies one placement. An SPMD task supplies exactly `B`
placements, indexed by logical Block ID. Core IDs may repeat. Each ID must be
within the configured device. Missing, extra or invalid placements fail during
Host submission. Graph enter and exit nodes carry dependencies and execute no
Blocks.

An orchestration can submit a synchronously starting SPMD task directly on
the outer task list. Set `task.launch_spec.set_require_sync_start(true)`
and provide at least two Blocks with distinct Core IDs. The Host places all
members at the same planned tick. Each participating PE reaches the Group
row on its own calendar, waits for its task's predecessors, then joins the
Group barrier. Each PE increments its Group’s 32-bit word in chip-wide sync SRAM. Each
participant reads that word until its value reaches the number of selected PEs. For ordinary SPMD,
the default `require_sync_start=false` lets each PE start as soon as its
own row is ready. Native Graph recording rejects synchronized SPMD in this
version.

At swimlane level 2 each participating PE records when its predecessors are
satisfied. The PE that satisfies the Group start condition records that
transition once. The capture also lists the issuing PE, slot offset, actual value and target in
`calendar_sync`. Level 3 includes checks that observed a value below target.
If Core 2 and Core 6 use only PEs 2 and 3, all four
participate directly. Each PE records when it can proceed. The swimlane
links the four participants through the actual release location. With
independent start it shows dependencies directly on the issuing PE.
See the [PE swimlane](README.md#pe-swimlane) for collection levels.

A placement such as `{6}` runs on PE 0 of Core 6 by default.
Setting `launch.thread_num` selects the first one to four PEs on each Core.
An explicit local PE list, such as `{6, {2, 0}}`, selects the physical PEs for that
Block. Duplicate or out-of-range PEs and unsupported synchronization requirements
reject before launch.

If `B < C`, some Cores have no task Blocks. If several Blocks share a Core,
each participating PE follows its own ordered rows. Finishing a row lets
that PE advance while other PEs continue their work. The last participant
finishes the Block. The task reports completion exactly once, after all its
Blocks finish. Device initialization and run completion include all Cores and PEs.

`calendar.json` reports the runtime sync words in allocation order. Each
word has a byte offset relative to chip sync SRAM, a width, an initial value
and a completion threshold. A single-PE leaf has no successor or join and
uses zero sync words. Each PE row lists its bound `sync_waits`. Group
Blocks with several PEs have a local participation count in the same shared
window when the enclosing task spans multiple Blocks. On a single-Block task
the final participating PE brings the task completion word to its target.

## Fixed data ownership

SRAM placement is part of the fixed data layout, independent of execution
placement. A kernel running on Core 0 may read a Tensor in Core 3's application
window. Remapping a Block never moves or reallocates the Tensor.

Workloads use explicit views for inputs, outputs and intermediates. Different
Blocks may have different Tensor views and scalars, provided their signatures
match. WSE records the complete access set across all Blocks, so a dependency on
a later Block's Tensor is not lost by looking only at the first Block's arguments.

## Graph recording and replay

Native Graph definitions preserve Block placement, per-Block Tensor bindings,
dynamic scalar origins and predicates. Rebinding changes addresses and values
through the Graph boundary; it does not change the fixed device model. Cached
Graph bindings must remain valid for the selected task layout.

A Graph boundary or dependency-only node connected to a kernel stores its
calendar record on the Core of the nearest placed kernel in the dependency DAG
and its completion word in chip-wide sync SRAM. The
kernel task ID breaks distance ties. A disconnected component containing only
dependency nodes retires in topological order during Host preparation. Its
`TASK_DONE` events have `source="host_prepare"` and null `core` and `pe`.

Predicate-false
tasks retire without executing their kernel body and still satisfy dependents.

## Validation examples

The WSE scene tests cover:

- Block counts below, equal to and above the configured Core count;
- explicit Core placement and one to four participating PEs;
- independent per-Block Tensor arguments, cross-Core access and fixed data owners;
- Graph recording, rebinding, predicates and reverse-order waits;
- an `SS → SPMD(4) → SS` Graph on Cores `7 → [6, 2, 6, 1] → 3`, with actual
  dispatch checked against the submitted placements and per-Core calendar on
  each replay, and the final SS consuming all four results;
- counter publication and capacity refusal before GO;
- startup failure rollback, timed waits and owner shutdown.

Run the two Graph tests to verify calendar scheduling with the ordinary Worker.

```sh
python -m pytest tests/st/wse/host_build_graph/calendar --platform wsesim --require-pto-isa
```
