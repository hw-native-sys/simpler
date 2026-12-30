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
members at the same planned tick. After the Core executor observes all
predecessors, it dispatches the row to the selected PEs. Each of these
PEs joins the startup barrier. The last arrival releases the cohort.
Ordinary SPMD has no cross-Core startup barrier. Native Graph recording
rejects synchronized SPMD.

If Core 2 and Core 6 select only PEs 2 and 3, those four PEs participate. With
`--enable-sync-trace`, the startup round identifies their arrivals, the last
arrival and their releases. In-kernel Block and explicit Group rounds appear
on the same physical PE tracks. The chip swimlane separately shows kernel
execution at L1 and scheduler readiness at L2. Task predecessor dependencies
that use sync SRAM retain their address and value in `calendar_sync`.
See the [PE swimlane](README.md#pe-swimlane) for collection levels.

A placement such as `{6}` runs on PE 0 of Core 6 by default.
Setting `launch.thread_num` selects the first one to four PEs on each Core.
An explicit local PE list, such as `{6, {2, 0}}`, selects the physical PEs for that
Block. Duplicate or out-of-range PEs and unsupported synchronization requirements
reject before launch.

## Execution modes

The mode describes how one Block runs, not how many Cores a task uses.
`WseKernelMode::MULTI_THREAD` is the default. It dispatches the kernel to
one or more PE workers. Selecting only one PE still uses the PE entry.

For `WseKernelMode::SINGLE_THREAD`, the executor runs the entire Block
on one thread. Register the kernel under its own function ID and export
its mode alongside `kernel_entry(int64_t *args)`:

```cpp
#include "kernel_mode.h"

extern "C" __attribute__((visibility("default"))) uint32_t wse_kernel_mode() {
    return static_cast<uint32_t>(WseKernelMode::SINGLE_THREAD);
}
```

Set `launch.mode = WseKernelMode::SINGLE_THREAD` and supply Core IDs only.
Leave `thread_num` at 1 and PE lists empty. The loader checks the declaration
in the child image; a conflicting launch, explicit Group or `sync_start`
is rejected before execution. The executor calls the body once per Block.
`get_core_id(args)`, `get_block_idx(args)` and `get_block_num(args)` identify
the invocation. There is no PE (`get_pe_id()` returns -1); do not use LINX
PE operations, PE barriers or PE DMA ports. The
[single-thread affine operator](../../../tests/st/wse/host_build_graph/direct_launch/kernels/single_thread_affine.cpp)
uses this contract both [on its own and in a mixed Graph](core-scheduling-validation.md).

## Block and Task completion

Both modes share one ordered calendar per Core. Even disjoint PE subsets
cannot overlap. A kernel must not wait for a later row on its own Core.
Other Cores can advance independently. Run startup and shutdown include
all Cores and PEs.

For an executed kernel Block, a Device completion event must identify the
dispatch and certify that **all selected PEs** have exited successfully
(or the single full-Block call has returned successfully). Reads that could
conflict with reuse must be finished and writes required by ordinary
successors must be visible to them. Only then may the Core advance to its
next row or credit the Block toward Task completion. This is a contract,
not a claim that a hardware completion primitive exists.

In [WSEsim](../runtime/host_build_graph/pe/pe_executor.cpp), the Core executor
sets `CoreDispatch::remaining` to the selected PE count and waits for zero.
After kernel return, status checks and barrier departure, each selected PE
decrements it once under the dispatch mutex for the current generation.
The counter and mutex are Host bookkeeping, not Device state or sync SRAM.
A single-thread call needs no PE reports. See
[phase barriers and exit tracking](core-scheduling-validation.md#phase-barriers-and-exit-tracking).

In `calendar.json`, `waits` preserves all logical Task dependencies.
Each row's `sync_waits` lists the completion words it actually checks.
A later row on the same Core observes a local producer's retirement
through row order. Remote consumers and rowless controls retain their
waits. A managed push releases its source within its issuing row. A successor on the
destination Core waits on its local threshold in `arrival_waits`.
An off-Core successor waits on the completion word published by
that destination once the sending row retires and the byte threshold is met.

A local Task reports completion on its last calendar row, even when
Block IDs run out of order. If a completion word is needed, that row
publishes one store. For a distributed Task with a completion word,
each Block contributes once. The final contributor records `TASK_DONE`
before publishing the target with release ordering. Waiters observe the
target with acquire ordering. Skipped Blocks follow the same protocol.
Group and synchronized launches retain their completion words.

A distributed leaf with no completion consumer needs no chip sync word.
For captures and observers WSEsim counts its Blocks on the Host to record
the exact `TASK_DONE` event. Otherwise it credits these Tasks together
at the Core rendezvous. A live status query checks the unretired rows.

Each Core joins the rendezvous once it has retired its rows, resolved
its control nodes and observed all incoming transfers. This includes
Cores that only receive data. The last arrival checks the Task total.
The simulator reports `RUN_DONE` after every Core and PE has retired.
Cancellation wakes both dependency and end-of-run waiters.

DMA has separate completion points:

- Kernel return does not drain [kernel-issued DMA](sram.md#asynchronous-dma-pushes-and-gm-prefetches).
  Keep the source stable and consume each ticket once with `dma_wait_source`
  before returning. WSEsim waits for the copy, but source release is not
  the receiver's notification. A receiver using `dma_wait_notify` can
  observe the destination byte threshold before the issuer consumes its ticket.
- For a single managed `WRITE_WITH_NOTIFY`, the PE submits one segment at
  a time and waits for its ticket before continuing. The next row on
  the source Core cannot overlap the send. The destination publishes
  completion after row retirement and the requested byte threshold.
- A [data-driven output](sram.md#data-driven-kernel-outputs) notification
  can release readers of that view while its producer is still running.
  It does not complete the producer Task or satisfy ordinary control edges.

## Failure handling

- Host validation rejects invalid placements before launch. Correct the
  request and resubmit.
- If thread creation fails before the startup gate opens, WSEsim cancels
  the gate and joins the threads it created. Only `NotStarted` lets the
  Host roll back the prepared run. A partial launch still requires a drain.
- If a kernel detects an error, call `report_kernel_error(args, nonzero_status)`
  and return. The executor checks the status on return and aborts the run.
  This failure poisons the chip run lane. Close the `Worker` and create
  a new one before retrying.

## Fixed data ownership

Remapping a Block never moves or reallocates its Tensors. A kernel can read
only its own Core's application SRAM. If a Block on Core 0 needs a Tensor
stored on Core 3, Core 3 must push it to a landing buffer on Core 0 before
the Block reads it.

Workloads use explicit views for inputs, outputs and intermediates. Different
Blocks may have different Tensor views and scalars, provided their signatures
match. WSE records the complete access set across all Blocks, so a dependency on
a later Block's Tensor is not lost by looking only at the first Block's arguments.

## Graph recording and replay

Native Graphs preserve execution mode, Block placement, per-Block Tensor bindings,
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
