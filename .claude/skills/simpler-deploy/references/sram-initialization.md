# Initialize WSE SRAM before launch

Use this path for local L3 `wsesim` with `host_build_graph`, fixed memory
and native SRAM visibility. Verify the selected integration tree provides
`SramBinding` and the selected communication entry before using these examples.
If missing, record the dependency gap and resolve it before implementation.
Keep supported mixed-domain paths distinct.
Reject inaccessible sources before H2D. Never silently switch to GM staging,
split the submission or extend runtime limits to make a case fit.

## One owner per invocation

Read the [binding contract](../../../../src/wse/docs/sram.md#initialize-local-sram-before-submission)
and [ordered SRAM source contract](../../../../src/wse/docs/sram-domain.md#bind-ordered-sram-sources).
A standalone program opens one batch and calls its operator's preparation.
A layer opens one batch around the whole graph. Pass it to every child on the
planning thread. The child registers views and writes only. Never nest
bindings on the same Worker.

The following sketches use application-supplied preparation functions,
registered handles, argument packing, ordered child indices and configuration.
Keep the prepared state with the caller across separate prepare and launch APIs.

```python
from simpler.wse import SramBinding

def prepare_standalone(worker, op, inputs):
    with SramBinding(worker) as batch:
        prepared = op.prepare(batch, inputs)
    return batch, prepared


def prepare_layer(worker, producer, consumer, inputs):
    with SramBinding(worker) as batch:
        front = producer.prepare(batch, inputs)
        tail = consumer.prepare(batch, front.outputs)
    return batch, front, tail
```

Use only the chosen scope per invocation. For either form, pack the root
from that scope’s views, one argument set per child in launch order. Route every launch path, including explicit argument
overrides, through the same binding. Validate overrides against those views.

```python
def launch(batch, handle, arguments, config, children):
    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, arguments, config, workers=children)

    return batch.launch(root)
```

Normal context exit preflights the entire batch and synchronously copies
static data. Launch only after that succeeds. The caller waits on the returned
RunHandle and keeps registrations, source allocations and descriptors through
the last use of outputs. Keep computation in the shared native deployment.

## Bind the actual bytes

- Record logical rank, Worker session, child, physical Device/Core/PE,
  allocation identity, dtype, shape, stride, access direction, producer and
  last reader. Use the operand's effective `base` once. Compare byte `span`
  including stride gaps separately from logical `nbytes`.
- For an existing resident input use `batch.input(tensor, child=child, core=core)`.
  This protects it automatically. Reuse a field already bound in this batch
  directly through its operand and `.tensor`. Borrowing it again can protect
  a range scheduled for initialization and cause a conflict.
- Check argument packers such as `NativeBindings.add` for unconditional
  `bind_input` calls. Borrowing a root range reserves it for the Worker's
  lifetime and can block this or a later H2D write. Preserve the exact
  validated writable operand through packing without reborrowing its root.
  Keep owner, extent, direction and window checks for every argument.
- Pass `address=` with the original allocation handle advanced to the first
  writable byte. Use `batch.view` for a neutral operand. Assign each operand
  one role through `batch.input`, `batch.output` or `batch.workspace`. Keep
  read-only tables separate from runtime destinations in the same arena.
- Supply `data=packed_bytes` of exactly `view.nbytes` bytes or `data=0` to the
  role method for initial contents. Split strided writes by row. Declare
  initialized outputs and scratch with their actual writable role. Order
  runtime writes and reads explicitly.
- Protect fixed regions, page tables and resident data before allocating
  scratch. Registering a role does not reserve allocator space.
  Use real allocations or prove fixed ranges disjoint from dynamic ones.
  Map each Core's intervals from H2D through last use, including
  alignment, frame reservations and directories. Check all callers before
  reclaiming unused reservations. Report peak occupied bytes versus capacity,
  conflicting fields, Core, live interval and shortfall on failure.
- Place weights and input shards directly in final SRAM. Count H2D staging
  separately. No application GM reads, writes or publication during compute. If the layout
  exceeds capacity, adjust placement or lifetimes and repeat the checks.

## Role and interface audit

Use the [physical handoff table](deployment.md#physical-handoff-check) and
the allocator's actual reservations. For each physical Core and active role
record these fields before and after the change:

```text
device,core,role,allocation,field,offset,reserved_bytes,alignment,alias,
static_write,runtime_readers,runtime_writers,directory_references,
first_write,last_read_drain,reuse_or_release,retention_reason
```

- Give every region a reader, writer or specific ABI/alignment requirement.
  Check reduction-only and synchronization-only participants and resident
  inputs with old staging slots. A shared task does not require identical
  frames. Assert on real allocations that unused weight and input regions
  are gone. Removing an upload alone leaves the reservation.
- When shortening a frame, change Python views, C++ offsets, reduction
  origins, output bindings and indirect directory ranges together. Keep every
  derived pointer within its allocation, including an intermediate base.
  Validate nonzero offsets, alignments, aliases and simultaneous live ranges.
  Never subtract a removed prefix to fabricate an out-of-bounds base.
- Keep each directly or indirectly reachable allocation until its last real
  reader drains. When handing completed outputs to another batch, transfer
  ownership to the caller before replacement runs cleanup. Test a new binding
  followed by reading retained outputs, rollback, and exactly one final release.
  Revalidate borrowed views against the new batch. Preserve a pending operand
  in its own batch without borrowing it again.
- Trace each retired GM, Copy, Bind or Directory path in both directions.
  Remove idle GM cursors, alignment calculations, validation, return fields,
  properties, caller forwarding, stale registrations, build inputs, aliases
  and obsolete assertions. Give the same batch one consistent field name.
  Update callers, tests and docs together. Keep actual allocations and state
  in live mixed-memory variants and test those paths separately.

## Prepare communication without publishing addresses at runtime

For the standalone DSv4.1 Indexer, prepare each existing exchange inside
the active batch. Supply ordered pairs of exact source and destination
[Endpoints](../../../../tests/st/wse/host_build_graph/dsv41/common/communication/tensor_transfer.py).
For multicast, append a second destination on the same receiving Core.
Include every synchronization participant, even a Core with no payload.

```python
from tests.st.wse.host_build_graph.dsv41.common.communication import indexer_exchange

exchange = indexer_exchange.prepare(
    batch, moves, device_ids=(device,), kernel=kernel_id, group=group_id, members=participants
)
```

Each participant is a `(child, core)` pair with child zero. Empty moves
return `None`. For a nonempty exchange, pass the stage in `exchange.arguments`
through the owning entry, keeping its Tensor directions and Scalar order.
When a stage shares a root with another stage, give `prepare` the existing
`sources` or `destinations` column in binding order. Pass the corresponding
typed views in that order to `indexer_exchange::submit`. This keeps each
allocation bound once. Orchestration validates the actual byte ranges.
Use `batch.indirect_input(view)` for any indirect reads outside the submitted
Tensor fields. Order payload readiness and final consumption explicitly.

Remove obsolete registrations, arguments, dependencies and generated bindings.
Update stale tests and layout docs. Replace assertions on preparation kernel IDs
with real source, range, placement, readiness and reuse checks. Cite application
examples only after their standalone and layer paths pass these checks.

## Failure, replay and release

Keep the Worker exclusive to participating WSE operations. Register only
owned cleanup with `batch.callback`. Replacement runs the old callbacks
before planning. Keep resident outputs needed by a later binding under
caller ownership. On preflight failure expect no transfer.
A failed transfer can leave earlier writes visible. Discard that batch and
prepare all fields again. Never submit a partially initialized graph.

On timeout keep the binding and registrations alive and wait again on the
same handle. A done flag alone cannot authorize reuse. For unconfirmed
reclamation, including submission failure without a handle, isolate the Worker,
preserve resources and use `worker.close()` for teardown. Avoid unconditional
cleanup on a failed wait. Close an abandoned ready binding or call
`batch.close()` after confirmed completion and the last reader.

Replay only after successful completion with unchanged layout, allocations
and intact initial contents. Launch revalidates but does not repeat H2D.
Reprepare for changed inputs or clobbered initial state. A new binding or
exclusive operation retires the previous completed binding.

## Measure the public call

Before changing deployment, extend the selected runner where evidence is
missing. Reuse existing dispatch counters where available.
Use the [wsesim memory collector](../../../../src/wse/docs/sram.md#trace-application-memory-in-wsesim)
on supported hosts. Mark missing scalar and link data unverified, never zero.
Use identical
input hashes, modes, toolchain, topology, requested placement and capture
boundaries. Record revisions, actual placement and any internal remapping.
Produce JSON and Markdown with one row per case and mode, including before,
after, delta and evidence paths.

| Evidence | Check |
| -------- | ----- |
| Runner and dispatch identities | For single-submit synchronous cases assert one root submission, one Run, one grouped node, one dispatch per participating Device, no intermediate Host waits and one final wait. Separate external predecessors and replay bookkeeping. |
| Dependency graphs | Key each task by owner, Run, Device, endpoint dispatch and task ID. Sum each task's `block_num` once, including repeated Core launches. Reject duplicate or incomplete captures. |
| Kernel source, registrations and access evidence | Classify compute, communication, copies, directory and bind by behavior. Audit mixed kernels. Require zero static helper tasks, runtime static publication and application GM staging. |
| Memory and synchronization | Report H2D calls, bytes and elapsed time, directory bytes, runtime transfer bytes by kind, GM uses, per-Core SRAM peaks and capacities, Group/barrier rounds and branch dependencies. |
| Original Golden and actual arrays | Assert each original check independently. Compare outputs elementwise across versions, replays and fresh execution with matching inputs. Report named deviations and investigate changes without relaxing thresholds. |

Measure first preparation, replay and rebind separately in the existing runner.

1. Classify successful H2D calls and bytes as weights, inputs, directories,
   padding/zeroing or other named data. Reconcile both sums to actual copies.
   For packed calls count each call once under a documented category and
   partition bytes by disjoint ranges. Separate diagnostic writes, failed
   attempts and completed prefixes on partial failure. Check unchanged replay
   issues no new initialization.
2. Report each Core's capacity, reserved high-water end including holes and
   alignment, and union of allocated intervals. Exclude address-only window
   carriers, count aliased bytes once, and distinguish reserved space from any
   measured simultaneous live peak.
3. Separate unique logical payloads, per-consumer bytes, repeated instruction
   accesses and measured link traffic. Record scalar and Tile coverage and
   direction, including runtime GM accesses. Host copies cannot establish zero
   GM or remote compute access. Do not substitute estimates for missing traces.

Test reordered Devices, noncontiguous Cores, unequal offsets, independently
remapped outputs, replay and changed inputs. Rebind changed inputs on the
same Worker at the same reusable input offsets and compare against a fresh
run. Never overwrite a retained output or alias while a reader still needs it.
Use disjoint storage for concurrently live versions. Exercise wrong owners,
bounds, conflicts, invisible sources and stale bindings.
Check failure before launch and distinguish rejected plans from transfer errors.

Preserve necessary communication. Explain every retained task and count difference.
An unknown placement, missing trace or unmatched input means unverified.
Assert the results explicitly even if the report command exits successfully.
Task reductions alone do not establish speedup.

## Reusing static replicas

Before using a local copy, record the physical device and core, Worker,
allocation identity and generation, range, logical shard, shape, dtype,
strides, encoding and immutable bytes or a trusted content version.
Compare against the requested operand. Equal addresses and pending writes
alone prove neither identity nor successful initialization.

A planned write may serve a consumer in the same initialization transaction
if failure prevents launch. For a later transaction require proof of successful
initialization and continuous ownership through the final read. Invalidate
on overwrite, failed preparation, release or replacement without ownership
transfer. Validate the lease at handoff, including indirect readers. Prefer
existing binding and lifetime guarantees. Do not create a second registry
when they suffice. Reject an invalid supplied reference or initialize only
missing destinations from an authoritative source before submission.
Exercise the [replica failure probes](acceptance-gates.md) on the public path.
