# L3-L2 Orchestrator Communication

L3-L2 Orchestrator Communication lets an L3 Host Orchestrator exchange payload
bytes and signal counters with a running L2 AICPU Orchestrator task.

This page documents the low-level region, payload, and counter primitives. For
the ordered SPSC message queue Region Template bound onto those primitives, see
[l3-l2-message-queue.md](l3-l2-message-queue.md).

The intended use case is in-flight interaction: L3 can write input payload,
publish a data-ready counter, wait for L2/AICore completion, and read output
payload without ending the L2 orchestration task. For where L3 and L2 sit in
the runtime stack, see
[hierarchical-level-runtime.md](hierarchical-level-runtime.md). For dynamic
cross-rank communication domains, see [comm-domain.md](comm-domain.md).

## 1. API

L3 creates a GM communication region for one chip worker:

```python
region = orch.create_worker_chip_region(
    worker_id=0,
    payload_bytes=payload_bytes,
    counter_bytes=128,
)

data_ready = region.counter(0)
completion = region.counter(64)

l2_args = TaskArgs()
for value in region.descriptor_scalars():
    l2_args.add_scalar(value)
l2_args.add_scalar(0)   # data_ready counter offset
l2_args.add_scalar(64)  # completion counter offset

orch.submit_next_level(l2_handle, l2_args, cfg, worker=0)

region.payload_write(input_offset, host_input)
data_ready.notify(seq, NotifyOp.Set)

completion.wait(seq, WaitCmp.GE, timeout=timeout_s)
region.payload_read(output_offset, host_output)

region.free()
```

Which call creates the region decides its lifetime. See
[§6. Lifetime Model](#6-lifetime-model).

The L3 handle exposes `descriptor_scalars`, `payload_write`, `payload_read`,
`counter(offset)`, and `free`. Payload operations copy contiguous bytes between
the caller's Host buffer and the region payload range. The steady-state data
path runs in the L3 Host process on both simulation and onboard platforms.
Simulation uses POSIX shared memory. On hardware the Host imports the child’s
payload and counter ranges through separate VMM shareable handles. It transfers
payload bytes with ACL copies. Counter handles expose `notify`, `test`, and
`wait` over 32-bit values using the [counter access path](#4-signal-counters)
selected for the provider device.

On L2, orchestration code consumes the descriptor and builds an endpoint:

```cpp
WorkerChipOrchEndpoint ep(desc);

uint64_t data_ready_addr = 0;
uint64_t completion_addr = 0;
ep.counter_addr(data_ready_offset, data_ready_addr);
ep.counter_addr(completion_offset, completion_addr);

int32_t observed = 0;
bool ok = ep.signal_wait(
              data_ready_addr, seq, WorkerChipOrchWaitCmp::GE, timeout, observed) &&
          ep.payload_read(input_offset, input_nbytes, input) &&
          ep.payload_read(output_offset, output_nbytes, output);

// The wrapper combines gm_addr/nbytes with task-level dtype and shape.
launch_aicore(input, output);
wait_aicore_done();
ep.signal_notify(completion_addr, seq, WorkerChipOrchNotifyOp::Set);
```

The L2 endpoint `signal_wait` timeout argument is in nanoseconds. The Python
`counter.wait(..., timeout=timeout_s)` API takes seconds and converts them to
nanoseconds before issuing the operation.

`payload_read` on L2 returns a GM view. It does not copy tensor bytes. Large
outputs should be written directly by AICore into an output view in the region.
L2 `payload_write` is byte-oriented and intended for small metadata or status
payloads, not as the primary large-output path. Payload access is not PTO-ISA
`TLOAD` or `TSTORE`; typed tensor/tile operations remain wrapper or AICore
concerns.

## 2. Region Descriptor

The descriptor is byte-oriented and is encoded as six `uint64_t` scalar slots:

```text
scalar[i + 0] = magic_version
scalar[i + 1] = region_id
scalar[i + 2] = payload_base
scalar[i + 3] = payload_bytes
scalar[i + 4] = counter_base
scalar[i + 5] = counter_bytes
```

| Field | Meaning |
| ----- | ------- |
| `magic_version` | Descriptor ABI marker and version. |
| `region_id` | Region identifier; `0` is reserved as invalid. |
| `payload_base` | Base GM address of the payload byte range. |
| `payload_bytes` | Size of the payload byte range. |
| `counter_base` | Base GM address of the signal counter range. |
| `counter_bytes` | Size of the signal counter range. |

The descriptor deliberately does not contain dtype, shape, stride, tensor rank,
tile layout, stream header layout, queue layout, or semantic counter names.
Wrappers pass those through task arguments or their own protocol fields.

The payload range is:

```text
payload_base .. payload_base + payload_bytes - 1
```

The counter range is:

```text
counter_base .. counter_base + counter_bytes - 1
```

`counter_base` is 64-byte aligned, and `counter_bytes` is a multiple of
`sizeof(int32_t)`. Counter addresses must be 4-byte aligned and inside the
registered counter range. The payload and counter ranges do not overlap.
`payload_base == 0` and `counter_base == 0` are not validity sentinels; only
the range sizes, alignment, overflow, overlap, and reserved `region_id == 0`
checks determine descriptor validity.

## 3. Control Path

The lifecycle control path carries a delegated-region command over the worker
mailbox or the ordered Direct MPI control lane. An A2/A3 or A5 TMR Direct MPI tree
routes the command to the provider's L2 rank, including through an intermediate
L3. Allocation and release use the same envelope. Each hop stages the request
and publishes the reply with its commit tag written last. Create returns the
six-scalar L2 descriptor and Host-private mapping metadata. Release follows
the L2 task drain and closure of the Host mappings.

The Host consumer and L2 provider must be on the same node. In a multi-node MPI
job, a nested L3 can create a region for an L2 on that L3's node. The Host can
access the imported Region while the L2 task is running.

The initiator is any Worker that owns a registry root, so one path serves both an
L3 providing its own chips and an L4 reaching an L2 through an L3. It plans once
— topology, provider, backing, layout, and attachments freeze before the first
hop — and names the provider by canonical endpoint path (`L3/L2[0]`,
`L4/L3[0]/L2[0]`). Each intermediate hop copies the envelope into a bounded
staging buffer, requires its own path to be a strict prefix of the provider path,
forwards the envelope unchanged to the next child, and republishes the reply. It
creates no region instance and takes no physical ownership. Only the terminal L2
provider agent keeps a transaction table and calls its region store.

A request is identified by `(session_instance_id, transaction_id)`: the session
nonce is the initiator Worker's registry identity, and transaction ids are issued
in increasing order and never reused. An identical allocation request replays
its cached success in `ACTIVE` or its cached error in `TERMINAL_FAILURE`. In
`CLEANUP_PENDING`, the provider returns `STORE_LIFECYCLE`. A repeat that
disagrees on any field is refused. Each provider agent keeps the highest
transaction id admitted per session and refuses anything at or below it without
allocating, so a request that outlives the eviction of its own record cannot
produce a second allocation. A transport or identity failure on this path is
not confined to one region: the initiator latches it as a session-level fatal,
admits no further delegated work, and tears the Worker down at its next safe
boundary. Region poison (§8) stays the narrower, per-region outcome for
data-plane failures.

Steady-state `payload_write`, `payload_read`, `SIGNAL_NOTIFY`, `SIGNAL_TEST`,
and `SIGNAL_WAIT` run in the L3 Host against parent-private import
metadata. The descriptor still contains L2-side payload and counter addresses
for the L2 AICPU endpoint; L3 Host operations do not dereference descriptor
addresses.

On onboard platforms, region create allocates two independent child-owned VMM GM
ranges — one for PAYLOAD, one for COUNTER — exports each through its own
shareable handle, and returns the import metadata to the parent. The parent
imports both and closes both mapped VMM imports before the child frees the
physical allocations. The native import remains provisionally owned until the
Python region is published. A region that belongs to a run is published into
that run. A region that belongs to the Worker is published onto the Worker and
is not reclaimed when the run ends. An interruption during import, wrapper
construction, or that publication closes the parent mapping and rolls back the
child region instead of leaving either resource untracked.

On the `a2a3` platform, a request to try Host counter mapping requires the Host
to bind the provider device before sending the allocation request. This prepares
the Host context before the child maps the counter range. The Host chooses the
actual counter access path after receiving the child's import metadata.

Every native payload, counter, and wait operation holds a lease on that parent
mapping for the complete GIL-released access. Closing first rejects new leases,
then waits for all active leases and the physical unmap to finish before it
returns; concurrent duplicate closes join that same completion. The Worker can
therefore release the child allocation only after no parent operation can still
touch it. If unmapping fails during close or construction rollback, the Host
retains the unfinished mapping and provider transaction. `Worker.close()`
retries the pending cleanup before shutting down the L2 transport.

After a successful unmap, the Host attempts to free the imported physical
handle and release the virtual address independently. Cleanup reports both
errors if necessary and retries only failed releases.

Each import is registered under an identity scoped to the Worker, transaction,
and region part. If the import is interrupted before Python receives its native
handle, rollback closes the mapping by that identity. The rollback retains
the identity if the native close fails, so a later cleanup can retry the same
mapping without affecting other regions.

For Direct MPI, the Host retains the provider transaction until a matching
release reply confirms cleanup. Its next release to the same provider can
acknowledge that exact transaction in an optional eight-byte field before the
provider path. The provider keeps unacknowledged release replies available for
replay until it receives that confirmation or the rank exits. It can also
retry unfinished VMM stages that are safe to repeat. If the provider route
becomes terminal after Host unmap, the Host records provider cleanup as
unconfirmed and drains the MPI job without sending ordered shutdown.
If the command loop fails with provider resources still owned, the executor reports
unconfirmed cleanup and leaves the remaining region out of implicit provider
sweep and device finalization.

## 4. Signal Counters

Signal primitives are address-based `int32_t` counter operations. The bottom
layer does not assign directions or names to counters. A wrapper can choose
offsets such as `0` for `data_ready` and `64` for `completion`.

L3 counter handles expose:

```python
counter.notify(value, NotifyOp.Set)
counter.notify(delta, NotifyOp.Add)
result = counter.test(cmp_value, WaitCmp.GE)
observed = counter.wait(cmp_value, WaitCmp.GE, timeout=timeout_s)
```

L2 endpoint methods expose the same primitive shape over explicit GM counter
addresses:

```cpp
ep.signal_notify(counter_addr, value, WorkerChipOrchNotifyOp::Set);
ep.signal_test(counter_addr, cmp_value, WorkerChipOrchWaitCmp::GE, result);
ep.signal_wait(
    counter_addr, cmp_value, WorkerChipOrchWaitCmp::GE, timeout, observed);
```

`NotifyOp` supports:

- `Set`: store the operand as the new counter value.
- `Add`: add the operand to the current counter value.

`Add` is a convenience read-modify-write operation, not an atomic operation.

For a same-node shareable VMM counter, the planner offers Host mapping
first when the runtime exposes `aclrtMemSetAccess`. It also offers four-byte
copies so a copy-only policy can admit the region. If the policy rejects
both candidates, planning fails. When the plan requests mapping, the L3 Host
checks the actual driver capabilities while importing the counter range.

1. For a mapping attempt, query the Host–Device connection with
   `aclrtGetDeviceInfo`. A non-UB result or unavailable query uses the default
   route.
2. For UB, import the shareable handle and call `aclrtMemMapSetLink` before
   reserving the virtual address and calling `aclrtMapMem`. Try single-port UB
   first. Try multi-port UB only when single-port returns `207021` (link type
   unsupported). If link selection fails or the API is unavailable, use the
   default route for copies.
3. Once the device mapping is in place, call `aclrtMemSetAccess` for Host
   read/write permission if a mapping attempt is still active. A successful
   grant lets the L3 CPU read and write the child's counter memory with acquire
   loads and release stores. A failed grant on the default route leaves the
   device mapping usable for copies. If `aclrtMapMem` or the Host grant fails
   after selecting an explicit UB link, close that import and reimport on the
   default route for copies.

On the copy path, each `aclrtMemcpy` reads or writes four bytes through the
importing device's mapping. If the runtime has no Host grant API, the Host
imports directly for copies. If the default import or device mapping fails,
region creation fails. Onboard payload transfers use `aclrtMemcpy` through the
separate payload import. Simulation reads and writes POSIX shared memory.

The L3 Host releases the GIL and polls the counter until the comparison
succeeds or the timeout expires. It holds the mapping lease throughout the
wait. After an unsuccessful read, if time remains, the Host requests a
5 µs sleep for mapped or simulated counters and 50 µs for ACL copies.
This limits CPU use during long device computations. Timer slack and
scheduling can delay the next poll beyond the requested interval.

The primitive layer requires only 4-byte counter-address alignment, allowing
one writer to pack related counters into the same cache line.

The ownership invariant is still single-writer per 64-byte cache line: all
counters in one cache line must have the same writer. Counters written by
different L3/L2 agents must not share one cache line. Wrappers should lay out
high-frequency or cross-agent signals on separate 64-byte lines.

`WaitCmp` supports `EQ`, `NE`, `GT`, `GE`, `LT`, and `LE`.
`counter.test(...)` / `signal_test` is a non-blocking snapshot, not a
zero-timeout wait. The primitive reads the current counter once, evaluates the
comparison, and returns immediately. On L3, it returns
`SignalTestResult(matched, observed)`. On L2, `signal_test` fills the endpoint
result with the same `matched` and observed counter fields.

For `test`, `matched` reports whether `observed` satisfies the requested
comparison. A mismatch is a normal polling result: it does not wait, does not
time out, and does not poison the region. Use `wait(..., timeout=positive)`
when the caller needs to block until the comparison matches or the timeout
expires.

At the abstract API level, `signal_notify` is the publish point for writes
ordered before the notify. A matched `signal_test` or `signal_wait` is the
observe point before reading protected data. A failed `signal_test` does not
establish observe semantics.

Onboard, cross-agent visibility relies on ordered Host accesses on the mapped
path or completed ACL copies on the copy path, together with endpoint cache
maintenance. Wrappers publish the signal after prior writes complete.

Primitive signal code does not impose sequence monotonicity and does not treat
`observed > cmp_value` as a protocol error. Queue, stream, or channel wrappers
may still store sequence numbers in counters and enforce wrapper-level
protocol rules separately. For monotonic `Add` or sequence counters, wrappers
should normally wait with `GE` or `GT`; `EQ` is appropriate only when the
wrapper guarantees the target value cannot be skipped.

Counter reset is expressed as `notify(0, NotifyOp.Set)`.

A region that belongs to the Worker keeps its counter values across
`worker.run`. The framework does not zero them between runs. The only writer
of a counter is the side the protocol assigns. The next run's task must not
assume a counter starts at 0. For a monotonic counter, use the previous run's
ending value as the baseline. Wait for `GT baseline` or `GE next_target`,
where `next_target > baseline`. If the previous run ended at 7, `GE 7` can
succeed before the producer publishes new data, exposing the previous payload.

## 5. Ordering

A single stream-style round can follow this order:

```text
L3:
  payload_write(input_offset, host_input)
  data_ready.notify(seq, Set)

L2:
  signal_wait(data_ready_addr, seq, GE)
  payload_read(input_offset, input_nbytes, input_view)
  payload_read(output_offset, output_nbytes, output_view)
  submit AICore(input_view, output_view)
  wait for AICore completion
  signal_notify(completion_addr, seq, Set)

L3:
  completion.wait(seq, GE)
  payload_read(output_offset, host_output)
```

The `EQ` versus `GE` choice is a wrapper decision. Prefer `GE`/`GT` for
monotonic sequence or `Add` counters, because `EQ` can miss a target if the
counter steps past it before the waiter observes the value. The primitive layer
only applies the requested comparison.

On onboard builds, correct payload/counter visibility depends on the common
`aicpu/cache_maintenance.h` helpers. The aarch64 path emits data-cache
maintenance instructions; sim and non-aarch64 paths are no-ops. See
[hardware/cache-coherency.md](hardware/cache-coherency.md).

All waits must use finite timeouts. Unbounded waits hide protocol deadlocks.

## 6. Lifetime Model

**Leaving a region that belongs to the Worker with neither a successful
explicit release nor `Worker.close()` leaks it.** `Worker.close()` is the
fallback and still reclaims a region that was never explicitly released. On an
abnormal process exit, the chip child's `provider_region_store.sweep()` is
the last line of defense, not a substitute for `close()`.

A region has one of two lifetimes, depending on which call created it.

`Orchestrator.create_worker_chip_region` creates a region that belongs to one
L3 orchestration execution. It may be reused by multiple L2 orchestration runs
submitted from that execution, but the handle is invalid after the L3
orchestration function returns. The run fence reclaims it. If an L3
orchestration execution exits with live regions, runtime cleanup marks them
released, drains submitted work, and then releases the physical resources.

`Worker._create_owned_worker_chip_region` creates a region that belongs to
this Worker. Both this entry and `Worker._create_owned_worker_chip_queue`
resolve a logical child ID to a slot once and require a local mailbox L2
before allocation. Direct MPI still supports run-owned allocations.
A run fence leaves the Worker-owned region in place. `Worker.close()` reclaims it.
The call is accepted only when no run is in flight and only from outside an
orchestration callback. A call while a run is in flight, and a call from
inside an orchestration callback, are both refused.

The handle has three important user-visible states. A live handle allows
payload, counter, descriptor, and `free` operations. `free()` marks the handle
released and rejects further payload, counter, or descriptor use.
A poisoned handle means progress is no longer trusted; only cleanup remains
valid.

After `free()`, the run fence reclaims a run-owned region. A Worker-owned
region stays in place until `Worker.close()` or a successful explicit release.
After explicit release, accessing that Worker-owned region fails with
`L3-L2 worker-owned region <id> has been released; create a new region to continue`.

Physical GM release is deferred until submitted L2 work that may hold the
descriptor has drained. This allows a region handle to become released in L3
without freeing memory still referenced by an in-flight L2 task.
`Worker.close()` drains in-flight run fences before it reclaims a
Worker-owned region. If a fence is still in flight after the cleanup
budget, close leaves the region in place and raises: `TimeoutError` when
running out of budget is the outcome, or the earlier error when the drain
already failed for another reason. Either way the worker stays closed and a
later `close()` retries the drain.

Three uses of a Worker-owned region are supported under the constraints below.
Use the internal `Worker._release_owned_worker_chip_region` for regions
and `Worker._release_owned_worker_chip_queue` for queues. Both enforce
the same ownership and drain requirements.

- Host access between runs goes through
  `Worker._worker_chip_region_host_access`. Inside that block the calling
  thread may read and write the payload and the counters. Outside the block,
  and outside an orchestration callback, that access is refused.
- Handing the region's descriptor to a task of some run is supported, with
  three constraints:

  - Counters keep their values across runs. See Signal Counters. The next
    task must not assume they start at 0.
  - `payload_base` and `counter_base` belong to the provider's device
    allocation. Submit the descriptor only while the region is usable.
    Never reuse cached GM addresses after a release or device reset.
  - An endpoint error that carries this region id is routed as described in
    Error Handling.

- Releasing the region uses that internal entry. The release is accepted only
  when no run is in flight and only from outside an orchestration callback.
  Before that release has been attempted, a call while a run is in flight is
  refused, and a call from inside an orchestration callback is refused.
  Neither refusal releases the region. A region that belongs to a run is
  refused; that run's fence reclaims it. A region that is never passed to
  that entry is still reclaimed by `Worker.close()`. `free()` still only
  marks the handle released and leaves the region in place until
  `Worker.close()` or this release.

  After a successful release, another call returns without releasing the
  region again. If release fails, the Worker stops admitting new work.
  A repeated explicit release raises the recorded error. `Worker.close()`
  retries any unfinished mapping cleanup or pending provider release as
  described in [Control Path](#3-control-path). Access after a failed
  release reports
  `L3-L2 worker-owned region <id> could not be fully reclaimed; no further work is admitted on this Worker, which has to be closed`.

  Release waits for Host access blocks on other threads to end before
  unmapping memory. Leave the calling thread's Host access block before
  releasing a region. Attempting release inside that block raises an error.

Concurrent creation is not supported. Registry tracking takes no lock, so two
overlapping creates have no defined result.

**Run admission and joined launch are separate decisions.** Creating a
run-owned region makes the next submission wait for ordered cleanup of
that run. Using an existing Worker-owned region adds no such wait.
The Host can admit a successor subject to
[automatic run admission](task-flow.md#automatic-run-admission).
On the device, a live exported region makes
`ChipWorker::joined_comm_generation()` return zero. The chip lane then
keeps the successor in FIFO order without joining its launch to the
predecessor. This also applies to unrelated tasks on the same ChipWorker.
The successor can reach native preparation while waiting for execution.
Draining the runs and explicitly releasing the last export restores joined
launch eligibility if the other launch conditions still hold.
[The A5 gate test](../tests/st/worker/comm_region/recursive_single_owner/test_worker_owned_joined_launch.py)
checks the native launch receipt, mailbox state and results on both sides
of that release.

Host DDR unregistration separately requires proof that the device has
finished using the backing. A Worker can retain every exported region and
still have unproven native work. In that case a missing or failed device
drain keeps the native run records and Host use records intact. Only a
successful drain permits recovery to proceed. Allowing joined launches
during export would require proof of last use across every queued
successor in the same device generation, including after failure or
cancellation, and reliable attribution of each failed operation.

## 7. Host Buffer Requirements

L3 payload buffers must be contiguous and large enough for the requested
transfer. On simulation platforms, the buffer only needs to be accessible from
the L3 Host orchestration code: runtime Host tensors, `bytes`, `bytearray`, and
writable contiguous memoryviews for reads are valid according to the
operation's read/write direction.

On hardware, the L3 Host imports the child-owned payload range through its VMM
shareable handle and transfers payload bytes with `aclrtMemcpy`. Payload buffers must be
ordinary contiguous L3 Host-accessible byte spans according to the operation's
read/write direction.

Small wrapper metadata is payload too. A header such as `{seq, DATA}` or
`{seq, STOP}` is copied through `payload_write`; any staging needed for a
backend is owned by the primitive payload transfer, not by the queue protocol.

## 8. Error Handling

Primitive `SIGNAL_TEST` mismatch is success with `matched = false` and the
current `observed` counter value; it does not poison the primitive region.
Primitive `SIGNAL_WAIT` timeout reports the last observed counter value and
does not poison the primitive region by itself.

Failures that may corrupt payload or region progress poison the corresponding
L3 Host region:

- L3 Host payload transfer failure after issue, including DMA failure;
- L3 Host counter access failure after issue, including signal notify failure;
- L2 endpoint fatal error reported with a valid `region_id`;
- explicit wrapper-level poison in future queue or stream abstractions.

Pre-command validation failures do not poison the region:

- malformed API arguments;
- invalid counter offset rejected by `region.counter(offset)`;
- notify or comparison operands outside the signed 32-bit range;
- non-finite wait timeouts or durations shorter than one nanosecond;
- non-contiguous Host tensor;
- unsupported Host buffer detected before command issue;
- out-of-bounds payload offset detected before command issue;
- descriptor extraction after release or poison.

A poisoned region rejects `payload_write`, `payload_read`, counter operations,
and `descriptor_scalars`. `free` and orchestration cleanup remain valid.

The [stream example](../examples/workers/l3/worker_chip_orch_comm_stream/)
and the cross-run test share the TMR endpoint reporter. For a failed
payload or counter operation, report the endpoint before returning from
the L2 orchestration function. This publishes the identity before the fatal
error so the Host can attribute it even when the message is unavailable.

```cpp
#include "tensormap_and_ringbuffer/worker_chip_orch_error.h"

if (!endpoint.payload_read(offset, bytes, view)) {
    report_worker_chip_endpoint_error(endpoint);
    return;
}
```

SPSC queue errors use their own session and transaction pair. When that
pair is unavailable, the Host cannot infer it from a Region ID.

The mailbox can carry the device ID, provider resource ID, error kind and
operation separately from the exception text. The Host processes every
failed completion in a run, deduplicating regions by device and provider
resource ID and SPSC queues by session and transaction ID. A queue failure
does not hide a simultaneous region failure. The caller still receives the
first exception with its original type and message.

If the mailbox identity cannot select a unique Worker-owned region, the
Host checks the reported region ID in the error text against both the
run's and the Worker's regions. A missing or ambiguous match for a
reported ID stops further admission. If any failure cannot be attributed,
the Host conservatively marks all live Worker-owned regions unusable.
A draining L2 closes admission independently of failure attribution.
Attributing a fatal to one region does not reopen a poisoned chip run lane.
Other live regions on that chip can still be accessed by the Host while
their mappings remain valid. A healthy chip can run a later task.

Once a Worker-owned region is poisoned, a later access fails with an error
that names the region id and says the region is worker-owned. Nothing clears
the poison, so the region cannot be used again. While the Worker still
accepts work, the region can be released between runs through
`Worker._release_owned_worker_chip_region`, and the same Worker can create a
new region without being closed. After that release, a later access fails
with the worker-owned released error in Lifetime Model. `Worker.close()`
still reclaims a poisoned region that was not released. If the Worker
already refuses further work, the release is refused, and `Worker.close()`
is what reclaims the region.

### Worker-owned region refusal reasons

| Event | Instance reason | User next step |
| ----- | --------------- | -------------- |
| The previous run failed | `run_failed` | Release the region and create another. |
| The chip process released its provider resources | `peer_released` | Do not use the region. |
| The fate of the device memory is unknown | `fate_unknown` | Rebuild the Worker. |

The chip child defers normal device teardown while the Host retains a
region. The Host checks the provider sweep record and child state before
payload and counter access. It applies the same check after the last Host
unmap, before delegated release, including on cleanup retries. A valid
sweep entry for this resource is terminal even while the child is still
finalizing. Two successful releases confirm `peer_released`. Any other
pair yields `fate_unknown`. Both outcomes block access and suppress
delegated release while allowing local unmap retries.

Without a matching entry, a live child can still handle a normal release.
If the child has exited, the Host reads the record once more to catch a
concurrent publication. A still-missing entry yields `fate_unknown`.

A2/A3 TMR carries the first explicit fatal prefix in the run's terminal
snapshot. Direct MPI providers use the high 32 bits of the opaque region ID
for the provider rank and the low 32 bits for its allocation sequence.
If a provider enters release-only drain without a published region ID, the
Host stops admitting work and retains the release path for all mappings.

## 9. Platform Support

- `a2a3sim`: full API and protocol support.
- `a5sim`: full API and protocol support.
- `a2a3` and `a5` onboard: full API support with ACL payload copies and
  [counter access selected at import](#4-signal-counters).

Simulation backends preserve the same API, ordering, timeout, and error
semantics as onboard backends.

## 10. Wrapper Example

The bottom layer does not define stream headers, opcodes, tensor schema, rings,
or stop semantics. A streaming wrapper can reserve payload bytes for that
protocol and reserve counter offsets for its own synchronization names.

For example, a wrapper can reserve payload offset `0..63` as a channel header,
followed by input and output tensor slices. It can use counter offset `0` for
`data_ready` and counter offset `64` for `completion`. One round writes
`{seq, DATA}`, publishes `seq` through `data_ready`, waits until
`completion >= seq`, and reads the output slice. Teardown can write
`{seq + 1, STOP}` and publish it through `data_ready`.

The [stream example](../examples/workers/l3/worker_chip_orch_comm_stream/README.md)
submits one L2 task per Run. Each task handles three DATA rounds. In
each round L3 copies a `float32[128 * 128]` input and a channel header
into the region. L2 builds GM tensor views from the descriptor, launches
an AIV kernel to add a scalar and publishes completion. L3 then reads and
checks the output.

The first task consumes DATA 1 through 3 and exits on STOP 4. Returning
from `Worker.run` acknowledges STOP, leaving Data Ready at 4 and Completion
at 3. With a Worker-owned region the next task receives the same descriptor
and waits for DATA 5. It exits on STOP 8. The two runs share one allocation
and require two chip task submissions.
