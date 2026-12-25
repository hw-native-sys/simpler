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

The L3 handle exposes `descriptor_scalars`, `payload_write`, `payload_read`,
`counter(offset)`, and `free`. Payload operations copy contiguous bytes between
the caller's Host buffer and the region payload range. For a cross-host Direct MPI child, see
[Direct MPI Regions](direct-l2-region.md) for remote Host references and the
command path. On one node, the steady-state data path runs in the L3 Host
process on both simulation and onboard platforms.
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

A direct off-node L3-to-L2 pair uses
[Region requests on the MPI command lane](direct-l2-region.md).
The following import and delegation rules describe same-node storage.

The lifecycle control path carries a delegated-region command over the worker
mailbox or the ordered Direct MPI control lane. An A2/A3 TMR Direct MPI tree
routes the command to the provider's L2 rank, including through an intermediate
L3. Allocation and release use the same envelope. Each hop stages the request
and publishes the reply with its commit tag written last. Create returns the
six-scalar L2 descriptor and Host-private mapping metadata. Release follows
the L2 task drain and closure of the Host mappings.

Importing a mapping requires the Host consumer and L2 provider on the same node. In a multi-node MPI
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
Python region is published into its run. An interruption during import, wrapper
construction, or run publication closes the parent mapping and rolls back the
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

A region belongs to one L3 orchestration execution. It may be reused by multiple
L2 orchestration runs submitted from that execution, but the handle is invalid
after the L3 orchestration function returns.

The handle has three important user-visible states. A live handle allows
payload, counter, descriptor, and `free` operations. A released handle has seen
`free()` and rejects further payload, counter, or descriptor use. A poisoned
handle means progress is no longer trusted; only cleanup remains valid.

Physical GM release is deferred until submitted L2 work that may hold the
descriptor has drained. This allows a region handle to become released in L3
without freeing memory still referenced by an in-flight L2 task.

If an L3 orchestration execution exits with live regions, runtime cleanup marks
them released, drains submitted work, and then releases the physical resources.

## 7. Host Buffer Requirements

L3 payload buffers must be contiguous and large enough for the requested
transfer. On simulation platforms, the buffer only needs to be accessible from
the L3 Host orchestration code: runtime Host tensors, `bytes`, `bytearray`, and
writable contiguous memoryviews for reads are valid according to the
operation's read/write direction.

On same-node hardware, the L3 Host imports the child-owned payload range through its VMM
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
- non-contiguous Host tensor;
- unsupported Host buffer detected before command issue;
- out-of-bounds payload offset detected before command issue;
- descriptor extraction after release or poison.

A poisoned region rejects `payload_write`, `payload_read`, counter operations,
and `descriptor_scalars`. `free` and orchestration cleanup remain valid.

L2 endpoint errors own structured fields inside L2, including `region_id`,
operation, counter address, operand, observed counter, kind, and message. The
[cross-host Direct MPI path](direct-l2-region.md#protocol-and-lifecycle)
uses the run's validated draining route to invalidate its Direct Regions.
For other endpoints, the L3 Host still uses the wrapper's canonical fatal
text format `L3-L2 endpoint error ... region=<id>` to identify a single region.

A2/A3 TMR carries the first explicit fatal prefix in the run's terminal
snapshot. Direct MPI providers use the high 32 bits of the opaque region ID
for the provider rank and the low 32 bits for its allocation sequence.
If a provider enters release-only drain without a published region ID, the
Host stops admitting work and retains the release path for all mappings.

## 9. Platform Support

The entries below describe same-node primitives. For cross-host support and
limits, see [Direct MPI Regions](direct-l2-region.md).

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

The related example lives in
`examples/workers/l3/worker_chip_orch_comm_stream` and is marked for `a2a3sim`,
`a2a3`, `a5sim`, and `a5`. It creates one region, submits one persistent L2
orchestration task, and drives three DATA
rounds from L3 while the L2 task stays in flight. Each round copies a
`float32[128 * 128]` input slice and a small channel header into the region;
L2 builds input/output GM tensor views from the descriptor, launches an AIV
kernel that adds a scalar to the input, publishes completion, and L3 reads back
and checks the output. The final STOP header lets L2 return, so `Worker.run`
drain acts as the acknowledgement without requiring a third counter.
