# Run Pipeline and the KernelLaunch Stream

`Worker.run` and `ChipWorker.run` do not simply call `rtKernelLaunch` and
return. A run is prepared on the host, launched on the device, and finalized on
the host again; the run pipeline exists to overlap the first part of
one run with the device work of another.

That split is often mistaken for a duplicate of the CANN stream. This page
states what the stream provides, what it cannot provide for a run, and which
parts of the pipeline are current behavior versus target direction.

## What the stream provides

`rtKernelLaunch` submits a device operation to a stream. A stream is an ordered
queue, so operations submitted to one stream execute in submission order.
Submission itself is asynchronous: `launch_execution` enqueues the run's device
work and returns without waiting for the device to finish it. Completion is
observed later through the run's stream pair and the completion/finalize path.

## What the stream does not provide

### It orders operations, not the state they read

`rtKernelLaunch` copies its argument struct; it does not snapshot the memory
that struct points at. A run's device segment reads a `Runtime` image, graph
images, task arguments, staging and DFX regions that live in device
memory. The host writes some of those regions while preparing a run. If the
next run prepared into the same bytes, the device could still be reading the
previous run's content.

The resource contract classifies storage by its data flow and ownership:

- `DELIVERED` regions carry this run's own content and need independent copies
  for in-flight runs, selected by the run's lease slot.
- `SCRATCH` regions are initialized once and reused by serialized device work.
- `POOLED_SCRATCH` is shared device workspace sized at bind time.
  For the GM heap, ordered runs share one fixed-capacity allocation and base per context.
  Run retirement and memory pressure never release this allocation; context
  teardown releases it after retained models and in-flight uses have ended.
  The HBG execution arena can grow when a graph needs more writable storage.
- `REPORTED` storage holds device-written results for host observation.
  Each live call owns its result lease through last use. The pool retains
  one idle region for reuse.
- `EXEC_HANDLE` names an execution stream, independent of the pipeline slot.

HBG Program and Kernel modes pool their GM heap within each context and deliver
an independent runtime image per run. Preparation relocates pointers without
writing shared heap contents. A5 Graph argument copies into the heap are
published in execution order, including on each captured replay. Kernel eager
and captured models sharing a context must execute in one caller-ordered domain;
their publication and complete device execution must not overlap. Retained
preparations retain the heap through all future and in-flight model uses.

During onboard HBG prepare, the Host packs the initial execution image for
both Program and Kernel modes. RTS always carries the runtime descriptor.
Eager execution and capture use the same delivery rules.

- With an A5 caller-owned [device snapshot](design/native-hbg-resource-reset.md),
  prepare uploads the prerequisites and image body once on a private stream
  and waits for completion. On eager execution and every replay, the caller
  stream restores the prerequisites and then the body by D2D before the entry
  fork. AICPU restores the 128-byte header from the RTS packet.
- Otherwise the RTS packet carries the full image. Any prerequisites are
  copied from pinned Host memory before the fork.

Runs that fit the current writable arena use the same device address across
pipeline slots. Growth preserves any allocation still referenced by a run or
model. AICPU and AICore refer to the same Simpler-owned shared state.
Scheduler notification and counter owners stay with the prepared execution
after Host image staging ends.

On A5, ordered prerequisite copies populate the Calendar tables and optional sample request
in scheduler storage. AICPU assembles the executable lane calendars there
before START. Ordered runs reuse that allocation while it fits. Runs whose
scheduler state must be read back for profiling retain separate device storage.

A2/A3 and A5 HBG use `RuntimeEnv.ring_heap[0]` as the context heap capacity in
bytes (a Python scalar broadcasts to all entries; HBG ignores entries 1–3).
Zero selects 256 MiB, matching the TMR per-ring default. Worker initialization
validates and snapshots capacity. Preparation allocates storage on demand
under memory admission and fixes the heap base. Changing capacity requires
a new worker. After orchestration, the aligned required span must fit
this capacity or prepare reports required/configured bytes and fails before
submission. There is no automatic growth. Small workloads should configure a
smaller capacity: fixed reservation can use more memory than demand-sized heaps.
The earlier 32 MiB and approximately 38.4 MiB heap workloads fit the default.
Check the required span for each graph. Across D live slots, sharing one
heap of capacity C saves `(D - 1) * C` bytes compared with separate heaps
of equal capacity.

TMR declares its heap, shared memory and
runtime image as scratch and delivers per-run task arguments. The runtime
allocates or reuses the storage for each admitted run at prepare time.
Prepared runs retain only their selected, committed regions. Heap, shared
memory and runtime image have independent owners even when their bank number
is the same; retaining one does not force replacement of the others.

The host builds each TMR instance image for the selected arena, shared memory
and heap addresses. Publishing that image, including replay at the same
address, installs its internal pointers. Each invocation resets queue cursors,
epochs, locks and completion state, then binds device operations and core
counts. Retirement releases the invocation bindings. On A2/A3, an interrupted
invocation leaves the instance unready and the next device user reconstructs
it from the independent bootstrap recipe. The storage owner releases the
backing once the last execution and graph references retire. The arena objects
require no device-side destructor.

Resource class and delivery carrier are separate. Kernel-mode Runtime control
descriptors travel in RTS-owned AICPU launch arguments, with packet-relative offsets
and lengths; their worker reports and teardown gates remain in separately owned
shared storage. AICore receives the shared address and bootstrap values as scalar
arguments. The `RUNTIME_IMAGE` region names the execution arena/image, not that
compact launch descriptor, so RTS descriptor delivery does not remove its bank
or retained owner. HBG images and scheduler metadata retain their own publication
and lifetime rules alongside the shared context heap. Caller input/output
allocations remain borrowed; neither resource classification nor a copied tensor
descriptor transfers ownership of their underlying buffers.

### It has no resource pool or admission counter

A stream's queue can accept many submissions, but the per-run device resources
are finite. When no slot's resource set is available, something must block the
caller before it prepares into a slot that is still in use. That blocking is
the run pipeline's admission; the selector is the run-resource lease
(`{slot_id, generation}`). The stream cannot supply either because it does not
know those buffers exist.

### A run has a host head and a host tail

A run is not only a device segment. It has:

1. a host head: resolve arguments, acquire resources, build or stage the
   runtime image, and publish the launch state;
2. a device segment: the AICPU/AICore work submitted on the stream pair;
3. a host tail: observe completion, validate results, copy back outputs, drain
   DFX, release the runtime image and return the resource lease.

The host owns state across these phases. An execution slot may return to
the pool before its caller receives the result. The retained handle keeps
the data required for finalization alive.

### One run uses two streams that cannot be merged

A run submits on an AICPU stream and an AICore stream. The AICPU Run kernel
spins in the handshake waiting for the AICore workers to report. If both were
serialized onto one stream, the AICore submission would sit behind a spin that
can never end. The two streams therefore stay distinct and have no mutual
ordering. Queued cross-run event waits order a successor behind its predecessor
on both execution roles; sharing scratch requires that device order.

## What overlaps today

Program and Kernel submissions share the native lane's ordering checks.
With two available slots, the host can prepare and enqueue a successor
while the previous run executes. Each successor still waits on the previous
run's whole-execution event on the device. If a required stream, borrow,
diagnostic record or other resource is unavailable, the lane keeps FIFO
order until progress is safe.

On A2/A3 TMR, a Kernel successor may retain an already initialized arena image
while one predecessor is active. Preparation records the exact image identity
and cache generation; it does not upload into the predecessor's live arena.
Launch must acquire an ordered claim naming the predecessor's owner and full
run identity. It rechecks the image and generation before submission. A revoked
initialization proof refuses a joined launch; only an exclusively owned arena
can be refreshed. A replaced image is refused even after the predecessor retires.
This does not enable arena reuse on A5 or HBG, or concurrent device execution.

On A2/A3, Kernel joined-launch readiness follows its context-owned hidden
streams, not the Program stream pool. Stream readiness alone grants no storage ownership:
borrowed buffers must still have registered native owners and retained loans
through completion and error cleanup. Framework adapters own any framework
storage references and release callbacks; retaining a Python tensor wrapper is
not a substitute for registering its storage with the native owner table.
Captured submissions keep their caller-ordered publication and retained-model
lifetime contract; the eager reuse check does not relax it.

The op-execute watchdog is not a reason to avoid queueing. It counts execution
time, not time spent waiting behind another operation: on a2a3, three two-second
operations queued on one stream under a three-second budget all completed, while
a single six-second operation was reaped with `507018`.

## How many runs can be in flight?

The runtime grant bounds the number of execution slots. A direct L2 Worker
can prepare a successor as soon as a slot and the predecessor allow it.
Preparation tries to reuse or allocate the resources the call actually needs.
An outstanding allocation wait keeps its place in the queue. Other submissions
cannot bypass it. A slot can become reusable before the application collects
its result.

A local L3 root must limit the queue before running the graph callback.
It starts with the smallest chip grant and updates the limit from endpoint
capacity reports at physical retirement. A full FIFO blocks the next callback.
When capacity shrinks, earlier leases stay valid and new work waits for space.

Every prepared run already holds a slot. The lane may enqueue consecutive
eligible successors without a separate limit on launches. L3 still requires
FIFO authorization, and every backend retains its preparation and launch
checks. Applications that need one outstanding run can wait on each handle
before submitting the next. See [automatic run admission](task-flow.md#automatic-run-admission)
for migration and byte-budget details.

## Related

- [Interface review](https://github.com/hw-native-sys/simpler/issues/2223).
- [task-flow.md](task-flow.md) — pipeline resource leases and whole-run FIFO
  admission in the current execution leaf.
- [chip-level-arch.md](chip-level-arch.md) — the host/AICPU/AICore split and
  the Layer 1/2 `prepare -> launch -> wait -> finalize` lifecycle.
- [#1853](https://github.com/hw-native-sys/simpler/issues/1853) — what the
  pipeline does not overlap and the open design questions.
- [#1717](https://github.com/hw-native-sys/simpler/issues/1717) — intra-run
  launch/orchestration overlap.
