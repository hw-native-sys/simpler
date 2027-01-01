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
  For the GM heap, ordered runs share a generation-safe pool that grows
  monotonically on demand within `runtime_env.ring_heap[0]`. Superseded
  generations stay pinned until live and retained leases retire, and drained
  superseded generations are reclaimed on commit, device-attached
  preparation/reclaim paths, or context teardown.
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

During onboard HBG prepare, the Host packs the runtime descriptor and task
image for the AICPU launch in both Program and Kernel modes. Eager execution
and capture use the same layout. A2/A3 and A5 keep read-only tasks and
argument pools in the RTS packet. On each A5 launch, AICPU restores the
128-byte shared header and builds GM argument vectors for ordinary kernels
using the delivered tensor descriptors and scalar values.

Runs that fit the current writable arena use the same device address across
pipeline slots. Growth preserves any allocation still referenced by a run or
model. AICPU and AICore refer to the same Simpler-owned shared state.
Scheduler notification and counter owners stay with the prepared execution
after Host image staging ends.

On A5, ordered prerequisite copies populate the Calendar tables and optional
sample request in scheduler storage. For eligible caller-owned runs, prepare
uploads a [device snapshot](design/native-hbg-resource-reset.md) of these
prerequisites on a private stream and waits for completion. The caller stream
restores them by D2D before the entry fork on eager execution and each replay.
Otherwise the prerequisites use H2D copies from pinned Host storage.
Ordered runs reuse scheduler storage while it fits. Runs whose
scheduler state must be read back for profiling retain separate device storage.

A2/A3, A5, and A6 HBG use `RuntimeEnv.ring_heap[0]` as the immutable context
heap upper-bound cap in bytes (a Python scalar broadcasts to all entries; HBG
ignores entries 1–3). Zero selects 256 MiB, matching the TMR per-ring default.
Worker initialization validates and snapshots the cap; changing the cap requires
a new worker. After orchestration, the aligned required span must fit within the
cap or prepare reports required/configured bytes and fails before heap or
execution-arena allocation or submission (earlier run-state or host-tensor
staging allocations may still occur). Preparation allocates GM heap backing on
demand under memory admission, growing monotonically up to the cap with
quantized steps (and exact-required fallback under tight workspace or device
memory budgets)
while reusing the committed backing with zero allocation on steady-state runs.
When a larger graph grows the heap, any live or retained run keeps its
superseded generation pinned until retirement, after which reclaim frees the
superseded backing. In steady state across D live slots, sharing one high-water
heap of size H saves `(D - 1) * H` bytes compared with separate per-slot heaps
(transient pinned superseded generations during growth count separately until
retired and reclaimed).

TMR declares its GM heap, shared-memory rings and runtime arena as scratch.
The worker resolves all ring capacities and relative arena offsets once at
initialization, before it creates the first instance. Program and Kernel binds
use that layout to acquire storage for the selected bank. An
independent model may need a separate instance. For each new allocation the
host passes the layout and addresses through a single RTS control command.
The AICPU initializes the arena and shared memory in place. Every invocation
resets the execution state and binds the current operations and core counts.
The run's launch package carries the invocation arguments. See
[TMR arena lifetime](design/run-completion-fence.md#tmr-arena-lifetime).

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

1. The host resolves arguments, acquires resources and prepares the
   runtime-specific launch state.
2. The AICPU and AICore execute on their respective streams. Onboard Program
   runs with [staged Host outputs](design/run-completion-fence.md#program-host-output-transfers)
   normally enqueue D2H on the AICPU stream after both kernels.
3. At physical retirement the host copies from pinned storage into the borrowed
   destinations, or reads the device slices directly if pinned memory was
   exhausted. Result observation checks the original streams and finalization
   releases the remaining resources.

The host owns state across these phases. An execution slot may return to
the pool before its caller receives the result. The retained handle keeps
the data required for finalization alive.

### One run uses two streams that cannot be merged

A run submits on an AICPU stream and an AICore stream. The AICPU Run kernel
spins in the handshake waiting for the AICore workers to report. If both were
serialized onto one stream, the AICore submission would sit behind a spin that
can never end. The kernels execute concurrently. For queued Program output D2H,
the AICPU stream waits for the AICore completion event after its own kernel.
Queued cross-run event waits order both successor streams behind the
predecessor before they reuse shared scratch.

## What overlaps today

The [execution model](execution-model.md#what-can-overlap) defines what
callers can rely on. The conditions below describe when current backends
can overlap successive runs.

Program and Kernel submissions share the native lane's ordering checks.
With two available slots, the host can prepare and enqueue a successor
while the previous run executes. Each successor still waits on the previous
run's whole-execution event on the device. If a required stream, borrow,
diagnostic record or other resource is unavailable, the lane keeps FIFO
order until progress is safe.

For TMR on both architectures, a successor can bind to the same scratch
while the predecessor is active. Preparation leaves the resident instance
untouched. The predecessor's whole-operator boundary orders the successor's
device entry before it can reset the instance.
Caller-owned models retain their selected backing through the last recorded
and in-flight use.

On A2/A3, Kernel joined-launch readiness follows its context-owned hidden
streams, not the Program stream pool. Stream readiness alone grants no storage ownership:
registered buffers retain native loans through completion and error cleanup.
For ordinary DEVICE/NONE Kernel eager calls the caller may also guarantee
the underlying external allocation's lifetime directly. Retain every
owner through the last use, including any outstanding successor on failure.
Captured submissions keep their caller-ordered publication and retained-model
lifetime contract.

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
