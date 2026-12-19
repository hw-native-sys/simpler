# Prepared capture resources and lifetime

For A5 Scalar scheduling, apply the [shared hardware and scheduling premises](../zh-cn/design/a5-hbg-graph-task/build-execute-separation.md#a5-hardware-principles). A future STARS event must retain its actual resource through all notification and observation uses; it cannot be reset or released merely because a task returned. Mapped SPRs are not a substitute without an allocation and release protocol.

[Execution and API](native-capture-common-contract.md) ·
[HBG state restoration](native-hbg-resource-reset.md)

## Owners and backing

Each prepared execution owns a `PreparedRunUse` that retains its immutable
`PreparedRunResources`. The execution moves from preparation to launch with
the same use. Wait consumption and Host observation update that use directly,
even when another execution has identical metadata. The runner retains each
unresolved use through device completion, queued waits, copyback, binding
release and Host cleanup. External owners can still retain the backing after
these obligations end.

| Resource | Ownership and last use |
| -------- | ---------------------- |
| Caller context, stream and external tensors | Caller-owned; valid through all recorded and in-flight uses. |
| Callable code and registration | Simpler retains the actual callable lease; referenced code cannot be unregistered. Unrelated callables remain independent. |
| Runtime descriptor and initial HBG execution image | Onboard Program and Kernel identify both sections by offset and length in the RTS launch packet. RTS retains the packet for replay. For eligible A5 caller-owned runs, the packet carries the image header and the submission generation owns the body on device, including for eager execution. |
| TMR runtime arena, heap and shared memory | Each prepared run retains its addresses. The worker constructs each [instance](run-completion-fence.md#tmr-arena-lifetime) before use. The AICPU resets its state on each execution. |
| HBG writable execution arena | Simpler shares the current allocation across ordered runs. Each prepared run retains the allocation named by its launch packet. On A2/A3 the entry restores the runtime and shared headers, binds immutable task records in RTS storage, and initializes writable task slots. A5 restores the mutable task prefix before scheduling. |
| A5 Calendar | Ordered prerequisite copies populate the Calendar tables in scheduler state. AICPU assembles the executable lanes there. The run retains this storage through lane retirement and PMU collection. |
| Copy sources | Submission storage and the published run view retain pinned sources (including Program-mode pinned scheduler host generations, with retired generations held on the runner until reclaim or finalize) and any private device snapshot for the lifetime of recorded copies and in-flight DMA. A retained model forces a new generation before another bind can write these buffers. |
| Shared state and scheduler resources | Simpler retains the shared AICPU/AICore backing, each workspace lease, and scheduler notification and counter owners until the last use. Both device roles receive the same shared addresses. |
| HBG GM heap | Preparation retains a fixed heap lease through its last use, including external model uses. |
| Internal streams, fences and caller-order events | Actual stream generation and event storage survive their recording/execution/wait references. |
| Program tensor staging | Writable HOST staging stays with the run through observation and cleanup. For ordinary Program preparation of HOST arguments on A2/A3 onboard HBG, with workspace management enabled and diagnostics disabled, read-only input staging has a separate workspace reference that ends at proved execution retirement. |

Host orchestration scratch, draft mirrors, and Program-mode per-slot synchronous
pinned transfer staging (`bind.args` H2D and `validate` D2H) can be reused once
their synchronous copies or readers end. Transfer staging is checked out
exclusively per slot for the duration of one synchronous transfer; a concurrent
same-slot caller (such as a retired run's copy-back overlapping a successor
bind) falls back to direct per-tensor transfers, and D2H coalescing bounds come
from the run's own `Runtime` state rather than mutable slot storage. Retired
pinned generations stay on the runner until reclaim or finalize. RTS launch snapshots and the Simpler-owned sources of
recorded DMA carry their respective replay lifetimes. Borrowed device addresses
in either carrier refer to separately retained backing.

The callable signature identifies read-only inputs (`IN`). Prepare copies their
bytes into execution input storage. Only an explicit `IN` skips HOST readback. Writable tensors and tensors
without a declared direction keep their device storage until readback. The next
call can overwrite the input once device execution has been proved complete and
the block has no remaining references.

Each managed native run owns a workspace record. Its blocks and any admission
waiters share that record, so a late observation updates only the original
run even after another call takes its slot. Execution retirement requires
proof of completion. It returns scratch and read-only inputs while the run
keeps writable HOST staging through copyback and binding release. Destruction
with incomplete proof quarantines every block the run still holds.

A parked prepare gives back scratch. A saved graph keeps the same workspace
record and tensor backing across retries. An attempt without a saved graph
returns its staging immediately. Abandoning a saved graph releases its
unsubmitted references. All slots can borrow the smallest fitting idle input
block. Growing an input keeps smaller blocks available for other calls until
allocation pressure requires space. A mixed call normally reserves its output
first so idle inputs can be reclaimed for that allocation. If the slot
already holds an oversized idle output block, the call tries to allocate its
input first. Under pressure it can return that output block and retry, then
allocate just the output capacity it needs. When an output must grow, the slot
can likewise return its idle, undersized output block after allocation fails.
Automatic admission retries with those bytes before trimming another slot.
Under a fixed grant a failed device
allocation can also retry once after returning idle input blocks or superseded
output blocks whose last reader has finished.
Live executions, pending outputs and saved graphs keep their backing until
their respective owners release it. Capture and diagnostics keep their existing
resource contracts.

Host snapshots and pinned DMA sources retain their per-run contents. The writable
HBG arena and A5 scheduler scratch can serve multiple retained runs at
the same address because each execution initializes them in stream order. When
a graph outgrows the current allocation, previous runs keep their recorded
addresses through their last use. A5 ChipSwimlane samples and Graph attribution
metadata live in a separate allocation that stays private through diagnostic
readback and any recorded uses.

HBG heap leases protect allocation lifetime, not historical scratch contents.
Same-context ordered preparations share one fixed-capacity allocation even while
models remain retained. Capacity and base remain fixed from the first successful
prepare allocation until context teardown. Oversized graphs fail before device
submission. Neither normal retirement nor workspace pressure trims the heap.
Failed finalization preserves the preparation and its heap lease for retry.
Heap sharing does not apply to
caller-owned persistent tensors, immutable images or retained diagnostic evidence.

## Framework-owned runs

A framework model ticket holds the submitted run directly. The run retains
the backing referenced by the recorded descriptor and arguments
while its pipeline slot can accept another run. A model destroy notification
allows the framework to finalize each run after its last use. The same
notification can serve multiple nodes in one model.

## Native caller-owned runs

Prepare each Kernel node with `simpler_prepare_caller_run` and submit it with
`simpler_submit_run_on_stream`. Keep the original run storage, borrowed
context, stream and tensors valid until checked finalization. A successful
submission returns execution capacity while preserving the backing named by
the launch. Other nodes can reuse the slot.

After destroying or cancelling the model, end outstanding uses on every
execution stream and call `simpler_finalize_run` for each original run. A
partial submission needs the same cleanup. A failed stream drain or reader
settlement leaves the run available for retry. Call finalization from a thread
that can use the borrowed device context and synchronize streams.

For diagnostics, the original run owns its window and associated collector
resources. Before finalization, stop other producers sharing the pool. After
finalization, flush diagnostics to observe artifact publication. See the
[ScopeStats contract](../dfx/scope-stats.md#native-tmr-capturereplay-collection)
and the [PMU contract](../dfx/pmu-profiling.md#native-capture-and-replay).
