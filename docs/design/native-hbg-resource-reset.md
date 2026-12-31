# HBG per-execution state restoration

A5 scheduling resets follow the [shared hardware and scheduling premises](../zh-cn/design/a5-hbg-graph-task/build-execute-separation.md#a5-hardware-principles): independent contended atomic units use 128 B isolation, and dependent ld/st or atomic sequences require explicit DSB. Future STARS events need initialization, generation/reuse and retirement ownership; no generic SPR event pool is currently assumed. These design requirements do not claim that the current wire layouts have already changed.

[Execution and API](native-capture-common-contract.md) ·
[Resource lifetime](native-hbg-prepared-lifetime.md)

## Prepared information and mutable state

HBG preparation materializes a fixed graph, task arguments and publication
sources. RTS replay executes the recorded submissions without rerunning Host
orchestration. Prepared information survives each execution; mutable scheduling
state is initialized at the device boundary that excludes its previous writers.
There is no separate Host-submitted reset task or new AICore launch ABI.

Onboard Program and Kernel normally deliver the runtime descriptor and initial
image in the AICPU launch. Each AICPU reader resolves checked offsets in its
own read-only packet view. Native admission and image restoration
initialize the writable state before schedulers start consuming the image.
The caller stream also orders any separate scheduler publications.
A recorded model can run repeatedly or be destroyed before its first execution.

On A2/A3, the AICPU entry restores the runtime and shared headers and binds the
initial task table directly to the RTS snapshot. During attachment, AICPU
initializes writable task slots and progress bytes from the used records in
disjoint AICPU thread partitions. An acquire/release arrival barrier publishes
every partition before any thread classifies tasks or inspects dependencies.
Tensor, scalar and fanin offsets resolve relative to their original read-only
record. The writable arena contains task slots and completion bytes rather than
a second copy of the immutable argument pools. Source cache maintenance covers the complete RTS image before consumers read it.
On A2/A3, image packets below 256 KiB retain serial restoration in the native
initializer. Larger packets use a validated, published image view. After
successful affinity admission, effective participants maintain disjoint whole
cache-line ranges, each completing its maintenance before an acquire/release
arrival. The last logical participant waits for every range, restores the mutable
prefix and patches references, then publishes image readiness. Other callbacks
remain excluded from image consumption. A reference repair failure is returned
to every participant; the repair owner cancels AICore startup before contributing
native completion. Header/admission rejection retains the gate's callback-zero
cancellation owner. These rendezvous are per invocation, and reuse requires all
previous native callbacks to have retired.

On A5 the writable part of the task image is the 128-byte shared header,
including the scheduler error state. AICPU restores and flushes it on every
launch. A nonempty image carries one `HbgImageReference` for
`tasks.initial_storage`. AICPU patches that field to the actual launch packet's task
table address. Task records, fan-in lists, tensor descriptors and the scalar
pool stay read-only in the launch packet.

For up to 65,535 ordinary Tensor pointers per launch, RTS fills the
pointer slots when it copies the arguments. Above that limit AICPU builds
the vectors in GM before START. This fallback and Graph shells require
`CalendarTaskBinding` slots indexed by task ID. On relocated launches without
`args_dump`, each Graph invocation's materialization owner initializes its
writable shell slot from the launch packet record before localizing the instance.
Fallback and `args_dump` launches bind shells eagerly before START. The Graph
materializer binds child arguments in invocation storage. A fully relocated
image without Graph shells needs only the shared header in its task workspace.

Calendar placement is independent of the relocation count. For an eligible
[static run](../../src/a5/runtime/host_build_graph/README.md#onboard-task-arguments-and-acl-graph-replay),
`packet_calendar_offset` locates `CalendarLaunch` relative to the start of
the shared-memory image. Completion targets and bound Calendar rows follow it.
Before START the AICPU initializer validates the layout, initializes the GM
`PercounterControl` and binds the delivered tables.
The task image and Calendar require no separate H2D or D2D copy.

A zero offset selects a Calendar in scheduler storage. For caller-owned
Kernel runs, prepare can upload a snapshot of the prerequisites once from
pinned memory. Eager execution and each replay restore those regions by D2D
on the caller stream before the fork. The task image stays in the packet.
For fully mutable, unreferenced images, the snapshot helper appends the
image body to the snapshot, restores it last and leaves the first 128 bytes
in the packet for AICPU.

Snapshot eligibility requires a 128-byte-aligned target and image length,
an image larger than the header and a writable prefix of at least 128 bytes.
For a partial reset, the image must have references and all of them must
write entirely inside that prefix. A prerequisite overlapping the prefix
disables the snapshot. If the image is ineligible or an optional device or
pinned allocation fails, the stream copies prerequisites from pinned Host
sources and RTS carries the full image. Release errors and failures after
an upload attempt fail preparation.

For Graph runs, AICPU prepares startup rows before START and streams later
segments as lanes execute. RTS delivers the recorded image on each replay.
The submission generation retains copy sources through all recorded and
in-flight uses. The initializer holds the packet until all callbacks finish
using it. After START, A5 records a retirement timeout as an error. AICPU
keeps the packet alive until outstanding readers acknowledge EXIT or device
recovery stops execution.

| Region | Preserved information | Per-execution state |
| ------ | --------------------- | ------------------- |
| Graph/task descriptions | Task topology, arguments, tensor/scalar bindings, shape, attributes and initial task kind | Scheduling progress and temporary execution links |
| A2/A3 shared task table | Used task count and prepared initial state for each task | Completion bytes, block claims, wake/early-dispatch lists and payload progress |
| A5 task arguments | Packed vectors and descriptors or source pools | RTS pointer relocation from Host-computed offsets, fallback GM bindings and Graph shell state |
| A5 Calendar | Bound rows and completion targets | GM control, topology, progress and Graph execution rows |
| Shared header | Layout and prepared bindings | Scheduler error bitmap, code and reporting thread |
| Runtime entry | Callable/code owners and prepared resources | Completion gate, initialization/classification counters and readiness flags |
| Handshake | Core identity/report payload for observation | Report-valid and READY markers after acknowledged retirement |
| Native result storage | Allocation and retained fault evidence | Current result publication and callback aggregation |

The delivered image contains the used task entries. Inline-completed tasks retain their
prepared completed initial state instead of being treated as pending device
work. Weights and caller-owned persistent tensor contents are not workspace to
clear. Address/scalar changes and Host-control changes are preparation changes,
not per-execution reset operations.

## Entry and exit ordering

Every invocation requires prior users of shared execution state to have ended.
Callback counts and successful enqueue alone cannot prove physical completion.
Caller/graph dependencies must prevent simultaneous execution against the same
mutable state.

The affinity entry gate rendezvous identifies native callbacks and invokes one
initializer before releasing runtime participants. It resets invocation-private
entry coordination and begins native result aggregation. Runtime cleanup hands
its terminal selection to the native completion owner; the last callback
publishes after its own runtime work and local cleanup.

For A3 and A5 legacy HBG, device runtime attachment restores shared-header and
task progress before classification and dispatch. Queue slots and the AICore
mailbox use their own initializers; zeroing raw memory is not a substitute.
The task/payload reset methods preserve prepared arguments while clearing
mutable progress. A3 resets scheduler errors on the boot leader and task state
in disjoint thread partitions; all participants reach the reset and classification
barriers even when attachment fails. A5 uses
`SharedMemoryHeader::reset_execution_state` for its serial reset.

On A5, a lane with a Calendar in the packet uses the bootstrap MIX flag
during discovery. START publishes the current control block and its borrowed
packet addresses. Only then can the lane read control, bind the Calendar and
report a pending admission timeout. For a Calendar published in GM, discovery
can overlap reads of stable scheduler metadata. Both paths wait for START
before reading the task argument base.

If discovery fails, AICPU posts EXIT requests before broadcasting EXIT.
Packet launches use `RuntimeSharedState::rejected_exit`, cleared once per
allocation. GM publication clears `PercounterControl::rejected_exit` on
each execution. A rejected lane clears its matching request and withdraws
its report. Its missing register window still leaves retirement unproved.

AICPU invalidates a Core's report and READY marker only after acknowledged
retirement establishes that the Core has finished the relevant report writes.
It publishes that invalidation with cache maintenance. Unacknowledged workers
retain their unresolved state. A recorded binding requires a fresh report
on each replay. The ACK covers report writes. Serialized reuse also requires
physical completion of the preceding execution.

## Functional results and fault evidence

`NativeInvocationCompletion` collects the actual callback contributions and the
runtime terminal selection. It does not authorize reuse of execution storage.
`NativeInvocationResultStorage` keeps the existing result prefix and a separate
`NativeInvocationEvidence` tail.

Program execution keeps its structured result record. Kernel calls request a
private record when any diagnostic in their own `CallConfig` is enabled;
DFX-off Kernel eager and capture use the same no-record completion path.
A zero private result address leaves callback completion unchanged.
Missing required terminal contributions, invalid handoff state and signed
execution errors remain functional errors without optional diagnostic detail.

Preparation initializes cold storage and storage without a proved previous
success. A Program lease reused after successful completion needs no per-run
Host verdict reset or result-prefix copy. After both kernels and queued output
copies, the original AICPU completion Event also orders a successor's shared
storage reuse. There is no separate result-copy handoff Event.
Device entry invalidates a requested result publication before new production;
recorded initialization never erases its evidence tail on each replay.

Requested retained fault evidence survives healthy replays and per-invocation state reset.
Reading or retaining a copy is not acknowledgement. Only explicit owner
acknowledgement or final destruction of its backing ends retention, after
physical exit; this introduces no public acknowledgement API. It is not an
Execute/Skip latch: a later independent invocation does not consult it to decide
whether to run. Real execution dependencies, device health and unproved prior users
still constrain subsequent use.

Program observation uses the original completion boundaries and preserves
SDK failures. The final AICPU callback returns functional and required
publication failures to the SDK; a diagnostic record alone cannot report
execution success or failure to the Host. Normal completion adds no result D2H.
Ordinary Kernel eager progress needs no result D2H. A failed Kernel
run may request optional structured detail after the required
observation. Requested retained recording backing reads replay evidence during external
resource cleanup; a failed read keeps the owner for retry. None of these reads
establishes physical completion or replaces the RTS execution error.

## Supported boundary

The [execution contract](native-capture-common-contract.md#support-and-qualification-limits)
states the platform and validation limits. A3 bounded replay and timeout cases
do not prove recovery from permanent hangs, missing handshake reports or absent
native callbacks. Acceptance of a retirement request is not completed retirement.
Unknown physical use continues to protect its backing.

The A3/legacy and A5 resident startup mechanisms are distinct; source changes or
CPU controls in both do not qualify A5 replay hardware. Host construction
statistics are not per-replay measurements. DFX recording, concurrent-model
execution and in-place parameter updates are not provided by this restoration
mechanism.

## Host packet storage

For onboard HBG runs, staging reserves the complete launch packet using the
staged Graph section length, descriptor layout, image length, required image
alignment and reference count. For a referenced image, Simpler aligns the
image data to a 64-byte offset and pads the packet to at least 4 KiB + 64 bytes.
For RTS copies this selects a cache-line-aligned allocation on ARM, where small packets
can otherwise have only 8-byte alignment. AICPU checks the actual image address
before binding references. The runtime compacts directly into the aligned image range.
Successful metadata staging seals the owned image; no caller may rewrite its
const prepared source before submission. A later prepare reacquires writable
staging. Ordinary caller-owned metadata is still snapshotted by copying.
Publication fills the prefix, descriptor, binding and reference table and keeps
the Host allocation alive in `KernelArgsHelper` until the run view is released.
On A5 the Host translates Tensor relocations to packet-relative offsets.

The internal HostApi staging request carries the actual reference count. WSE
and simulator paths retain their ordinary staging behavior.
If the final layout does not match the reserved layout, publication constructs
an ordinary packet and copies the image. An allocation retained by prepared
resources or a launch helper is detached on the next staging acquire, including
same-capacity reuse. Releasing metadata does not release an in-flight packet.
This Host optimization does not remove RTS delivery, source cache maintenance,
or initialization of writable Device state.
