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

Onboard Program and Kernel deliver the runtime descriptor and initial image in
the AICPU launch. AICPU resolves both sections from checked offsets in the RTS-delivered packet. Native admission and image restoration
initialize the writable state before schedulers start consuming the image.
Caller-stream ordering also applies to prerequisite copies such as the A5
scheduler state. A recorded model can run repeatedly or be destroyed before
its first execution.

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

A5 restores the mutable task prefix to the shared arena. The Calendar tables
and run epoch are staged in the scheduler state as ordered prerequisites; AICPU
assembles the executable lane calendars before START. The initializer holds
the packet until all callbacks finish using it. Each replay on either platform starts from the
snapshot recorded for that launch. RTS storage must remain valid through all
AICPU and AICore consumers; captured models retain it for subsequent replays.

| Region | Preserved information | Per-execution state |
| ------ | --------------------- | ------------------- |
| Graph/task descriptions | Task topology, arguments, tensor/scalar bindings, shape, attributes and initial task kind | Scheduling progress and temporary execution links |
| Shared task table | Used task count and prepared initial state for each task | Completion bytes, block claims, wake/early-dispatch lists and payload progress |
| Shared header | Layout and prepared bindings | Scheduler error bitmap, code and reporting thread |
| Runtime entry | Callable/code owners and prepared resources | Completion gate, initialization/classification counters and readiness flags |
| Handshake | Core identity/report payload for observation | Report-valid and READY markers after acknowledged retirement |
| Native result storage | Allocation and retained fault evidence | Current result publication and callback aggregation |

The restored image contains the used task entries. Inline-completed tasks retain their
prepared completed initial state instead of being treated as pending device
work. Weights and caller-owned persistent tensor contents are not workspace to
clear. Address/scalar changes and Host-control changes are preparation changes,
not per-execution reset operations.

## Entry and exit ordering

Every invocation requires prior users of shared execution state to have ended.
A callback count, report epoch or successful enqueue is not that physical proof.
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

A5 resident HBG has a different startup path. Before READY, Core can read stable
configuration but must not consume a previous invocation's mutable error as its
own. A recorded context-wait timeout is reported only against the context made
available for this invocation. Initialization failure reports through its own
owner and retirement path. A bounded watchdog is not permission to overwrite a
context still used by a Core.

AICPU invalidates a Core's report and READY marker only after acknowledged
retirement establishes that the Core has finished the relevant report writes.
It publishes that invalidation with cache maintenance. Unacknowledged workers
retain their unresolved state. This protects serial reuse even when a recorded
binding reuses its report epoch; it does not turn an ACK into proof of complete
kernel exit or replace the inter-execution completion dependency.

## Functional results and fault evidence

`NativeInvocationCompletion` collects the actual callback contributions and the
runtime terminal selection. It does not authorize reuse of execution storage.
`NativeInvocationResultStorage` keeps the existing result prefix and a separate
`NativeInvocationEvidence` tail.

Program execution keeps its structured result record. Kernel calls request a
private record when any diagnostic in their own `CallConfig` is enabled;
DFX-off Kernel eager and capture use the same no-record completion path. The
existing run epoch remains the actual invocation/report identity even when the
private result address is zero. There is no separate public error-history knob.
Missing required terminal contributions, invalid handoff state and signed
execution errors remain functional errors without optional diagnostic detail.

Initial Kernel caches are warmed after mandatory execution reservations. Only
an explicit allocation OOM with a null output may leave that optional cache
missing; initialization-copy and other failures remain fatal. A requested
capture preparation requires already initialized backing. It does not perform
a synchronous cold-result upload during capture or silently omit the request.
Device entry invalidates a requested result publication before new production;
recorded initialization never erases its evidence tail on each replay.

Requested retained fault evidence survives healthy replays and per-invocation state reset.
Reading or retaining a copy is not acknowledgement. Only explicit owner
acknowledgement or final destruction of its backing ends retention, after
physical exit; this introduces no public acknowledgement API. It is not an
Execute/Skip latch: a later independent invocation does not consult it to decide
whether to run. Real execution dependencies, device health and unproved prior users
still constrain subsequent use.

Ordinary eager progress and successful result observation require no private
result D2H. A failed run may request optional structured detail after the required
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

For onboard A3 image references, staging reserves the complete launch packet
using the staged Graph section length, descriptor layout, image length and
reference count. The runtime compacts directly into its aligned image range.
Successful metadata staging seals the owned image; no caller may rewrite its
const prepared source before submission. A later prepare reacquires writable
staging. Ordinary caller-owned metadata is still snapshotted by copying.
Publication fills the prefix, descriptor, binding and reference table and keeps
the allocation alive in `KernelArgsHelper` until the run view is released.
Neither execution entry signature nor the RTS packet layout changes.

The internal HostApi staging request carries the actual reference count. A5,
WSE and simulator paths retain their ordinary staging behavior when it is zero.
If the final layout does not match the reserved layout, publication constructs
an ordinary packet and copies the image. An allocation retained by prepared
resources or a launch helper is detached on the next staging acquire, including
same-capacity reuse. Releasing metadata does not release an in-flight packet.
This Host optimization does not remove RTS delivery, source cache maintenance,
or initialization of writable Device state.
