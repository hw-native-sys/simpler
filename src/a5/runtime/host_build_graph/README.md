# A5 Host Build Graph calendar scheduler

The Host places each kernel block and role on an AICore and builds a Calendar
for each physical lane. A lane executes its rows in order. Ordinary tasks and
Graph invocations can appear in the same submission. The Host compiles the
outer DAG into ordinary lane rows and Graph slots. The slots determine where
all lanes execute `SyncAll`.

## Resource dependencies

Use `rt_submit_task_with_resource_deps(kernels, args, predecessors, count)`
when a kernel may hold a lane while it waits for work outside the local DAG.
The Host copies the predecessor IDs during submission. Within a Graph,
use only earlier kernels of the same recording. At the outer level, use
earlier kernels or the `task_id` of an earlier Graph call. To protect work
from a Graph invocation, pass `GraphSubmitOptions{bucket, predecessors, count}`
to [rt_submit_graph](../../../common/host_build_graph/docs/GRAPH_EXECUTION.md).
The Host rejects dummy tasks, boundary parameters and handles from another
scope, folds duplicates and removes existing completion dependencies.

Every invocation has its own outer edges, including repeated calls of one
definition. Phase planning follows both completion and resource predecessors
of each shell and phase anchor. Existing `SyncAll` boundaries satisfy edges
from earlier phases. Only same-phase edges constrain lane placement. An
earlier phase must be able to finish without a response from a later one.
Keep kernels requiring such overlap in the same phase.
See the [shared ABI contract](../../../../docs/developer-guide.md#host-build-graph-orchestration-abi)
before reusing a compiled orchestration library.
Keep outer resource edges fixed for a given `outer_calendar_hash`. Inside a
Graph, include all choices that change resource edges in the Graph Config.
Each invocation reuses the definition's local task IDs. A cached or training
plan for the same `(config_id, calendar_hash)` requires the same normalized
resource edges, even when the Graph is invoked at another outer position.

For an edge A → B in one phase, the placement must let A and its prerequisites make
progress even if B never returns. B may start before A completes. The edge
does not add a device wait, make data visible or extend buffer lifetime.
Use ordinary dependencies for values that B reads from A.

Cold placement checks lane order and synchronization against the order in
which blocks were placed. For predicates and deferrable tasks, a directed
event check distinguishes a blocking prerequisite from an independent
branch that only shares a successor. A predicate or deferred completion on B
is allowed when it cannot block A or another protected predecessor. If B
also protects a resource, its own progress must be proved. PGO checks the
proposed execution order, including barriers and start cohorts. The check
adds ordering constraints to the local event graph without charging extra
cycles or changing the device image format.
Both endpoints stay in their original phase during optimization.

The caller owns communication order, matching peer operations, launch of
all participants, and signal reset before reuse. For example, a fused Mesh
kernel whose sending blocks publish before waiting can use `sync_start`
to reserve capacity for all blocks. A subsequent gather can depend on its
local publication for data and on an earlier branch for resources. The
scheduler has no knowledge of peer ranks or message order.

## Image and execution

| Storage | Contents and operations |
| ------- | ----------------------- |
| RTS launch packet | Onboard task image, Graph Calendar source and initial state, or eligible static Calendar rows and completion targets. |
| GM workspace | Shared header, scheduler control, mutable tables, Graph execution rows and readiness sectors, and per-core `Handshake::retired_lifecycle` acknowledgements. Runs that need writable Calendar storage also place the source ranges here. |
| SSBUF | Per-cluster rendezvous tokens for MIX roles and eligible blocks of the same consumer, and the block context read by each kernel. |
| SoC SRAM | Run-wide START and EXIT, logical DONE counts, defer indicators, and Graph-run progress credits. |
| SPR | Fallback per-core quiescence acknowledgement through each core's `COND` nonce on non-calendar runs or TMR. |

A single `CalendarHeader` describes the calendar. Each ordinary span or
Graph invocation has one `CalendarSpanRecord`. Invocations of the same
Graph plan share its immutable rows and one `CalendarLaneSlice` per worker.
The AICPU reads each slice as it assembles the lane, including the startup
prefix. Each lane selects its dispatch replica at entry using the common stride.

Adjacent spans share one `SyncAll` control row. A leading Graph needs no
entry barrier. A final Graph settles outstanding deferred completions at
lane exit. During the handshake, AICPU workers reset notifications and
readiness, assemble the initial rows and prepare any leading Graph. The
last successful partition records the completed cut. The leader publishes
START once the startup rows and any leading Graph are ready. AICPU workers
resume from each lane's span and row cursors while AICore executes.

One cursor assigns invocations in calendar order across handshake, startup and
execution. Each owner materializes every task and binds every dispatch replica
before claiming another invocation. Preparation may finish out of order.
A cluster sees only the continuous prefix for which both the Graphs and the
required lane segments are ready. The first Graph can finish binding
during lane assembly, but its readiness still depends on the completed
startup cut. Each physical cluster polls its own 128-byte
Graph-ready sector at a Graph-entry `SyncAll` before entering the invocation's
rows. A lane checks each business row's dependencies and calls the
bound kernel with its block index and block count.
A lane's plain-call flag is derived from the rows assigned to that lane.
A MIX block uses a local SSBUF rendezvous across its participating roles.
For `sync_start`, the Host places the entire cohort on distinct compatible lanes.
Each block can enter after its own lane and dependencies are ready. The kernel
handles any synchronization between blocks of the cohort.
The kernel's output barrier precedes completion publication.

On A5, a lane can bind up to twelve consecutive calls in a local window.
Each call uses 32 bytes of local metadata. After finalizing the DONE
observers, the Host walks each lane backwards within its phase. It records
the length available at every eligible starting row, including starts
after an input wait or in the middle of a long run. A row that publishes
DONE without an exit barrier ends its window.

The 16-byte execution row keeps the wait count intact. Flag 13 denotes
a paced wait when the count is nonzero. With zero waits it marks a window
start. Only those rows store the number of additional calls in bits 16
through 19 of `mix_delta`. Compact joins retain the low 16 bits and the
collect actions keep their existing high bits. Full-width joins keep the
original word.

The same lane loop consumes the lengths in single and multi-phase runs.
The lane prefetches argument slots and Tensor descriptors, then installs the
block context in SSBUF when it reaches each call. Hardware barriers, output
fences and DONE credits retain their per-row order. An entry signal already
issued by the preceding row is consumed once. Both AIC and AIV reset their
kernel registers using the initializer compiled for their own instruction set.

Control rows, predicates, joins requiring peer arrivals, and software
dependency waits stay outside a window. A bound follower still waits for
its local release when it reaches the call. The compact L2 recorder shares
the window path with L0. Deferred tasks, full diagnostics, argument capture
and task timing keep the ordinary row path.

### Graph boundaries

Graph invocations execute serially. The Host places external producers before
the entry boundary and external successors after the exit boundary. Every
physical lane issues and receives each `SyncAll` in order, including lanes with
no business rows. The output fence and assigned deferred waits precede the
issue. A lane acquires visibility before the next business kernel reads its
inputs.
Adjacent Graphs share the boundary between them. A lane stops prefetching
at each Graph entry. Before issuing that entry's `SyncAll`, it waits for
the AICPU to publish the Graph and invalidates the affected row cache lines.
At other boundaries a lane can issue a wait-free `SyncAll` when its
preceding window completes. The control row advances the boundary ordinal
and consumes the release exactly once. When this ordinary boundary has
a following business row, the lane may preload its first dispatch line
while the current window binds. This hint cannot cross a Graph entry,
an exit wait or another boundary.

After sampling, the Host can move ordinary tasks within their legal
dependency windows when the calendar predicts a shorter combined duration.
Each local search pass budgets actual phase recomputations, including the
origin and destination, and bounds paired-candidate checks independently.
Each chip caches the placement in its own outer calendar plan, keyed by
the outer bucket selected by the orchestration within the registered Callable.

Set `args.launch_spec.set_phase_anchor(true)` on tasks that publish or wait
for a remote signal, including tasks recorded inside a Graph. Mark both ends
when the local DAG cannot express their ordering. In a phase with an anchor,
the planner keeps partial barriers justified by DAG dependencies and skips
optional waits between independent branches. This includes collecting Cube
returns across Vector lanes and aligning a Cube exit with an unrelated MIX.
For ordinary tasks the anchor also preserves submission order relative to
Graph invocations in cold and trained calendars. Use DAG edges for local
dependencies. A synchronous task can need an anchor even when `may_defer`
is false.

During construction each local DAG uses the same placement, completion barrier,
and input wait planning as an ordinary calendar. The Host folds dependency-only Graph
rows when the phase can carry their dependencies directly.

While the release is pending, the lane can bind the next window in
the same iteration that handles the boundary. A row with a hardware
entry barrier can participate because binding only prepares the call.
The lane acquires the SyncAll release before signaling the row's barrier.
Calls with software input waits retain their ordinary dependency checks.

The Host assigns serial invocations the same packed output address range,
sized to the maximum `Graph::required_heap` in the run. Each invocation has
separate execution storage for its arguments. Tensors passed through a Graph
boundary retain their caller's storage.

For kernels inside a Graph, every deferred wait (`defer_wait`) must settle
within that invocation. A deferred wait must never depend on a later Graph
invocation making progress. Express dependencies between Graph invocations as
explicit DAG edges.
If an independent ordinary task produces the signal on the same device, make it
a predecessor of the Graph so the Host schedules it in an earlier phase.
If that task must first observe the defer registration inside the Graph, put it
inside the same Graph so both operations can execute before the invocation exits.
Place a task that publishes a deferred condition before any same-lane task that
waits for that condition and express the constraint in the submitted ordering.

### Onboard task arguments and ACL Graph replay

As on A3, the AICPU launch packet carries the read-only task records, fan-in
lists, tensor descriptors and scalar pool for both Program and Kernel runs.
On each A5 launch, AICPU restores the 128-byte shared header in GM. A nonempty
task image has one reference that binds `tasks.initial_storage` to the task
table at its actual device address in the RTS packet. Simpler pads small
referenced packets past 4 KiB so RTS places the image on a 64-byte boundary.

Host packs each ordinary task's aligned argument vector into the same
packet. RTS fills its Tensor pointer slots using packet-relative offsets.
Scalar words, including indirect table addresses, pass through by value.
After START, each AICore lane reads the task table base once and adds the
dispatch offset to find the vector. An ordinary Calendar can therefore
replay without AICPU rebuilding these vectors in shared working memory.

The RTS relocation count is 16 bits. Count each ordinary address slot, even
when several slots refer to the same descriptor. Graph boundary arguments
belong to the invocation. If a launch needs more than 65,535
ordinary Tensor pointers, the packet carries their descriptors and Scalar
values. Host sizes a writable region after any Graph shells. AICPU writes
the same aligned argument vectors there in task order before START, with
each predicate following its task's arguments. Graph shells need writable
execution state. Each packet reserves one writable shell per Graph invocation.
The invocation index selects that shell. The original task ID locates its source
in the packet and identifies it for profiling. On relocated launches without
`args_dump`, the thread preparing each Graph initializes its own shell. For launches over the limit or with `args_dump`,
AICPU binds the shells eagerly before START.

Each Graph invocation has its own Tensor and argument pools. The ordinary
packet, overflow workspace and Graph materializer use the same word-based
reservations. Each kernel vector holds Tensor descriptor addresses followed
by Scalar values and any reserved predicate tail, rounded up to 64 bytes
with a minimum of one line. A failed reservation leaves the cursor unchanged.
The final cursor must match the plan before packet-end padding. During replay
AICPU rebinds each child's Tensors and inherited Scalars for this invocation.

Where argument copies are needed, the writer reserves all three at once.
Each copy has its own Tensor descriptors immediately before the vector.
The writer returns the device address of the first copied vector. The
dispatch writer uses the required absolute or relative reference. Each
nonempty Graph invocation's copy region begins on a 128-byte boundary.
Each nonempty copy occupies `T * sizeof(Tensor) + 8 * kernel_argument_words(T, S)`
bytes. Empty calls keep one line for the primary vector and require no copies.
The eight-byte prefetch hint holds a 32-bit byte distance and two 16-bit
counts for argument slots and descriptors. Only those hints saturate.
All reservations, copy strides and dispatch locations use the full counts.

At bind time Host resolves each active role's Kernel ID against the current
registration. An A5 Graph template in this launch contains an 8-byte header
and one 8-byte entry per active role, in task order. Repeated invocations
share these addresses and bind their own arguments. The recorded Graph and
the current ordinary tasks supply the IDs. The cached placement plan supplies
the schedule and binding positions. DFX can keep separate IDs for structural
checks. AICPU publishes the dispatch records only after validating the
template and binding the invocation.

A5 HBG uploads neither a kernel entry table nor a callable object table.
When a run selects a task for argument dumping, Host binds the widest active
signature, the output visibility mask and all active kernel IDs in that
task's dump record. AICPU captures the actual values at dispatch and
completion. Changing the dump level on a later run does not require
re-registering the callable.

Treat descriptors and argument words as read-only. Order writes to tensor
contents and indirect input tables before execution on the caller stream.

Eager execution and capture use the same layout. For a nonempty static run,
the Host appends `CalendarLaunch`, completion targets and bound Calendar rows
to the task image. This requires no Graph invocation, deferred row, predicate,
URMA domain, PGO sample, task timing, PMU, chip swimlane or argument dump.
Before START, AICPU initializes the writable GM control block and binds it to
the delivered rows and targets. This path submits no H2D or D2D copy for the
task image or Calendar, even above the RTS relocation limit.

For Graph invocations the packet holds the bound Calendar, Graph descriptors,
templates and outer task inputs. The first callback entering the affinity
filter restores the packet and initializes the GM control block while the
other callbacks arrive. When RTS relocates the arguments and a separate
order worker is available, the initializer can also validate the Graph
order and write entry boundaries before CPU selection. This work is
private to the invocation. All callbacks still report their CPU and
participate in admission and cleanup.

After admission the order worker can initialize the outer counters while
other workers assemble the initial lanes. The leader takes unclaimed
counter work before releasing the handshake partitions. Once the order
and counters are ready, the first Graph can bind its arguments and expand
in parallel with lane assembly. Publication waits for the required lane
segments. START also requires core discovery and the initial Graphs.
Each materializer owns its Graph's body counters.

Each outer task carries a 24-byte input, including its read-only completion
slot base. GM keeps a separate 128-byte atomic sector per task. AICPU
assembles dispatch records, execution rows and mutable waits there. Sampling,
task timing and PMU outputs also use GM. Packet and workspace bounds are
checked independently. This path needs no separate Calendar or scheduler
state upload.

Runs without packet support, Graph images that exceed the combined launch
size limit, and other ordinary runs needing mutable Calendar storage use
[separate publication](../../../../docs/design/native-hbg-resource-reset.md).
A caller-owned run can upload prerequisites once during prepare and restore
them by D2D on each execution, or copy them from pinned Host storage.
Replay uses the recorded bindings and current tensor contents. Each new run
executes Host orchestration and builds its own tasks, dependencies, arguments
and table addresses, even on a Calendar cache hit.

### Indirect input tables

When an outer task reads a tensor through a caller-owned argument table,
declare that read on the same `rt_submit_task` call. The kernel still receives
only its ordinary arguments. A table entry can refer to a nonempty DEVICE view
of an output created in this run, a tensor allocated by `alloc_tensors`, or
an external device tensor.

```cpp
// host_words belongs to the caller and outlives the orchestration callback.
const auto view = producer.get_ref(0).slice(0, 3, 10);
const simpler::hbg::IndirectTensorInput inputs[]{{view, host_words[0]}};
CoreTaskArgs args;
args.add_scalar(device_table_address);
rt_submit_task(kernels, args, inputs, 1);
```

Each read follows the dependency rules of `add_input`. In a manual scope,
provide the required edges with `set_dependencies`. Declare each reader,
including readers of aliases. The heap planner keeps the backing allocation
live through all of them. Readers can share a table word if they request the
same address. A conflicting request fails the bind. The overload is unavailable
inside an HBG Graph body.

The input descriptors need only survive submission. Keep the Host words
writable at stable addresses through prepare, including resource retries.
After a successful prepare, each word contains the final device address of the
view's first element. This includes the byte offset from `start_offset` exactly
once. An external buffer keeps its original base. Supply shapes and strides
separately if the kernel needs them.

The caller publishes the table to the device in stream order before launch
and keeps it valid through the last use. For ACL Graph replay, dedicate the
table to the recording or restore its contents before each replay. A new run
must declare its own inputs and use its own prepare result.

### Task completion

Predicated multi-block and MIX tasks share one verdict per task and launch
generation (derived from the lane's `START` lifecycle word). The first row to
reach the dispatch point after observing its inputs evaluates the operand and
publishes the result. Every other row uses that verdict after its own input and
rendezvous checks. On a false predicate each row skips its kernel and retires
with its ordinary completion protocol, so a dependent task can still observe
the full cohort's completion. The Host, AICPU, and AICore must agree on the
Calendar bootstrap protocol before START. Use executor artifacts from the same
runtime build.

After its output fence, a producer publishes its completion credit or registers deferred
work. Consumers use the counted dependency to enter the kernel. Deferred work contributes
its credit after settlement. MIX rendezvous, ordered group barriers and cluster-local
input sharing use their own synchronization paths.

The planner links counted producers only through true completion dependencies.
Each local chain records cumulative credits, task boundaries and sticky defer
bits. The Host checks the maximum chain width and the sum of the largest local
demands. When a 24-bit count or eight defer bits could saturate, admission
also checks the limiting quota in batches and splits only at task boundaries.
Fan-in groups and the run-wide Graph progress word have separate reservations.

At launch, the leading ordinary rows have zero prefixes. Each AICPU thread
advances its private cursor over skipped ranges using their chain summaries.
It relocates the claimed Graph and the ordinary rows through the next Graph
entry, including exit waits and inline waits on all replicas. The producer
and all its observers use the same physical slot and adjusted target.
`SyncAll` orders reuse without clearing credits or sticky bits. A new launch
resets every cursor. With profiling enabled, Graph materialization records
three elapsed device-counter durations within the materialization interval.
`prefix_ticks` covers prefix setup and skipped ranges after counter clearing.
`completion_relocate_ticks` covers the current Graph's chain bases, split-chain
members when needed, and the following ordinary ranges. `task_bind_ticks`
covers the Graph task loop and exit waits, including the per-task completion
targets, dispatches and argument copies. The interval also includes setup,
counter clearing and GraphExecution materialization outside these durations.

## SoC SRAM capacity

The CANN `aclrtCntNotify` resource leases 32-bit words in SoC SRAM. The device
accesses each word through three 32-bit MMIO aliases. SET writes or reads the
word. ADD issues one atomic increment per command. OR sets a mask of bits
atomically. ADD and OR have no return value. A consumer observes the resulting
word with a separate load from SET. The kernel output fence precedes either
completion command on the producer.

For ordinary Program runs, the first calendar preparation queries the
driver for the available CntNotify count `C`. The calendar requests exactly
`floor(3 * C / 4)` handles, independent of the slot directory size and the
first request. It leaves the remaining counters in the shared pool for SDK
events. With 2,047 available counters it creates and maps 1,535 handles.
The other 512 stay in the pool throughout preparation.

If the first request exceeds the grant, preparation fails before creating
any handles. The driver can overstate the local quota. If SDK creation
stops early at `A` handles due to quota exhaustion, the calendar applies
the same fraction to `A` and releases the excess before mapping. If the
reduced grant is too small or another SDK operation fails, preparation
publishes no table. The runtime releases any partial allocation and keeps
failed cleanup retryable.

Each fresh AICPU or AICore stream needs one counter for its first event.
The remaining counters are shared, so a successful calendar grant cannot
guarantee stream capacity. Before the first kernel launch, the runner records
a dedicated event on the AICore stream and then on the AICPU stream. This
acquires the SDK counters for a new exclusive pair, a replacement AICore
stream or the default single-slot pair. Reuse of an admitted pair adds no
records or Host waits. Program runs with a caller-provided stream check both
streams on each launch because the caller controls the stream lifetime.

A completed event can retain a counter after its stream is destroyed. If a
record fails for lack of counters, the runner releases idle completion,
caller-order and cross-run proof events, including those on old slot storage
retained by a result. It retries the failed record once if it released any
events. Active boundaries and pending waits stay intact.
The admission event has no waiters and is destroyed on success or failure.
If admission fails, the runner returns `NotStarted` before kernel submission
and releases any unpublished exclusive pair. Live streams can still hold
counters. Failed event destruction is retried before reuse or at close.

A successful grant stays fixed for the context lifetime. One word is reserved
for START/EXIT and every round can use all remaining business words for DONE,
fan-in and Graph-run progress. Further preparations share the immutable SET
address table, even while an earlier result retains its lease. Binding derives
ADD aliases from the aligned SET addresses and performs no physical allocation
or mapping. A request larger than the published grant fails bind with the
requested and granted counts. To query the quota again, close the Worker
and create and initialize a new Worker. Unchanged availability can yield
the same grant.

For example, with 18 available counters the grant is 13 words. Requests
of 4 then 13 or 13 then 4 share the same table. Five counters remain, enough
for two fresh stream pairs. A third concurrent pair needs a sixth counter
and is refused before launch. With 21 available counters the grant is 15,
leaving six for three pairs.

The native-run admission contract serializes these Program runs. A joined
successor queues the predecessor's whole-operator completion wait before its
own entry and AICore launch, including when using a caller-provided Stream.
Host preparation only binds addresses. Device initialization clears this round's
business words after that wait. The lifecycle word has fixed index zero and is
excluded from the business table regardless of this round's demand.

Independent Kernel preparations and captured/replayable calendars keep separate
leases; Program capture is unsupported. Active run and replay owners prevent
physical release. Close stops further acquisition and releases only unleased
resources; a failed release remains retryable. Device reset abandons old handles
without SDK release calls, and a new context explicitly reopens the cache.

Quota exhaustion in isolated preparations also fails bind before launch.
The cache immediately releases the failed pool's partial allocation and
retains any handles that could not be released for cleanup on retry or close.
The `complete SoC SRAM lease required` error reports `requested`, `received`
and `status`. Check the requested slot count and the SDK allocation error in
the preceding `scheduler notification acquire failed` message when diagnosing
quota exhaustion. The AICPU clears the calendar counters before it releases the lanes. The
last physical lane contributes one progress credit when it issues each
boundary. Each lane contributes another after its final work and boundary.
The supervisor also waits for all asynchronous registrations to settle.

One additional SoC SRAM SET slot carries START and EXIT for all workers in the
run. Each lane samples the previous lifecycle word, clears
`Handshake::retired_lifecycle` and both work-window endpoints, then orders
these stores and its identity before publishing `aicore_done`. A single
`dcci` writes back the startup report (and AICPU also clears
`retired_lifecycle` when invalidating a report whose startup markers remained
nonzero).

Each lane reuses that sample to compute the same next `START` as the AICPU.
It initializes its asynchronous registration scratch and SSBUF context with
`START + 1`. This keeps zero reserved for an absent writer even when `START`
wraps. Replaying the same Host image therefore refreshes the lane's registration
state without another SoC SRAM read. Writers and reservations are local to
the invocation. The lane checks the generation and group index on access and
the serial on each reservation. Generations can repeat after wraparound or a
lease change.

On normal completion in `Start`, each active lane derives its `EXIT` generation
from `START` (`launch_signal | AICORE_LIFECYCLE_EXIT_BIT`), clears its startup
handshake markers (`aicore_done`, `aicpu_ready`), writes any nonzero
`work_start_cycle` and `work_end_cycle` endpoints, and flushes `retired_lifecycle`
in a single `dcci(CACHELINE_OUT)` before polling `post_close_release`. Each
pre-start `Retire` lane echoes the observed EXIT word with cleared startup
markers in `retired_lifecycle`. AICPU releases only matching lanes and skips
steady-state GM invalidation writes when startup markers are already zero.
Non-calendar A5 HBG and A5 TMR keep the COND nonce handshake.

When `packet_calendar_offset` is nonzero, the lane takes its MIX initialization
flag and the device-latched scheduler timeout from the bootstrap descriptor.
The lane and AICPU use the same timeout conversion and default. The lane waits
for START before reading scheduler control or the RTS image. After acquiring
START it invalidates the data cache, binds the Calendar and prepares its
SSBUF context.

With a Calendar published in GM, an active lane can use discovery to prepare
its local SSBUF context from the launch shape and Host metadata. It invalidates
the data cache before this preparation. Until START, cached reads must stay
off every cache line the AICPU can update.

An ordinary GM Calendar with hardware barriers can stage an entire lane that
fits in one local window of at most twelve calls. The calls must have no
predicates, software input waits or wide MIX joins. For onboard tasks, all
four ordinary dispatch replicas share the task's argument vector
and the same descriptors in the packet. Every replica uses the same kernel
entry, completion credits and tensor buffers. A lane divides the logical cluster range into
four reader groups and stages only a replica on its own physical die.
A group on the other die, a partial window, Graph assembly, deferred work
or diagnostic collection retains the normal binding and replica selection.

A staged lane checks the header's worker count against its launch shape.
The supervisor already validates that same count against all discovered
workers before issuing START. Only after acquiring START can a lane
prefetch the first argument vector and issue the staged calls. This path
retains hardware synchronization, per-call completion and final exit waits.

Each AIV initializes its own SSBUF mailbox with the prior lifecycle word
before reporting. After acquiring START the AIC forwards it to both AIVs.
A changed mailbox prompts one read of the global lifecycle word. Only
that word admits the AIV. A late AIV that sees EXIT skips execution and
acknowledges exit in `Handshake::retired_lifecycle` unless discovery rejected it.
AIVs also read the global word every 64 polls in case discovery fails before
the relay. The two mailboxes occupy reserved space
before the private invocation contexts. Context offsets and the SoC SRAM
lease count stay unchanged.

After discovery and calendar initialization, the AICPU leader publishes the next
even generation with a direct store to SET. When argument dumps, chip swimlane and
incremental Core Swimlane capture are off, AICPU partitions skip supervisor sink polling
and unconditional `EXIT` broadcasts: after any Graph preparation finishes, each
partition retires directly on its lanes' coherent `Handshake::retired_lifecycle`
writes while monitoring `lane_error`, Graph preparation failures, and the
progress watchdog. Each deferred registration or settlement renews the full
no-progress budget. While other progress signals are quiet, the watchdog checks
completion credits every sixteenth of that budget. A retiring partition compares
the sum with the previous scan, initially zero at START. The supervisor polls
sinks and Graph boundaries directly. When it confirms new credits, it normally
uses the confirmed total as the next baseline. If a prior scan already saw
more than the previously confirmed total, some of the new credits may overlap
that scan. The supervisor then reads the table to distinguish work on the
newly completed sink from partial work on other sinks. A completion already
seen by the scan does not restart the timer when the direct poll catches up.

Only progress renews the budget. An unchanged scan leaves the deadline in place.
At the deadline the watchdog checks credits even if the next probe is not yet
due. On calendars with deferred tasks, both the supervisor and retiring
partitions recheck registrations and settlements before reporting a stall.
Either count can advance after the last poll without adding a DONE credit.
A change renews the budget at that check.
With prompt polling, a credit can take up to one probe interval to detect.
Actual detection time also depends on when the AICPU polls and scans the table.

A partition waiting for its peers before parallel URMA cleanup keeps monitoring
execution until all partitions arrive or the shared abort deadline expires.
Only the participant that records the first error in the shared header emits
the detailed failure diagnostic. A single participant claims responsibility for
aborting Graph preparation and broadcasting `EXIT`. A peer that has received all
its acknowledgements can return that error while the owner waits for the Graph
publication lock. Silent cores stay unreleased past the shared teardown deadline.
Runs with `args_dump`, chip swimlane or incremental Core Swimlane capture retain the supervisor and
explicit `EXIT` broadcast. If discovery fails, the AICPU first records
that EXIT generation for each worker without a validated register window.
For a Calendar in the packet, the Host clears `RuntimeSharedState::rejected_exit`
once per allocation. For a Calendar in GM, each publication clears
`PercounterControl::rejected_exit`. A rejected lane clears its matching slot
and withdraws `aicore_done` before returning, even if its first lifecycle
sample already shows EXIT. Missing windows still leave retirement unproved.
The lease outlives every worker using it. START and EXIT use CntNotify.
The supervisor or one-shot monitor observes the first lane error and requests
shutdown for the whole run. Hardware and simulated lanes check their dependency
first. After every 256 unsuccessful software polls they also sample EXIT.
A failed producer never publishes DONE, so its waiting consumers can then
retire without executing or publishing a completion. After START, AICPU keeps
the RTS packet alive until every reader acknowledges retirement. A timeout
records an error and the callback keeps waiting for outstanding readers.
A lane stuck inside a kernel or hardware barrier can require platform recovery.
On runtime-owned Program streams, the host matches the AICPU exception to the
submitted task and confirms the run's device result before aborting the
AICore stream. A matched notice stays pending while live readback cannot
confirm the run's result and the AICore boundary is outstanding. The
configured waits and the CANN operator watchdog still bound execution
when the result stays undecided or the run uses external streams.
Host abort propagation applies to runs on that stream pair without
physical completion proof. Explicit observation of a completed predecessor
uses the SDK verdict from its original streams.
The terminal retains a latched failure even if ready rows publish completion
during retirement. A failed run abandons pending completions. The runtime
retains their backing while it lacks proof that every worker has stopped.
An aborted lane can leave its active profiling buffer unpublished.

## Completion and defer

One SoC SRAM word holds a 24-bit completion count and up to eight sticky defer
bits. Tasks can share the count when the Host can prove their completions advance
in order. A task that may defer uses its own sticky defer bit within
the slot. The Host reserves a GM completion record for each block and role of
a task that may defer.

1. After the output barrier, an execution with no registered signal issues a
   DONE ADD in SoC SRAM. A barrier-only row publishes completion through its
   hardware barrier. The scheduler can take the DONE ADD path after observing
   that a single monotonic counter wait is already satisfied. A final AIV
   dispatch can keep one exclusive URMA request on the issuing lane as
   described below. Other pending executions publish one record in GM and
   set their task's defer bit in SoC SRAM.
2. A successor reads the DONE word in SRAM. It checks the count first. If the
   count is short and the task's defer bit is set, it visits the task's
   registration records in GM and can claim any unowned record with a CAS.
3. The owner alone polls the signals in that record. Once all of them are
   satisfied, it issues one DONE ADD for the producing block and role.
4. The remaining successors observe the DONE threshold and can proceed. A
   phase exit services registrations for tasks without a polling successor in
   that phase.

Dependencies within a phase use the same completion protocol regardless of
Graph membership. At a phase boundary, all lanes participate in the hardware
SyncAll after their business rows and assigned deferred-completion waits.
Cross-phase dependencies are ordered by that rendezvous, not by Graph shell
counters. For a calendar containing Graphs, the supervisor observes a
separate progress counter with one credit per boundary and one per retired
lane. A single Graph with no boundaries still owes one credit per lane.
The supervisor also waits for all registered deferred completions to settle.
When supervision is enabled, ordinary calendars use sink-completion observation.

The scheduler waits for dependency completion and orders kernel entry after
observing DONE. A MIX leader can use the barrier before its SSBUF release to
order its own entry. Its followers order their own release observations at
entry. A5sim orders handoffs between different core groups using its software
barriers, DONE waits, and local MIX joins. For unpredicated rows, the scheduler
validates the callable and resolves the optional timing slot from the dispatch
metadata during binding, before waiting for task inputs.
Each kernel is responsible for the cache lines it reads through cached scalar
loads. Before reading data written by another execution agent, the kernel must
invalidate the affected lines and wait for that maintenance to finish. This
includes data at a reused GM address. A kernel that knows the input range can
use `DCCI SINGLE_CACHE_LINE` for those lines, followed by a `DSB`. The scheduler
maintains the cache for its own control data reads.

Each lane's invocation context contains an SSBUF marker for access to its
registration scratch. The kernel sets the marker before validating the deferred
registration context. After the output fence, the scheduler checks the GM
registration only when the marker is set and clears it on a successful check.

A single predecessor can have multiple registrations when different blocks or
roles defer. Each registration has its own owner and can contain up to 64
signals.

For an ordinary deferred task with one AIV role and at most 64 blocks,
the Host assigns one slot per block at the end of the completion array.
Each block publishes its bit once after writing back the record. Adding
distinct powers of two to the publication word cannot carry into another
bit. Blocks without pending conditions leave their bits clear. An observer
orders each fresh nonempty snapshot with a DSB before reading slot data.
It starts at a lane-dependent position and scans the remaining bits before
refreshing the snapshot. The observer still claims each record with a CAS.

Graph body tasks, multiple roles, AIC tasks and wider launches use linked
records allocated from the front of the same array. In mixed runs the list
cursor stops before the reserved slots. The supervisor counts only actual
registrations and settlements. Each launch clears the publication words
and counts, including on a calendar cache hit.

During Host publication, the calendar fills `PercounterControl::urma` with the
run's URMA domain bindings. The table is empty when the run has no URMA domains.
After all AICores prove retirement, the active AICPU threads partition and
validate/repair the stopped URMA queue rows in parallel before the finalizer
merges their results and writes the report at `PercounterControl::urma_report_address`.
The finalizer flushes the verdict before setting the report's `published` flag.

The sending AIV reserves every target of a URMA request before posting its
first WQE. Each target identifies the domain, the physical queue row, and the
cumulative SQ basic-block and CQ entry counts. For `PER_PEER`, the row is
`peer * rows_per_peer + session.qpIdxBase + jetty`. The calendar
saves the submitting AIV with the group, so a successor on another core can
check exactly those rows. On shared rows observers take a claim while checking CQEs
and advancing the SQ tail, CQ tail and CQ doorbell. A later target may retire
first. When the earlier observer finds its target already reached, it leaves
the queue counters in place and publishes its own completion credit.

Within a registration, consecutive pending URMA targets for the same
workspace and physical row share one row claim. The observer checks each
target against the locally verified SQ and CQ tails. It publishes the
verified prefix once before releasing the row, even if a later check fails.
The first missing CQE stays pending for this claim, even if hardware
completes it during the scan. Later targets still undergo consistency
checks, but only targets independent of that CQE can advance. The next
claim reads the slot afresh. Targets retired before the claim use the
existing tail checks because their slots may already have been reused.
Other rows and engines can still make progress, and a single remaining
URMA target can use the usual probe.

The Host leaves paced counter polling off for waits on producers that may
defer. During a direct dependency wait or a non-summarized follower wait,
a lane can probe the first missing CQE when its owned record has only one
pending URMA condition left. A direct wait processes one input at a time.
Fused helpers keep checking the shared threshold without a probe.
On shared rows the probe is read-only. After a failed lock attempt the lane checks the
row owner before retrying. The lane periodically checks the CQ tail in case
another observer has already retired and reused the slot, and revisits the
registration records so other records can progress. A paired follower checks the
local release before each probe.

An AIV task qualifies for exclusive observation only when each vector
worker it uses has a single deferred execution row in the phase. A second
row disqualifies both tasks, even when ordered by a wait or barrier.
A phase exit drains deferred sinks before SyncAll. The selected plan
retains the eligibility bit with each local task. The Host counts all
uses of the plan when setting up URMA domains. Graph owners propagate
both defer bits when writing execution records.
Only a single URMA condition covering one outstanding CQE can use the
exclusive probe. The sealed registration supplies the CQE sequence. The
observer compares it with the CQ tail and checks the published SQ head
against the registered block target. The issuing AIV can still hold the
submission counter in its cache. The observer records the target and outstanding SQ span
on the physical row before polling. It checks the CQE owner bit, status
and final SQ block, then fences the doorbell and SQ tail before publishing
the CQ tail to the external tail reader. A second fence covers the CQ tail
and any timing sample before DONE. The observer clears the intent after
DONE, before publishing settlement and arriving at SyncAll.

A final AIV dispatch can retire its single exclusive URMA request on the
issuing lane. This requires a DONE command, no completion barrier, no
exit waits and no Graph retirement credits. The kernel has returned and
no other dispatch needs this lane. An input-only capture still runs its
return boundary before polling. Output capture rejects deferred submission
before the kernel posts work.

At seal, the lane validates the token and live queue state, arms the
exclusive recovery intent and releases its registration scratch. It keeps
the probe local to this row without publishing a shared record or defer
bit. Both local and shared requests increment `async_registered` at seal
and `async_settled` after successful retirement. This lets both watchdogs
observe progress. In a list-only calendar, the local request consumes
its reserved index without linking it into the list.
The lane polls until completion, error or a supervisor exit request.
A valid CQE advances the queue tails before one DONE contribution. A CQE
error leaves the recovery intent armed. EXIT while pending clears the
intent without writing any tails, so shutdown can drain the posted prefix.
Neither failure path contributes DONE. Calendar training records the
kernel end and communication completion separately.

An observer with a pending exclusive probe skips up to two opportunities
to claim an unowned bitmap record. An idle lane can take it immediately.
The allowance starts when an idle probe becomes active. Switching between
pending records does not renew it. This bounds the delay when only one
observer can advance the task.

When a different pending group takes over the probe, the observer clears
and fences the displaced row's intent. The original group stays claimed.
Its next visit checks the current queue targets again and may use the
locked path if a later post has advanced them. A busy row or an immediately
ready group leaves the current probe and its intent intact. If a direct
or follower wait aborts while that probe is still pending, it clears the
intent without publishing a completion credit. Shutdown can then inspect
the full posted prefix, including any later submissions.

After core retirement a nonzero exclusive span identifies an interrupted
probe. The drain bounds each tail to its old or armed position and verifies
the armed CQE against the saved target. It also verifies any later posted
prefix before replaying the absolute writes in doorbell, SQ tail, CQ tail
order. It replays the doorbell without reading its value, even when both
tails wrap to zero. It refuses repair if the armed CQE may have been
overwritten. Inconsistent counters for a later post on a verified row
report `invalid-queue` and leave the intent intact.
The run flag alone never authorizes repair of a row.

For an independent multi-block consumer with multiple predecessors, the Host
can assign the dependency checks to distinct consumer lanes. Each assigned lane
must be able to reach the consumer's wait without relying on other consumer rows
to execute. A lane with multiple assignments visits its pending predecessors
in turn. Each completed predecessor contributes once to a shared SoC SRAM
counter. The rest of the consumer lanes only wait for that counter. MIX and
synchronized SPMD retain their per-block entry protocol and dependency checks.

The Host can omit a wait when the calendar proves that the lane has already
observed the required completion, including through a retained dependency.
The Host emits input descriptors only for tasks with at least one row that
reads them.
Within a cluster, eligible consumer blocks can share an input-ready observation
through SSBUF. The lane assigned to service a deferred producer continues to
poll it directly.

A phase can fuse the DONE counts of independent producers that have one common
remaining consumer. Each producer
keeps its own defer bit and a lane that can service its registrations. The
consumer waits for the combined count. Wide groups use a bounded,
cluster-dependent interval between unsuccessful reads to reduce contention
when many lanes poll the same SoC SRAM counter. A helper checks promptly when
at most two credits remain or its producer has published a defer bit.
The Host proves fusion eligibility while planning and reuses the result on
cache hits. The independence check has a phase-wide edge budget. Groups
without a completed proof use ordinary fan-in.

## Online PGO and tracing

Online Calendar PGO is enabled by default. For temporary DFX investigation of
cache growth, construct an A5 HBG Worker with `disable_pgo=True`.

```python
from simpler import Worker, WorkerSpec

worker = Worker(WorkerSpec(2, device_id=0), platform="a5", runtime="host_build_graph", disable_pgo=True)
worker.init()
```

The setting also applies to the chip children of an L3 Worker. With
`disable_pgo=True`, the runtime skips both Calendar caches, sampling, and
plan publication. Within a single bind, calls to the same recorded Graph
template share one static plan even if their `calendar_hash` values differ.
Each call keeps its own arguments, outer dependencies, and completion state.
The next bind builds fresh plans.

L2 and L3 workers can also disable PGO for individual chip callables at
registration. Leave Worker-level PGO enabled to use PGO for Decode and static
calendars for Prefill in the same Worker.

```python
from simpler import Worker, WorkerSpec

mixed_worker = Worker(WorkerSpec(2, device_id=0), platform="a5", runtime="host_build_graph")
prefill = mixed_worker.register(prefill_callable, disable_pgo=True)
decode = mixed_worker.register(decode_callable)
mixed_worker.init()
```

The choice is fixed for each registration and contributes to its callable
identity. Registrations of the same callable share its device image across PGO
settings. Worker-level `disable_pgo=True` disables PGO for every registration.
A runtime without per-callable support rejects the opt-out during native
registration.

With caching enabled, all three `CallConfig.calendar_pgo_mode` settings look up
the same outer and sub-Graph plans. A hit reuses the published plan. An
in-flight training run lends its initial plan without starting another sample.
Concurrent misses for the same outer hash recheck the cache after waiting
for the first builder. Other outer hashes can build independently.
The mode determines what happens on a miss in each scope.

| Mode | Outer miss | Sub-Graph miss |
| ---- | ---------- | -------------- |
| `0` / `"default"` | Train and cache | Train and cache |
| `1` / `"graph_only"` | Cache the static plan | Train and cache |
| `2` / `"disabled"` | Cache the static plan | Cache the static plan |

On A5 and a5sim, call [`rt_set_outer_calendar_hash(uint64_t)`](../../../../docs/zh-cn/design/hbg-outer-calendar-hash.md)
once before the top-level C++ entry returns. This is required in all three
training modes unless the Worker or registration sets `disable_pgo=True`.
Zero is a valid bucket. A missing key fails the bind. Repeated declarations
and declarations inside Graph bodies fail orchestration. A retained plan
keeps its key across resource retries.

A scope with training disabled publishes its static plan during binding.
For example, run a callable with `"disabled"` and then `"default"` with the
same buckets. Both scopes reuse the static plans without sampling or training
as long as the entries remain cached. To train a fresh plan, use a new bucket
for that scope.

The first run of a cold bucket executes a calendar generated from the submitted
DAG and execution shapes. When training is enabled, sampled rows record
kernel start, output barrier completion, defer registration, and defer
settlement. These samples distinguish physical lane occupancy from logical
completion.

On A5 hardware, Program and runner-managed Kernel executions share one
feedback path, including when diagnostics are enabled. A sampled run reserves
a private device buffer and a pinned Host buffer. The entry stream clears
the device region before either launch stream can write to it. AICore writes
the selected timing rows. The last successful AICPU callback commits the
sample header after any required run result. Neither the header nor the rows
share storage with the next execution's scheduler state.

After physical retirement the runner hands the sample to its reader thread.
One asynchronous copy on a dedicated stream transfers the header and all rows.
Once that stream has drained, the reader releases the device buffer. A second
thread scores the Host snapshot and releases the Host buffer. The runner
limits outstanding samples by its execution capacity. If a reservation fails,
the run uses its initial plan and a later invocation may retry. A failed read
or an uncommitted header cannot publish a trained plan.

When pinned memory runs out, the runner can reclaim idle Host snapshots
without waiting for the reader or trainer. A pending stream drain retains
both buffers. The run's `reported_bytes` includes the usable capacity of the
leased device block, even when the current sample uses only part of it.
The workspace budget excludes this separately allocated device memory.

Waiting for a result does not wait for training. A bind during training can
log `REUSE` before the eventual `STORE` and `HIT`. The application still
receives execution errors and requested diagnostics through their usual paths.
Caller-owned preparation, including capture, never requests a new sample. It
selects a plan at bind time. Replay keeps that plan even if training publishes
another plan later. The simulator runs feedback inline.

The Host compares the sampled placement with up to ten placement variants
and can then refine vector lanes using the measured start times. The variants
cover submission order, wait-aware priority, backfill, vector batches and
independent MIX blocks. Backfill can fill an idle interval with ready work of
the same resource class while preserving the selected task's estimated start
and placements.

For a barrier-eligible full-width 1C2V task without `sync_start` or deferred
completion, the `mix_blocks` candidate places each block on the earliest
available cluster. A cluster can run multiple blocks while another is busy.
Each block keeps its local MIX join. The Host derives waits and barriers from
the resulting layout and selects the candidate only if it lowers the protocol
score. Cross-phase placement also considers this candidate.

For phases containing synchronized MIX tasks (`sync_start`), both
intra-phase training and cross-phase placement restrict candidates to the
whole-wave `submission` placement (retaining the cold placement if rejected),
reserve full-width synchronized MIX starts from their true dependency-ready
time (without side-branch delay) ahead of competing waves whose occupancy would
delay them while allowing shorter ready waves from other classes that fit
before the reserved start to fill idle gaps, and check last completion,
aggregate start and completion progress, individual regressions, and
delayed-cohort ready-to-start wait (measured from producer completion) against
the cold baseline in cycle units. Extra lane wait counts against a candidate
only when that synchronized cohort starts or completes later. The evaluator
replays lane and wait events,
including periodic DONE probes, fused producer counts, completion, and lane
retirement. It uses the latest ready block and the measured duration from the
latest kernel entry of each cooperative cohort. Both `outer` and `graph_bucket`
cache events log the selected `variant`.

Each chip owns two independent LRU maps per Callable registration.

- `outer_calendars[outer_calendar_hash]` holds at most 128 `OuterCalendarPlan` entries.
  One plan stores the ordinary task IDs, dependency folds, contiguous lane
  sources and Graph slots. Each slot identifies the invocation and shell and
  describes the preceding ordinary rows. The tail follows the last slot.
  Pure Graph submissions need no outer samples.
- `graph_plans[{config_id, calendar_hash}]` holds at most 512 `GraphCalendarPlan`
  entries. The Config registry uses Graph ID, Config type, hash and equality
  to distinguish colliding configurations. Every A5 `rt_submit_graph` supplies
  a bucket in `GraphSubmitOptions`. A new Graph bucket leaves the outer
  plan and other Graph buckets intact.

The Host runs orchestration on every invocation. It pins each selected plan
under the cache lock and assembles outside the lock. A miss partitions only
the affected scope. Phase objects exist during construction and training.
The published rows carry their MIX joins, barrier schedule, polling and
completion rules. The last invocation of a repeated bucket supplies its
sample. Other calls can borrow the complete cold plan during training
(`REUSE`). Feedback must still own its training token and registration to
publish. Eviction drops the lookup reference. In-flight readers retain
their selected rows. When training moves resource arrays to a new outer plan,
their bytes transfer from training to encoded storage without increasing
live or peak storage. Each chip can optimize ordinary placement within
its own dependency windows.

For both outer and Graph `STORE` records, `training_us` starts after sample
readback and cost extraction. It includes scoring and final encoding of the
selected plan and stops before taking the publication lock. A static
Graph-only skeleton has no training work and reports zero.

The outer calendar stores the complete execution order, the mapping from
invocation ranks to spans and the resource totals for ordinary spans. It
validates their relative dispatch, wait and extra offsets before publication.
The existing submission checks also collect Graph shell IDs, compare ordinary
task shapes and count argument copy bytes. With structural DFX disabled, an
outer HIT or REUSE skips top-level `TaskInput` construction and fold replay,
even if a Graph bucket misses. The Host reads producer IDs only when building
the corresponding plan or checking structural DFX. An outer miss does not
cause another read of a cached Graph's dependencies. Device-side Graph
materialization still loads its own topology. The plan retains kernel task IDs in their
original order and the folded sink list for ordinary-only calendars. Binding
reads current arguments and resolves the registered entries for those IDs.

The Host combines the cached totals with one contribution per distinct Graph plan,
scaling additive demands by the number of uses. It assigns each lane a
contiguous output interval before the AICPU starts assembling rows.
Concurrent binds lease separate scratch buffers and release all plan
references on return. Only sampled binds retain timing offsets for feedback. The
Host links repeated selections of each Graph plan during lookup and uploads
each source once. The chosen combination, final offsets, notification leases
and writable outputs belong to the current call. PMU and sampling use their
own diagnostic tables without changing the selected plans.

The Host reserves a private output interval and argument copy area per
invocation. Each selected plan contributes one read-only table of local tasks,
waits and exits. The AICPU owner uses the body base and local task index to
write the final dispatch replicas, predicate metadata and waits. It advances
the argument cursor using the actual task payload and checks the final size
before publishing the instance. Graph counters and dispatch outputs occupy
device workspace outside the Host upload. Ordinary dispatches are staged
compactly and copied into their final replica positions during startup.

The Host checks topology, ordinary task mappings, shell positions, and the
task and row counts of each selected Graph. As it binds each Graph task,
the AICPU checks its roles, row count, predicate, synchronization and defer
flags, and timing slot. A mismatch prevents publication of the invocation.
Inline-completed tasks retain their original IDs. A caller must still keep
the DAG and kernel contract consistent within a bucket.

Setting `SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` (default `0` / unset) enables
outer and sub-Graph structure verification in all three modes when caching
is enabled. Graph Config body invariance is checked even when the Worker or
Callable bypasses the cache.
A pending training entry retains its immutable reference until publication
or rollback. A rejected bind leaves the pending entry intact.
Cold binds with DFX record exact reference structures (covering
cluster count, task counts, Graph invocation and shell positions, active kernel IDs,
block/subtask counts, sync/predicate/defer/anchor flags, task timing slots,
sub-Graph Tensor and Scalar counts, and dependencies before folding),
and warm hits report the first mismatching task and field and fail bind without
corrupting the cached plan. Buckets for the same Config share an immutable
reference. Both the initial lookup and the recheck after waiting for a builder
pin the selected Graph plan and its own reference together. A sibling bucket
cannot supply a missing reference. Hitting an entry created while
`SIMPLER_HBG_CALENDAR_DFX_ENABLE=0` after enabling DFX fails bind with an
explicit missing-reference diagnostic. When `SIMPLER_HBG_CALENDAR_DFX_ENABLE` is
unset or `0`, zero reference structures are built or compared.

Calendar cache diagnostics label each `MISS`, `REUSE`, `HIT`, and `STORE` as
`kind=outer` or `kind=graph_bucket`. The `key` field identifies the lookup key
in logs. `REUSE` denotes an in-flight initial plan. `STORE` records publication
of a trained plan or a `"default"` pure-Graph outer skeleton. A static
miss in a scope with training disabled publishes immediately, so the next
lookup can log `HIT` without an intervening `STORE`. When a cold Graph needs
training but feedback is disabled, repeated uses share one unpublished plan
within the bind. Each use logs `MISS` because no training entry exists.

Chip Swimlane is a separate diagnostic stream. It can display actual kernel runs
and scheduler events for all invocations, including the rows for which online
PGO did not request samples.

Tasks tagged with `CoreTaskArgs::set_task_timing_slot` record kernel start and
return with Chip Swimlane disabled. For each slot, the AICPU merges the earliest
start and latest return across retired lanes. Tasks in Graph bodies contribute
their own tags. Repeated tags produce one window on the device phase timeline.

## Offline costs for the initial outer calendar

After submitting the last ordinary task in the A5 Host orchestration callback,
call `rt_calendar_cost_profile()`. Save the returned `graph_signature` with
your measured costs outside the callable image. The returned `task_cycles`
vector starts with one entry per submitted task, indexed by
`TaskId::local_id()`. Replace the default ones with positive cycle estimates
per block and active role. Each block and role of a task uses the same
estimate. Keep entries for inline tasks so later task IDs still line up.

On a later run, submit the current tasks and then pass the saved profile
through `orchestration_api.h` before returning from the callback.

```cpp
simpler::hbg::CalendarCostProfile costs{saved_signature, measured_cycles};
costs.stable_mix_blocks = true;  // Keep eligible full synchronized MIX blocks on their clusters.
costs.fill_wait_gaps = true;     // Permit ready work to fill idle intervals. Defaults to false.
bool accepted = rt_set_calendar_costs(costs);
```

The setter copies matching costs. A zero cost, wrong length or mismatched
signature returns false and restores normal placement. The signature covers
the callable image, task order, completion dependencies, resource recipients
and their distinct predecessors, kernel IDs, block counts, active masks,
execution attributes, tensor geometry and cluster count. Addresses and scalar values
stay local to the current bind. Explicit Graph submissions and recording
callbacks return an empty profile and decline offline costs.
Gap filling uses the same 20,000-cycle priority window as online backfill.
An `A5 calendar: OFFLINE` INFO log reports the signature, row count and
placement options when the Host builds a plan from these costs.

For a phase with resource dependencies, the Host replays the encoded offline
plan before it can run or enter the cache. If the replay cannot prove local
progress, the Host tries ordinary cold placement with its own checks.
A cache hit reuses the verified plan without repeating the replay.

An accepted profile only affects initial placement on a cache miss or when
`disable_pgo=True`. A cached plan or an in-progress training seed takes
precedence. Online PGO still samples the initial plan and can replace it.
Use a new `outer_calendar_hash` to try another profile with caching enabled.
