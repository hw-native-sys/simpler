# A5 Host Build Graph calendar scheduler

The Host places each kernel block and role on an AICore and uploads a calendar
for each physical lane. A lane executes its rows in order. Ordinary tasks and
Graph invocations can appear in the same submission. The Host partitions the
outer DAG into phases and inserts `SyncAll` control rows at Graph boundaries.

## Image and execution

| Storage | Contents and operations |
| ------- | ----------------------- |
| GM | Host-uploaded compact source ranges with uniform-stride dispatch replicas and startup row prefixes up to the first post-START Graph entry boundary, device-streamed remaining lane row segments, per-cluster Graph-ready sectors, dependency descriptors, and per-core coherent `Handshake::retired_lifecycle` exit acknowledgements. Non-leader AICPU threads overlap counter reset, startup-prefix staging and any Phase-0 Graph materialization with leader startup and topology configuration before START, and all AICPU threads stream remaining lane row segments and Graph materializations in phase order while lanes run. |
| SSBUF | Per-cluster rendezvous tokens for MIX roles and eligible blocks of the same consumer, and the block context read by each kernel. |
| SoC SRAM | Run-wide START and EXIT, logical DONE counts, defer indicators, and Graph-run progress credits. |
| SPR | Fallback per-core quiescence acknowledgement through each core's `COND` nonce on non-calendar runs or TMR. |

Several invocations can share a Graph's read-only source rows. All phases in an
image share one dispatch replica stride so the Host uploads only the compact
source image (embedding pre-resolved startup row prefixes up to the first
post-START Graph entry boundary using replica-zero offsets), while each lane
selects its reader-group replica at entry. Only inter-phase transitions carry
`SyncAll` control rows: an initial Graph at Phase 0 is materialized before START
without a pre-entry barrier, and a final Graph phase settles unobserved deferred
records at lane exit without a trailing barrier. Non-leader AICPU threads
overlap notification counter reset, per-cluster readiness reset, startup-prefix
staging and any Phase-0 Graph materialization with leader handshake setup and
topology configuration; once the startup prefix and any Phase-0 Graph are ready,
the leader publishes START immediately and all AICPU threads stream subsequent
lane row segments and Graph materializations in phase execution order
concurrently with AICore execution. Each physical cluster polls its own 128-byte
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
The Host caches independent placements by outer DAG
signature and collective placements by signature and participant group ID.
Collective choices never replace the independent placement.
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

Each phase uses the same placement, completion barrier, and input wait
planning as a single-phase calendar. The Host folds dependency-only Graph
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

### Task completion

After its output fence, a producer publishes its completion credit or registers deferred
work. Consumers use the counted dependency to enter the kernel. Deferred work contributes
its credit after settlement. MIX rendezvous, ordered group barriers and cluster-local
input sharing use their own synchronization paths.

## SoC SRAM capacity

The CANN `aclrtCntNotify` resource leases 32-bit words in SoC SRAM. The device
accesses each word through three 32-bit MMIO aliases. SET writes or reads the
word. ADD issues one atomic increment per command. OR sets a mask of bits
atomically. ADD and OR have no return value. A consumer observes the resulting
word with a separate load from SET. The kernel output fence precedes either
completion command on the producer.

The Host leases all required SoC SRAM words for DONE, fan-in and Graph-run progress. Quota exhaustion fails bind before launch. This makes the
counter demand visible at the point of failure so it can be investigated.
The `complete SoC SRAM lease required` error reports `requested`, `received`
and `status`. Check the requested slot count and the SDK allocation error in
the preceding `scheduler notification acquire failed` message when diagnosing
quota exhaustion. For `0-Graph` calendars the AICPU clears all calendar counters
before releasing the lanes; for calendars with Graph invocations each counter
belongs to the phase that first allocates it and is cleared at most once per run
(deferred slots may remain un-cleared if a run stops before binding that
invocation). Counters first
allocated by ordinary phases (including trailing phases) or any phase-0
`initial_graph_invocation` are cleared upfront in `HEAD` alongside
`progress_notify`, while counters first allocated by deferred Graph invocations
are cleared and drained via per-slot SET readback plus read/write barriers
inside `calendar_graph_prepare_step` before publishing `MATERIALIZED`. Later phases (including subsequent Graphs or trailing ordinary
phases) that reuse an earlier completion chain preserve its accumulated target
and sticky defer bits without clearing it again. The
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

On normal completion in `Start`, each active lane derives its `EXIT` generation
from `START` (`launch_signal | AICORE_LIFECYCLE_EXIT_BIT`), clears its startup
handshake markers (`aicore_done`, `aicpu_ready`), writes any nonzero
`work_start_cycle` and `work_end_cycle` endpoints, and flushes `retired_lifecycle`
in a single `dcci(CACHELINE_OUT)` before polling `post_close_release`. Each
pre-start `Retire` lane echoes the observed EXIT word with cleared startup
markers in `retired_lifecycle`. AICPU releases only matching lanes and skips
steady-state GM invalidation writes when startup markers are already zero.
Rejected lanes acknowledge via `rejected_exit_` and withdraw their own
`aicore_done` before returning. Non-calendar A5 HBG and A5 TMR keep the COND
nonce handshake.
After reporting, an active A5 lane can use the discovery interval to prepare
its local SSBUF context from the launch shape and Host metadata. It invalidates
the data cache before this preparation. Until START, cached reads must stay
off every cache line the AICPU can update.

An ordinary calendar with hardware barriers can stage an entire lane that
fits in one local window of at most twelve calls. The calls must have no
predicates, software input waits or wide MIX joins. The Host binds
all four ordinary dispatch replicas to equivalent read-only argument slots
and descriptors. Every replica uses the same kernel entry, completion
credits and tensor buffers. A lane divides the logical cluster range into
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
even generation with a direct store to SET. When diagnostic dumps and chip
swimlane collection are disabled, AICPU partitions skip supervisor sink polling
and unconditional `EXIT` broadcasts: after any Graph preparation finishes, each
partition retires directly on its lanes' coherent `Handshake::retired_lifecycle`
writes while monitoring `lane_error`, Graph preparation failures, and the
progress watchdog. Each deferred registration or settlement renews the full
no-progress budget. While other progress signals are quiet, the watchdog checks
completion credits every sixteenth of that budget. On phased Graph
calendars the scan covers `HEAD` counters, `progress_notify`, and deferred
Graph invocations whose `prep_state` has reached `MATERIALIZED`, skipping
unmaterialized deferred slots that have not yet been cleared. A retiring partition compares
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
Runs with `args_dump` or chip swimlane enabled retain the supervisor and
explicit `EXIT` broadcast. If discovery fails, the AICPU first records
that EXIT generation for each worker without a validated register window. The Host
upload clears these per-worker slots before launch. A late worker that first
samples the current EXIT can acknowledge its matching slot and return. The
run still reports incomplete retirement for those missing windows.
The lease outlives every worker using it. START and EXIT use CntNotify.
The supervisor or one-shot monitor observes the first lane error and requests
shutdown for the whole run. On hardware, calendar dependency waits observe only
their dependencies. Lanes sample EXIT in diagnostic waits and on abort. On
runtime-owned Program streams, the host matches the AICPU exception to the
submitted task and confirms the run's device result before aborting the
AICore stream. A matched notice stays pending while live readback cannot
confirm the run's result and the AICore boundary is outstanding. The
configured waits and the CANN operator watchdog still bound execution
when the result stays undecided or the run uses external streams.
Host abort propagation applies to runs on that stream pair without
physical completion proof. Explicit observation of a completed predecessor
uses the SDK verdict from its original streams.
Simulated cores sample EXIT cooperatively because they are host threads.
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
   that a single monotonic counter wait is already satisfied. A pending
   deferred execution publishes one record in GM and sets its task's defer bit
   in SoC SRAM.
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

During Host publication, the calendar fills `PercounterControl::urma` with the
run's URMA domain bindings. The table is empty when the run has no URMA domains.
After all AICores prove retirement, the active AICPU threads partition and
validate/repair the stopped URMA queue rows in parallel before the finalizer
merges and publishes `PercounterControl::urma_drain`.

The sending AIV reserves every target of a URMA request before posting its
first WQE. Each target identifies the domain, the physical queue row, and the
cumulative SQ basic-block and CQ entry counts. For `PER_PEER`, the row is
`peer * rows_per_peer + session.qpIdxBase + jetty`. The calendar
saves the submitting AIV with the group, so a successor on another core can
check exactly those rows. Observers take a per-row claim while checking CQEs
and advancing the SQ tail, CQ tail and CQ doorbell. A later target may retire
first. When the earlier observer finds its target already reached, it leaves
the queue counters in place and publishes its own completion credit.

The Host leaves paced counter polling off for waits on producers that may
defer. During a direct dependency wait or a non-summarized follower wait,
a lane can probe the first missing CQE when its owned record has only one
pending URMA condition left. A direct wait processes one input at a time.
Fused helpers keep checking the shared threshold without a probe.
The probe is read-only. After a failed lock attempt the lane checks the
row owner before retrying. The lane periodically checks the CQ tail in case
another observer has already retired and reused the slot, and revisits the
registration list so other records can progress. Only the locked prefix
check authorizes a completion credit. A paired follower still checks the
local release before each probe.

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
from simpler import Worker

worker = Worker(level=2, platform="a5", runtime="host_build_graph", device_id=0, disable_pgo=True)
worker.init()
```

The setting also applies to the chip children of an L3 Worker. The Worker
builds static calendars for each invocation and bypasses Calendar PGO cache
lookups, training samples, and plan publication. The Callable still retains
Graph Config values and their recorded task structures for validation across
binds. That state can grow when requests introduce new Graph Configs.

L2 and L3 workers can also disable PGO for individual chip callables at
registration. Leave Worker-level PGO enabled to use PGO for Decode and static
calendars for Prefill in the same Worker.

```python
from simpler import Worker

mixed_worker = Worker(level=2, platform="a5", runtime="host_build_graph", device_id=0)
prefill = mixed_worker.register(prefill_callable, disable_pgo=True)
decode = mixed_worker.register(decode_callable)
mixed_worker.init()
```

The choice is fixed for each registration and contributes to its callable
identity. Registrations of the same callable share its device image across PGO
settings. Worker-level `disable_pgo=True` disables PGO for every registration.
Both settings preserve Graph Config structure validation. A runtime without
per-callable support rejects the opt-out during native registration.

When Worker-level and per-callable PGO are enabled, `CallConfig.calendar_pgo_mode` controls
per-dispatch Calendar caching and PGO:

- `0` / `"default"`: cache and PGO-train both Graph phases and ordinary phases.
- `1` / `"graph_only"`: keep Graph phase caching (`graph_bucket` / `graph_args`)
  and PGO training active, while ordinary phases skip `outer_signatures`, phase
  placement, plan cache access, device sampling, and background PGO training.
  Once all Graph phases hit, PGO-sampling-triggered diagnostic overhead is
  eliminated even when outer ordinary tasks or arguments change every
  invocation; independent diagnostics (such as PMU, task timing, profiling, or
  args dump) and lane eligibility still determine whether AICore executes
  `PlainCalls`.
- `2` / `"disabled"`: build static calendars without cache lookup, sampling, or
  PGO training for all phases. Graph Config structure validation remains active.

The first run of a shape executes a calendar generated from the submitted DAG
and execution shapes. Sampled rows record kernel start, output barrier
completion, defer registration and defer settlement. These samples distinguish
physical lane occupancy from logical completion.

The Host scores the sampled placement and up to nine candidate calendars. The
candidates cover submission order, wait-aware priority, backfill, and vector
placement variants. Backfill can fill an idle interval with ready work of the
same resource class while preserving the selected task's estimated start and
placements. The evaluator replays lane and wait events, including periodic
DONE probes, fused producer counts, completion and lane retirement. It uses
the latest ready block and the measured duration from the latest kernel entry
of each cooperative cohort. The worker caches the placement with the smallest
estimated end time. For an ordinary single-phase submission it also keeps the
emitted execution rows and wait plan on `CalendarPlan::prepared`. The cache key
includes the task timing slots.

On top of the selected `CalendarPlan`s, `CalendarCache` adds two bounded Host
caches:

- **Phase templates** (`CachedPhaseTemplate` / `CachedRangeCalendar::PhaseTemplate`,
  used on Graph submissions), keyed by `(CalendarPlan identity, clusters, phase
  execution shape)`, cache the emitted execution rows, local joins, barrier
  schedule, and wait plan for a phase alongside a non-owning `owner_plan`
  (`std::weak_ptr<const CalendarPlan>`). Two phases sharing the same
  `CalendarPlan` but differing in execution shape (for example handoff
  eligibility or per-phase task timing slots) receive distinct templates in both
  cached and uncached assembly. Hardware entry barriers, cross-group handoffs,
  and partial barriers remain scoped per phase, matching AICore's per-row
  `CALENDAR_EXEC_BARRIER_RECEIVE` execution while run-wide
  `cfg.task_timing_slots != nullptr` continues to govern run-level execution
  mode selection such as `PlainCalls`.
- **Unbound range images** (`RangeCalendarImage`), bounded to 8 most-recently-
  used entries per Callable and shared across both ordinary and Graph
  submissions, cache the complete unbound image whenever the submission is
  non-empty (`!inputs.empty()`) and every participating phase uses a cacheable,
  non-sampling published `CalendarPlan` (`input.cacheable && !input.sample`).
  Empty submissions bypass `range_images` so they cannot evict warm images.
  The image key covers the exact inputs to image assembly (selected plans, phase
  shapes and physical task IDs, Graph templates and invocations, sampling flags,
  and PMU metadata). `build_cached_range_calendar_shared` returns the immutable
  image through `*out_cached` on both hits and cacheable first-build misses,
  while bypassed builds populate `*out_owned`.

Reusable phase templates are also kept in a separate bounded MRU pool
(`CalendarCache::phase_templates`, 256 `std::shared_ptr<const CachedPhaseTemplate>`
entries per Callable), decoupled from full-image admission. Miss snapshots under
`cache->mutex` copy only `shared_ptr` handles rather than deep-copying template
keys. Because each `CachedPhaseTemplate` holds a `std::weak_ptr<const CalendarPlan>`
`owner_plan`, pooled templates never keep rolled-back or replaced plans alive;
`CalendarTraining` explicitly purges aborted or replaced baseline plans from
`phase_templates` and `range_images`, `CalendarPlanCache` LRU / outer-signature
evictions purge referencing entries from both caches so evicted plans are not
retained by stale full images, and retention/lookup prunes expired entries so
dead training plans cannot occupy pool slots. When a PGO update replaces one phase's
`CalendarPlan`, the full image misses while unchanged phases reuse their
prepared templates. When any phase is sampling (`input.sample == true`), borrows an in-flight
training plan (`REUSE`, marked `input.cacheable = false`), or uses a one-shot
ephemeral plan (for example `CalendarFeedbackMode::Disabled` with no published
plan, or an uncached ordinary phase under `CalendarPgoMode::GraphOnly`),
full-image admission is skipped so non-reusable images (including failed
background sample allocations and retries) cannot occupy or evict warm
`range_images` entries. Concurrent `REUSE` binds of an in-flight training plan
may still read already-cached live templates from `phase_templates` for their
own assembly, but never write back into `phase_templates` or admit into
`range_images`—preventing both before-cleanup pinning and after-cleanup
resurrection of rolled-back or replaced training plans. Cacheable phase
templates built during a sampling bind remain in `phase_templates` while the
owning training plan is live or after it is published. `CalendarCache` also
tracks a monotonic `plan_eviction_generation` incremented on every plan purge
so lock-free range-image assembly skips cache writeback if any plan was evicted
between selection and publication, still returning the built image for the
current run without resurrecting evicted plans. On production binds, the Host
copies the immutable image bytes once into the per-run host upload buffer and
rebinds all per-run state directly into that buffer (`bind_range_calendar_to_buffer`)
without cloning the cached image or patch vectors: SoC SRAM counter leases,
completion and wait notifications, ordinary task kernel entries, argument
addresses, argument replicas, predicates, and device buffers.

For a declared multi-rank calendar group, a calendar containing unconditional
synchronous cohorts collects three valid samples on the same initial
placement. For each such cohort, the cost model uses the whole observation
with the shortest maximum completion latency, breaking ties by total latency.
Other rows retain their first measurement. The Host evaluates candidates on
the combined cost model and requires each accepted candidate to be no worse
than the initial placement on every complete original observation. This
reduces the effect of variable peer waits without inventing block-level
measurements or assuming knowledge of the inter-rank communication edges.
The rule applies to both ordinary and Graph calendars.

A repeated Graph in the same submission samples its last matching invocation.

A Graph submission can supply `GraphSubmitOptions::calendar_hash` to share an
online PGO plan across argument values. The Worker scopes each bucket to a
registered Callable and a Graph ID. Each distinct scheduling structure and
core topology in the bucket trains its own plan. A later bind can reuse a
published plan and binds its current arguments and counter addresses. Without
the option, Graphs use the exact argument-derived key. The caller controls
which arguments share a bucket and should compare warm timings for its
representative members.

Within a registered Callable, a Graph ID and equal Config must record the same
body structure in each bind. Put construction choices such as a shape-derived
block count or a phase anchor in Config equality. Bind reports the first
structural difference from the earlier body before Calendar lookup or training.
The check applies to both explicit buckets and the exact argument path.

Calendar cache diagnostics label each `MISS`, `REUSE`, `HIT` and `STORE`
as `kind=graph_bucket`, `kind=graph_args` or `kind=outer`. The `key` field
identifies the lookup key in logs. A successful `STORE` records one trained
plan, and `REUSE` denotes an in-flight initial plan.
`COHORT_SAMPLE` reports progress toward the three valid observations, and
`COHORT_SCORE` records the selected and initial placements' predictions on
each original observation.

Chip Swimlane is a separate diagnostic stream. It can display actual kernel runs
and scheduler events for all invocations, including the rows for which online
PGO did not request samples.

Tasks tagged with `CoreTaskArgs::set_task_timing_slot` record kernel start and
return with Chip Swimlane disabled. For each slot, the AICPU merges the earliest
start and latest return across retired lanes. Tasks in Graph bodies contribute
their own tags. Repeated tags produce one window on the device phase timeline.
