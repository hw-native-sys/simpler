# A5 Host Build Graph runtime

## Bind and execute

1. The worker registers the callable and loads its host orchestration library.
2. Bind runs orchestration and resolves task dependencies. The Host reads each
   recorded Graph through its bounded image view and binds the registered kernels. The Host assigns the task blocks to physical lanes and packs
   calendar assembly sources, kernel bindings and dependency targets. The graph image
   preserves each top-level task's identity and keeps its argument pools.
3. Bind leases SoC SRAM slots. Prepare snapshots the scheduler data and
   execution image. On board, [ordered copies](../../../../../docs/design/native-hbg-resource-reset.md)
   populate scheduler state before the entry fork. The AICPU validates the
   reported core topology, initializes the lease and releases execution.
4. Before START, AICPU threads materialize all Graph instances, bind their
   arguments, and assemble a continuous calendar for each lane. The AICore
   indexes only its lane's final row table. SyncAll control rows separate
   phases and use the same hardware handoff on every participating lane.
5. Each AICore checks its row's conditions, performs any MIX or
   `sync_start` rendezvous, runs the kernel and retires the row. The output
   fence precedes DONE publication. A lane with further work hands deferred
   conditions to a polling consumer or lane boundary. A final AIV dispatch
   with no remaining duties can poll one exclusive URMA request locally
   until it completes, fails or observes an exit request. See the
   [completion protocol](../README.md#completion-and-defer).
6. On normal completion in `Start`, each calendar lane derives `EXIT` from
   `START` and self-retires into coherent `Handshake::retired_lifecycle`
   (only pre-start `Retire` lanes retire from the observed
   `EXIT` word). When argument dumps, chip swimlane and incremental Core
   Swimlane capture are off, AICPU skips sink polling and unconditional `EXIT` broadcasts,
   instead monitoring `lane_error`, Graph prepare failures, and its two-stage
   stall watchdog (publishing `EXIT` on demand upon fault or timeout); otherwise
   AICPU observes sink thresholds and deferred settlement before requesting
   `EXIT` on completion or error. In both modes, AICPU waits for confirmed
   `retired_lifecycle` (and `post_close_release` gating) before reusing run
   storage or collecting staged PMU records.

See the [calendar scheduler](../README.md) for hardware boundaries, SoC SRAM
capacity, completion and defer details.

## Storage

| Storage | Run data |
| ------- | -------- |
| GM | Graph images, compact task and argument image, per-lane calendar and binding tables, deferred registrations, `Handshake::retired_lifecycle`, sampled timing and diagnostic buffers |
| SSBUF | Per-cluster rendezvous, current block context and the lane's defer marker |
| SoC SRAM | DONE, START and boundary counters, including sticky defer bits |
| SPR | Core launch and fallback `COND` nonce quiescence acknowledgement (non-calendar runs and TMR) |

The task window covers all top-level submissions. Each Graph uses one outer
slot, and its children get storage in the invocation's graph heap. Bind
validates the required storage and notification capacity before the lanes run.
Graph children execute with resolved row bindings and remain identifiable
by the outer task and the child's local ID.

## Online profile-guided planning

The worker caches planned calendars in memory. On a miss, the Host generates
a calendar from the submitted DAG and execution shapes and enables the online
samples for the chosen invocation. A completed run returns kernel start,
output-fence end, defer registration and defer completion timings to the Host.
The Host can use those timings to replace the cached calendar. Repeated Graphs
with the same key share a plan and retain separate bindings and counters.
Closing the worker releases its cache.

## Diagnostics and errors

Native launch retirement and Host status remain part of the run contract. A
timeout or lane error is reported through the run's status. Return from a
shutdown partition alone is insufficient to release its storage.

A5 HBG chip swimlane L1 shows actual kernel intervals, L2 shows calendar
transitions, L3 adds scheduler stages and L4 adds instrumented memory and
notification operations. Argument dumps use the selected kernel's before and
after boundaries. PMU samples are attached to the exact kernel execution and
collected after core retirement. See [Profiling levels](profiling_levels.md).
