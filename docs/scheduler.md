# Scheduler — DAG Dispatch Internals

The Scheduler is the single-threaded DAG executor for one hierarchical
`Worker`. The Orchestrator constructs slots and dependencies; the Scheduler
dispatches READY slots, processes worker completions, releases downstream
dependencies, and retires terminal slots.

See [orchestrator.md](orchestrator.md) for submission and dependency inference,
and [worker-manager.md](worker-manager.md) for endpoint execution.

## 1. Queue topology

READY queues separate directed tasks from work that can run on any SUB worker:

```text
NextLevelReadyQueues
├── group FIFO
└── stable worker id -> single-task FIFO

DirectedSubReadyQueues
└── stable worker id -> single-task FIFO

ReadyQueue
└── shared SUB FIFO (untargeted singles and groups)

Scheduler
└── completion FIFO
```

`Orchestrator::enqueue_ready` is the only READY router:

```text
NEXT_LEVEL single -> next_level.single[target_worker_id]
NEXT_LEVEL group  -> next_level.group
SUB with target   -> targeted_sub.single[target_worker_id]
SUB without target -> ready_sub
```

Both immediately-ready submissions and dependency-released consumers use
this function. A directed task keeps its target even after waiting in PENDING.

Each `ReadyQueue` is a mutex-protected non-blocking FIFO partitioned by
`run_id`. Ordinary group, single and SUB dispatch share one active-head
snapshot per pass. L4 can then dispatch a ready single from an
[independent request](worker-topology.md#independent-l4-requests) on
another child's active lane. When a partition empties it is removed.

For staging, the scheduler scans consecutive leased successors in FIFO
order. A `prepare_only` task can stage only after earlier tasks targeting
its endpoint have been published. For example, if A depends on B and
targets worker 0, a later run must wait to stage on worker 0 until A is
dispatched. It may stage on another available worker.

For a local NEXT_LEVEL group, the scheduler checks FIFO order, a free
staging lane and a request frame on every target before claiming the
group's single task slot. A blocked group stays at the head of its queue.
If a member fails during publication, unpublished members fail locally
and published members must drain before the group retires.

A task with an unsatisfied dependency requests result delivery for its run.
This lets the producer release its dependent task even when a staged
successor keeps the endpoint busy after physical END.

Early activation of staged work requires all preceding submissions to close and all
their dispatches to reach acceptance without error. The scheduler offers
the entire authorized prefix to the endpoints. Only natively prepared
work can activate early.
See [Orchestrator lifecycle](orchestrator.md#1-python-facade-and-c-internal-api).

Root submission, run activation, stop requests, a worker publishing itself
idle, and group-member completions that do not enqueue an event advance
a wake generation under the Scheduler condition-variable mutex. Failure
notices and terminal results enter the completion FIFO under the same mutex. The wait predicate checks for a completion or an
unconsumed wake generation.
Blocked queue heads therefore remain queued without keeping the predicate
permanently true. Ready queues have no blocking pop or shutdown state.

The predicate is edge-triggered, and that is a contract on everything that
feeds it: **any state change that turns already-queued work into placeable
work must push a completion or advance the generation.** The predicate no
longer re-reads queue occupancy or worker state, so a change that only mutates
those is invisible to a parked Scheduler.

Two producers are easy to miss because neither pushes a completion.
`dispatch_ready` re-queues work it could not place — through
`enqueue_ready_cb`, which by design does not notify — so the retry depends
entirely on a later edge. And an endpoint lane publishes its completion *before*
it publishes its lane state: it calls `on_complete` and only then decrements
`inflight_`. That order is deliberate, so a stopping Scheduler cannot read a
worker as no longer busy while its final completion is still unqueued — which
means the completion wake alone can land on a worker that still reads as
occupied, and the dispatch pass it triggers finds nothing placeable.

What makes the retry happen is that the Scheduler does not park while any lane
is busy: the wait on `completion_cv_` is taken only when
`WorkerManager::any_busy()` is false. A lane that is still occupied therefore
gets another progress round and another dispatch pass without needing an edge
at all, and the edge-triggered predicate governs only the genuinely idle case.

Popping a slot is not the same as owning it. A run whose graph callback throws
fails and consumes its own unstarted slots, so the Scheduler claims each slot
with an atomic `READY -> RUNNING` compare-exchange at the moment it dispatches;
a lost claim means the cancelling path already owns that slot.

## 2. Scheduler loop

The Scheduler drains completions before dispatching new work:

```cpp
while (true) {
    wait_until_completion_or_new_wake_generation();

    drain_completions();  // Propagate failures before examining the ready queues.

    reserved_workers = dispatch_next_level_group();
    dispatch_next_level_singles(reserved_workers);
    dispatch_sub_ready();
    dispatch_targeted_sub_ready();
    if (scan_preparable) {
        for (auto run : eligible_independent_subtrees()) {
            dispatch_next_level_singles({}, run, /*verify_group_barrier=*/false);
        }
        dispatch_preparable_next_level();
    }
    authorize_eligible_staged_launches();

    if (stop_requested && all workers are idle) {
        drain final completions;
        dispatch one final pass;
        break;
    }
}
```

`loop_mutex` covers completion and dispatch slot access.
`Orchestrator::release_run` uses the same mutex to retire a completed
independent request's slot or compact a quiescent ring. Neither can
remove a slot while the Scheduler holds a reference.

## 3. Directed NEXT_LEVEL dispatch

### Single tasks

Every single task contains one exact stable `target_worker_id`. For each
registered NEXT_LEVEL worker, the Scheduler checks only that worker's FIFO:

```text
if target has a free active lane, request capacity and queued work:
    pop FIFO head
    READY -> RUNNING
    dispatch to that exact worker
```

There is no idle-worker search, rebinding, work stealing, or scan into another
worker's queue. Outside a group-head reservation, each worker FIFO progresses
independently, so a busy worker A does not block READY work for worker B.

### Group tasks

A group is one DAG node with one exact stable worker ID per member. The
scheduler examines only the group FIFO head. For an active run it uses
the following procedure.

```text
resolve every target worker
if all targets are free with request capacity or all can queue in device order:
    pop the group
    initialize all member states
    READY -> RUNNING
    dispatch member i to target_worker_ids[i]
else:
    leave the group at the FIFO head
    reserve every target against single-task dispatch
```

For [successive Groups on the same chips](orchestrator.md#group-ordering-within-a-run),
each busy target must have accepted the preceding Group into its native
queue and have room to stage the next member. Targets that already finished
can use their active lanes. A Group in a later run needs a free staged
lane and request frame on every target.

In the active run, a blocked FIFO head reserves every target against new
single-task dispatch while existing work drains. Singles on other workers
continue normally, and later groups do not reserve workers because the
Scheduler does not scan past the FIFO head. The reservation is released when
the group launches.

A blocked head is structurally stalled when one of its reserved targets is
idle and that target's single FIFO is non-empty. If that state persists for
five seconds, the Scheduler emits one native warning for the episode with the
group slot, busy target IDs, idle-but-queued target IDs, and their single FIFO
head slots. A head change or disappearance of the structural condition starts
a new episode. The warning does not classify the state as a deadlock and does
not release the reservation.

## 4. SUB dispatch

A single SUB task with a target Worker ID enters that worker's FIFO. The
Scheduler skips busy targets without blocking other workers' queues. It never
moves a directed task to another worker.

Untargeted singles and SUB groups share a FIFO. The Scheduler checks this FIFO
before the directed queues. It picks any idle SUB worker for a single or enough
distinct idle workers for a group. If too few are idle, it requeues the task,
ends the shared pass and proceeds to the directed queues.

This is intentionally separate from NEXT_LEVEL placement. SUB free scheduling
does not provide a compatibility path for omitted NEXT_LEVEL targets.

## 5. Dependency release and PENDING updates

Submission counts outstanding dependencies in `fanin_count`. A consumer
with outstanding waits enters PENDING. Each dependency releases once.
Ordinary dependencies wait for successful completion. An eligible local
Device edge waits only until the producer leaves the Group FIFO for
dispatch. If the producer is already running, that wait is satisfied at
submission. The scheduler still checks acceptance on each target before
dispatching the consumer. The Device edge retains the producer and
propagates failure even after the consumer becomes READY.

```cpp
if (++consumer.fanin_released >= consumer.fanin_count) {
    if (CAS(consumer.state, PENDING, READY)) {
        enqueue_ready_cb(consumer_slot);
    }
}
```

The compare-and-swap ensures that exactly one producer completion performs
the PENDING-to-READY transition. The callback routes by the consumer's own
type and exact target, not by the producer.

If a producer fails, `poison_task` moves not-yet-running downstream consumers
to FAILED instead of READY. Poisoned tasks are never dispatched but still
release references and retire normally.

## 6. Completion and group aggregation

Each `WorkerThread` reports a `WorkerCompletion` containing the slot,
`group_index`, outcome, and error message. A single-task completion goes
directly to the Scheduler completion FIFO.

Group members update per-member terminal state under `group_mu`. If one
member fails while peers are still running, `worker_done` queues a failure
notice. The scheduler cancels unpublished descendants, propagating the error
through running Device consumers. Those consumers keep their resources and
cannot report success. Independent Groups remain eligible. Undispatched SUB
members are marked skipped.

The last member queues the aggregate result. If an early Device consumer
delivers successfully while its producer is still awaiting a final result,
the producer records that consumer in `delivered_consumer`. Only the next
Group on the same chips can use this edge. The scheduler resumes delivery
when the producer settles, including any inherited error. Sharing a FIFO
without a dependency adds no such wait.

When the result is settled, the Scheduler

1. moves the slot to COMPLETED or FAILED;
2. releases or poisons downstream consumers;
3. releases references held on this task's producers;
4. calls `try_consume` when all fanout references are released.

The Orchestrator's consume callback erases TensorMap entries that still point
to the slot, releases its Ring storage, and decrements the active-task count.

## 7. Lifecycle and invariants

`Worker::init` registers and starts WorkerManager endpoints first, freezes the
stable NEXT_LEVEL worker-ID queue map, initializes the Orchestrator, and then
starts the Scheduler. `Scheduler::stop` requests termination, wakes the loop,
waits for workers to become idle, drains final completions, and joins its
thread.

The scheduling invariants are:

1. A NEXT_LEVEL slot always has exactly one target per member.
2. A NEXT_LEVEL single is present only in its target worker's FIFO.
3. A NEXT_LEVEL group is present only in the group FIFO and launches only on
   its complete target set.
4. A directed SUB single has exactly one target and uses only its FIFO.
   Untargeted singles and SUB groups carry no targets and use the shared FIFO.
5. Only the Scheduler calls `WorkerThread::dispatch`.
6. Only one successful PENDING-to-READY transition enqueues a consumer.
7. A group produces one aggregate DAG completion regardless of member count.
8. A NEXT_LEVEL single does not wait for a not-yet-dispatched peer at the same
   scheduler level; work that requires concurrent placement is submitted as a
   group.

## 8. Related documents

- [hierarchical-level-runtime.md](hierarchical-level-runtime.md)
- [orchestrator.md](orchestrator.md)
- [worker-manager.md](worker-manager.md)
- [task-flow.md](task-flow.md)
