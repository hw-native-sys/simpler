# Scheduler — DAG Dispatch Internals

One Scheduler thread owns each hierarchical Worker's live DAG and drives
its endpoint lanes. The builder posts a prepared slot ID and producer IDs.
The Scheduler attaches edges, routes ready tasks, settles completions
and reclaims execution records.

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
├── command FIFO (registration, scope release, lifecycle, reclamation)
└── completion FIFO (member result, early failure, terminal result)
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

Early activation of a successor requires all preceding submissions to
close and all their dispatches to reach acceptance without a known error.
For an [eligible local chip task](comm-domain.md#declaring-domains-for-early-enqueue)
the scheduler can grant permission in the initial `TASK_READY` frames.
For work already staged with `prepare_only`, the scheduler offers the
authorized prefix to the endpoints. A CHIP task must report native
preparation for early `ACTIVATE`. A nested orchestration callback can
start after validation to construct its own child tasks.
See [Orchestrator lifecycle](orchestrator.md#1-python-facade-and-c-internal-api).

The idle Scheduler waits for commands, completions or a change to the
wake generation. The wait predicate and both inboxes share the same mutex.
A blocked ready head alone cannot trigger a busy loop. While any endpoint
owns work the Scheduler keeps polling. Run activation, returned capacity
and shutdown notify the Scheduler when the set of eligible work changes.

## 2. Scheduler loop

`post` appends a command and wakes the Scheduler. `invoke` waits for
a reply when called by another thread. The Scheduler executes its own
`invoke` calls inline to avoid waiting on its own queue.

```text
Take the current command batch and release the inbox lock
Poll transport and endpoint lanes
Drain completion events and propagate failures
Apply the command batch in FIFO order
Dispatch eligible Groups, directed tasks and free SUB work
Advance staged work and return to polling
```

A producer can finish while the builder is preparing its consumer.
If completion runs first, registration sees the final outcome.
Otherwise completion visits the registered edge. The Scheduler finishes
each traversal before processing any command that could remove its slots.

The loop mutex serializes endpoint handoff with shutdown. The builder
never acquires it to reclaim feedback. When stopping, the Scheduler drains
owned work and queued events before closing command admission.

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
can use their active lanes. Both receive `TASK_READY` so each L2 can
enqueue after its own preparation. A Group in a later run needs a free staged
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

The Scheduler counts outstanding waits during registration. A task with
live waits stays PENDING until `try_mark_ready` observes the final release.
The Scheduler then enqueues the task once using its own type and target.

An ordinary edge releases on success. An eligible local Device edge
releases when the producer leaves the Group FIFO for dispatch, or is
already satisfied if the producer is running. The Scheduler still checks
each chip's acceptance before handing off the consumer. The producer's
terminal result propagates failures and never releases the same wait
twice. An unrelated dependency remains outstanding.

Only a real edge conveys failure or retains the producer. The same-chip
`queued_after` relationship alone is a placement constraint.

## 6. Completion and group aggregation

`worker_done` receives a `WorkerCompletion` with slot, member index,
outcome and error. Calls from outside the Scheduler post a member event.
Scheduler-driven endpoint progress handles the member immediately. A
synchronous local chip rejection stops the dispatch pass before the
next Group member or individual call is sent. This also protects tasks
whose cancellation is pending until the callback closes submission.
An endpoint that already owns a frame must still return its terminal result.

The Scheduler records each member once. The first failure cancels peers
and queues an early failure notice if members remain outstanding.
`poison_task` fails unstarted dependents and invalidates results through
running Device consumers. Those consumers keep their resources until
delivery. Undispatched SUB members are marked skipped.

The last member queues the aggregate result. If an early Device consumer
delivers successfully while its producer is still awaiting a final result,
the producer records that consumer in `delivered_consumer`. Only the next
Group on the same chips can use this edge. The scheduler resumes delivery
when the producer settles, including any inherited error. Sharing a FIFO
without a dependency adds no such wait.

Once the outcome is settled, the Scheduler publishes `TaskCompletion`,
releases or fails dependents and returns each retaining reference.
Scope release arrives in a separate command. When all references are
gone, the consume callback transfers the output journal to
[TensorMap](orchestrator.md#retirement), releases the Ring position and
decrements the run's active count. The Scheduler can reclaim consumed
slots later without invalidating an observed result.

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
