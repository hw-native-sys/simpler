# Hierarchical Level Runtime — Level Model and Component Composition

Callable identity update: public hierarchical registration returns
`CallableHandle`; Direct MPI task frames carry the handle hash digest and each
target resolves it to a private local slot. See
[callable-identity-registration.md](callable-identity-registration.md).

This document covers:

- The **L0–L6 level model** (what each level represents)
- The **three engine components** (Orchestrator / Scheduler / Worker) and
  their division of responsibility
- How components compose recursively from L3 upward

For details of each component's internals, see:

- [orchestrator.md](orchestrator.md) — submit flow, TensorMap, Scope, Ring, task state machine
- [scheduler.md](scheduler.md) — dispatch loop, queues, completion handling
- [worker-manager.md](worker-manager.md) — WorkerManager pools and MPI endpoint progress
- [task-flow.md](task-flow.md) — Callable / TaskArgs / CallConfig data flow, execution leaves
- [remote-l3-worker-design.md](remote-l3-worker-design.md) — design proposal
  for scheduling remote L3 workers as NEXT_LEVEL children

For the L2 chip-level details (host `.so`, AICPU, AICore), see
[chip-level-arch.md](chip-level-arch.md).

---

## 1. Level Model

The runtime uses a 7-level hierarchy mirroring the physical topology of Ascend
NPU clusters:

```text
L6  network3  / CLOS2 / Cluster    ── full cluster (N6 super-nodes)
L5  network2  / CLOS1 / SuperNode  ── super-node (N5 pods)
L4  network1  / POD   / Pod        ── pod (4 hosts)
L3  node      / HOST  / Node       ── single host machine (16 chips + M SubWorkers)
L2  chip      / CHIP  / Processor  ── one NPU chip (shared device memory)
L1  —         / DIE   / L2Cache    ── chip die (hardware-managed)
L0  core      / CORE  / AIV, AIC   ── individual compute core (hardware-managed)
```

The first column is the level word **this code** uses — `WorkerLevel` in
[`python/simpler/worker_level.py`](../python/simpler/worker_level.py), the
`[STRACE]` span prefix, and `SceneTestLevel`. L1 has no word because no Worker
sits there. The second column is the **Ascend architecture documentation's** code
for the same level, and the third is the physical entity it denotes.

L3 is where the three disagree, and that is worth reading closely: we call it
`node`, the architecture docs call it `HOST`, and the entity is a Node. `host` is
the *processor* name in this repository — `HostLogger`, the `host_span` ABI,
`host_runtime.so` — so reusing it as a level word made one word mean both "which
processor" and "which level".

**L2 is the boundary** between two worlds:

- **L0–L2** (on-device): AICPU scheduler, AICore/AIV workers, device Global
  Memory. Managed by the chip-level runtime (see
  [chip-level-arch.md](chip-level-arch.md)). Communication via shared GM with
  atomics and barriers.
- **L3 and L4** use the host scheduling engine and Direct MPI parent/child endpoints. L3 schedules chip executors and CPU SUB workers. L4 schedules L3 executors. L5 and L6 are architectural levels beyond the current Direct MPI launcher.

| Parent | NEXT_LEVEL child | Placement |
| ------ | ---------------- | --------- |
| L3 | L2 chip executor | One rank per device, on its assigned host |
| L4 | L3 orchestrator | Each L3 rank owns the routes to its declared children |

**This table is the one place the level words are mapped to physical entities.**
Every word names a **topology position**, never a processor and never a
deployment fact. A level above `node` is named for how many network hops separate
it from the node, not for the hardware that implements it: `network1` is the layer
commonly deployed as a **pod**, `network2` as a **supernode**, `network3` as a
**cluster**. The words count hops because that correspondence is not fixed —
sometimes a node sits under a pod, sometimes directly under a supernode — and
naming a level after an interconnect does not work either, since it is mostly SU
and sometimes RoCE. Note the digit counts hops rather than the level number:
`network1` is L4.

L3 is `node` for the same reason, and **not** `host`: `host` names the *processor*
that `HostLogger`, the `host_span` ABI and `host_runtime.so` belong to, and L3
merely happens to run there. So does L4, and so does part of the chip runtime —
a level word taken from a deployment location cannot be exclusive. The ladder is
defined once, in
[`python/simpler/worker_level.py`](../python/simpler/worker_level.py); everything
else in the tree uses the level word alone.

`Worker` is a single C++ class that handles every level from L3 upward — the
`level` parameter is a diagnostic label; behavior does not branch on it. The
same Orchestrator/Scheduler/Worker code runs unchanged.

---

## 2. Three Components — Roles

Every level L3+ runs three cooperating components. Each has its own dedicated
thread in the parent process.

### Orchestrator (Orch thread)

The **DAG builder**. Exposed to the user's orchestration function as the
first argument of `submit_*`. Runs single-threaded on the user's thread.

Owns:

- `Ring` — fixed-size slot pool, allocates with back-pressure
- `TensorMap` — tensor dependency key to producer slot lookup, drives automatic
  dep inference. Local keys contain a pointer; remote keys contain buffer
  identity and logical offset.
- `Scope` — lifetime management for intermediate tensors

One `submit_next_level(callable, task_args, config, worker=worker_id)` call:

1. allocates a slot
2. moves task data into the slot
3. walks `TaskArgs` tags (INPUT/OUTPUT/INOUT/OUTPUT_EXISTING/NO_DEP) to
   lookup/insert TensorMap entries
4. records fanin metadata on producer slots
5. attaches fanout edges and routes READY work to its target queue

See [orchestrator.md](orchestrator.md) for the 7-step submit flow and state machine.

### Scheduler (Scheduler thread)

The **DAG executor and endpoint progress owner**. A dedicated C++ thread that handles:

- **directed NEXT_LEVEL queues** — one single-task FIFO per stable worker ID
  plus one all-targets-ready group FIFO
- **shared SUB queue** — freely select idle SUB WorkerThreads
- **completion queue** — slots whose worker finished; release fanout, wake downstream consumers, retire slot
- **endpoint progress** — submit, activate, poll, and stop every endpoint lane

The Scheduler never inspects task data — it just moves slot ids between queues
and consults TaskSlotState metadata.

See [scheduler.md](scheduler.md) for the dispatch loop and coordination.

### WorkerManager and child ranks

The manager resolves a directed NEXT_LEVEL submission by its worker ID and picks an available CPU worker for SUB submissions. Each scheduler lane drives preparation, activation, acceptance and completion of work on one endpoint. Each parent shares one MPI progress owner across its routes. See [Worker Manager](worker-manager.md).

## Recursive execution

For an L4 controlling two L3 workers with four L2 workers per L3, the world has eleven ranks before adding any SUB workers. The parent owns two outgoing routes. Each L3 owns another four. Worker IDs are scoped to the immediate parent and pool. The MPI rank uniquely identifies the process inside the job.

An application gets its root via `Worker.current()` under the MPI launcher. Topology selects each child's level, parent and deployment. Moving an L3 or L2 to another host preserves callable registration, targeted submission and completion. Buffer placement still matters. Use explicit remote handles or an appropriate import when the consumer cannot map the owner's backing.

See [application launch](install.md), the [hierarchical example](../examples/workers/l4/vector_add_mpi_direct_l3/README.md) and [chip runtime](chip-level-arch.md).
