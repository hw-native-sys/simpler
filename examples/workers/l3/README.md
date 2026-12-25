# L3 — Host-level multi-chip examples

**L3 = HOST**: one host machine that drives multiple L2 chips plus M
SubWorkers (plain Python callables), coordinated by an Orchestrator running in
the host process. This is where you first see the *DAG* model — you submit a
task per chip — each pinned to its target chip worker id — and each task
carries a dependency graph via `orchestrator` APIs.

See [`docs/hierarchical-level-runtime.md`](../../../docs/hierarchical-level-runtime.md)
for the full L0–L6 diagram and [`docs/task-flow.md`](../../../docs/task-flow.md)
for data-flow end to end.

## Minimum Worker lifecycle

L3 adds two steps before `init()`:

```python
from simpler.worker import Worker

worker = Worker(
    level=3,
    platform="a2a3sim",
    runtime="tensormap_and_ringbuffer",
    device_ids=[0, 1],        # two chips
    num_sub_workers=1,        # one Python post-processing callable
)

# 1. Register sub-worker callables BEFORE init (level >= 3 only).
#    Returns an opaque handle you pass to orchestrator.submit_sub(...) later.
postprocess_handle = worker.register(
    lambda args: print("post-process received", args)
)

worker.init()                 # starts the selected chip and SubWorker transport,
                              # then starts the C++ scheduler

def my_orch(orch, args, cfg):
    # orch is the Orchestrator. Submit one task per chip + any sub work.
    # orch.submit_next_level(..., worker=chip_id) targets one chip.
    # orch.submit_sub(postprocess_handle, sub_args) schedules a Python callable.
    ...

try:
    entry = worker.register(my_orch, kind="orch")
    worker.run(entry, my_args, my_config)
finally:
    worker.close()            # shuts down child processes and releases shm
```

Two things to know before reading the example:

1. **This example registers child programs before `init()`**. That keeps startup
   simple and lets chip children pre-warm their callable state before the
   first DAG dispatch.
2. **The orchestration function is a *plain Python function*, not a C++
   kernel.** It runs in the host process and calls `orch.submit_*(...)` to
   hand work to chip children through Direct MPI by default on Linux A2/A3. Local
   mailbox execution remains available for workloads that depend on it.

## What each example demonstrates

Roughly in reading order — each row assumes the ones above it. Every directory
has its own README with the run commands and what the golden check proves.

### Start here

| Directory | New concept |
| --------- | ----------- |
| [`multi_chip_dispatch/`](multi_chip_dispatch/) | Two chips + one SubWorker. An orchestration fn dispatches a `ChipCallable` to each chip, then submits a Python callable to collect/verify results. The smallest correct L3 program. |
| [`child_memory/`](child_memory/) | Load a weight with `worker.device_memory(worker_id=0)` and reuse its Tensor view across two kernel calls on that chip. |
| [`device_copy_offset/`](device_copy_offset/) | `copy_to` / `copy_from` with `dst_offset` / `src_offset`: a sub-range is named by the allocation plus an offset, and the L2 child applies that offset to the base it resolved itself. |
| [`worker_runtime_env/`](worker_runtime_env/) | One L3 worker shares its ring sizes across three L2 tasks. |

### Communication domains and collectives

| Directory | New concept |
| --------- | ----------- |
| [`allreduce/`](allreduce/) | The minimal collective: allocate a domain, submit one task per rank, golden-check the sum. |
| [`ffn_tp_parallel/`](ffn_tp_parallel/) | Two dependent stages per rank — AIC matmul then AIV cross-rank reduce — with the producer/consumer edge inferred from a shared buffer address rather than declared. |
| [`domain_rank_map/`](domain_rank_map/) | What `orch.allocate_domain` actually hands each chip: dense per-domain ranks, explicit member identities, distinct buffers for overlapping domains. |
| [`dual_domain_overlap/`](dual_domain_overlap/) | Two overlapping domains where worker 1 holds a different rank in each, plus `submit_next_level_group`. |
| [`ep_dispatch_combine/`](ep_dispatch_combine/) | Production-shape MoE dispatch/combine: three chained AIV kernels, a five-phase routing protocol, and a hand-laid-out window. The largest example here. |

### Driving a task that is already running

Both submit one long-lived L2 task and then exchange data with it in flight —
a serving loop rather than a batch DAG.

| Directory | New concept |
| --------- | ----------- |
| [`worker_chip_message_queue/`](worker_chip_message_queue/) | Request/response streaming over the L3-L2 queue: input and output arenas, `peek`/`read_into`/`release`, cooperative `request_stop`. Responses are not paired one-to-one with requests. |
| [`worker_chip_orch_comm_stream/`](worker_chip_orch_comm_stream/) | The raw form underneath: a shared payload region plus counters, driven by `notify` / `test` / `wait` on a monotonic sequence. |

**Collective algorithm tests** (allreduce, allgather, reduce_scatter, broadcast, all_to_all) have moved to `tests/st/worker/collectives/`. See the scene tests there for the full algorithm corpus including multi-mode allreduce (onephase, twophase, ring, bidirectional_ring, ibing).

## Prerequisites

Same as L2 (see [`../l2/README.md`](../l2/README.md)): venv + `pip install .`.

On Linux, the A2/A3 device examples use Direct MPI by default. Install
`mpi4py`, use MPICH, and build Simpler and mpi4py against the same MPI
installation. Make its shared libraries discoverable by the dynamic loader
before importing Simpler, and initialize the first MPI Worker on the
application main thread. See [Building with MPI](../../../docs/developer-guide.md#building-with-mpi).

Local mailbox execution remains available with `l2_transport="mailbox"`.
The Device-domain CLIs select mailbox on A2 and Direct MPI on Linux A3.
macOS simulation retains mailbox support. CPU-only L3 pools default to Direct MPI on Linux only when an
A2/A3 platform is explicitly selected. Direct MPI SubWorker Host staging
and writeback each have a 1 MiB limit per task.
