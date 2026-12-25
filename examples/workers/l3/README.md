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

An L3 Worker coordinates its direct children. Each L2 child owns a device.
A SubWorker runs Python functions at the same level as its L2 siblings.

```python
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs


def report(args):
    print("post-processing")


spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")])
with Worker(spec, platform="a2a3sim") as worker:
    postprocess = worker.register(report, kind="sub")

    def graph(orch, args, cfg):
        orch.submit_sub(postprocess, TaskArgs())

    entry = worker.register(graph, kind="orch")
    worker.init()
    worker.run(entry)
```

`worker.register(chip_callable)` targets L2 children. Submit its handle with
`orch.submit_next_level(...)` in the graph. Registering before `init()` lets
the children prepare their programs at startup. The context manager closes
the Worker after the graph completes.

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

Local mailbox execution remains available with `transport="mailbox"`.
The Device-domain CLIs select mailbox on A2 and Direct MPI on Linux A3.
macOS simulation retains mailbox support. CPU-only L3 pools default to Direct MPI on Linux only when an
A2/A3 platform is explicitly selected. Direct MPI SubWorker Host staging
and writeback each have a 1 MiB limit per task.
