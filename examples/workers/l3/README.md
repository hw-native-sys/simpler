# L3 — Host-level multi-chip examples

An L3 scheduler manages L2 chips and Python SubWorkers. Its host-side
orchestration function submits tasks to the DAG and names each target
chip by its logical ID.

See [`docs/hierarchical-level-runtime.md`](../../../docs/hierarchical-level-runtime.md)
for the full L0–L6 diagram and [`docs/task-flow.md`](../../../docs/task-flow.md)
for data-flow end to end.

## Minimum Worker lifecycle

This example uses two chips and a Python SubWorker on one host.
The `children` sequence contains all three nodes. The two kinds use
independent IDs, so a chip and the Python process can both have ID 7.

```python
from simpler import Worker, WorkerSpec

node = WorkerSpec(
    3,
    children=[
        WorkerSpec(2, name="first", worker_id=7, device_id=0),
        WorkerSpec(kind="sub", name="check", worker_id=7),
        WorkerSpec(2, name="second", worker_id=25, device_id=1),
    ],
)
worker = Worker(node, platform="a2a3sim", transport="mailbox")

chip_handle = worker.register(chip_callable)
postprocess_handle = worker.register(postprocess, workers=[worker.topology["check"]])

def my_orch(orch, args, cfg):
    orch.submit_next_level(chip_handle, first_args, cfg, worker=orch.topology["first"])
    orch.submit_next_level(chip_handle, second_args, cfg, worker=25)
    orch.submit_sub(postprocess_handle, sub_args, worker=orch.topology["check"])

try:
    worker.init()
    worker.run(my_orch, my_args, my_config)
finally:
    worker.close()
```

Registering before `init()` includes the callables in the startup snapshot.
Each task's tensor arguments describe data dependencies. See
[`multi_chip_dispatch`](multi_chip_dispatch/README.md) for building
`sub_args` from the two chip outputs, and
[Declaring a Worker tree](../../../docs/design/worker-declarations.md)
for placing the same roles across hosts.

## What each example demonstrates

Roughly in reading order — each row assumes the ones above it. Every directory
has its own README with the run commands and what the golden check proves.

### Start here

| Directory | New concept |
| --------- | ----------- |
| [`multi_chip_dispatch/`](multi_chip_dispatch/) | Two chips + one SubWorker. An orchestration fn dispatches a `ChipCallable` to each chip, then submits a Python callable to collect/verify results. The smallest correct L3 program. |
| [`child_memory/`](child_memory/) | Load a weight with `worker.device_memory(worker_id=0)` and reuse its Tensor view across two kernel calls on that chip. |
| [`device_copy_offset/`](device_copy_offset/) | `copy_to` / `copy_from` with `dst_offset` / `src_offset`: a sub-range is named by the allocation plus an offset, and the forked chip child applies that offset to the base it resolved itself. |
| [`worker_runtime_env/`](worker_runtime_env/) | One L3 worker shares its ring sizes across three L2 tasks. |

### Communication domains and collectives

| Directory | New concept |
| --------- | ----------- |
| [`allreduce/`](allreduce/) | The minimal collective: allocate a domain, submit one task per rank, golden-check the sum. |
| [`ffn_tp_parallel/`](ffn_tp_parallel/) | Two dependent stages per rank — AIC matmul then AIV cross-rank reduce — with the producer/consumer edge inferred from a shared buffer address rather than declared. |
| [`domain_rank_map/`](domain_rank_map/) | What `orch.allocate_domain` actually hands each chip: dense per-domain ranks, `KeyError` for non-members, distinct buffers for overlapping domains. |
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

The mailbox transport uses local child processes. A standalone A2/A3 L3
with chip children defaults to Direct MPI, including simulation. See
[Building with MPI](../../../docs/developer-guide.md#building-with-mpi)
for its Linux prerequisites.
