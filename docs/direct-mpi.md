# Direct MPI

Direct MPI runs a [declared Worker tree](design/worker-declarations.md)
on one or more hosts. The application owns rank 0. Each L2 chip, nested
scheduler and Python SubWorker has its own executor rank. A scheduler
sends tasks to its direct children and receives their completions.

## Declare the placement

This example uses one chip per host. Each chip inherits its immediate
parent's address. Replace both addresses with reachable IPv4 addresses
and start the application on the first host.

```python
from simpler import Worker, WorkerSpec

chip = WorkerSpec(2, device_id=0)
pod = WorkerSpec(4, host="192.0.2.10", children=[
    WorkerSpec(3, name="local", children=[chip]),
    WorkerSpec(3, name="peer", host="192.0.2.20", children=[chip]),
])
with Worker(pod, platform="a2a3sim") as worker:
    print(worker.topology)
    worker.init()
```

```text
L4 @ 192.0.2.10
|-- local L3 id=0 @ 192.0.2.10
|   `-- L2 id=0 @ 192.0.2.10 device=0
`-- peer L3 id=1 @ 192.0.2.20
    `-- L2 id=0 @ 192.0.2.20 device=0
```

The root runs in the application process. Its declaration has no
`worker_id`. An explicit root `host` must be local at `init()`.
Schedulers use parent-local child IDs and topology nodes. Process ranks
are grouped by host. Moving a named child preserves its logical ID when
its position and the IDs reserved by its siblings stay the same.

To target the second L3, register an importable orchestration function
with `worker.register(fn, workers=[worker.topology["peer"]])`. Both
transports support this call and the same
[child handle arguments](design/worker-declarations.md#pass-a-task-handle-from-l4-to-l3).

## Start and close the tree

Use [matching MPICH, mpi4py and native builds](developer-guide.md#building-with-mpi)
on Linux. Start the first MPI Worker on the main thread. The rank
interpreter or wrapper supplied as `mpi_python_executable` must exist
at the same absolute path on every host. Each rank must be able to
import the application modules used by its dispatchers and startup hooks.

`init()` starts the supervisor and launches the executor ranks. Every
rank needs network access to the controller for startup and cleanup.
The supervisor distributes the topology and initial registrations.
Each child inherits its parent's runtime settings. When the root `Worker`
specifies [startup archives or a hook](design/worker-declarations.md#prepare-all-direct-mpi-schedulers-below-the-root),
every scheduler below the root installs the same archives and runs the
hook with its own startup context. A scheduler reports readiness after
preparing its own children. Work can start when `init()` returns.

For ordinary Host tensors, ranks on one host can share a mapping.
Across hosts the scheduler stages readable views at dispatch and
returns writable views on completion. For explicit remote allocations
see [Direct MPI buffers](direct-mpi/buffers.md). For frame encoding,
staging and ordering see the [protocol](direct-mpi/protocol.md).
For cross-chip Device windows see [Communication domains](comm-domain.md).

`close()` stops admission, drains accepted work and requests shutdown.
Each rank reports its own cleanup status. A missing heartbeat can
trigger a coordinated failure. It does not prove that a rank released
its resources. Check the per-rank reports before reusing those resources.

## Examples

- [Two-host vector group](../examples/workers/l4/vector_add_mixed_l3/README.md) uses host buffers on the first L3 and resident buffers on the second.
- [Peer TLOAD](../examples/workers/l4/global_tload_mixed_l3/README.md) allocates one domain across two L3 subtrees.
- [Controller and executor cleanup](../examples/workers/l4/vector_add_mpi_direct_l3/README.md) describes failure handling and per-rank reports.
