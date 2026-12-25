# Direct MPI

[Chinese design guide](zh-cn/direct-mpi.md)

A [WorkerSpec tree](worker-topology.md#start-and-close-a-tree) uses a single
transport for the whole hierarchy. Pass `transport="mailbox"` or `"mpi"` to
`Worker(spec)` to choose explicitly. `"auto"` selects MPI for a cross-host tree.
The examples below use the level-based constructor.

- **Local mailbox** connects forked children on the same host through
  shared memory. For a local L4 or higher, call `add_worker()` for each
  child before initializing the parent.
- **Direct MPI** assigns the children to MPI ranks on one or more hosts.
  A standalone L3 places its L2s with `device_ids` and `device_ips`.
  An L4 declares all its children in `deployment`, including those on
  the controller host. That L4 cannot also call `add_worker()`.

When attaching to an explicit MPI topology, pass each child's `logical_id`
to `register(workers=...)` and task submissions. For example, if executor
slots 0 and 1 have logical IDs 1 and 0, `worker=0` selects the second child.
To keep targeting the first child, pass `worker=1` or its topology node.
When `logical_id` is omitted, it defaults to the executor's `worker_id`.

## Compose a local tree

```python
from simpler import Worker

with Worker(level=4) as parent:
    child = Worker(level=3, platform="a2a3sim", runtime="tensormap_and_ringbuffer",
                   device_ids=[0], l2_transport="mailbox")
    worker_id = parent.add_worker(child)
    parent.init()
```

The parent initializes the L3 in the child process. Use the ID returned by
`add_worker()` for directed submissions to this child.

## Place one L3 on each host

Start the application on the first host. Replace the example addresses
with IPv4 addresses reachable from both hosts. Supply `args` as the
`TaskArgs` for `my_app:dispatch`. The L4 root runs `route` locally and
uses the dispatcher handle to submit to an L3.

```python
from simpler import Worker
from simpler.worker import RemoteCallable

deployment = {
    "controller_host": "192.0.2.10",
    "children": [
        {"device_ids": [0]},
        {"host": "192.0.2.20", "device_ids": [0]},
    ],
}
with Worker(level=4, deployment=deployment, platform="a2a3sim") as worker:
    handle = worker.register(RemoteCallable("my_app:dispatch"), workers=[0, 1])

    def route(orch, args, cfg):
        orch.submit_next_level(handle, args, cfg, worker=1)

    entry = worker.register(route, kind="orch")
    worker.init()
    worker.run(entry, args)
```

```text
L4 application @ 192.0.2.10
|-- L3 worker 0 @ 192.0.2.10
|   `-- L2 worker 0 @ 192.0.2.10 device 0
`-- L3 worker 1 @ 192.0.2.20
    `-- L2 worker 0 @ 192.0.2.20 device 0
```

The L3 worker ID is its index in `children`. In this example,
`orch.submit_next_level(handle, args, cfg, worker=1)` selects the second L3.
That rank imports `my_app:dispatch` and runs it with its own orchestrator.
Its chip has local worker ID 0. MPI groups ranks by host, so always use
the logical worker ID for submission.

On Linux, A2/A3, A5 and their simulators support Direct MPI with
`tensormap_and_ringbuffer` and `host_build_graph`. Standalone A5 and A5Sim
L3 workers default to mailbox. Set `l2_transport="mpi"` to opt in.
For standalone L3 and L4 Direct MPI, omit `comm_profile` or set it to
`"a5-fabric-v1"` on A5 hardware and `"sim"` on A5Sim. Worker construction
rejects a mismatch even when L4 infers the platform from its children.

On real A5 devices in one superpod, global Device domains map HBM windows
through Fabric V2. Local mailbox domains use IPC for peer mappings.
[Domain teardown](comm-domain.md#unified-creation-and-reuse) keeps owner
windows until all peers confirm unmapping. An unconfirmed release prevents reuse.
For defaults and SubWorker placement, see the
[Python API reference](user/reference/python-api.md#l4-direct-mpi-deployment).

## Start and close the tree

Automatic deployment requires Linux and [matching MPICH, mpi4py and native builds](developer-guide.md#building-with-mpi).
Call the first MPI Worker's `init()` on the main thread. Every rank must
be able to import the dispatcher's module. If the hosts use different
checkouts, set `mpi_python_executable` to a wrapper at the same absolute
path on both hosts. Each wrapper enters its own checkout and executes
its own Python interpreter. For SSH launch, verify non-interactive access
from the controller to the peer before starting the application.

The application owns rank 0. The supervisor launches the executor ranks,
checks readiness and collects per-rank cleanup reports. The hosts need
network access to the controller's startup and cleanup listeners.
After `init()` returns, tasks and control messages travel over MPI.
See the [protocol](direct-mpi/protocol.md) for frame encoding and ordering.

On one host, Direct MPI shares ordinary Host tensors by file descriptor.
Across hosts, it stages readable views at dispatch and returns writable views on successful
completion. Use [resident remote buffers](direct-mpi/buffers.md#resident-remote-buffers)
to keep Host data on a selected L3 across runs. Two L3 ranks on one host
can share a window of that allocation through `remote_export()` and
`remote_import()`. Use [communication domains](comm-domain.md) for shared
device windows.

`close()` stops admission, drains accepted work and requests shutdown.
For a Worker-managed launch, every executor must acknowledge shutdown and
every rank must confirm successful cleanup. If a final report is missing
or reports failure, `close()` raises even when the launcher exits successfully.
If the supervisor exits with a nonzero status during shutdown, check the
per-rank cleanup records and restart the application before starting another
MPI Worker. This applies even if the local MPI disconnect succeeded.
A missing heartbeat can trigger a coordinated failure.

## Examples

- [Two-host vector groups](../examples/workers/l4/vector_add_mixed_l3/README.md) use Host buffers on both L3 workers.
- [Peer TLOAD](../examples/workers/l4/global_tload_mixed_l3/README.md) allocates one domain across two L3 subtrees.
- [Supervisor launch](../examples/workers/l4/vector_add_mpi_direct_l3/README.md) allocates buffers on two L3 ranks, copies the results back and checks each rank's cleanup report.
