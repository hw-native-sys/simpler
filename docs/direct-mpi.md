# Direct MPI

[Chinese design guide](zh-cn/direct-mpi.md)

The application declares a [WorkerSpec tree](worker-topology.md) and starts
it once with `Worker.init()` on the root host. The root Worker owns the
runtime configuration and program registrations. A [child reference](callable-identity-registration.md#registration-on-a-worker-tree)
selects a scope in that tree from the application process. All edges in the
tree use one transport.

- **Local Mailbox** connects child processes on one host over shared memory.
- **Direct MPI** places every non-root node on its own MPI rank. A tree
  that spans hosts always uses Direct MPI. The default `transport="auto"`
  selects it automatically. An explicit `"mailbox"` rejects that placement.

## Compose a local tree

The L3 inherits its host from the L4. Its L2 owns device 0 on that host.
Use `transport="mpi"` to run the same declaration with Direct MPI.

```python
from simpler import Worker, WorkerSpec

l3 = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
pod = WorkerSpec(4, children=[l3])
with Worker(pod, platform="a2a3sim", transport="mailbox") as worker:
    worker.init()
```

## Place one L3 on each host

Start the Python application on the first host. Replace the addresses with
reachable IPv4 addresses. Each L3 owns device 0 on its own host.

```text
L4 @ 192.0.2.10
|-- L3 name=l3_a id=0 @ 192.0.2.10
|   `-- L2 id=0 device=0
`-- L3 name=l3_b id=1 @ 192.0.2.20
    `-- L2 id=0 device=0
```

Make `my_app.dispatch(orch, args, cfg)` importable on both hosts. This
example assumes it accepts empty task arguments. Register it on both L3s
and submit to `l3_b` by name. A logical worker ID belongs to its parent
and remains independent of the MPI rank assigned at launch.

```python
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

pod = WorkerSpec(4, host="192.0.2.10", children=[
    WorkerSpec(3, name="l3_a", children=[WorkerSpec(2, device_id=0)]),
    WorkerSpec(3, name="l3_b", host="192.0.2.20", children=[WorkerSpec(2, device_id=0)]),
])

with Worker(pod, platform="a2a3sim") as worker:
    dispatch = worker.register("my_app:dispatch", kind="orch", level=3)

    def route(orch, args, cfg):
        orch.submit_next_level(dispatch, args, cfg, worker=orch.topology["l3_b"])

    entry = worker.register(route, kind="orch")
    worker.init()
    worker.run(entry, TaskArgs())
```

On Linux, A2/A3, A5 and their simulators support Direct MPI with
`tensormap_and_ringbuffer` and `host_build_graph`. Standalone A5 and A5Sim
L3 workers default to mailbox. Set `transport="mpi"` to opt in.
For Direct MPI, omit `comm_profile` or set it to
`"a5-fabric-v1"` on A5 hardware and `"sim"` on A5Sim. Worker construction
rejects a mismatch with the root platform.

For both runtimes, standalone and nested L3 workers negotiate
[L2 staging](direct-mpi/protocol.md#direct-mpi-l2-staging) at startup.
The grant includes the running task. A grant of one keeps dispatch serial.
With a larger grant, the scheduler can queue independent successors on the
same L2. Only the oldest eligible successor can launch early, after the
predecessor has launched and the runtime has confirmed native preparation.
With staging-capable L2 children, a nested L3 can also negotiate
[two requests from L4](direct-mpi/protocol.md#two-l4-requests-to-the-same-l3).

On A2/A3, the L3 first tries Fabric V2 for a Device domain without workspaces.
If export reports 207000 and the selected L2s share the L3 host, the
[whole domain can retry with VMM IPC](comm-domain.md#unified-creation-and-reuse).
Task dispatch and control still use Direct MPI.

On real A5 devices in one superpod, global Device domains map HBM windows
through Fabric V2. Local mailbox domains use IPC for peer mappings.
[Domain teardown](comm-domain.md#unified-creation-and-reuse) keeps owner
windows until all peers confirm unmapping. An unconfirmed release prevents reuse.
For defaults and SubWorker placement, see the
[Worker topology guide](worker-topology.md#start-and-close-a-tree).

## Start and close the tree

Start the application once on the root host. `Worker.init()` requires Linux
and [matching MPICH, mpi4py and native builds](developer-guide.md#building-with-mpi)
for Direct MPI. Put MPICH's `mpirun` on `PATH`. Call the first MPI Worker's
`init()` on the main thread. For SSH launch, verify non-interactive access
from the root host to its peers. All hosts must reach the startup and
cleanup listeners on the root host.

If hosts use different checkouts, set `mpi_python_executable` on the root
Worker to a wrapper at the same absolute path on every host. Each wrapper
enters its local checkout and executes the local Python interpreter.
Each selected scheduler must be able to import its orchestration module.

The application process owns rank 0. Its internal supervisor launches
all non-root ranks, including local children. The root resolves placement,
IDs and settings once. Each rank uses the assigned topology and initializes
its own resources. For the example above, the startup order is

```text
Application              Supervisor             L3, L2 ranks
Worker(pod)
register(...)            (programs pending in application)
init()  ----------------> mpirun --------------> validate placement
                          <--------------------- ready
        <---------------- prepared
join as rank 0 <-------------------------------> join as executor ranks
                          allow initialization -> prepare child routes
publish registrations -------------------------> install on selected targets
init() returns <-------------------------------- acknowledge
```

To distribute Python source to non-root schedulers, set `startup_artifacts`
on the root Worker. The supervisor reads each archive once. Before joining
MPI, each non-root scheduler verifies and installs the same archives.
The root, L2 ranks and SubWorkers skip installation. Installation makes
the modules importable without executing their source.

For example, package `entry.py` with a `dispatch(orch, args, cfg)` function
at the root of a USTAR archive. Supply the expected SHA-256 digest as
`expected_sha256`. The prefix `my_app` makes the module available as
`my_app.entry` on each L3.

```python
from simpler.startup_artifacts import StartupArtifactSpec

archive = StartupArtifactSpec("tasks.tar.gz", expected_sha256, "my_app")
with Worker(pod, platform="a2a3sim", startup_artifacts=[archive]) as worker:
    dispatch = worker.register("my_app.entry:dispatch", kind="orch", level=3)
    worker.init()
```

The [application root](callable-identity-registration.md#registration-on-a-worker-tree)
registers programs and starts runs. Initial and live registrations use
the same [MPI controls](direct-mpi/protocol.md#control-payload). To prepare
local resources, dispatch an orchestration to the target scheduler.
For example, an L3 can create a retained [communication domain](comm-domain.md)
on its first call and look it up by name on later calls.

On one host, Direct MPI can share exportable Host buffers by file descriptor.
For a writable private file mapping on Linux, the owner stages the requested
view even when the SubWorker runs on the same host. It copies inputs at
dispatch and writes outputs back to the owner's mapping only on success.
The file itself remains unchanged. Across hosts, Direct MPI stages readable
views and returns writable views on successful completion. Use [resident remote buffers](direct-mpi/buffers.md#resident-remote-buffers)
to keep Host data on a selected L3 across runs. Two L3 ranks on one host
can share a window of that allocation through `remote_export()` and
`remote_import()`. Use [communication domains](comm-domain.md) for shared
device windows.

`close()` stops admission, drains accepted work and requests shutdown.
Every executor must acknowledge shutdown and
every rank must confirm successful cleanup. If a final report is missing
or reports failure, `close()` raises even when the launcher exits successfully.
If the supervisor exits with a nonzero status during shutdown, check the
per-rank cleanup records and restart the application before starting another
MPI Worker. This applies even if the local MPI disconnect succeeded.
A missing heartbeat can trigger a coordinated failure.

## Examples

- [Two-host vector groups](../examples/workers/l4/vector_add_mixed_l3/README.md) use Host buffers on both L3 workers.
- [Peer TLOAD](../examples/workers/l4/global_tload_mixed_l3/README.md) allocates one domain across two L3 subtrees.
- [Two-host Vector Add](../examples/workers/l4/vector_add_mpi_direct_l3/README.md) allocates buffers on two L3 ranks, copies the results back and checks each rank's cleanup report.
