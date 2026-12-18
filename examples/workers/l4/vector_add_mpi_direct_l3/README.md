# L4 Direct MPI vector add

The application creates two L3 schedulers with [one Worker tree](../two_host.py).
Each L3 has a separate L2 rank per device. The controller uses
`remote_malloc` to allocate the operands and output on each L3, sends a
vector addition to the first L2 on each host, and verifies both results.
L4 registers the chip program on each L3 with `subtree=node`. Each
submission carries the corresponding program handle and an L2 logical ID.
The L3 function reads them with `args.handle(0)` and `args.scalar(0)`.
The A3 example also allocates a global communication domain across the chips.

## Run on the L4 parent

Follow the [two-host setup](../../README.md#examples-that-span-two-machines).
On the application host, replace the example addresses and wrapper path
and run

```bash
python -m examples.workers.l4.vector_add_mpi_direct_l3.main \
    --local-host 192.0.2.10 --remote-host 192.0.2.20 \
    --local-devices 0,1 --remote-devices 0,1 \
    --python /opt/simpler/rank-python
```

`Worker.init()` starts a supervisor process on the application host. The
application owns logical rank 0. The supervisor launches only the executor
ranks and distributes their startup records. The caller provides a
`WorkerSpec` tree and registrations before `init()`.

Pass `startup_hook` or `startup_artifacts` to the root `Worker` to prepare
both L3 schedulers. These options require at least one scheduler below the
root. With `transport="auto"` they select Direct MPI even on one host.
An explicit `transport="mailbox"` rejects them. See the
[startup hook example](../../../../docs/design/worker-declarations.md#prepare-all-direct-mpi-schedulers-below-the-root).

The [Network1 test](test_vector_add_mpi_direct_l3.py) additionally checks
the job, session and worker IDs, final sequence, shutdown command and
successful cleanup for each expected MPI rank.

## A5 declarative compute tests

The A5 cases use the tensor-map and ring-buffer runtime without a global
communication domain. The A5Sim compute tests run on one host by default.
The Network1 tests use two hosts and one A5 device per host.

| Case | Controller host | Peer host |
| ---- | --------------- | --------- |
| `two-l3` | L4, L3 and its L2 | L3 and its L2 |
| `one-l3` | L4, L3 and its first L2 | The same L3's second L2 |

To declare the `two-l3` layout through the Python Worker API, set the L4
root's address and the remote L3's address. Each chip inherits its L3's host.

```python
from simpler import Worker, WorkerSpec

local, peer = "192.0.2.10", "192.0.2.20"
chip = WorkerSpec(2, device_id=0)
pod = WorkerSpec(
    4,
    host=local,
    children=[
        WorkerSpec(3, name="node_a", children=[chip]),
        WorkerSpec(3, name="node_b", host=peer, children=[chip]),
    ],
)
worker = Worker(pod, platform="a5", transport="mpi")
```

For `one-l3`, move the remote address to the second L2.

```python
node = WorkerSpec(3, children=[chip, WorkerSpec(2, host=peer, device_id=0)])
pod = WorkerSpec(4, host=local, children=[node])
worker = Worker(pod, platform="a5", transport="mpi")
```

See [Declaring a Worker tree](../../../../docs/design/worker-declarations.md)
for startup, shutdown and Python SubWorkers on both hosts.

On the controller, prepare the callable, inputs and expected results before
allocating either device. Use the same checkout and cache for execution.

```bash
source .venv/bin/activate
python -m examples.workers.l4.vector_add_mpi_direct_l3.prepare
```

On A5 hosts with IPoURMA interfaces, Simpler filters these interfaces
during MPI initialization. To select a specific reachable interface, set
`UCX_NET_DEVICES` in the controller and rank environments.

The Network1 test reads the prepared data and requires a cache hit. Select
one parameter of `test_network1_declarative_l4_compute` per device allocation.
The two rounds reuse Host Buffers on both routes. Each L3 checks its own
rank and uses an intermediate owned by the expected L2 to compute
`(lhs + rhs) + rhs`. The controller checks the returned bytes and the final
cleanup report from every rank.

## Running it in CI

The Network1 workflow verifies MPICH and mpi4py on both hosts before
reserving devices. It provides `NETWORK1_LOCAL_IP`, `NETWORK1_REMOTE_HOST`
and `NETWORK1_MPI_PYTHON` to pytest. The rank wrapper at that shared
absolute path loads the environment of the device reservation on its host.

## Transport and failure handling

See the [Direct MPI protocol](../../../../docs/direct-mpi/protocol.md) for
task frames, staging and health checks. Workers poll for task progress,
so an idle rank may occupy a CPU core. Heartbeats allow the controller
to detect loss of progress, even when no task is active.

A fatal MPI progress error can abort the job. When the supervisor broadcasts
a coordinated failure, rank 0 wakes pending operations and lets the supervisor
wait for cleanup reports up to the job's cleanup deadline.

A missing heartbeat indicates suspected loss of progress, not proof that an
executor has exited or released its device and communication resources. Resource
reuse requires independent cleanup confirmation.

Normal close stops task admission, sends lifecycle `SHUTDOWN` to each idle
executor, then drains MPI sends. Native `Worker.close()` releases the Python
GIL so progress can release outbound byte credit during teardown. Python
still enforces init-owner thread affinity and serializes close attempts.

### Per-rank close reports

Each executor (including each L2) reports `command=observed` only after validating its own `SHUTDOWN`
frame. It reports `cleanup=succeeded` or `failed` after the command loop's
buffer release, heartbeat channel close, and local `Worker.close()` attempt.
Command-processing errors remain fatal runtime errors and do not by themselves
make the release result `failed`. Buffer-release errors are collected separately,
so they remain visible even when a command also fails; the original command
exception still propagates as a job failure.
The L4 context reports its own close separately; its `command=not_observed`
means close started locally, without an incoming shutdown command. An L4
report does not acknowledge any L3's shutdown or release.

The controller and executors send cleanup records to a dedicated listener
in the supervisor. Each host must be able to reach the controller host.
The supervisor supplies the port and authentication token at startup.
Task frames travel over Direct MPI.

The supervisor writes one JSON line per expected rank to standard output
under the `mpi_direct_cleanup` key. The Network1 test captures this output
after `Worker.close()` and checks each record against the declared topology.

| `sequence` | Meaning |
| ---------- | ------- |
| 0 | No report reached the supervisor. |
| 1 | Close began. The release result is unknown. |
| 2 | Close finished. Check `cleanup` and `failures` for the local release result. |

A successful report describes local cleanup. Process exit is tracked
separately as `process_exit=unknown`. The supervisor's exit code applies
to the job as a whole. A crash, abort or stalled close may leave an
incomplete report.

### Job failure handling

The supervisor owns the launcher process group; the launcher owns the MPI
world. A rank failure, invalid frame, or shared credit/health timeout fails
the whole world. Fatal runtime errors call `MPI_Abort`. A controller crash relies
on the launcher's rank-failure cleanup. A network partition is detected through
MPI errors or the finite session/heartbeat deadline.
The supervisor runs on Python's main thread. On `SIGTERM` or `SIGHUP` it
terminates the launcher's process group and restores the caller's signal
handlers after cleanup. Each startup peer has one absolute read deadline,
capped at five seconds and the remaining startup budget; fragmented messages
cannot extend it. Unauthenticated connections are ignored, while authenticated
rank or state inconsistencies fail startup immediately. When a rank reports a
startup error, the supervisor gives all ranks one shared `session_timeout_s`
budget to close their workers and hooks before it terminates the job. The first
startup error is preserved. The sender and the receiving rank both enforce
the 64-archive limit before encoding or installing startup artifacts.
MPI launcher's rank variables take priority over an inherited `SLURM_PROCID`,
which is only a fallback.
MPICH and Open MPI command construction is covered by unit tests. The CPU
integration test exercises a real three-rank roundtrip, kills rank 0, and stops
an executor while the controller is idle to check that no rank survives;
launcher cleanup is verified with MPICH 4.1.3.
Open MPI cleanup and cross-host partitions still require validation in the
deployment environment.
