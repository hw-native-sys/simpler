# Independent Direct MPI tasks

The server runs one L4 Worker with a simulated two-device L3 (ID 0) and
two independent Python SubWorkers (IDs 1 and 2).

```python
from simpler import Worker, WorkerSpec

chips = [WorkerSpec(2, device_id=i) for i in (0, 1)]
root = WorkerSpec(
    4,
    children=[
        WorkerSpec(3, children=chips),
        WorkerSpec(kind="sub", worker_id=1),
        WorkerSpec(kind="sub", worker_id=2),
    ],
)
worker = Worker(root, platform="a2a3sim", transport="mpi")
```

The server registers `compute` on the L3 with `workers=worker.topology.workers`
and `transfer` on both SubWorkers with `workers=[1, 2]`.
Simpler starts the MPI ranks and handles shutdown.

With MPI, `mpi4py` and the Simpler simulation runtime installed, create a private
directory. Run the server and independent client in separate terminals.

```bash
mkdir -m 700 /tmp/task-example
python -m examples.workers.l4.direct_mpi_tasks.main run /tmp/task-example/control.sock
python -m examples.workers.l4.direct_mpi_tasks.main client /tmp/task-example/control.sock --directory /tmp/task-example
```

Commands contain `request_id`, `task_id`, `task_type`, `target_instance` and
`parameters`. Every accepted/terminal receipt echoes the identity; a transfer's
receipt also names its local `rank`. Native submissions remain on the L4 callback
thread. Per-target observers drain accepted tasks before the connection closes.
Routing errors preserve task identity and the connection; timeouts report
`pending` before the actual terminal. Session termination reports `unknown`.

The client holds local rank 0 at a FIFO gate. The next P calculation and another
request's rank-1 communication task must finish before it releases that gate.
Business ordering belongs to the client; L4 does not count chunks or gate Decode.
Applications retain their buffer exports until communication completion is known;
an unknown result requires reconciliation before releasing KV or Fabric windows.
