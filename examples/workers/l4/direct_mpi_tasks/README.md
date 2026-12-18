# Independent Direct MPI tasks

The server runs one L4 `Worker(deployment=...)` with a simulated two-device
L3 (ID 0) and independent Host Subworkers (IDs 1 and 2). The server registers
the same Python transfer function on both with `workers=[1, 2]`. Simpler
starts the MPI ranks and handles shutdown.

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
