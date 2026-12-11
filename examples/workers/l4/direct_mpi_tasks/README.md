# Independent Direct MPI tasks

This CPU example uses the existing Direct MPI supervisor and an independent
client in one L4 `run`. Compute targets an L3; transfer targets a Host worker ID.
Host callbacks simulate compute/transfer. Save the placement as `topology.json`:

```json
{
  "controller_host": "127.0.0.1",
  "executor_ranks": [
    {"rank":1,"worker_id":0,"host":"127.0.0.1","platform":"a2a3sim","device_ids":[0,1]},
    {"rank":2,"worker_id":1,"host":"127.0.0.1","platform":"a2a3sim","role":"subworker"},
    {"rank":3,"worker_id":2,"host":"127.0.0.1","platform":"a2a3sim","role":"subworker"}
  ]
}
```

With MPI, `mpi4py` and Simpler's simulation runtimes installed, create a private
directory and start the supervisor and client in separate terminals:

```bash
mkdir -m 700 /tmp/task-example
python -m examples.workers.l4.direct_mpi_tasks.main run /tmp/task-example/control.sock --topology topology.json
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

For pure Host execution, keep only the Host nodes with worker IDs 0/1 and MPI
ranks 1/2; pass `--host-only` to the client. Its gate proves independent progress
without a compute L3/card. The placement above uses application-mapped IDs 1/2.
