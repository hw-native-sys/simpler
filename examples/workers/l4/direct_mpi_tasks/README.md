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

## A5 Host Build Graph

Use the same MPI-enabled Simpler build, Python path, MPICH, mpi4py and A5
runtime on every host. Run from the checkout root. Compile before requesting
devices. For simulation, add `--platform a5sim` to both commands.

```bash
example=examples.workers.l4.direct_mpi_tasks.hbg
python -m "$example" --compile --binary a5.bin
```

On shared servers run the platform precheck and each launch inside the
corresponding device allocation. Substitute the granted IDs. For two hosts,
start the MPICH proxy within the peer allocation. Only L4 reads the binary
in a nested launch.

```bash
# One L3 with resident device buffers. Use --devices 0 for one chip.
python -m "$example" --binary a5.bin --devices 0,1
# Two local L3s take alternating entries from the device list.
python -m "$example" --binary a5.bin --nested --devices 0,1
# Two hosts with one chip each. Device IDs are local to each host.
python -m "$example" --binary a5.bin --nested --controller "$LOCAL_IP" \
    --peer "$PEER_IP" --devices 0 --peer-devices 0
```

The standalone L3 alternates targeted and group submissions on multiple
devices. It disables Calendar PGO for diagnostics. Nested workers use the
default policy. The fixed C++ orchestration calls `rt_set_outer_calendar_hash(0)`.
Each L3 reads the chip handle from `args.handle(0)` and forwards the inputs, output
and Host control tensor. Every round checks all 4096 FP32 results against
`2 * input + control + 4`.

L4 places one Host SubWorker per chip after L3 workers 0 and 1. While Host 2
waits on a FIFO, an independent task on Host 3 and one chip submission must
finish. A dependent task on Host 3 must read Host 2's marker after release.
The remaining rounds run with the gate open. These transfers use ordinary
buffers and do not require Fabric or KV movement.
