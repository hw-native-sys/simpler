# Independent Direct MPI tasks

The server runs one L4 `Worker(spec, transport="mpi")` with a simulated two-device
L3 (ID 0) and independent Host Subworkers (IDs 1 and 2). The server registers
the same transfer function on both with `children=worker.topology.subworkers`. Simpler
starts the MPI ranks and handles shutdown.

On Linux with MPICH, `mpi4py` and the Simpler simulation runtime, create a private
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

The client holds local rank 0 at a FIFO gate until the next compute task and
another request's communication task on rank 1 both finish. The client decides
which tasks depend on each other. Keep exported buffers and Fabric windows
alive until communication completes. If the result is `unknown`, confirm
completion before releasing them.

## A5 Host Build Graph

Use the same MPI-enabled Simpler build, Python path, MPICH, mpi4py and A5
runtime on every host. Run from the checkout root. Compile before requesting
devices. For simulation, add `--platform a5sim` to both commands.

```bash
example=examples.workers.l4.direct_mpi_tasks.hbg
python -m "$example" --compile --binary a5.bin
```

On shared servers, run the platform precheck before reserving devices.
Use the granted IDs and run the Python command on the root host. For two
hosts, the root Worker starts Direct MPI. The remote ranks must run in the
peer allocation. Only L4 reads the binary in a nested launch.

```bash
# One L3 with resident device buffers. Use --devices 0 for one chip.
python -m "$example" --binary a5.bin --devices 0,1
# Two local L3s take alternating entries from the device list.
python -m "$example" --binary a5.bin --nested --devices 0,1
# Two hosts with one chip each. Device IDs are local to each host.
python -m "$example" --binary a5.bin --nested --local-host "$LOCAL_IP" \
    --remote-host "$PEER_IP" --devices 0 --remote-devices 0
```

The standalone L3 alternates targeted and group submissions on multiple
devices. It disables Calendar PGO for diagnostics. Nested workers use the
default policy. The fixed C++ orchestration calls `rt_set_outer_calendar_hash(0)`.
Each L3 reads the chip handle from `args.handle(0)` and forwards the inputs, output
and Host control tensor. Every round checks all 4096 FP32 results against
`2 * input + control + 4`.

L4 places one Host SubWorker per chip. The SubWorkers have their own IDs
starting at 0. While the first SubWorker waits on a FIFO, an independent
task on the second SubWorker and one chip submission must finish. A dependent
task on the second SubWorker reads the first SubWorker's marker after release.
The remaining rounds run with the gate open. These transfers use ordinary
buffers and do not require Fabric.
