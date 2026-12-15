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

Run from the checkout root on Linux with a matching MPI-enabled Simpler
build, MPICH, mpi4py and the A5 HBG runtime. Compile once outside the
device allocation. Pass `--platform a5sim` to both compilation and launch
to use the simulator.

```bash
example=examples.workers.l4.direct_mpi_tasks.hbg
python -m "$example" --compile --binary a5.bin
```

On shared servers run the following launches inside device allocations,
substituting the granted IDs. Run the platform precheck on each host.
For two hosts, MPICH must start its remote proxy inside the peer allocation.
Both hosts need the same Python executable path, installed runtime and
importable example modules. Only the controller reads the binary.

```bash
# One L3 with two local L2 workers. Use --devices 0 for a single card.
python -m "$example" --binary a5.bin --devices 0,1 --rounds 6
# Compare the same standalone calculation with mailbox.
python -m "$example" --binary a5.bin --devices 0 --transport mailbox --rounds 6
# One L4 with two local L3s, using alternate entries from the device list.
python -m "$example" --binary a5.bin --nested --devices 0,1
# Two L3s on separate hosts. Supply reachable IPv4 addresses.
python -m "$example" --binary a5.bin --nested --controller "$LOCAL_IP" \
    --peer "$PEER_IP" --devices 0,1 --peer-devices 0,1
```

The standalone L3 explicitly selects MPI, registers a single ChipCallable
and reuses two 16 KiB device Buffers per rank. Rounds alternate targeted
and group submissions when multiple devices are present. Each checks all
4096 FP32 outputs against `2 * input + control + 4`. Timings in `run_ms`
exclude explicit upload and readback. The first run includes cold setup.
`receipt_ms` measures submission through completion, including execution.

In the nested example L3 IDs 0 and 1 each address their own devices from
logical ID 0. Their physical IDs can repeat across hosts. The L4 registers
the chip once. Each L3 looks up its local handle by digest and forwards the
Host inputs, output and graph control tensor. One Host Subworker per chip
follows the L3s in alternating host order, starting with ID 2.

```python
handle = worker.register(transfer, workers=[2, 3])
# In the L4 orchestration callback
receipt = TaskCompletion()
orch.submit_sub(handle, args, worker=2, completion=receipt)
if not receipt.wait(25):
    raise TimeoutError("task still pending")
```

The controller waits for Host 2 to signal entry into a FIFO gate. It checks
independent Host and compute receipts while the gate is closed. A dependent
Host task must wait for Host 2's output and read its four-byte marker after
release. The gate is released in a finally block. A timeout leaves a task
pending. Propagate execution and close errors, and retain outstanding
resources if shutdown cannot be confirmed.

MPI ranks start with independent address spaces. Materialize small inputs as
explicit Host Buffers and load resident weights on their owning devices.
The deployment does not inherit Serving's Python tensors, file descriptors
or window sources. These tasks simulate communication scheduling without
Fabric V2 or KV transfer.
