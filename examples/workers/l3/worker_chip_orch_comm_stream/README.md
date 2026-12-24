# worker_chip_orch_comm_stream — closed-loop host/L2 handshake over a shared region

The lower-level counterpart to [`worker_chip_message_queue`](../worker_chip_message_queue/).
Same idea — the host drives a task that is already running — but instead of a
queue with arenas and opcodes, the host and the L2 orchestration share a raw
**region**: one payload area plus a small counter area they signal through.

Three rounds of a strict ping-pong, then a stop:

```text
host: write input  ->  bump data_ready  ->  wait completion  ->  read output
L2:   wait data_ready  ->  transform  ->  bump completion
```

See [`docs/l3-l2-orch-comm.md`](../../../../docs/l3-l2-orch-comm.md) for the
mechanism.

## What this exercises

| Concept | How |
| ------- | --- |
| **Creating the region** | `orch.create_worker_chip_region(worker_id=0, payload_bytes=..., counter_bytes=...)`, described to L2 via `region.descriptor_scalars()`. |
| **Named counters at fixed offsets** | `region.counter(0)` is `data_ready`, `region.counter(64)` is `completion`. The offsets are passed to the kernel as scalars — both sides must agree. |
| **Notify / test / wait** | `counter.notify(seq, NotifyOp.Set)` publishes; `counter.test(seq, WaitCmp.GE)` polls without blocking and returns a snapshot; `counter.wait(seq, WaitCmp.GE, timeout=...)` blocks. The example calls `test` first and only falls back to `wait` when it did not already match — the fast path costs no block. |
| **Explicit payload transfer** | `region.payload_write(offset, tensor, nbytes)` and `payload_read(...)`, at offsets the host lays out itself: header at 0, input at 64, output after the input. |
| **A monotonic sequence as the protocol** | Round *n* sets `data_ready` to *n* and waits for `completion >= n`. `GE`, not `EQ`, so a host that fell behind still makes progress. |
| **In-band shutdown** | The first stop is round `_ROUNDS + 1` with opcode 2 in the header — the same notify path as a data round, no separate channel. |
| **Passing a typed scalar** | `add_scalar(ctypes.c_float(7.0))` stores the float's bits. A ctypes scalar is read at its own width and zero-extended, so the encoding matches C++ `to_u64()`; a bare Python float narrows to single precision. |

## Run

Run on a single device. On Linux, the A2/A3 tests exercise the same Region
with mailbox and Direct MPI. Select one with `-m "not direct_mpi"` or
`-m direct_mpi`. Direct MPI requires MPICH, mpi4py and a native MPI build.
Run the Host and L2 on the same machine so they can share the Region.

```bash
pytest examples/workers/l3/worker_chip_orch_comm_stream --platform a2a3sim
pytest examples/workers/l3/worker_chip_orch_comm_stream --platform a2a3 --manual include --device 0
```

The test file is also the example — `run_closed_loop_stream(platform,
device_id)` is importable directly.

## Reuse one Region across runs

`test_worker_owned_stream` drives two chip tasks on the same L3 Worker.
The Host creates a Region after `worker.init()`, outside the orchestration
callback. Each batch registers the orchestration once with
`worker.register(orch, kind="orch")`. Each `worker.run(root)` then submits
its own chip task.
The first sends data at sequences 1, 2 and 3, followed by STOP at 4.
STOP terminates that task and leaves the counters intact. The second task
starts at 5 and processes fresh input. Its STOP is sequence 8.

```python
run_closed_loop_stream("a5sim", 0, worker_owned=True, runs=2)
```

The example uses internal Worker methods. `run_batch` explicitly releases
the shared Region between runs after the last task returns. The enclosing
`finally` calls `worker.close()`, which also reclaims Regions left live on
error. Code accessing the payload or counters between runs must enter
`worker._worker_chip_region_host_access()`. A live exported Region prevents
joined chip launches. The runtime chooses launch eligibility automatically.

## Measure allocation reuse

Run the benchmark from the checkout root. Choose one lifetime and one batch
size per invocation. Use the same device for both lifetimes.

```bash
python -m examples.workers.l3.worker_chip_orch_comm_stream.benchmark --platform a5sim --device 0 --lifetime orch --runs 8
python -m examples.workers.l3.worker_chip_orch_comm_stream.benchmark --platform a5sim --device 0 --lifetime worker --runs 8
```

For A5 hardware, submit each invocation separately through `task-submit`
with `--platform a5` and the assigned device. The benchmark warms up one run
and then records ten batches by default. JSON output includes each batch's
delegated allocation count and wall time in milliseconds, plus the median
and interpolated 95th percentile. Timing includes Region creation, all
runs, root registration and removal, input generation, output checks and
Region release. Worker startup, chip callable registration, warmup and
shutdown are outside the timed batches.

For 1, 8 or 64 runs, the per-orchestration path allocates 1, 8 or 64 times
and the Worker path allocates once per batch. At one run the reuse benefit
is zero. Both paths submit as many chip tasks as there are runs. Timing
differences include run and communication overhead.

## Endpoint failures

The L2 task calls `report_worker_chip_endpoint_error(endpoint)` on a failed
payload or counter operation. It publishes the provider resource ID before
raising the fatal error, even when A5 returns only a code to the Host.
An invalid channel header has no endpoint identity. In that case the Host
conservatively blocks reuse of all live Worker-owned regions.

## Verification

After each round the host reads the output area and asserts every one of the
16,384 elements equals `input + 7.0` within `1e-5`. Because the check runs
**inside the loop**, a round that returned the previous round's data is caught
immediately — the inputs differ per round by construction (`round_idx * 1000 +
(i % 251)`), so a stale buffer cannot pass.

## File structure

```text
worker_chip_orch_comm_stream/
├── kernels/
│   ├── aiv/
│   │   └── kernel_worker_chip_transform.cpp
│   └── orchestration/
│       └── worker_chip_orch_comm_orch.cpp
├── benchmark.py
├── test_worker_chip_orch_comm_stream.py
└── README.md
```
