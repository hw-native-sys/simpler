# `multi_chip_dispatch/` — two chips, one orchestration, one SubWorker

Dispatches the same `vector_add` `ChipCallable` to two chips (each with its own
input tensors), then fires a Python `SubWorker` callable that depends on both
chip outputs. The smallest correct L3 program.

## What's new vs. L2 `vector_add`

| Concept | Where it shows up in `main.py` |
| ------- | ------------------------------ |
| Shared host buffers | `worker.create_buffer(t)` retains shared Torch storage across fork. `worker.create_buffer(nbytes)` allocates named storage for other launch modes. |
| `TensorArgType` tags | `INPUT` / `OUTPUT_EXISTING` drive DAG dependency tracking |
| ChipCallable handle | `chip_handle = worker.register(chip_callable)` **before** `init()` |
| Python SubWorker | `sub_handle = worker.register(fn)` **before** `init()` |
| `Worker(level=3)` config | `device_ids=[0, 1]`, `num_sub_workers=1` |
| Orchestration | `orch.submit_next_level(chip_handle, ...)` per chip + `orch.submit_sub(sub_handle, args)` |

## Layout

```text
multi_chip_dispatch/
  main.py
  kernels/
    aiv/vector_add_kernel.cpp       # same kernel as l2/vector_add (copy)
    orchestration/vector_add_orch.cpp  # same orch as l2/vector_add (copy)
  README.md
```

Both kernel files are verbatim copies from `../../l2/vector_add/kernels/` —
kept in this directory so each example is independently readable. If you've
read through the L2 example the kernel / orchestration sources are already
familiar.

## The DAG

```text
                         ┌────────────────────┐
                         │  vector_add on     │
                         │  chip 0            │ ──┐
                         │  (a0, b0) → out0   │   │
                         └────────────────────┘   │
                                                  ▼
                                         ┌───────────────┐
                                         │  SubWorker    │
                                         │  (Python fn)  │
                                         └───────────────┘
                                                  ▲
                         ┌────────────────────┐   │
                         │  vector_add on     │   │
                         │  chip 1            │ ──┘
                         │  (a1, b1) → out1   │
                         └────────────────────┘
```

Three nodes, two edges. The sub waits until **both** chip tasks finish because
its `TaskArgs` includes both chips' output buffers tagged `INPUT`.
The scheduler infers this from the tags; you never list dependencies
explicitly.

## The lifecycle, step by step

### 1. Register callables before initialization

```python
def subworker(sub_args): ...

chip_handle = worker.register(chip_callable)
sub_handle = worker.register(subworker)
```

This example calls **`register()` before `init()`** for every callable — both
the `ChipCallable` dispatched to chips and the Python sub functions — so
startup can seed child registries and pre-warm chip callables before the first
DAG dispatch.

### 2. Prepare host buffers for the child processes

The example allocates two input buffers and one output buffer per chip. With
local fork and Torch's `file_descriptor` sharing strategy, it registers each
shared CPU tensor before `init()`. Passing temporary tensors leaves the Worker
holding the storage references across fork.

```python
shape = (N_ROWS, N_COLS)
host_buffers = [
    [worker.create_buffer(torch.empty(shape, dtype=torch.float32).share_memory_()) for _ in range(3)]
    for _ in device_ids
]
worker.init()
```

The A5 simulator uses the fork path above with Torch's `file_descriptor`
sharing strategy. A2A3 uses Direct MPI by default and A5 hardware can start
chips with exec. For these platforms and for Torch's `file_system` sharing
strategy, the example initializes the Worker first and allocates named shared
memory with `worker.create_buffer(N_ROWS * N_COLS * 4)` for each buffer.
Both paths generate the inputs directly in their shared storage after startup.
For example, the parent can fill an input with
`torch.frombuffer(a.host_view(), dtype=torch.float32).normal_()`.

### 3. Orchestration function — submit nodes

```python
def orch_fn(orch, _args, cfg):
    for i, (a, b, out) in enumerate(host_buffers):
        chip_args = TaskArgs()
        chip_args.add_tensor(a.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
        chip_args.add_tensor(b.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
        chip_args.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        orch.submit_next_level(chip_handle, chip_args, cfg, worker=i)

    sub_args = TaskArgs()
    for _, _, out in host_buffers:
        sub_args.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
    orch.submit_sub(sub_handle, sub_args)
```

The orch function runs **in the parent process**. Each `orch.submit_*` adds a
node to the DAG; the scheduler (running on C++ threads) actually picks up the
nodes and dispatches them to the chip child processes. The orch function
returns immediately after submitting all nodes — `Worker.run` will then drain
the DAG before returning.

### 4. `Worker.run(orch_fn, ...)` — blocks until DAG drains

```python
worker.run(orch_fn, args=None, config=CallConfig())
```

When the call returns, the chip tasks have written the outputs and the sub task has run.

### 5. Verify + close

The parent can read the chip outputs directly through Torch views. Drop all
views before calling `release_buffer`. The example releases the buffers while
the children are still running, then shuts down the Worker.

```python
for i, (_, _, out) in enumerate(host_buffers):
    actual = torch.frombuffer(out.host_view(), dtype=torch.float32)
    matches = torch.allclose(actual, expected[i], rtol=1e-5, atol=1e-5)
    del actual
    assert matches

for buffers in host_buffers:
    for buf in buffers:
        worker.release_buffer(buf)
worker.close()
```

## Run

```bash
python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1
```

Example output from simulation:

```text
[multi_chip_dispatch] devices=[0, 1]
[multi_chip_dispatch] compiling kernels for a2a3sim...
[multi_chip_dispatch] init worker...
[multi_chip_dispatch] running DAG (2 chip tasks + 1 sub)...
[chip_process pid=... dev=0] ready
[chip_process pid=... dev=1] ready
[multi_chip_dispatch] subworker fired (received 2 tensor refs) ✅
[multi_chip_dispatch] chip 0: max |out - expected| = 0.000e+00
[multi_chip_dispatch] chip 1: max |out - expected| = 0.000e+00
[multi_chip_dispatch] all golden checks PASSED ✅
```

On real hardware (`-p a2a3 -d 0-1`) device memory is a separate address space
from host memory, but the runtime handles DMA transparently based on the
`TensorArgType` tags — the user-side code is identical to sim.

### Direct MPI across one or more hosts

Run your application with `python app.py` and pass the deployment to its
`Worker(level=3)`. `Worker.init()` starts an L2 rank for each card. For example,
use one local card and one remote card:

```python
worker = Worker(
    level=3,
    platform="a2a3",
    runtime="tensormap_and_ringbuffer",
    controller_host="192.0.2.10",
    device_ids=[4, 5],
    device_ips=[None, "192.0.2.20"],
)
# Register ChipCallables here.
worker.init()
try:
    worker.run(orchestration, args, config)
finally:
    worker.close()
```

Use Linux with MPICH and mpi4py. Initialize the first Worker on the main thread
unless MPI is already initialized with `MPI_THREAD_MULTIPLE`.
The application is rank 0 and the C++ Scheduler advances Direct MPI
requests. Build Simpler and mpi4py against the same MPI installation, and
make Simpler and the matching Python environment available on each host.
The native extension in an MPI-enabled build links to the MPI shared
libraries. Make those libraries discoverable by the dynamic loader on every
host before importing Simpler, including in applications using mailbox.
See [Building with MPI](../../../../docs/developer-guide.md#building-with-mpi).

For hosts with different rank environments, set `mpi_python_executable` on the
Worker to a wrapper present at the same absolute path on each host. Each copy
of the wrapper sets the working directory, activates its host's environment,
and forwards its arguments to the corresponding Python interpreter.

Standalone `a2a3` and `a2a3sim` Workers using
`tensormap_and_ringbuffer` default to Direct MPI.
For a single host, pass only `device_ids`. For a multi-host deployment, pass
one `device_ips` entry per card. Use `None` or a local IPv4 address for a
local card, and the target IPv4 address for a remote card. Worker IDs follow
the input order even when the launcher groups MPI ranks by host. Set
`controller_host` when the routes to remote hosts use different local addresses.

Direct MPI supports regular Host tensors from `Worker.create_buffer()`, local
Python subworkers, prewarming, and chip diagnostics. Use
`Worker.flush_diagnostics()` to wait for reports from L2 and
`Worker.device_memory_info(worker_id)` to query an onboard chip. For local
workloads using mailbox-specific features, set `l2_transport="mailbox"`.

L2 ranks initialize devices after the application joins the MPI communicator.
After device initialization is released, the application allows the
supervisor the cleanup timeout to collect results and exit. A rank without a
terminal cleanup report stays `unknown`. Restart the application if a dynamic
join timeout requests it.

Direct MPI accepts contiguous Host tensors backed by
`worker.create_buffer(nbytes)`. The scheduler stages inputs when a task is
ready and writes outputs back before marking it complete. The ChipCallable signature determines the
transfer direction. TaskArgs tags control dependency tracking. The combined
inline payload is limited to 1 MiB per task. Writable views within each task
must be disjoint. The submission checks these restrictions before scheduling.
CPU SubWorkers started by Direct MPI map the same named Host buffers. Use
`device_memory(worker_id=...)` and `committed_device_memory(worker_id)` to manage and query ordinary device
allocations on the selected L2.

## Common pitfalls

- **Forgetting `OUTPUT_EXISTING` on writable tensors** → runtime treats them
  as new allocations rather than writing into the provided buffer, and the
  sub task reads from a different tensor than the one the host expects.
- **Skipping `worker.close()`** → leaks chip child processes and shared
  memory segments. See
  [issue #604](https://github.com/hw-native-sys/simpler/issues/604) for the
  kind of downstream CI breakage this causes.

## Next step

For multi-host (L4+) composition, where L3 workers themselves become children
of a higher-level `Worker`, see the unit tests under
`tests/ut/py/test_worker/test_l4_recursive.py` until a dedicated L4 example
lands.
