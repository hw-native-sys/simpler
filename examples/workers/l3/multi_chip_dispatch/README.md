# `multi_chip_dispatch/` — two chips, one orchestration, one SubWorker

Dispatches the same `vector_add` `ChipCallable` to two chips (each with its own
input tensors), then fires a Python `SubWorker` callable that depends on both
chip outputs. The smallest correct L3 program.

## What's new vs. L2 `vector_add`

| Concept | Where it shows up in `main.py` |
| ------- | ------------------------------ |
| Shared-memory tensors | `torch.randn(...).share_memory_()` for forked mailbox children |
| `TensorArgType` tags | `INPUT` / `OUTPUT_EXISTING` drive DAG dependency tracking |
| ChipCallable handle | `chip_handle = worker.register(chip_callable)` **before** `init()` |
| Python SubWorker | `sub_handle = worker.register(fn)` **before** `init()` |
| `WorkerSpec(3, ...)` | Two chips and one Python SubWorker in `children` |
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
its `TaskArgs` includes both `host_out[0]` and `host_out[1]` tagged `INPUT`.
The scheduler infers this from the tags; you never list dependencies
explicitly.

## The lifecycle, step by step

### 1. Pre-init — shared-memory tensors + callable registration

```python
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType
from simpler_setup.torch_interop import make_tensor_arg

host_a = [torch.randn(128, 128).share_memory_() for _ in device_ids]
host_b = [torch.randn(128, 128).share_memory_() for _ in device_ids]
host_out = [torch.zeros(128, 128).share_memory_() for _ in device_ids]

chips = [WorkerSpec(2, device_id=device) for device in device_ids]
node = WorkerSpec(3, children=[*chips, WorkerSpec(kind="sub", name="notify")])
worker = Worker(node, platform=platform)

def subworker(sub_args): ...
chip_handle = worker.register(chip_callable)
sub_handle = worker.register(subworker, workers=[worker.topology["notify"]])
```

The example assigns chip Worker IDs 0 and 1 for any pair of device numbers.
The Python SubWorker also gets ID 0 because the parent numbers each kind
independently.

With local mailbox children, `share_memory_()` makes the tensors available
through inherited mappings. Direct MPI handles transfers on each route.
The registrations above seed child registries before the first DAG dispatch.

### 2. `init()` starts the tree

`worker.init()` starts two chip Workers, one Python SubWorker and the
parent's C++ scheduler. On A2/A3, including simulation, this standalone
L3 defaults to Direct MPI. On A5 and A5Sim it defaults to local mailboxes.
For a local mailbox run on either platform, pass `transport="mailbox"`.

### 3. Orchestration function — submit nodes

```python
def orch_fn(orch, _args, cfg):
    for i, chip in enumerate(orch.topology.workers):
        chip_args = TaskArgs()
        chip_args.add_tensor(make_tensor_arg(worker, host_a[i]),   TensorArgType.INPUT)
        chip_args.add_tensor(make_tensor_arg(worker, host_b[i]),   TensorArgType.INPUT)
        chip_args.add_tensor(make_tensor_arg(worker, host_out[i]), TensorArgType.OUTPUT_EXISTING)
        orch.submit_next_level(chip_handle, chip_args, cfg, worker=chip)

    sub_args = TaskArgs()
    for i in range(len(device_ids)):
        sub_args.add_tensor(make_tensor_arg(worker, host_out[i]), TensorArgType.INPUT)
    orch.submit_sub(sub_handle, sub_args, worker=orch.topology["notify"])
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

After this returns, all tags on `host_out` are satisfied: chip tasks have
written, sub task has run.

### 5. Verify + close

The parent reads the chip results in `host_out` once `worker.run()` returns.

```python
for i in range(len(device_ids)):
    assert torch.allclose(host_out[i], expected[i], rtol=1e-5, atol=1e-5)
worker.close()
```

## Run

```bash
python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1
```

The Linux application prints the following lines among the runtime messages.

```text
[multi_chip_dispatch] devices=[0, 1]
[multi_chip_dispatch] compiling kernels for a2a3sim...
[multi_chip_dispatch] init worker...
[multi_chip_dispatch] running DAG (2 chip tasks + 1 sub)...
[multi_chip_dispatch] subworker fired (received 2 tensor refs) ✅
[multi_chip_dispatch] chip 0: max |out - expected| = 0.000e+00
[multi_chip_dispatch] chip 1: max |out - expected| = 0.000e+00
[multi_chip_dispatch] all golden checks PASSED ✅
```

On real hardware (`-p a2a3 -d 0-1`) device memory is a separate address space
from host memory, but the runtime handles DMA transparently based on the
`TensorArgType` tags — the user-side code is identical to sim.

### Direct MPI across one or more hosts

Run your application with `python app.py`. The example below places one
chip on each host and uses physical device 4 on both. The L3 application
submits tasks to logical IDs 0 and 1. Replace the sample IPv4 addresses
with reachable addresses on the two hosts.

```python
from simpler import Worker, WorkerSpec

local, peer = "192.0.2.10", "192.0.2.20"
node = WorkerSpec(
    3,
    host=local,
    children=[WorkerSpec(2, device_id=4), WorkerSpec(2, host=peer, device_id=4)],
)
worker = Worker(node, platform="a5")
try:
    worker.init()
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

Standalone `a2a3` and `a2a3sim` L3 Workers with chip children use
Direct MPI by default for both runtimes. A5 and A5Sim support Direct MPI
with `tensormap_and_ringbuffer`. Select `transport="mpi"` on one host or
set a remote `host` on any child to select MPI automatically.
A5 Direct MPI supports ordinary device buffers and staged Host tensors.
Onboard A5 also supports [exportable device buffers](../../../../docs/user/reference/python-api.md#shared-device-buffers).
Fabric V2 requires a shared SuperPoD. IPC requires the same host and device.
Global communication windows remain unavailable through A5 Direct MPI.
As with the A5 mailbox,
a peer failure can cancel a task before launch. Peer cancellation does not
interrupt a kernel already running on an A5 device.

Omitting a child's `host` selects its parent's host. Set the root `host`
explicitly when routes to peers use different local interfaces. Logical
Worker and SubWorker IDs stay fixed when MPI groups ranks by host.

A CPU-only L3 with local SubWorkers uses mailboxes by default. For Direct
MPI across hosts, declare each Python process on its target host.

```python
pool = WorkerSpec(
    3, host=local, children=[WorkerSpec(kind="sub"), WorkerSpec(kind="sub", host=peer)]
)
worker = Worker(pool, platform="a2a3sim")
```

Use `orch.submit_sub(handle, args, worker=1)` to target the peer. The
same two SubWorkers can share a `children` sequence with chip Workers.

Direct MPI supports regular Host tensors from `Worker.create_buffer()`,
worker-wide ring sizing, and chip diagnostics. Use
`Worker.flush_diagnostics()` to wait for reports from L2 and
`Worker.device_memory_info(worker_id)` to query an onboard chip. For local
workloads using mailbox-specific features, set `transport="mailbox"`.

L2 ranks initialize devices after the application joins the MPI communicator.
After a fatal L2 command failure, the supervisor waits up to
`session_timeout_s` (default 30 seconds) for final cleanup reports
before terminating the remaining MPI job. A rank without a final report has
`unknown` cleanup status. Restart the application after such a failure or
when a dynamic join timeout requests it. After a normal close, the application
can create another MPI Worker.

Direct MPI accepts contiguous Host tensors backed by `make_tensor_arg()` or
`Worker.create_buffer()`. The scheduler stages inputs when a task is ready and writes outputs back
before marking it complete. The ChipCallable signature determines the
transfer direction. TaskArgs tags control dependency tracking. The combined
inline payload is limited to 1 MiB per task. Writable views within each task
must be disjoint. The submission checks these restrictions before scheduling.
CPU SubWorkers started by Direct MPI copy readable Host arguments at dispatch
and return writable arguments on success. Views of one backing retain their
offsets and aliases. The staged arena and the writeback payload each have a
1 MiB limit per task. Use `device_memory(worker_id=...)`
and `committed_device_memory(worker_id)` to manage and query ordinary device
allocations on the selected L2.

## Common pitfalls

- **Private tensors with forked mailbox children.** Use
  `share_memory_()` before the fork so children can write into the parent's
  backing storage.
- **Forgetting `OUTPUT_EXISTING` on writable tensors** → runtime treats them
  as new allocations rather than writing into the provided buffer, and the
  sub task reads from a different tensor than the one the host expects.
- **Skipping `worker.close()`** → leaks chip child processes and shared
  memory segments. See
  [issue #604](https://github.com/hw-native-sys/simpler/issues/604) for the
  kind of downstream CI breakage this causes.

## Next step

For L4 composition, see [Declaring a Worker tree](../../../../docs/design/worker-declarations.md)
and the [Direct MPI vector-add example](../../l4/vector_add_mpi_direct_l3/README.md).
