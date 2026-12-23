# `multi_chip_dispatch/` — two chips, one orchestration, one SubWorker

Dispatches the same `vector_add` `ChipCallable` to two chips (each with its own
input tensors), then fires a Python `SubWorker` callable that depends on both
chip outputs. The smallest correct L3 program.

## What's new vs. L2 `vector_add`

| Concept | Where it shows up in `main.py` |
| ------- | ------------------------------ |
| Shared-memory tensors | `torch.randn(...).share_memory_()` — chip children see the same storage |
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
its `TaskArgs` includes both `host_out[0]` and `host_out[1]` tagged `INPUT`.
The scheduler infers this from the tags; you never list dependencies
explicitly.

## The lifecycle, step by step

### 1. Pre-init — shared-memory tensors + callable registration

```python
host_a   = [torch.randn(...).share_memory_() for _ in device_ids]
host_b   = [torch.randn(...).share_memory_() for _ in device_ids]
host_out = [torch.zeros(...).share_memory_() for _ in device_ids]

def subworker(sub_args): ...
chip_handle = worker.register(chip_callable)   # ChipCallable: BEFORE init()
sub_handle  = worker.register(subworker)        # Python SubWorker: BEFORE init()
```

`share_memory_()` moves the tensor's storage to a `mmap` region. After
`fork()`, the chip child process has that region mapped at the same virtual
address, so when the kernel writes to `host_out[i]`, the parent's tensor sees
it immediately. No explicit copy back.

This example calls **`register()` before `init()`** for child programs — both
the `ChipCallable` dispatched to chips and the Python sub functions — so
startup can seed child registries and pre-warm chip callables before the first
DAG dispatch.

### 2. `init()` — fork + C++ scheduler

Worker allocates `MAILBOX_SIZE` shared-memory mailboxes (one per chip, one per
sub), forks child processes, and starts the C++ scheduler. After this call
returns, 4 processes are alive: parent, sub, chip 0, chip 1.

### 3. Orchestration function — submit nodes

```python
def orch_fn(orch, _args, cfg):
    for i in range(len(device_ids)):
        chip_args = TaskArgs()
        chip_args.add_tensor(make_chip_tensor_arg(host_a[i]),   TensorArgType.INPUT)
        chip_args.add_tensor(make_chip_tensor_arg(host_b[i]),   TensorArgType.INPUT)
        chip_args.add_tensor(make_chip_tensor_arg(host_out[i]), TensorArgType.OUTPUT_EXISTING)
        orch.submit_next_level(chip_handle, chip_args, cfg, worker=i)

    sub_args = TaskArgs()
    for i in range(len(device_ids)):
        sub_args.add_tensor(make_chip_tensor_arg(host_out[i]), TensorArgType.INPUT)
    orch.submit_sub(sub_handle, sub_args)
```

The orch function runs **in the parent process**. Each `orch.submit_*` adds a
node to the DAG; the scheduler (running on C++ threads) actually picks up the
nodes and dispatches them to the chip child processes. The orch function
returns immediately after submitting all nodes — `Worker.run` will then drain
the DAG before returning.

### 4. `Worker.run(entry, ...)` — blocks until DAG drains

```python
entry = worker.register(orch_fn, kind="orch")
worker.run(entry, args=None, config=CallConfig())
```

After this returns, all tags on `host_out` are satisfied: chip tasks have
written, sub task has run.

### 5. Verify + close

Because `host_out` is shared memory, reading it in the parent gives the chip
output directly. No `copy_from` needed.

```python
for i in range(len(device_ids)):
    assert torch.allclose(host_out[i], expected[i], rtol=1e-5, atol=1e-5)
worker.close()
```

## Run

```bash
python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1
```

Expected output (sim, macOS / Linux):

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
`Worker(level=3)`. `Worker.init()` starts an L2 rank for each card. In this
chip-only example, a single L3 controls a local L2 (worker 0) and a remote
L2 (worker 1). Both hosts can use the same device ID.

```python
worker = Worker(
    level=3,
    platform="a5",  # Use "a2a3" for A2/A3.
    runtime="tensormap_and_ringbuffer",
    controller_host="192.0.2.10",
    device_ids=[4, 4],
    device_ips=[None, "192.0.2.20"],
)
# Register ChipCallables here.
worker.init()
try:
    entry = worker.register(orchestration, kind="orch")
    worker.run(entry, args, config)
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
`tensormap_and_ringbuffer` default to Direct MPI on Linux.
Standalone `a5` and `a5sim` Workers use the mailbox by default. For an A5
`tensormap_and_ringbuffer` or `host_build_graph` Worker, set `l2_transport="mpi"` on one host or
pass `device_ips` or `subworker_ips` to place ranks across hosts.
A5 Direct MPI supports ordinary device buffers and staged Host tensors.
Onboard A5 also supports [exportable device buffers](../../../../docs/user/reference/python-api.md#shared-device-buffers).
Fabric V2 requires a shared SuperPoD. IPC requires the same host and device.
A5 Direct MPI can map global Device windows across hosts in the same SuperPoD.
As with the A5 mailbox,
a peer failure can cancel a task before launch. Peer cancellation does not
interrupt a kernel already running on an A5 device.

For a multi-host deployment, pass
one `device_ips` entry per card. Use `None` or a local IPv4 address for a
local card, and the target IPv4 address for a remote card. Worker IDs follow
the input order even when the launcher groups MPI ranks by host. Set
`controller_host` when the routes to remote hosts use different local addresses.

A standalone CPU-only L3 with either `num_sub_workers` or `subworker_ids`
uses local mailbox SubWorkers when the platform, transport and remote placement
are omitted.
Set `platform="a2a3"` or `"a2a3sim"` to use Direct MPI by default on Linux,
or set `l2_transport="mpi"` explicitly. To place
two subworkers on different hosts, set `subworker_ids=[0, 1]` and
`subworker_ips=[None, "192.0.2.20"]`. This list selects Direct MPI and works
with or without devices. Use `orch.submit_sub(handle, args, worker=1)` to
target the second host regardless of the number of L2 workers.

Direct MPI supports regular Host tensors from `Worker.create_buffer()`,
worker-wide ring sizing, and chip diagnostics. Use
`Worker.flush_diagnostics()` to wait for reports from L2 and
`Worker.device_memory_info(worker_id)` to query an onboard chip. For local
workloads using mailbox-specific features, set `l2_transport="mailbox"`.

L2 ranks initialize devices after the application joins the MPI communicator.
After a fatal L2 command failure, the supervisor waits for final cleanup
reports before terminating the remaining MPI job. On physical A2/A3 it
uses the longer of `remote_session_timeout_s` (default 30 seconds) and the
[device cleanup budget](../../../../docs/user/reference/python-api.md)
(default 80 seconds). A rank without a final report has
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
1 MiB limit per task. For larger arguments in a local L3 CPU pool, set
`l2_transport="mailbox"` when constructing the Worker. Use `device_memory(worker_id=...)`
and `committed_device_memory(worker_id)` to manage and query ordinary device
allocations on the selected L2.

## Common pitfalls

- **Not using `share_memory_()`** → chip child sees zeros where it expects
  inputs. `torch` tensors without `share_memory_()` live in each process's
  private heap.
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
