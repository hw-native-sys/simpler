# Python API reference

The surface you write against, hand-maintained: what `**config` keys `Worker`
accepts, `CallConfig` defaults, and the argument-order footguns a generator
cannot state. For the complete generated listing of every public symbol and
signature, see the API pages on the
[documentation site](https://www.pypto.ai/simpler/user/reference/api/worker/).
Treat the source as authoritative when the two disagree, and fix this page in the
same change.

`Worker` is available from the package root; the remaining task and callable
types live in `simpler.task_interface`, and the tracing helpers in
`simpler.trace`. All of them resolve on first access, so `import simpler` alone
stays cheap and does not require the `_task_interface` extension.

```python
from simpler import Worker, trace     # or: from simpler.worker import Worker
from simpler.task_interface import (
    ArgDirection, CallConfig, ChipCallable, CoreCallable,
    DataType, TaskArgs, TaskHandle, Tensor, TensorArgType,
)
from simpler_setup import KernelCompiler, SceneTestCase, scene_test
```

## `WorkerSpec` and `WorkerTopology`

Use `from simpler import WorkerSpec, WorkerTopology` to declare a tree and
inspect the `WorkerTopology` returned by `spec.resolve()`. See
[Worker topology](../../worker-topology.md) for placement, IDs and examples.
Passing the declaration to `Worker` makes the resolved tree available as
`worker.topology` before `init()`. The original declaration is `worker.spec`.

## `Worker`

```python
Worker(spec, *, platform="a2a3", runtime="tensormap_and_ringbuffer",
       transport="auto", startup_timeout_s=120, session_timeout_s=30,
       disable_pgo=False, bind_numa_memory=False, collect_across_runs=None,
       comm_profile=None, startup_artifacts=(), **config)
```

A `WorkerSpec` declares every child, device, logical ID and host. Pass only
execution settings at the root. See [starting a tree](../../worker-topology.md#start-and-close-a-tree)
for transport selection, configuration inheritance and MPI preparation.
Use `init()` to start the entire tree. Use `close()` or a `with` block for teardown.

The application root supplies these execution settings. All descendants
inherit the same settings.

| Key | Applies to | Meaning |
| --- | ---------- | ------- |
| `platform` | all | `a2a3`, `a2a3sim`, `a5`, `a5sim`, `a6`. A6 supports single-device L2 with `host_build_graph` only |
| `runtime` | all | `tensormap_and_ringbuffer` or `host_build_graph` |
| `transport` | L3–L6 | `"auto"`, `"mailbox"` or `"mpi"`. Cross-host placement requires Direct MPI. |
| `startup_timeout_s` | all | Time for initialization and pre-registered programs, in seconds. Defaults to 120. |
| `health_timeout_s`, `heartbeat_interval_s` | Direct MPI | Peer health deadline and heartbeat interval. The interval must be shorter than the deadline. |
| `py_control_timeout_s` | schedulers | Maximum wait for a SubWorker control reply, in seconds. Defaults to 30. |
| `comm_profile` | A5 Direct MPI, standalone L3 and L4 | Omit for automatic selection. An explicit value must match the platform, `"a5-fabric-v1"` on A5 hardware or `"sim"` on A5Sim. |
| `disable_pgo` | A5 HBG L2/L3 (including simulation) and A6 HBG L2 | uses static calendars for temporary diagnostics and defaults to `False` |
| `bind_numa_memory` | Linux, forked local A5 HBG chip workers | Defaults to `False`. Request [host memory binding to the assigned CPU node](../../worker-topology.md#host-cpus-for-local-a5-chip-processes), including on a single chip. |
| `workspace_budget_bytes` | onboard L2 | Optional positive byte limit on internal HOST argument staging (retained temporary storage, and read-only input staging on A2/A3 HBG) and three pooled arenas; both owned and borrowed contexts manage these regions by default |
| `heap_ring_size` | all | heap ring sizing |
| `mpi_python_executable` | Direct MPI | Absolute path to the rank interpreter or wrapper on every host |
| `session_timeout_s` | Direct MPI | Session timeout in seconds (default 30). After a fatal L2 failure, the supervisor allows at least this long for cleanup reports. |

For coordinated cleanup on physical A2/A3 and A5, local parents and the
Direct MPI supervisor allow one stream sync timeout for the device drain
and 30 seconds for reset, probe and reporting. The default stream sync
timeout is 50 seconds, giving an 80-second cleanup budget. If the
[timeout ordering](../../troubleshooting/local-timeout-defaults.md) is
invalid, the device and parent both use the default timeout.

Local mailbox parents allow at least 60 seconds for normal shutdown. A child
that reports using Core swimlane profiling with serial cleanup gets at least
120 seconds. Nested schedulers pass this requirement up the tree.

Direct MPI uses the longer of the largest device cleanup budget and
`session_timeout_s`. A device rank that must close immediately after a fatal
command notifies the supervisor before starting teardown. The supervisor
stops waiting when all ranks have reported. The budget limits the wait for
reports and cannot guarantee recovery.

On A5 and A5Sim, each Direct MPI rank checks its own host when MPI first
initializes. If the host has `ipourma*` interfaces and `UCX_NET_DEVICES` is
unset, Simpler shortens the MPICH port name by excluding those interfaces.
It includes other interfaces unless their state is `down`, plus native RDMA
ports when present. Simpler leaves discovery to UCX if it cannot read the
full list from sysfs, the list is empty or exceeds 64 entries, or an entry
contains a comma or equals `all`.

The application shares one MPI initialization across Workers, even across
platforms. If your hosts communicate over IPoURMA, set `UCX_NET_DEVICES`
to a reachable interface on each host before starting the first MPI Worker.
Setting `UCX_NET_DEVICES=all` restores UCX discovery. On hosts with many
addresses, the port name can still exceed mpi4py's limit after filtering.
If the application's `MPI.Open_port()` fails, restart the application before
starting another MPI Worker. For an oversized port name, set `UCX_NET_DEVICES`
to a reachable interface before restarting.
See the [A5 Direct MPI example](../../../examples/workers/l3/multi_chip_dispatch/README.md#direct-mpi-across-one-or-more-hosts).

### SubWorker IDs and placement

Declare a CPU leaf with `WorkerSpec(kind="sub")`. Compute and CPU children
have independent logical IDs under each parent. Use a unique sibling name
to select a child. Read the resolved ID from `worker.topology` when needed.
An omitted address inherits the parent's address. Use one IPv4 address per
machine and install matching Linux MPICH, mpi4py and Simpler builds on both.

Direct MPI selects Host storage per hop, including inside nested L3s.
A same-host CPU SubWorker can reuse the original Host FD. Access only
declared elements and release all callback views before returning. Shared
writes may be visible even on failure or cancellation. Restore or fully
overwrite those ranges before the next Run, or use independent outputs.
A failed producer blocks pending dependents. Successful group members
are not rolled back.

Cross-host and unshareable views use copies. Only successful, uncancelled
tasks with validated results and any required release acknowledgment
publish writable elements. Each task may stage and return up to 512 MiB
each, excluding shared views. Staging includes leading offsets and counts
overlapping prefixes once. Writeback counts each writable extent including
stride gaps. If either total exceeds 1 MiB, the Worker reserves the arena
against its 2 GiB staging budget and transfers chunks of at most 4 MiB.
See the [Direct MPI protocol](../../direct-mpi/protocol.md#task-payload).

```python
from simpler import Worker, WorkerSpec

spec = WorkerSpec(3, host="192.0.2.10", children=[
    WorkerSpec(2, name="chip", device_id=0),
    WorkerSpec(kind="sub", name="local"),
    WorkerSpec(kind="sub", name="peer", host="192.0.2.20"),
])

with Worker(spec, platform="a2a3sim") as worker:
    transfer = worker.child("peer").register(copy_data, kind="sub")
    worker.init()
    # In the root orchestration, use orch.submit_sub(transfer, args).
```

For an L4 tree, declare the L3 schedulers in `children`. Register their
importable orchestration with `worker.register(stage, kind="orch", level=3)`.
Register the L2 program once with `chip = worker.register(program)`. Pass the
handle to the L3 through `TaskArgs.add_handle(chip)`. The L3 reads it with
`args.handle(0)` and submits it to its own children. See
[Direct MPI](../../direct-mpi.md) for the launch sequence and requirements.

### Lifecycle

| Method | Notes |
| ------ | ----- |
| `child(name_or_node) -> WorkerRef` | Select a direct child of a declared tree. The reference can select children and manage its own registrations. |
| `register(target, *, kind=None, level=None, children=None, disable_pgo=False) -> CallableHandle` | On [a declared Worker tree](../../callable-identity-registration.md#registration-on-a-worker-tree), select a whole level or a list of exact targets. The default is all L2s for chip programs, the current scheduler for orchestration and the direct CPU pool for SubWorkers. |
| `unregister(handle_or_slot)` | Releases one [registration](../../callable-identity-registration.md#registry-contract). Wait for runs that may use it and [retire L2 prepared submissions](#native-framework-queue-submission) first. |
| `init(runtime_env=None, *, borrowed_context_generation=None)` | Resolves binaries; owns or borrows the direct L2 device context, or starts children |
| `close()` | Retires runtime resources and children; resets only an owned device. Put it in a `finally` |

A fatal SDK device error can terminate an
[isolated Program child](../../design/run-completion-fence.md#isolated-program-worker-recovery).
The child exits without resetting the device. Stop submitting to that Worker.
Once `close()` has reaped the child, create a new Worker, register its
callables, initialize it and check a known result. The application decides
whether a failed request is safe to retry.

Register child programs before `init()` to install them at startup, or
register them after initialization to install them on live targets before
`register()` returns. A root-only orchestration stays in the application process
and may capture local state. On a declared tree, any selection that includes
a child scheduler requires an importable module-level function on both transports.
Python orchestration and SubWorker callbacks must be synchronous. Returning
an awaitable, generator or async generator fails the run.

Each onboard L2 program Worker that owns its context initializes a local SDMA
workspace on its device. Local prefetch on A2/A3 and A5 needs no communication domain.
For peer SDMA, pass `workspace_engines=("sdma",)` when allocating a
[supported L3 domain](../../comm-domain.md#sdma-workspace-and-peer-access).
The domain maps the peer windows and borrows the local workspace.
Direct MPI supports peer SDMA on A3 TMR and A5 TMR or HBG when all
domain members run on the L3 host. A5 requires Device windows.
Pass `args.add_domain_context(handle, rank)` to bind the context at the
target L2. Local mailbox Workers support peer SDMA on A2/A3 TMR and
A5 TMR or HBG Device domains.

In `ChipWorker.init()`, pass options after `runtime_env` by keyword.

### Borrowed device context and caller ordering

For direct onboard L2, `worker.init(borrowed_context_generation=token)` borrows
an already-current RTS context. `token` is a nonzero uint64 supplied by the caller,
which must keep that context alive and use a new token for a new context generation.
It is not a reset detector or an allocation-ownership certificate. Borrowed
initialization requires onboard execution and does not provision an SDMA workspace.

Both onboard ownership policies install the same internal workspace accounting.
`workspace_budget_bytes` optionally limits HOST argument staging (the retained
temporary buffer, and read-only input staging on A2/A3 HBG) and three pooled
arenas, including retained generations. It excludes caller tensors,
registered code, diagnostics, RTS argument blocks and provider memory; it is not
a device-wide memory ceiling. An absent budget imposes no byte limit. A budget
refusal whose native preparation rolls back completely releases this invocation's
Buffer references. The same Worker can accept a smaller valid call; the Buffer
can close once all its other users retire. A rollback without complete release
evidence retains its references and stops further native admission.

`worker.submit(handle, args, caller_stream=stream)` uses a nonzero integer RTS
stream handle for this invocation; `run` accepts the same keyword. The stream is
required for borrowed execution and may also be supplied to owned L2 execution.
An owned L2 Program keeps its original bound-stream observation when given a
caller stream. Its AICPU callbacks report runtime failures through their actual
SDK return, as on owned streams. Completion also checks required output delivery
and cleanup. There is no additional result-record transfer or second stream wait.
L3+/Remote do not accept these process-local context/stream values. Registration,
TaskArgs, Buffer/Tensor and RunHandle remain the same public interfaces.

Borrowed submission accepts DEVICE operands and explicit HOST/NONE controls; it
rejects implicit tensor H2D. Keep external allocations, context and stream alive
through retirement. Successful submit has already enqueued both kernels and the
caller exit dependency, so work appended to that caller stream is ordered after
the operator. Caller synchronization can establish device results; `RunHandle.wait`
still performs runtime retirement. Graph recording uses the native framework
queue interface below; ordinary RunHandle retirement does not establish a
graph's last-use boundary. Borrowed close does not reset the caller device or destroy its stream.

For consecutive Kernel eager submissions with only DEVICE/NONE tensors and
diagnostics off, the caller can wrap external storage without native owner
registration. Keep the actual allocation alive until **all** its users retire,
including a successor already queued when its predecessor fails. The lane can
poll for space. If it cannot enqueue in order, it reports
`simpler.task_interface.RunPreparationRefused` after clean rollback. For
capacity pressure, wait on the earlier handles and retry only if repeating
Host orchestration is safe. A timeout or an unclassified error gives no
release guarantee. Keep the storage until confirmed retirement or recovery.

Frameworks with a separate host emission queue must place the submission in
that queue's callback; passing a stream integer alone does not order a Python
call against framework work still waiting for host emission. The optional
[framework Kernel reference](../../../examples/workers/l2/framework_kernel/README.md)
uses the same public Worker for TMR and HBG. Its eager operator keeps
frame and storage owners alive while Torch queues dependent operations.
HOST controls and diagnostic changes
can still require waiting for a predecessor. It
requires matching torch/torch_npu/CANN. Its graph consumer uses the same
`Worker.prepare_submission` token and native queue bridge, retaining the original
run until graph destruction and checked cleanup. See the
[common execution contract](../../design/native-capture-common-contract.md).

### Memory

Use `worker.device_memory()` after L2 initialization. At L3, select a
child with `worker.device_memory(worker_id=child)`. For a declared tree,
`child` is a direct L2 topology node or its logical ID. A device Buffer's
`owner_worker_id` selects that same child on the owning L3. See
[resource selection](../../worker-topology.md#select-a-child-and-reuse-its-resources).
For example, `WorkerSpec(2, worker_id=7, device_id=3)` maps logical ID 7 to device 3.
The selected device determines which operations are available.

| Selected memory | Obtaining storage | Lifetime |
| --------------- | ----------------- | -------- |
| `DynamicDeviceMemory` (A2/A3, A5) | `buf = memory.malloc(nbytes)` | The caller releases the buffer with `memory.free(buf)` on the same Worker and rank. |
| `FixedDeviceMemory` (WSE) | `base = memory.get_base_addr(coreid=2)` for Core 2 local application SRAM or `base = memory.get_base_addr(memory="global")` for GM | Worker initialization creates the windows. Use `base + byte_offset` within a window. Worker close ends the view's lifetime. |

Use `worker.copy_to` and `worker.copy_from` with either kind of memory.
Use `buf.tensor(shapes, dtype)` to describe a tensor within a device allocation.

| Method | Notes |
| ------ | ----- |
| `copy_to(dst, src, *, dst_offset=0, src_offset=0, nbytes=None)` | H2D; `dst` is a device `Buffer`, `src` a host `Buffer` from `create_buffer` (at L2, also any torch tensor or writable buffer). `nbytes` defaults to the rest of the host side after `src_offset`, so `copy_to(dst, src)` transfers the whole host backing |
| `copy_from(dst, src, *, dst_offset=0, src_offset=0, nbytes=None)` | D2H; `dst` is the host `Buffer` (at L2, also any writable buffer). Same defaulting, measured from `dst_offset` on the host side |
| `create_buffer(nbytes) -> Buffer` / `Buffer.close()` | Shared host backing this Worker owns; build a view over `handle.shm.buf`, name it on the wire with `Tensor(handle, shapes=shapes, dtype=dtype)` |
| `Buffer.host_view()` | CPU view of the local Host backing. Release the view and its derivatives before closing the backing |
| `release_buffer(buffer)` | After accepted uses retire, pass the original Host Buffer to its creating Worker to release storage and any cached registration. If a child still holds exported views, release them and retry with the same closed handle. After a mailbox timeout, close and recreate the Worker. On direct L2, the registering Worker can also close a wrapped or native device source. Repeated release is safe. |
| `Buffer.shm.buf` | CPU bytes of shared Host storage. Host-source domain buffers expose the whole rank window; select slices with `domain.buffer_range(name)`. Device-source HBM buffers have `shm=None` |
| `remote_malloc` / `remote_free` / `remote_copy_to` / `remote_copy_from` | Allocate Host storage on a selected Direct MPI child, transfer data and retire the owner handle. Use the original handle with the parent Worker and session that created it. |
| `remote_export` / `remote_import` / `remote_release_import` | Share a bounded window between children in the same POSIX shared memory namespace. See [remote buffer ownership](../../direct-mpi/buffers.md#resident-remote-buffers) for access and lifetime rules. |

For [Direct MPI copies](../../direct-mpi/buffers.md), use Host and device
buffers from the same Worker.

A partial update names the **whole allocation plus an offset** — `copy_to(dev, src,
dst_offset=32, nbytes=16)`. A handle rebuilt at `base + 32` is not an interior view of that
allocation; it is a different canonical identity that names no allocation at all, and is refused.
Both offsets are bounded together with the length against the *registered* extent, so an offset
cannot walk a legal-looking length past the end.

For direct A3/A5 L2 Workers with an owned device context, use
`args.add_tensor(tensor, transfer=TensorTransfer.MAP)` to let the device access
a Worker-owned Host Buffer without staging a copy. The Tensor keeps its HOST
descriptor. Each accepted call retains its use until completion or proven
cancellation. Borrowed contexts and graph capture do not accept Host MAP. See
[Buffer ABI](../../buffer-abi.md) for transfer defaults and release behavior.

For local A3/A5 TMR L3 Workers, set MAP on the child task arguments inside the
callback. Each consuming child prepares or reuses its own mapping of the
Worker-owned Host Buffer. See the [L3 shared-table contract](../../design/a5-host-ddr.md#l3-shared-tables)
for backing lifetime and release behavior.

### Shared device buffers

On A2/A3 and A5, program-mode Workers use the same allocation and export API.
An owner tries Fabric V2 first for `exportable=True`. If the required ACL
functions or a SuperPoD are unavailable, or the driver reports an unsupported
Fabric operation during allocation, the owner uses integer IPC. Partial Fabric
storage must be completely released before allocating IPC storage. Allocation
errors such as insufficient memory and failed imports are reported to the
caller. Never switch the handle of an existing allocation.

Mailbox and Direct MPI use the same sharing metadata on supported deployments.
The transport does not choose the handle type. Direct MPI routes lease
changes to the owning L2 by buffer ID, generation and token. An IPC result
cannot be returned across hosts. For a remote L2, Direct MPI requires Fabric
at allocation time and disables IPC fallback. This does not enable new MPI launch topologies.
Ordinary allocations and communication windows have separate lifetimes.
No communication domain is required.

Each owner keeps its Worker and pool alive while consumers have access.
For direct L2, keep the allocation's ACL context current when freeing shared
buffers or closing the Worker. A mismatched context prevents release. Restore
the allocation context and retry the failed free or close.

```python
memory = worker.device_memory(worker_id=rank)
pool = memory.malloc(pool_bytes, exportable=True)
exported = worker.export_buffer(pool)
```

**Keep handles confidential.** Both Fabric and IPC disable PID validation.
Any process that can reach the allocation and obtains its handle may be able
to map the entire backing. Share exports only with trusted processes
over a confidential channel. The application authenticates each recipient
and restricts distribution to authorized peers. Never log the handle or the
control message. Consumers must discard every copy after unmapping and
before acknowledging retirement. Lease retirement cannot revoke a leaked handle.

For Fabric, select a local ACL device in the same SuperPoD before importing.
The consumer can map the handle directly without exchanging process IDs.
IPC requires the same host and device. Check `exported.handle_type` before
sending a lease across hosts.

Pass the `BufferExport` object to a trusted Python consumer or use the
application's control protocol to carry its fields. Preserve the opaque
`descriptor`, lease `token`, `device_id`, `superpod_id`, `mapping_bytes`,
`shareable_handle` and all 128 bytes of a Fabric `fabric_handle`. The consumer
can reconstruct the export with `BufferExport(**fields)`. The `handle_type`
and `logical_bytes` properties are derived from the export.

Map each allocation once in the consumer's current ACL context. For a Tensor
from this pool, `mapping.address(tensor)` validates its backing and applies
`tensor.byte_offset` once.

```python
from simpler.buffer_export import BufferMapping

mapping = BufferMapping(exported)
address = mapping.address(tensor)
# Use the address and wait for all external accesses to finish.
mapping.close()
```

Consumers that receive byte ranges instead of Tensors can use `mapping.base`
plus an allocation-relative offset. Check each range against
`exported.logical_bytes` before using an external transfer engine. The mapped
size may include padding. Keep the importing ACL context current through close.

Each consumer needs a lease. Repeated exports reuse one physical handle.
Releasing a lease does not invalidate a handle already sent.
The controller orders conflicting accesses. After every consumer has finished
accesses and closed its mapping, acknowledge retirement to the respective
owner. Call `worker.release_export(exported)` once per lease, then
`memory.free(pool)`. Free and Worker close refuse outstanding leases.

If a copy fails, some writes may have completed. Keep both leases and mappings
until retirement is proven. A lost acknowledgment also requires retaining the
lease. Retry a failed close on the same mapping. If construction raises
`BufferImportError`, close `error.mapping`. If retention raises
`BufferExportError`, use `error.exported` to reconcile release with the owner.
A failed owner free can be retried with the same buffer.

The [manual A5 test](../../../tests/st/a5/host_build_graph/vector_example/run_fabric_buffer.py)
uses `prepare --data DIR` outside device allocation. Run `local --data DIR
--device "$TASK_DEVICE"` on one or two cards. For two hosts, use `receive` and
`send` with the same receiver `--host`, `--port` and private shared
`--key-file` on a trusted network. Each host needs its own prepared directory
and one device allocation. The control channel authenticates peers but does
not encrypt metadata. It carries only the export and acknowledgment. Run it
only on an isolated trusted network or through an encrypted tunnel.
The example uses its own JSON messages and synchronous ACL copies in chunks
of up to 512 KiB. It compares every byte and checks allocator accounting.
Concurrent host submissions alone cannot establish device-side overlap.

### Execution

`run()` and `submit()` take a live `CallableHandle` as `callable`. An L2 root runs a
registered chip program. At L3 and above, register the Python orchestration
on the root with `entry = worker.register(fn, kind="orch")`. Passing a
function directly, a handle from another Worker, a released handle or a
registration that only targets children fails validation. Keep `entry`
registered until all runs using it have retired.

```python
entry = worker.register(fn, kind="orch")
worker.run(entry, first_args, config)
run = worker.submit(callable=entry, args=second_args, config=config)
run.wait()
worker.unregister(entry)
```

| Method | Notes |
| ------ | ----- |
| `run(callable, args=None, config=None, *, caller_stream=None) -> None` | Blocks until the run completes |
| `submit(callable, args=None, config=None, *, caller_stream=None, success_predecessor=None, completion_callback=None) -> RunHandle` | Returns a completion handle. Ordinary device-only Kernel eager calls refuse pressure. Other paths may wait for capacity. L3+ graph construction is synchronous. |
| `wait_any(handles, timeout=None) -> RunHandle or None` | L3+ only. Returns a handle ready for `result()`, or `None` on timeout, wake or cancellation of the wait. [Independent L4 requests](../../worker-topology.md#independent-l4-requests) can finish out of submission order. |
| `live_domains() -> dict[str, CommDomainHandle]` | Currently allocated communication domains |

`RunHandle` exposes the `done` property, `wait(timeout=None)`, and
`result(timeout=None)`.

For [Program Host outputs](../../execution-model.md#program-host-outputs),
keep `OUT` and `INOUT` storage alive and exclusive from submission through
release. A pending run may already have written the destination. Read it
only on success. Failure leaves its contents unspecified, and a wait timeout
does not release the storage.

`caller_stream` applies only to direct L2 submissions. Hierarchical Workers
support two other options. `success_predecessor` requires a handle from the
same Worker and gates device activation while Host orchestration can run
early. A synchronous `completion_callback(error)` runs before the Worker
publishes the result. See the [execution model](../../execution-model.md)
for ordering, reuse and completion guarantees.

Direct L2 handles validate the execution context inside the native wait.
`ExecutionContextRefused`, imported from `simpler.task_interface`, is a
`RuntimeError` subclass for current-context preflight refusal. It supplies no
completion verdict: the handle, its argument snapshot and its Buffer uses remain
intact; restore the required context before retrying.

`RunPreparationRefused`, also from `simpler.task_interface`, is a terminal
`RuntimeError` subclass stating that this invocation enqueued no operator kernel and
released its native input bindings and preparation resources. It can surface
from submit, or from wait when preparation was deferred. It also covers launch
setup that explicitly returned `NotStarted`, once finalize has released all
bindings and preparation resources. The original launch error code and message
remain observable, and a usable Worker can retry with the same Buffer. A backend
exception or absent active-execution pointer alone supplies no such proof.
The Worker releases
only that invocation's source references; another live run still protects a
shared Buffer. It does not certify that the environment accepts another call,
or undo host orchestration effects and completed synchronous copies.
Unclassified native errors and partial launches retain unproven uses; error
messages do not determine the classification. Borrowed-context initialization
is available for direct onboard L2 through
`Worker.init(borrowed_context_generation=...)`. Neither refusal type proves
that an external allocation belongs to that context.

READY Worker operations validate through the shared operation lease, outside the
lifecycle lock and before their bodies run. Direct L2 operations check the native
current-context predicate; L3+ operations retain their own child/environment
contracts. This covers allocation, free, copies, registration and future leased
APIs. Only `device_location`, a source-descriptor query with no device operation,
explicitly skips current-context validation. Close checks separately before its
CLOSED admission fence and teardown-attempt publication. An unaccepted context
refusal preserves READY, callable handles and source uses; restore the context
before retrying. Once close has been accepted, a teardown failure retains CLOSED
and its cleanup debt. Re-entering close in the required context can retry that
debt; it does not reopen the Worker. Native registration and the legacy
ChipWorker registry also check before their state changes. Direct native
allocation, free, copies, device-memory queries and diagnostic flush validate
before calling the backend; cached host counters and descriptors do not perform
device operations.

At L3 and above, the Worker calls the registered function as
`fn(orch, args, cfg)`. The caller's [Host declarations](../../buffer-abi.md#reading-and-writing-host-elements-in-orchestration)
apply throughout the callback and to child submissions. An `INPUT` must be
disjoint from writable Host arguments in the same callback or CPU SubWorker
task. Use `INOUT` for an in-place update that reads the original value.
Call the following `Orchestrator` methods on the graph callback thread.

| Method | Notes |
| ------ | ----- |
| [`get_tensor_data(tensor, indices) -> int \| float`](../../buffer-abi.md#reading-and-writing-host-elements-in-orchestration) | Read one ready Host element. Pass a tuple of logical integer coordinates, one per axis. |
| [`set_tensor_data(tensor, indices, value) -> None`](../../buffer-abi.md#reading-and-writing-host-elements-in-orchestration) | Write one Host element after conflicting tasks finish. An `INPUT` remains read-only through aliases. |
| [`host_view(tensor)`](../../buffer-abi.md#reading-host-input-metadata-in-orchestration) | Read ready Host metadata as a read-only `memoryview` for vectors or a `HostTensorView` for higher dimensions. Creates no DAG edge and waits for no producer. |
| `submit_next_level(callable_handle, args, config=None, *, worker: int, completion=None) -> TaskHandle` | Hands a callable to one exact NEXT_LEVEL child and returns an opaque handle for explicit task dependencies |
| `submit_next_level_group(callable_handle, args_list, config=None, *, workers, ccu_bindings=None, completion=None) -> TaskHandle` | Select workers by ID or topology node. Submit one group DAG node from a list of `TaskArgs` or one L3 CHIP [`GroupTaskArgs`](#grouptaskargs) template |
| `submit_sub(callable_handle, args=None, *, worker=None, completion=None)` | Schedules a registered host-side Python callable on the Subworker pool or one selected Subworker |
| `allocate_domain(*, name, members, window_size=None, buffers=(), retain_after_run=False, memory_source=AddressSpace.DEVICE, window_buffers=None)` | L3/L4 creation returning `CommDomainHandle`; legacy L3 `workers=` and chip-id indexing remain supported |
| `get_or_allocate_domain(*, name, members, window_size=None, buffers=(), retain_after_run=False, memory_source=AddressSpace.DEVICE, window_buffers=None)` | Reuse the same live handle after full configuration validation, or create it |
| `get_domain(name_or_ref)` / `release_domain(handle)` | Creator-local name lookup or borrowing by `CommDomainRef`; only the creator owns release |
| `copy_to_domain(handle, rank, data, ...)` / `copy_from_domain(handle, rank, nbytes, ...)` | Synchronous bounded staging for Device-source domains before task submission. L3 requires declared slices. |
| `alloc(shape, dtype) -> Buffer` | Allocates an orchestration intermediate on the shared heap and registers it for use as a message queue payload. The runtime reclaims it after its consumers and scope finish. |
| `alloc_child_tensor(worker_id, shapes, dtype, *, exportable=False) -> Buffer` | Allocates a caller-owned buffer on the selected child chip. With `exportable=True`, the owner tries Fabric V2 and falls back to local IPC when unsupported. Release exports before freeing the buffer. |
| `export_child_buffer(buffer)` / `release_child_export(exported)` | Lease an exportable allocation to a trusted consumer and confirm retirement |
| `free(handle)` | Releases a device allocation through its registered chip owner after all accepted uses retire. |

Create a fresh `simpler.task_interface.TaskCompletion` for each submission whose
result is needed inside the callback. After successful submission, `.done` reports
terminal state; `.wait(timeout=seconds)` returns `True` on success, `False` on wait
expiry, or raises the task error. Omit timeout to wait until completion. Timeout
leaves work in flight: retain buffers until the result is consumed.

### Group feedback

One L3 callback can submit a Group per step and consume results while the
run stays open. A successful `wait()` covers every member's output delivery.
This example keeps two sets of buffers. Before reusing a set for step
17, wait for step 15 and consume its result. Step 16 can still be running.

Here `chip` is a registered child program. The application supplies the
step count `steps`, `build_args(step, slot)` and `consume_result(step, slot)`.
Keep both sets of buffers allocated until the run ends. Build current
arguments each time as either a list of `TaskArgs` or one
[`GroupTaskArgs`](#grouptaskargs).

```python
from simpler.task_interface import TaskCompletion


def resident(orch, args, config):
    pending = [None, None]
    for step in range(steps):
        slot = step % 2
        if step >= 2:
            pending[slot].wait()
            consume_result(step - 2, slot)
        with orch.scope():
            pending[slot] = TaskCompletion()
            orch.submit_next_level_group(
                chip, build_args(step, slot), config,
                workers=[0, 1], completion=pending[slot],
            )
    for step in range(max(0, steps - 2), steps):
        slot = step % 2
        pending[slot].wait()
        consume_result(step, slot)


entry = worker.register(resident, kind="orch")
worker.run(entry)
```

Simpler automatically checks whether [Groups on the same chips](../../orchestrator.md#group-ordering-within-a-run)
can queue early, even if you omit `completion`. An intervening `orch.alloc()`
or SUB task does not break chip ordering. A Device producer that was blocked
when you submitted the consumer can still overlap it once dispatched.
An inferred Device dependency local to one chip can use that chip's
execution order. An inferred Host dependency or an explicit `add_dep`
or `add_dep_wait` requires the producer Group to succeed. Use an explicit
dependency if every rank must finish before the next Group runs. For
implicit accesses,
[protect copyback and order cross-rank reads and writes](../../comm-domain.md#caller-responsibilities-for-asynchronous-runs).
An early Device consumer reports success only after its producer succeeds.
A producer failure cancels pending dependents. Already queued dependents
finish delivery and report the error. Independent Groups retain their own
results. If the Worker cannot confirm cancellation, pending waits raise.
Keep buffers alive until teardown confirms reclamation.

An unresolved `success_predecessor` can require a callback to return before
work can start. An unbounded `wait()` on a pending result raises
`RuntimeError` in that builder or in the completion callback responsible for
releasing the gate. Poll `.done`, use a timeout or wait outside the callback.
A predecessor that already succeeded at submission adds no hold.

### Worker placement

Use `worker.register(transfer, kind="sub")` to cover a scheduler's direct
CPU pool. Omit `worker` in `orch.submit_sub(transfer, args)` to let the
scheduler choose an idle child. To restrict a registration to specific
children, pass `children=[worker.topology["peer"]]`. A directed submission
must select an authorized child. The application orders access to shared
device resources.

For existing KV allocations, use `exportable=True` when allocating the pool.
See [shared device buffers](#shared-device-buffers) for both transports.
After the consumer closes its mapping, an L4 owner can call
`worker.retire_remote_device_export(l3_id, exported)` outside its run. This
retires the matching L3 export even if that L3 has stopped admitting runs.
Complete this handshake after normal L3 release too: its final ACK reclaims
retirement history. Retry the same token and descriptor after a pending reply;
ACK retries never repeat RETIRE. After this API returns, the old token no
longer provides replay proof. Unacknowledged and unknown records remain protected.

For retained Device-source A3 Fabric domains (local L3 or global, including
Direct MPI L4), `worker.export_comm_domain_window(domain, domain_rank)` leases
one logical rank window. Use `simpler.buffer_export.DomainWindowMapping` on
that host/device's ACL context; `address(offset, nbytes)` enforces window bounds.
Retain allocation/domain and context until transfers complete, registrations
are removed and mappings close. Release with `release_child_export` for child
allocations or `worker.release_comm_domain_window` for domain windows.

Onboard A2/A3 and A5 L3 domains may select `memory_source=AddressSpace.HOST`.
Both methods can [borrow Host Buffers](../../comm-domain.md#borrow-existing-host-buffers)
with `window_buffers={member_id: buffer}`. Use a distinct, equally sized Buffer
from this Worker's `create_buffer()` for each member. Their size determines
`window_size`. Omit `bindings` and `initializer` and wait for `domain.freed` before
releasing the original Buffers. The creator still owns the domain handle.
A5 supports synchronous Host-source MTE and an optional URMA workspace in
`host_build_graph` and `tensormap_and_ringbuffer`. Cross-rank Host-source URMA
has been verified on a UB Host–Device link. A5 HCCS validation is pending.
Each rank has a Host window. L3 accesses it with `buffer.shm.buf` and selects named
slices with `domain.buffer_range(name)`. Both allocation methods accept a synchronous
`initializer(domain)` for new Host domains. See [A5 Host-source domains](../../a5-host-comm-domain.md)
and [A2/A3 Host-source windows](../../comm-domain.md#a2a3-host-source-windows).

`domain.member(rank).buffers[name].tensor(...)` has the same L3/L4 semantics and routes to its owning chip.
`domain.ref` is immutable across nodes; `local_context(rank)` requires a local mapping.
Handles borrowed via `CommDomainRef` reject `release()` and `with`. Cached Tensor use enrolls later runs automatically.
Any thread holding the owning handle can call `domain.release()`. Coordinate release with other
submitters. Once accepted, release sets `domain.released` and rejects new uses. Even outside a
callback, `release()` can return while accepted runs still hold the window. Wait for each such
run with `RunHandle.result()` and check `domain.freed` to confirm physical reclamation.
When all participating ranks defer a collective release (`CommTeardownDeferred` from
`simpler.task_interface`, subclass of `RuntimeError`), views stay revoked and callers can retry
`domain.release()` or `worker.close()` after active uses retire.
Repeated `release()` does not wait for pending runs or retry a terminal cleanup failure.
The Worker tracks unconfirmed cleanup for `worker.close()`.
For scalar-only ref/context tasks, the owner's callback must call `get_domain(name_or_ref)`;
a child lookup does not enroll the owner's run.

## Callables and task args

```python
CoreCallable.build(signature=[ArgDirection...], binary=kernel_bytes)

ChipCallable.build(
    signature=[ArgDirection...],
    func_name="my_orchestration",     # the exported orchestration symbol
    binary=orch_bytes,
    children=[(func_id, core_callable), ...],
    platform=platform,               # use "wsesim" for a custom WSE entry
)
```

The scene compiler selects the platform automatically. For custom builds,
omitting `platform` or selecting A2/A3, A5 or A6 reserves 384 signature slots
for up to 256 Tensors and 128 Scalars together. Use `platform="wsesim"` for
4608 slots supporting up to 4096 Tensors and 512 Scalars together. Unused
Scalar slots cannot hold additional Tensors, and vice versa.

`ArgDirection` is `SCALAR`, `IN`, `OUT`, or `INOUT`. The signature list is
positional and defines the task-arg order. Each declared tensor position
must match the [direction supplied by the caller](#tensor-argument-directions).
An empty signature leaves the caller's directions intact.
`func_id` must match the id the
orchestration submits. `ChipCallable` exposes `binary_size` and
`scalar_count`. `scalar_count` counts the signature's `SCALAR` entries,
including for callables loaded from cached bytes. The tensor count is
`sig_count - scalar_count`.

For a hardware kernel, pass the result of `simpler_setup.extract_text_section()`
directly to `CoreCallable.build()`. The alignment is read from the object file
and cannot be supplied or overridden through this API. Extraction fails if the
section or its alignment cannot be read. For an extracted kernel,
`CoreCallable.binary_align` reports the effective alignment, with a 16-byte
minimum and a 1 MiB limit. A hardware registration rejects a child that lacks
extracted alignment metadata before uploading it.

Simulator shared libraries are passed as plain `bytes`. They do not use the
hardware upload path, and `CoreCallable.binary_align` reports 0 when there is
no extracted alignment.

`ChipCallable.child_offset(i)` measures from the start of the parent's
storage area. It includes the fixed-capacity signature, orchestration
binary and any padding or earlier children. The child's executable code
starts after its own header. The child offset need not be a multiple of 64.

Public `Worker` calls use `TaskArgs` containing address-free `Tensor` views at
every level. The L2 leaf resolves those views into a fixed snapshot of
`ChipTensor` descriptors and scalars. WSE uses `wse::ChipArgs` and other
platforms use `ChipStorageTaskArgs`. Callers pass the original `TaskArgs`
to `Worker.run()`.

Direct L2 `Worker` and forked chip children each own a native chip binding.
They share runtime initialization; the parent Worker owns public callable handles,
and each child resolves them to its local native slots.
The lower-level public `ChipWorker` remains a separate compatibility entry;
its handles and Python registry are not used by `Worker` internally.

The lower-level `ChipWorker.run(handle, args)` accepts the same `TaskArgs` for
scalars and contiguous HOST/H2D tensors. DEVICE Buffer arguments use
`submit()` on an L2 Worker, which supplies live-source validation. Keep host backing
storage alive until the synchronous call returns; after a native-call error,
keep it alive until `finalize()` succeeds. ChipWorker retains imported mappings
and refuses further public runs until that teardown. `ChipStorageTaskArgs`
remains accepted only as a resolved-address compatibility path. See
[invocation binding](../../buffer-abi.md#direct-l2-invocation-binding).

For L3+ graph construction, `TaskArgs.add_dep(*handles)` adds `WAIT | RETAIN`
edges: each consumer waits for its producers and keeps their task-owned
resources alive until it completes. `TaskArgs.add_dep_wait(*handles)` adds
ordering-only `WAIT` edges. Handles must come from a NEXT_LEVEL submit in the
same orchestration run; they are opaque and cannot be constructed by the
caller.

[`TaskArgs.snapshot_for_replay()`](../../orchestrator.md#1-python-facade-and-c-internal-api)
copies local argument descriptors. Retain the backing through the last replay.
Never reuse `orch.alloc()` or `worker.alloc_shared_tensor()` buffers across runs.

```python
args = TaskArgs()
args.add_tensor(Tensor(device_buffer, shapes=(rows, cols), dtype=DataType.FLOAT32), TensorArgType.INPUT)
```

For a dynamically allocated device buffer, use the `Buffer` returned by
`memory.malloc(nbytes)`. At direct L2 a local device source can also use
`Buffer.wrap`. For a fixed window, construct the view with
`(base + byte_offset).tensor(shapes, dtype)`.
`Tensor(buffer, *, shapes, dtype, strides=None, byte_offset=0)` validates a view
without allocation or transfer. `buffer.tensor(...)` remains a compatibility
forwarder. Views carry descriptor values; they do not own the backing allocation.
Add tensors **in signature order**, before any scalars. `DataType` carries
the element types.

For allocation diagnostics, `simpler.task_interface.ProvenanceTable` exposes
two queries. `check_dispatch(args, target_worker_id)` checks device operands
against the table and returns `None` or the first failing `(index, reason)`.
`group_identities(members)` takes a list of `TaskArgs` and returns a
`frozenset` of all distinct Buffer identities, including previously used
backings. This query neither validates targets nor retains allocations.
The Worker manages per-run retention internally.

### Tensor argument directions

`TaskArgs.add_tensor(tensor, tag=TensorArgType.INPUT, *, transfer=None, no_dep=False)`
declares how the callee uses this view for one invocation. The same declaration
applies to each member of a [group](#grouptaskargs).

| Caller tag | Direction | Needs the incoming value | May write | Required Buffer grant |
| ---------- | --------- | ------------------------ | --------- | --------------------- |
| `INPUT` (default) | `IN` | Yes | No | READ |
| `OUTPUT` or `OUTPUT_EXISTING` | `OUT` | No | Yes | WRITE |
| `INOUT` | `INOUT` | Yes | Yes | READWRITE |

Use `OUTPUT_EXISTING` for a caller-allocated destination that the callee
overwrites. The callee may use values it produces within the call, including
reading them back when the storage grant and access API permit it. If any
result depends on the incoming contents of a writable view, use `INOUT`.
Inspect a `TaskArgs` entry with `args.tag(i)`, `args.direction(i)`,
`args.transfer(i)` and `args.no_dep(i)`.

At L3+, `no_dep=True` skips TensorMap lookup and publication for that entry.
The caller must order its conflicting uses explicitly. Direction, transfer
and access checks still apply. In the examples below, `previous` is a task
handle from this Run, `x` is one writable view and `shards` is a list
of writable views in worker order.

```python
from simpler.task_interface import GroupTaskArgs, TaskArgs, TensorArgType

args = TaskArgs()
args.add_tensor(x, TensorArgType.INOUT, no_dep=True)
args.add_dep(previous)

group_args = GroupTaskArgs()
group_args.add_tensor(shards, TensorArgType.INOUT, no_dep=True)
group_args.add_dep(previous)
```

With automatic inference enabled, a pure output publishes a writer without
waiting for earlier users. Before reusing storage, add dependencies on any
outstanding writers and readers. An `INOUT` update also needs explicit
dependencies on outstanding readers. See [TensorMap ordering](../../orchestrator.md#semantics).

### Program tensor transfers

The invocation direction and transfer request determine which bytes move for
direct L2 calls and L3 chip submissions, including groups. L3 checks each local
chip group member against the Buffer grant and any declared signature before
dispatch, for both per-worker lists and `GroupTaskArgs` templates. A conflict
raises `ValueError` before any member is dispatched.

| Argument | Before device use | On successful completion |
| -------- | ----------------- | ------------------------ |
| `HOST/H2D` with `IN` | Upload the current contents | No writeback |
| `HOST/H2D` with `INOUT` | Upload the current contents | Write the result back |
| `HOST/H2D` with `OUT` | Reserve output storage without reading the Host value | Write the result back |
| `DEVICE/NONE` | Use the supplied device view | Leave the data on the device |

Keep storage alive through completion. For a direct L2 Program, keep
`HOST/H2D IN` inputs of at most 4 MiB per tensor and HBG `HOST/NONE IN`
controls stable until `submit()` returns successfully. After that, you can
refill those bytes for the next call if **every use of that range** is a
snapshotted read. The same rule covers ready external inputs submitted to
local L3 chip tasks and groups, including `GroupTaskArgs` templates. Runtime-owned
intermediates from `orch.alloc()` and values produced by another task follow
their dependencies. Keep them available to their consumers. A pending Host
write anywhere in the copied byte span, including gaps in a strided view,
defers the read to dispatch. This applies even to writes with `no_dep=True`.
Use `add_dep` or another producer edge to order those accesses.

Local A5 HBG Program workers reserve 32 MiB of shared memory per chip for
small H2D inputs. A worker registers that memory once at startup. With a
ready external input and a free range, L3 packs those inputs once per
destination chip. L2 completes the pack with any remaining inputs. A pack
of up to 16 MiB including alignment gaps can use one asynchronous upload.

L3 uses the Worker's shared heap for other ready reads, including Host
controls and fallback when registration or pool space is unavailable.
Ranks that broadcast the same range share its heap copy. Allow space for
these inputs alongside any live outputs in each ring. Submission fails if
the required heap allocation exceeds `heap_ring_size`.

Wait for completion before changing larger H2D inputs, mapped storage,
`OUT` or `INOUT` ranges, including aliases of those ranges. An `INOUT`
argument keeps its original writeback destination even when its initial
value is snapshotted. A wait timeout does not release storage. Read
results only after success.
See [child_memory](../../../examples/workers/l3/child_memory/README.md) for a
changing Host input alongside a weight uploaded once and
[ffn_tp_parallel](../../../examples/workers/l3/ffn_tp_parallel/README.md)
for a device buffer shared between two stages.

Kernel submissions require device operands and reject implicit transfers.
HBG can also use explicit [Host controls](#host-controls-in-hbg-orchestration)
for orchestration, subject to the entry point's access rules. TMR device
orchestration cannot consume `HOST/NONE`.

### Program arguments

`TaskArgs.add_handle(h)` appends a registered `CallableHandle` for a scheduler.
`args.handle(i)` reads it in insertion order, with a separate zero-based index
from scalars and tensors. `clear()` removes all three kinds of arguments.
`snapshot_for_replay()` returns `None` for arguments containing programs.

Each receiving scheduler borrows only the part of the registration in its
subtree, for the duration of the invocation. Submit to L2 or a SubWorker
with data alone and pass the execution handle as the first submit argument.
See [passing programs to nested schedulers](../../callable-identity-registration.md#passing-programs-to-nested-schedulers).

### GroupTaskArgs

`GroupTaskArgs` describes the arguments for one CHIP group. In a local or
Direct MPI L3 callback, pass it to `submit_next_level_group` in place of a
list of per-worker `TaskArgs`. Both forms create one DAG node and return one
`TaskHandle`. Keep each backing allocation live through run completion.

```python
from simpler.task_interface import GroupTaskArgs, TensorArgType

# x is a contiguous FP32 Tensor of shape (2, 128, 64). The ordered
# outputs are separate (128, 64) Tensors accessible to workers 1 and 0.
args = GroupTaskArgs()
args.add_tensor(x, shape=(128, 64), strides=x.strides[1:], rank_stride_bytes=x.strides[0] * 4)
args.add_tensor(outputs, TensorArgType.OUTPUT_EXISTING, name="outputs")
workers = [1, 0]
# The CHIP signature takes (shard_index, shard_count, seed) after the tensors.
args.add_scalar([0, 1])
args.add_scalar(len(workers))
args.add_scalar((7, 8))
group = orch.submit_next_level_group(chip, args, config, workers=workers)
```

- `add_tensor(tensor, tag=TensorArgType.INPUT, *, shape=None, strides=None,
  offset_bytes=0, rank_stride_bytes=0, transfer=None, name="", no_dep=False)` snapshots a
  shared `Tensor` or an ordered list or tuple of one `Tensor` per worker.
  For logical rank `r`, the selected view begins at
  `selected.byte_offset + offset_bytes + r * rank_stride_bytes`. Either supply
  both the local shape and positive element strides or inherit both. The
  optional name identifies the argument in diagnostics. The tag, transfer
  request and `no_dep` policy apply to every rank. Each member requires
  the same local shape and dtype. [Transfer defaults and constraints](../../buffer-abi.md)
  apply to the resulting views, including contiguous HOST/H2D storage.
- Add tensors before scalars. Each `add_scalar(value)` supplies one scalar slot
  per member, encoded like `TaskArgs.add_scalar`. A single value is broadcast.
  A list or tuple is copied at insertion and must have exactly one value per
  submitted worker, including for a single worker. Worker 1 receives
  `(0, 2, 7)` above and Worker 0 receives `(1, 2, 8)`. The caller sets the
  scalar order and logical shard values. For a subset, pass the original
  shard count and indices if the program requires them.
- `add_domain_context(domain)` appends the device context for `workers[r]`,
  even if domain membership uses a different order. Supply window descriptors
  in logical rank order. For Direct MPI the L2 resolves its device context in
  the scalar slot you specified. A standalone L3 and an L3 under L4 both
  address their direct L2 children by worker ID. Worker IDs are scoped to the
  submitting L3 and are independent of MPI ranks, physical device IDs and
  global device ranks. For an L4 domain borrowed with `orch.get_domain(ref)`, only chips
  granted to this L3 can participate. Each keeps its global domain rank.
  A5 CHIP groups accept `ccu_bindings` for Device windows on the submitting
  L3's host, with either mailbox or Direct MPI. Pass registration handles
  from `domain.get_or_register_ccu()` for each selected worker.
- `add_dep(*handles)` and `add_dep_wait(*handles)` apply to the whole group.
  With either explicit dependency, even a consumer of just `outputs[0]` waits
  for every member to finish. Inferred Device dependencies can use
  [per-chip ordering](#group-feedback). An invalid member prevents the
  entire submission. Use a list of complete `TaskArgs`
  for L4-to-L3 dispatch, remote dispatchers or members needing different
  computation to prepare their arguments.

### Invocation workspace capacity

On A2/A3 and A5, HBG separates its fixed-capacity GM heap from its growable
execution arena. [RuntimeEnv](#runtimeenv) sets the heap capacity at worker
initialization. Preparation allocates the heap on demand under memory
admission and rejects any graph whose heap requirement exceeds the capacity.
The first successful allocation fixes the heap address for that context.

The execution arena can grow when a later graph needs more storage. An empty
first HBG call does not require a nonempty warmup before submitting a larger
graph within the configured heap capacity. Failed replacement allocation
preserves committed storage, and retained runs keep the backing they reference.
Public submission errors retain their existing cleanup requirements.

Ordered HBG runs in one context share heap and writable execution storage while
retaining their own initial images. Concurrent Host preparation does not grant
independent device scratch: launches and recorded replays must be ordered before
reusing shared contents. Other runtimes follow their declared resource contracts.
A recorded run retains its prepared backing through the graph's last use;
ordinary retirement alone cannot establish that boundary. See the
[resource lifetime contract](../../design/native-hbg-prepared-lifetime.md).

### Borrowed device storage

The example uses an initialized direct L2 Worker and a caller stream belonging
to its current RTS context. Supplying the stream works with owned initialization
and is required with borrowed initialization.

```python
from simpler.buffer import Buffer

source = Buffer.wrap(address=ptr, nbytes=capacity, location=worker.device_location)
args = TaskArgs()
args.add_tensor(Tensor(source, shapes=(count,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
worker.submit(callable_handle, args, caller_stream=stream).result()
source.close()
```

`worker.device_location` is available after direct L2 initialization. The token
identifies that native environment binding, including its process, incarnation
and context generation; it cannot be replaced by a device ordinal or used on
another Worker. Source checks reject a changed or successfully retired native
binding even if the Python facade still reports READY. Reading the location
performs no RTS call; current-context validation remains an execution precondition. `Buffer.wrap(..., access=...)` accepts
an existing `AccessMode` grant (default `READWRITE`) and registers caller-owned
storage without consumer attachment. Submission performs that attachment.

The caller owns the allocation and guarantees its real device, capacity and
lifetime. `source.close()` revokes an idle registration without freeing memory;
it refuses in-flight or unproven completion. `DynamicDeviceMemory.free` and Worker copy
operations do not manage this external allocation. Use its allocator for IO
and physical release. HOST and remote wrapping are outside this interface.
The provider may use owned or borrowed RTS initialization; this does not transfer
physical ownership of the wrapped allocation. See the [source lifetime contract](../../buffer-abi.md#borrowed-device-sources-at-direct-l2)
for failure and Program Worker teardown behavior.

### Native device storage

On a direct A2/A3 L2 Worker initialized with a borrowed context, use
`worker.register_device_storage(owner, address=ptr, nbytes=capacity)` to
register an external allocation for native run borrowing. `owner` is a
`simpler.NativeStorage` capsule, not a Python tensor or an integer pointer.
Use the returned Buffer for all views. The optional `access` grant defaults to
`READWRITE`. Retry an interrupted `close()` on the same Buffer. Do not free the
address manually or submit with an unconfirmed release. See the
[native ownership contract](../../buffer-abi.md#native-storage-owners).

## `RuntimeEnv`

Pass startup settings once when initializing a worker.

```python
from simpler import RuntimeEnv

capacity = RuntimeEnv(ring_task_window=[128, 64, 32, 16], ring_heap=8 << 20, ring_dep_pool=256)
worker.init(runtime_env=capacity)
```

An owned A5 Program Worker initializes the [SDMA prefetch workspace](../../comm-domain.md#a5-local-l2-prefetch) automatically.

Each ring field takes a scalar broadcast to four rings or a sequence of four integers.
Zero and omitted entries select runtime defaults. The worker validates every
entry at initialization, including those a backend ignores. A nonzero task
window must be a power of two from 4 through `INT32_MAX`. A nonzero heap must
be at least 1,024 bytes and a nonzero dependency pool must be from 4 through
`INT32_MAX`. Backends may impose additional limits. Later edits to the Python
object leave that worker unchanged. Create a new worker to change its settings.

The root passes these settings to every chip in the tree, including remote
L2 Workers launched by Direct MPI.

| Runtime | Task window | Heap | Dependency pool |
| ------- | ----------- | ---- | --------------- |
| TMR | `ring_task_window` per ring | `ring_heap` bytes per ring | `ring_dep_pool` per ring |
| HBG on A2/A3 and A5 | `ring_task_window[0]` | `ring_heap[0]` bytes, default 256 MiB | Ignored |
| HBG on WSE | `ring_task_window[0]` | Measured from the graph | Ignored |

## `CallConfig`

`CallConfig()` defaults are fine for an ordinary run. The runtime selects the
AICPU thread count from the device topology and workload.

| Field | Default | Meaning |
| ----- | ------- | ------- |
| `enable_chip_swimlane` | `0` | `0` off; `1`–`4` select detail. L2 and same-host L3; a lower level simply records fewer device streams, and cross-Rank merging works at any of them |
| `enable_dump_args` | `0` | Capture per-task arguments |
| `enable_pmu` | `0` | `0` off; `>0` selects the event type |
| `enable_dep_gen` | `0` | Emit the dependency graph |
| `enable_scope_stats` | `0` | Writes `<output_prefix>/recording_N/execution_M/scope_stats/scope_stats.jsonl` |
| `calendar_pgo_mode` | `0` | A5 and A6 HBG training on a cache miss. `0` (`"default"`) trains both scopes, `1` (`"graph_only"`) trains only sub-Graphs, `2` (`"disabled"`) trains neither |
| `output_prefix` | `""` | **Required whenever any diagnostic is enabled** |

`validate()` runs at every submit/run entry point and throws if a diagnostic is
on without `output_prefix`.

All three modes check the same outer and sub-Graph caches. On a miss in a
scope with training disabled, the runtime caches the static plan immediately.
For example, switching from `"disabled"` to `"default"` with the same buckets
reuses those plans without training while they remain cached. Worker or
Callable `disable_pgo=True` bypasses both caches.

In A5, a5sim and A6 HBG, the top-level C++ orchestration must call
[`rt_set_outer_calendar_hash(uint64_t)`](../../zh-cn/design/hbg-outer-calendar-hash.md)
once per bind when caching is enabled. All three PGO modes require a key.
The call can follow task construction. Use zero for a fixed schedule, or
call `rt_set_outer_calendar_hash(active_rows)` if only the row count determines
the outer schedule. Use separate buckets for incompatible
layouts. Set `SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` before the first call to
diagnose a structure mismatch. DFX checks both scopes in all three modes.
Graph Config checks remain active even when caching is disabled. A bucket
with samples or a plan created without DFX lacks the reference required to
validate a subsequent call.

For A5 HBG, each device plans and trains independently even when an L3
Worker uses `submit_next_level_group`. Each device starts independently.
The program expresses cross-rank dependencies through its communication operations.

## `simpler.trace`

Use the runtime Host clock and log to record application work and handoffs.

| Name | Use |
| ---- | --- |
| `span(name, **attributes)` | Measure a scope as a context manager or decorator. It emits on exit, including when the body raises. |
| `instant(name, **attributes)` | Mark an observation on the calling thread. Connect two events with matching `flow_out` and `flow_in` IDs. |
| `track(name, serial=False)` | Record independent lifetimes with `begin(name, token)` and `end(token)` in one process. Use `track.span()` for a scoped interval. |
| `producer(name)` | Give a library its own namespace for the operations above. |
| `enabled()` | Check whether the runtime is collecting Host records before constructing expensive attributes. |

```python
from simpler import trace

with trace.span("my_phase", batch=16, layer=3):
    ...
```

Names are prefixed `ext.<producer>.`, so your spans can never be mistaken for
the runtime's own. See
[host trace markers](../../dfx/host-trace.md#emitting-your-own-spans-with-simplertrace)
for what the namespace guarantees in each view, the cost of one attempt, and how
to read the records back.

## Native framework queue submission

Use `Worker.enqueue_kernel(callable, args=None, config=None, *,
caller_stream=address, enqueue=callback, keepalive=(...))` for an asynchronous
operator on a direct L2 Worker initialized with a borrowed context. It returns
`None`. The caller stream must report `ACL_STOP_ON_FAILURE` and be outside
graph capture. Use DEVICE/NONE tensors and disable diagnostics.

```python
with torch.npu.stream(stream):
    worker.enqueue_kernel(
        handle, args,
        caller_stream=stream.npu_stream,
        enqueue=lambda capsule: bridge.enqueue_native(capsule, tensors),
        keepalive=(stream, *buffers, *tensors),
    )
    result = tensors[-1] * 2
```

The callback must submit on the selected stream or retain the native
reference in the framework queue. It can raise or return a nonzero integer
to reject a call. Dropping the last unconsumed reference cancels the
operator. Later enqueues poll a rotating batch of earlier calls. Registration,
unregistration and buffer release check all pending calls. Close drains
outstanding calls. These operations can surface deferred submission failures.
No per-operator wait is required. A keepalive finalizer that calls `close()`
on the thread already closing the worker receives a `RuntimeError`.

The framework checks host queue failures and asynchronous device errors at
its normal synchronization points. STOP applies across the shared context.
An Event can still succeed when a queue callback failed before emitting
device work, so an Event alone cannot replace framework error handling.
For an explicit two-stream verdict use the ticket API below. Validate values
separately when the operation requires finite results. See
[eager Kernel operators](../../design/native-framework-submission.md#eager-kernel-operators).

`Worker.prepare_submission(callable, args, config, caller_stream=address,
keepalive=(...))` prepares a direct L2 invocation without launching it or waiting
for lane capacity. It snapshots arguments/configuration, including readonly HOST/NONE control
contents, and reserves the callable
and referenced Simpler buffers. Pass external tensor and stream owners in
`keepalive`; raw addresses do not retain storage. The framework adapter uses the
same token for ordinary submission and graph recording. For a graph it registers
the model-destruction notice before enqueue, retains the original run through
all replays, and releases owners only after checked native cleanup. L3 Python
orchestration is outside this interface.

WSE simulation has no caller streams. On `wsesim`, `prepare_submission()`
raises `NotImplementedError` for ordinary programs before reserving buffers.
Use `Worker.submit()` or `Worker.run()` without a caller stream.

The returned `PreparedSubmission` supports the usual `RunHandle.wait()` and
`done` property. On the Python thread, pass `ticket.native_handle` to your native adapter.
The capsule is named `simpler.NativeSubmission`. The adapter and extension must
be rebuilt together; there is no independent ABI version negotiation. Its header is
`src/common/worker/native_submission.h`. Resolve the include directory with
`from simpler_setup.environment import PROJECT_ROOT`, then
`PROJECT_ROOT / "src/common/worker"`. This selects the repository in an editable
install and `simpler_setup/_assets/src/common/worker` in a wheel install.
The adapter retains a
`NativeSubmissionRef` before returning to Python and captures only that native
reference in its framework queue callback. Calling its `submit()` uses the
existing chip lane admission and caller-stream entry/exit ordering. Retain,
submit and release require no Python calls or GIL. Native submit errors must be
reported through the adapter's error channel before consumers use outputs.

Tokens are one-shot. If enqueue fails before submission, `ticket.cancel()` can
cancel an ordinary pending token. It returns false for a consumed, previously
cancelled or model-owned token. A true result confirms cancellation. Check
`safe_to_release` before dropping owners. If cancellation raises, keep
tracking the ticket.

A registered graph retains its ticket until the adapter receives the model
destroy notice and completes checked resource release. Until then,
`ticket.done` stays false and `ticket.wait()` remains pending even for an
unused token or a submission that failed before launch.

A cancelled or consumed token rejects later submission. `ticket.wait()` or
`Worker.close()` retires Python owners after completion. An ordinary pending
token can make close time out. Cancel it and retry close. Keep every
pending ticket in the adapter's tracking collection. Dropping its last accessible
Python reference does not cancel it, and there is no public lookup API to recover
that ticket for cancellation. If it is never consumed, close cannot drain it.
Unknown completion errors conservatively retain owners.

`ticket.safe_to_release` reports whether this invocation's external owner uses
have been discharged by existing cleanup. It is false before retirement and on
timeout or unknown completion. It can become true even when `wait()` raises an
execution error whose cleanup is proven; the original error remains observable.
A successful owner-close recovery can also discharge previously unknown uses.
An unclassified native submission failure without a returned run supplies no
cleanup proof and may require successful Worker close before owners can be
released. This differs from a proven pre-launch refusal or a failed run whose
cleanup is already complete; do not treat all failures as requiring a new Worker.
Do not use `done` or error message text as release evidence. The adapter should
periodically retire completed tickets with bounded observation and retain any
that cannot yet be safely retired. An enqueue exception may occur after the
callback starts: check `cancel()` and keep tracking the ticket if it returns false.

The last callable registration cannot be unregistered while a prepared token or
ordinary L2 run still retains its use. A refusal preserves the registration for
retry after retirement; physical completion alone does not retire the Python use.

Keep the interpreter alive
until queued callbacks and Worker cleanup finish; tokens cannot cross a fork.

See the [native queue example](../../../examples/workers/l2/framework_kernel/native_submission.py)
for real framework producer/kernel/consumer ordering and cancellation handling.

## `simpler_setup`

Compilation and test scaffolding. Exported from the package root:

| Name | Use |
| ---- | --- |
| `KernelCompiler` | `compile_incore(source_path, core_type, pto_isa_root, extra_include_dirs)`, `compile_orchestration(runtime_name, source_path)`, `get_orchestration_include_dirs(runtime)` |
| `ensure_pto_isa_root()` | Clones/updates the pinned pto-isa checkout and returns its path |
| `extract_text_section(binary)` | Extract hardware code as `ExtractedText` |
| `ExtractedText` | The extractor's `bytes` result carrying read-only section alignment |
| `scene_test(level, runtime)` / `SceneTestCase` | The decorator and base class for declarative examples and tests |
| `TensorArg`, `Scalar`, `TaskArgsBuilder`, `CallableNamespace` | Scene-test arg construction; `TensorArg` is separate from the runtime `Tensor` type |
| `make_chip_tensor_arg`, `torch_dtype_to_datatype` | torch interop |
| `parse_platform` | Platform string parsing |
| `RuntimeBuilder` | Runtime build orchestration |

Analysis CLIs live under `simpler_setup.tools`; see
[command-line flags and tools](cli.md).

## See also

- [How-to: write and run a kernel](../how-to/write-and-run-a-kernel.md)
- [Task Flow](../../task-flow.md) — how these handles travel through the runtime
- [Communication Domains](../../comm-domain.md) — `allocate_domain` semantics

### Host controls in HBG orchestration

`Tensor` describes a view; transfer is chosen separately for each `TaskArgs` entry:

```python
from simpler.task_interface import TensorTransfer

args.add_tensor(control, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
args.add_tensor(control, TensorArgType.INPUT, transfer=TensorTransfer.H2D)
```

With HOST backing, the first entry stays on the host for HBG `get_tensor_data`.
The second becomes a DEVICE operand after Program copies it. Pass each entry to
the matching consumer; host access to DEVICE and device access to HOST are errors.
Host `set_tensor_data` requires an OUT/INOUT declaration and changes only the HOST
binding. It does not upload that write to the separate device binding. The caller
keeps the backing alive through completion and explicitly waits/copies any prior
device result before submitting a host consumer. TMR device orchestration rejects
HOST/NONE. Neither path creates a cross-side mapped view.
