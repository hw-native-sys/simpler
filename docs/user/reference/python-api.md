# Python API reference

The surface you write against, hand-maintained: what `**config` keys `Worker`
accepts, `CallConfig` defaults, and the argument-order footguns a generator
cannot state. For the complete generated listing of every public symbol and
signature, see the API pages on the
[documentation site](https://www.pypto.ai/simpler/user/reference/api/worker/).
Treat the source as authoritative when the two disagree, and fix this page in the
same change.

`WorkerSpec` and `WorkerTopology` are available from the package root without
the native extension. `Worker`, `task_interface` and `trace` load on first access.

```python
from simpler import Worker, WorkerSpec, WorkerTopology, trace
from simpler.task_interface import (
    ArgDirection, CallConfig, ChipCallable, CoreCallable,
    DataType, TaskArgs, TaskHandle, Tensor, TensorArgType,
)
from simpler_setup import KernelCompiler, SceneTestCase, scene_test
```

## `Worker`

Declare the tree with `WorkerSpec` and pass its root to `Worker`. See
[Declaring a Worker tree](../../design/worker-declarations.md) for the full
L2 through L6 example and migration guide.

```text
WorkerSpec(level=None, *, kind="worker", name=None, worker_id=None,
           host=None, device_id=None, children=None)
Worker(spec, *, platform="a2a3", runtime="tensormap_and_ringbuffer",
       transport="auto", startup_timeout_s=120, session_timeout_s=30,
       disable_pgo=False, enable_sdma=None, collect_across_runs=None,
       comm_profile=None, startup_hook=None, startup_artifacts=(), **config)
```

### Topology

| Spec field | Meaning |
| ---------- | ------- |
| `level` | L2 binds a single chip. L3 through L6 schedule work. Omit it for a SubWorker. |
| `kind` | `"worker"` for a Worker or `"sub"` for a Python SubWorker |
| `name` | Optional nonempty string. Siblings share one name space across both kinds. |
| `worker_id` | Optional non-negative int32 ID unique among siblings of one kind. The root must omit this ID. |
| `host` | IPv4 address of this node. An omitted or loopback child address inherits its immediate parent's host. At startup, the root checks that an explicit address belongs to the application host. |
| `device_id` | Host-local physical chip number. Required on L2 and forbidden elsewhere. A declared tree can own each host and device pair only once. |
| `children` | Ordered sequence of `WorkerSpec` nodes. Mix Workers exactly one level below the parent with SubWorkers. L2 and SubWorkers have no children. |

Each parent reserves explicit IDs and then assigns the lowest available IDs
to remaining children in declaration order, independently for each kind.
`worker.topology` is a read-only `WorkerTopology` node with resolved hosts
and IDs. Its `children`, `workers` and `subworkers` tuples preserve declaration
order. Use `worker.topology["name"]` to look up a named direct child.
Each L2 has a read-only `global_device_rank`. The tree resolver numbers
chips from zero in depth-first order, visiting compute children by ascending
logical ID at each level. See the [two-host example](../../design/worker-declarations.md#look-up-global-device-ranks).

A scheduler can run just Python SubWorkers. Declare the complete tree
before constructing the root.

### Launch options

Pass runtime settings once to the root `Worker`. Each child inherits its
parent's settings. To install a task on a specific scheduler, use
`register(..., subtree=...)` before `init()`. This changes only that
scheduler's registrations.

| Key | Applies to | Meaning |
| --- | ---------- | ------- |
| `platform` | all | `a2a3` (default), `a2a3sim`, `a5`, `a5sim` |
| `runtime` | all | `tensormap_and_ringbuffer` (default) or `host_build_graph` |
| `transport` | L3+ | `"auto"` selects Direct MPI for remote descendants, startup hooks or archives, a custom `mpi_python_executable`, or a standalone A2/A3 L3 with chips, including simulation. Other local trees use mailboxes. Select `"mailbox"` for local children or `"mpi"` to require Direct MPI. A standalone L2 takes only `"auto"`. |
| `startup_timeout_s` | all | Startup budget in seconds, including child readiness (default 120) |
| `session_timeout_s` | remote sessions | Session timeout in seconds (default 30). On a fatal MPI failure, this bounds the supervisor's wait for cleanup reports. |
| `disable_pgo` | A5 HBG L2/L3, including simulation | Use static calendars for temporary diagnostics. Off by default. |
| `enable_sdma` | A2/A3 | Provision the SDMA workspace on supported runtimes. Off by default. |
| `collect_across_runs` | all | Retain profiling records across runs. Off by default. |
| `comm_profile` | L3 through L6 | Shared communication profile. Defaults to `a3-fabric-v1` on physical A2/A3 and `sim` elsewhere. Direct MPI requires the platform default. |
| `startup_hook` | Direct MPI | A `NodeStartupHook` calls the same importable function with each descendant scheduler's own startup context. |
| `startup_artifacts` | Direct MPI | Every descendant scheduler installs the same sequence of `StartupArtifactSpec` archives before running the hook. |
| `mpi_python_executable` | Direct MPI | Optional absolute interpreter or wrapper path available on every host. Supplying it selects MPI and conflicts with `"mailbox"`. |
| `workspace_budget_bytes` | onboard L2 | Optional positive byte limit on internal HOST argument staging (retained temporary storage, and read-only input staging on A2/A3 HBG) and three pooled arenas; both owned and borrowed contexts manage these regions by default |
| `heap_ring_size` | L3 through L6 | Heap ring size in bytes for each scheduler. |

A [startup hook or archive](../../design/worker-declarations.md#prepare-all-direct-mpi-schedulers-below-the-root)
requires at least one scheduler below the root. The root, L2 chips and
SubWorkers skip both steps. Setting `transport="mailbox"` with a hook or
archive raises an error.

### Direct MPI placement

An L3 root can own chip and Python children on several hosts.
Here `orch.submit_sub(handle, args, worker=7)` targets the remote Python
process. `orch.submit_next_level(chip_handle, args, worker=7)` targets local
device 0. Moving either target to another host preserves its ID.

```python
local, peer = "192.0.2.10", "192.0.2.20"
node = WorkerSpec(
    3,
    host=local,
    children=[
        WorkerSpec(2, name="chip", worker_id=7, device_id=0),
        WorkerSpec(kind="sub", name="transfer", worker_id=7, host=peer),
        WorkerSpec(2, name="peer_chip", host=peer, device_id=0),
    ],
)
worker = Worker(node, platform="a2a3sim")
handle = worker.register(transfer, workers=[worker.topology["transfer"]])
```

To schedule two L3 Workers, give each a chip. The second chip inherits the
remote L3's host. Use an orchestration function
importable on both hosts. The application calls `init()`
once on the L4, and the tree stays live until `close()`.

```python
from my_app.tasks import run_node

chip = WorkerSpec(2, device_id=0)
pod = WorkerSpec(
    4,
    host=local,
    children=[
        WorkerSpec(3, name="node_a", children=[chip]),
        WorkerSpec(3, name="node_b", host=peer, children=[chip]),
    ],
)
worker = Worker(pod, platform="a5")
handle = worker.register(run_node, workers=[worker.topology["node_b"]])
```

Direct MPI supports both runtimes on A2/A3. On A5 and A5Sim it requires
`tensormap_and_ringbuffer`. Physical A5 devices cannot allocate global
communication domains. They support [exportable device buffers](#shared-device-buffers)
on compatible systems, including Fabric V2 within a shared SuperPoD.

On A5 and A5Sim, each Direct MPI rank checks its own host when MPI first
initializes. If the host has `ipourma*` interfaces and `UCX_NET_DEVICES` is
unset, Simpler shortens the MPICH port name by excluding those interfaces.
It includes other interfaces unless their state is `down`, plus native RDMA
ports when present. Simpler leaves discovery to UCX if it cannot read the
full list from sysfs, the list is empty or exceeds 64 entries, or an entry
contains a comma or equals `all`.

The controller shares one MPI initialization across Workers, even across
platforms. If your hosts communicate over IPoURMA, set `UCX_NET_DEVICES`
to a reachable interface on each host before starting the first MPI Worker.
Setting `UCX_NET_DEVICES=all` restores UCX discovery. On hosts with many
addresses, the port name can still exceed mpi4py's limit after filtering.
If the controller's `MPI.Open_port()` fails, restart the application before
starting another MPI Worker. For an oversized port name, set `UCX_NET_DEVICES`
to a reachable interface before restarting.
See the [A5 Direct MPI example](../../../examples/workers/l3/multi_chip_dispatch/README.md#direct-mpi-across-one-or-more-hosts).

After `init()`, use `create_buffer()` to pass Host views to L3 or L2 through
`TaskArgs`. Direct MPI selects the transfer for each parent-child pair.
On the same Linux host, the child maps the original anonymous file on first
use and reuses it until release. Writes are visible even if the task fails.
Across hosts, use contiguous views. The scheduler copies `INPUT` and `INOUT`
after dependencies complete and returns `OUTPUT` and `INOUT` on success.
It sends up to 1 MiB inline and transfers larger payloads in chunks.
Explicit remote Buffers remain available for resident data.

Automatic deployment uses Linux and matching MPICH, mpi4py, and native MPI
support. Call the first MPI Worker's `init()` on the application main thread.
Use a reachable controller address for a multi-host job.

### Lifecycle

| Member | Notes |
| ------ | ----- |
| `spec` | Original read-only declaration, before host inheritance and automatic ID assignment |
| `topology` | Resolved Worker tree. Available before initialization. |
| `register(target, *, workers=None, subtree=None, disable_pgo=False) -> CallableHandle` | Register a chip callable, Python function or orchestration import path. `workers=` limits eligible direct children. `disable_pgo` applies to A5 HBG chip callables. |
| `unregister(handle, *, subtree=None)` | Release a registration on the same scheduler. The last L2 use must be [safely retired](#native-framework-queue-submission). |
| `init(runtime_env=None, *, borrowed_context_generation=None)` | Resolves binaries; owns or borrows the direct L2 device context, or starts children |
| `close()` | Retires runtime resources and children; resets only an owned device. Put it in a `finally` |

Before `init()`, pass a descendant scheduler from `worker.topology` to `subtree=`
to register or unregister on that scheduler. Omit `subtree=` for root
registrations, including changes on a running Worker. For example, to
register a chip program on the second L3 of `pod` before startup, use

```python
node = worker.topology["node_b"]
handle = worker.register(program, subtree=node)
```

Use `worker.register(run_node)` for all direct child schedulers or
`worker.register("my_app.tasks:run_node", workers=[node])` for one.
Both transports accept the same registration. Direct MPI requires the
orchestration function to be importable on the executor. Local Mailbox
can also use a local closure.

`fn(args)` targets SubWorkers. `fn(orch, args, config)` targets child
schedulers at L4 and above. Pass topology nodes of
one kind in `workers=` to disambiguate signatures or overlapping logical IDs.
For a subtree registration, select children of the specified scheduler.

Pass the registered program to the L3 callback with `args.add_handle(handle)`.
The callback retrieves the local handle with `args.handle(0)`.
See the [registration examples](../../design/worker-declarations.md#select-targets-for-registration-and-submission).

### Borrowed device context and caller ordering

For direct onboard L2, `worker.init(borrowed_context_generation=token)` borrows
an already-current RTS context. `token` is a nonzero uint64 supplied by the caller,
which must keep that context alive and use a new token for a new context generation.
It is not a reset detector or an allocation-ownership certificate. Simulator and
SDMA options are rejected for borrowed initialization.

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

Frameworks with a separate host emission queue must place the submission in
that queue's callback; passing a stream integer alone does not order a Python
call against framework work still waiting for host emission. The optional
[framework Kernel reference](../../../examples/workers/l2/framework_kernel/README.md)
uses the same public Worker for TMR and HBG, preserves frame/storage owners and
uses the final framework completion boundary before runtime retirement. It
demonstrates ordering, not overlapping execution: native admission, predecessor
retirement and capacity backpressure can still wait. It
requires matching torch/torch_npu/CANN. Its graph consumer uses the same
`Worker.prepare_submission` token and native queue bridge, retaining the original
run until graph destruction and checked cleanup. See the
[common execution contract](../../design/native-capture-common-contract.md).

### Memory

Use `worker.device_memory()` after L2 initialization. At L3, select a
child by its NEXT_LEVEL ID. For example, with
`children=[WorkerSpec(2, worker_id=7, device_id=3)]`, `worker.device_memory(worker_id=7)`
selects device 3. A buffer allocated through this selector reports
`buf.owner_worker_id == 7`. Both Local Mailbox and Direct MPI accept
`worker.device_memory(worker_id=buf.owner_worker_id).free(buf)`.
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
| `release_buffer(buffer)` | Release Worker-owned storage after accepted uses retire. For a mapped Host Buffer, this also releases its cached registration |
| `Buffer.shm.buf` | CPU bytes of shared Host storage. Host-source domain buffers expose the whole rank window; select slices with `domain.buffer_range(name)`. Device-source HBM buffers have `shm=None` |
| `remote_malloc` / `remote_free` / `remote_copy_to` / `remote_copy_from` / `remote_export` / `remote_import` / `remote_release_import` | Direct MPI children after `init()`. For `remote_malloc` and `remote_import`, `worker=` accepts a direct Worker node or its logical ID, including sparse IDs. See [Direct MPI buffers](../../direct-mpi/buffers.md). |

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

| Method | Notes |
| ------ | ----- |
| `run(callable, args=None, config=None, *, caller_stream=None) -> None` | Blocks until the run completes |
| `submit(callable, args=None, config=None, *, caller_stream=None) -> RunHandle` | Non-blocking |
| `live_domains() -> dict[str, CommDomainHandle]` | Currently allocated communication domains |

`RunHandle` exposes the `done` property, `wait(timeout=None)`, and
`result(timeout=None)`.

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

At L2 the `callable` is a registered `ChipCallable` handle. At L3+ the top-level
callable is a **Python orchestration function** `f(orch, args, cfg)`, where
`orch` is the `Orchestrator`:

| Method | Notes |
| ------ | ----- |
| `topology` | Resolved subtree of the current scheduler |
| `submit_next_level(callable_handle, args, config=None, *, worker, completion=None) -> TaskHandle` | Hands a callable to one exact NEXT_LEVEL child and returns an opaque handle for explicit task dependencies |
| `submit_next_level_group(callable_handle, args_list, config=None, *, workers) -> TaskHandle` | Submits one group DAG node and returns its opaque handle |
| `submit_sub(callable_handle, args=None, *, worker=None, completion=None)` | Schedules a registered host-side Python callable on the Subworker pool or one selected Subworker |
| `allocate_domain(*, name, members, window_size, buffers=(), retain_after_run=False, memory_source=AddressSpace.DEVICE)` | Returns a `CommDomainHandle`. Pass chip Worker IDs at L3 and `(node_worker_id, chip_worker_id)` pairs at L4. The order in `members` defines domain ranks. |
| `get_or_allocate_domain(*, name, members, window_size, buffers=(), retain_after_run=False, memory_source=AddressSpace.DEVICE)` | Reuse the same live handle after full configuration validation, or create it |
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

Pass direct child nodes or integer IDs to `register(..., workers=[...])`
and the three submission methods. Select SubWorkers for Python tasks
and child schedulers for orchestration functions.
A node must belong to the submitting parent and match the target kind.
Use `orch.topology["chip"]` for named lookup in a callback. A name alone
is invalid as a submission target.

A restricted SubWorker handle accepts only `submit_sub` with a selected
SubWorker (optional for a single target). With an unrestricted handle,
omit `worker` for pool scheduling.
Submit independent tasks before waiting to let each Subworker progress on its own.
The application assigns card mappings and orders access to device resources.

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
A5 supports synchronous Host-source MTE and an optional URMA workspace in
`host_build_graph` and `tensormap_and_ringbuffer`. Cross-rank Host-source URMA
has been verified on a UB Host–Device link. A5 HCCS validation is pending.
Each rank has a Host window. L3 accesses it with `buffer.shm.buf` and selects named
slices with `domain.buffer_range(name)`. Both allocation methods accept a synchronous
`initializer(domain)` for new Host domains. See [A5 Host-source domains](../../a5-host-comm-domain.md)
and [A2/A3 Host-source windows](../../comm-domain.md#a2a3-host-source-windows).

`domain.member(rank).buffers[name].tensor(...)` has the same L3/L4 semantics and routes to its owning chip.
`domain.ref` is immutable across nodes; `local_context(rank)` requires a local mapping.
Borrowed handles reject `release()` and `with`. Cached Tensor use enrolls later runs automatically;
release waits for accepted tasks, and unknown cleanup remains tracked and reported with `freed=False`.
When all participating ranks defer a collective release (`CommTeardownDeferred` from
`simpler.task_interface`, subclass of `RuntimeError`), views stay revoked and callers can retry
`domain.release()` or `worker.close()` after active uses retire; inside `with domain.request():`,
an error already raised by the request body takes precedence over an exit-time `CommTeardownDeferred`.
Repeated `release()` is a no-op after successful reclamation or an accepted in-callback mark, and
after a terminal cleanup failure it returns without re-running backend teardown (check `domain.freed`
for physical reclamation; unconfirmed cleanup obligations stay tracked for `worker.close()`).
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
)
```

`ArgDirection` is `SCALAR`, `IN`, `OUT`, or `INOUT`. The signature list is
positional and defines the task-arg order. `func_id` must match the id the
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

`ChipCallable.child_offset(i)` returns the offset of the child object from
the start of the parent's storage area. The child's executable code starts
after its own header. The storage-relative child offset is not the code
address and need not be a multiple of 64.

Public `Worker` calls use `TaskArgs` containing address-free `Tensor` views at
every level. The L2 leaf resolves those views into the internal
`ChipStorageTaskArgs` / `ChipTensor` representation; callers do not pass that
internal representation to `Worker.run()`.

Direct L2 `Worker` and forked chip children each own a native chip binding.
They share runtime initialization; the parent Worker owns public callable handles,
and each child resolves them to its local native slots.
The lower-level public `ChipWorker` remains a separate compatibility entry;
its handles and Python registry are not used by `Worker` internally.

The lower-level `ChipWorker.run(handle, args)` accepts the same `TaskArgs` for
scalars and contiguous HOST/H2D tensors. DEVICE Buffer arguments use
the L2 `Worker.submit` method, which supplies live-source validation. Keep host backing
storage alive until the synchronous call returns; after a native-call error,
keep it alive until `finalize()` succeeds. ChipWorker retains imported mappings
and refuses further public runs until that teardown. `ChipStorageTaskArgs`
remains accepted only as a resolved-address compatibility path. See
[invocation binding](../../buffer-abi.md#direct-l2-invocation-binding).

For a call to a child scheduler, `TaskArgs.add_handle(callable_handle)`
appends a reference to a registration on that scheduler. In its callback,
`args.handle(index)` resolves the reference by zero-based index. Handles
and scalars have separate indices. The callable can then run on eligible
children via `submit_next_level`, `submit_next_level_group` or `submit_sub`.
See [passing a task handle](../../design/worker-declarations.md#pass-a-task-handle-from-l4-to-l3).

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
Add tensors **in signature order**, before any scalars. Use `INPUT` for an
input, `OUTPUT_EXISTING` for a caller-allocated output, and `INOUT` for an
input/output view. `DataType` carries the element types.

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

Pass capacity settings once when initializing a worker.

```python
from simpler import RuntimeEnv

capacity = RuntimeEnv(ring_task_window=[128, 64, 32, 16], ring_heap=8 << 20, ring_dep_pool=256)
worker.init(runtime_env=capacity)
```

Each field takes a scalar broadcast to four rings or a sequence of four integers.
Zero and omitted entries select runtime defaults. The worker validates every
entry at initialization, including those a backend ignores. A nonzero task
window must be a power of two from 4 through `INT32_MAX`. A nonzero heap must
be at least 1,024 bytes and a nonzero dependency pool must be from 4 through
`INT32_MAX`. Backends may impose additional limits. Later edits to the Python
object leave that worker unchanged. Create a new worker to change its capacity.

An automatically launched worker tree passes these settings to chip descendants.
For an independently launched Direct MPI job, configure capacity in the
device-owning `executor_ranks` entries before launch.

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
| `calendar_pgo_mode` | `0` | A5 HBG Calendar PGO scope: `0` (`"default"`, outer + sub-Graph), `1` (`"graph_only"`, sub-Graph only), `2` (`"disabled"`) |
| `outer_calendar_hash` | `None` | Top-level outer Calendar bucket (`0..2**64 - 1`, or `None` to clear). **Required on A5 `host_build_graph` `ChipCallable` submissions whenever outer Calendar PGO is enabled** (`disable_pgo=False` on Worker and Callable, and `calendar_pgo_mode == 0`) |
| `output_prefix` | `""` | **Required whenever any diagnostic is enabled** |

`validate()` runs at every submit/run entry point and throws if a diagnostic is
on without `output_prefix`.
Target-bound A5 `host_build_graph` submissions additionally reject
`outer_calendar_hash is None` whenever outer Calendar PGO is active.
Set the value on each chip submission, including those made by an L3 orchestrator.
A bucket may reuse the same task order, dependency edges, launch widths,
Graph positions and synchronization constraints across changing addresses and
scalar values. For example, if an orchestration emits one task per active row,
set `config.outer_calendar_hash = active_rows` before each submission when all
other scheduling decisions are fixed. Use separate buckets for incompatible
layouts. Set `SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` before the first call to
diagnose a structure mismatch. Outer validation runs only with outer PGO
enabled. Graph Config checks remain active under DFX even when PGO is
disabled. Enable DFX before collecting the first training sample. A bucket
with samples or a plan created without DFX lacks the reference required to
validate a subsequent call.

For A5 HBG, each device plans and trains independently even when an L3
Worker uses `submit_next_level_group`. A device start gate synchronizes
execution and leaves each device's calendar independent.

## `simpler.trace`

Puts your own phases on the same host timeline the runtime's spans land on, on
the same clock and in the same log. One producer, one span, one gate:

| Name | Use |
| ---- | --- |
| `span(name, **attributes)` | A timed region, as a `with` block or a decorator. Emits even when the block raises, and does not swallow the exception. A marker is a span whose body does no work — there is no separate zero-duration call |
| `producer(name)` | A `Producer` with the same `span` / `enabled`, for a library that wants its own name instead of the default `app` |
| `enabled()` | Whether spans are being emitted right now — ask before building attributes that cost more than the span |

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

Tokens are one-shot. If enqueue fails, `ticket.cancel()` retires a token that has
not started native submission; it returns false once the token is consumed or
already cancelled. A true result confirms cancellation, not successful cleanup:
check `safe_to_release` before dropping owners. If cancellation raises, keep
tracking the ticket; the exception does not prove that it remains unconsumed.
A cancelled or consumed token rejects later submission. `ticket.wait()` or
`Worker.close()` retires Python owners after completion. An unsubmitted,
uncancelled token can make close time out; cancel it and retry close. Keep every
pending ticket in the adapter's tracking collection: dropping its last accessible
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
