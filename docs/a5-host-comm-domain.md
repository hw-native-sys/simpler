# A5 Host-source Device communication domains

An A5 L3 Worker can create a Device communication domain whose per-rank windows
live in Host DDR. By default each L2 owns a separate Host allocation that the L3 CPU can fill
directly. A5 Host URMA also accepts existing file ranges. With `workspace_engines=()`, each requesting Device maps the local
and peer Host windows for synchronous MTE reads. Selecting
`workspace_engines=("urma",)` registers the table for asynchronous URMA reads
and publishes the local Host DDR device mapping in `windowsIn[rankId]`. Peer slots stay zero. Host UBMEM
access (including local Host DDR) and URMA cannot run concurrently, even on
different addresses.
The Host does not become an additional rank, and the table needs no matching
HBM allocation.

On one A5 machine, the application chooses the weight location per domain.
With `memory_source=AddressSpace.HOST`, each rank's weight shard lives in its
ChipWorker-owned Host DDR. With the default `AddressSpace.DEVICE`, each shard lives
in its rank's HBM. Both domains can stay open in one Worker. For a Host table,
the issuing AIV submits the selected peer rows into its local HBM, where the
dependent consumer can use them after completion. A2/A3 uses the same domain
API with MTE and SDMA. [A2/A3 Host-source windows](comm-domain.md#a2a3-host-source-windows)

| Host-source path | TMR | HBG calendar | Workspace |
| ---------------- | --- | ------------ | --------- |
| Synchronous peer MTE, A5 PR and DT | Supported | Supported | `()` |
| Asynchronous peer URMA | Verified on DT with a UB Host link | Harness enables UB and HCCS; DT UB verified, HCCS URMA transfer pending | `("urma",)` |

MTE mappings use `aclrtHostRegisterV2(..., ACL_HOST_REG_MAPPED)` followed by
`aclrtHostGetDevicePointer` in the requesting rank's process. Each address belongs
to the requesting Device; a source rank's Device address cannot be reused by a
peer. With `workspace_engines=()`, the domain publishes no asynchronous workspace
descriptors and performs no URMA or SDMA capability query.
Peer Host writes and `MAPPED | PINNED` registration are outside this contract.

When mapping peer Host windows (`workspace_engines=()`), ranks import peers in
ring-staggered order (`(rank + step) % nranks`) without per-step barriers to
disperse initial peer registration targets and reduce concurrent registration
contention (ranks advance independently, so skew in local preparation or
registration speed can still cause overlapping targets). For Host windows of at
least 64 MiB, the host applies advisory `madvise(..., MADV_NOHUGEPAGE)` before
`aclrtHostRegisterV2` to help reduce transparent-hugepage compaction stalls
during large multi-rank registration; if the advisory fails, registration still
proceeds. Host domain allocation logs separate phase durations in milliseconds:
`local_ms` (`local_prep_ms` and `local_reg_ms`), `peer_wait_ms`, `peer_reg_ms`,
`peer_import_ms`, `barrier_ms` (plus `urma_init_ms` for URMA domains),
`upload_ms`, and `total_ms`.

Host-source URMA has passed on Ascend950DT_9581 (UB Host–Device link), including
CANN 9.3.0 validation for TMR.
The TMR and HBG tests query the Host–Device link on both allocated
devices: they run on UB and HCCS topologies and skip cross-rank Host-source
URMA reads on PCIe (A5 HCCS Host-source URMA hardware execution has not yet been
verified separately).
On the A5 PR PCIe CI machine, Host mapping and segment registration succeeded
but Host-source URMA reported an ACK timeout; this remains an unresolved
[hardware-specific failure](https://github.com/hw-native-sys/simpler/pull/2913#issuecomment-6681762026).
Before entering the URMA collective, all ranks must prepare their local windows.
A positive registration result does not establish peer reachability. CANN's
Host-mapping UDMA capability query can report `NOT_SUPPORTED` while HCCL URMA
successfully transfers Host windows
([#3126](https://github.com/hw-native-sys/simpler/issues/3126)), so domain allocation
does not use that query or a SoC allowlist. It attempts Host registration and
URMA initialization directly; their errors still fail allocation through the
normal abort/rollback path. Transfer failures remain errors during execution.

## Use existing files as windows

Inside an A5 L3 orchestration callback, pass a mapping from member IDs to
`WindowSource` objects. The supported implementation is `FileSource`.
Keys use the same worker IDs as `members`. Dictionary order and physical device
numbers do not determine which file a member opens.

```python
from simpler import FileSource
from simpler.task_interface import AddressSpace, CommBufferSpec

table = orch.get_or_allocate_domain(
    name="engram",
    members=[0, 1],
    memory_source=AddressSpace.HOST,
    workspace_engines=("urma",),
    sources={
        0: FileSource("/data/rank0.bin", offset=72, nbytes=32768),
        1: FileSource("/data/rank1.bin", offset=72, nbytes=32768),
    },
    buffers=[CommBufferSpec("table", "float32", 8192, 32768)],
    retain_after_run=True,
)
```

File windows require local mailbox L2 workers. Direct MPI is unsupported.
Each source covers exactly one window. The common positive `nbytes` must be a
multiple of 64 and determines `window_size`. An explicit size must match.
`offset` defaults to zero and can start inside a page. Buffer offsets are
relative to the selected range. Here the first byte of `table` is file byte 72.
The L2 maps and registers whole pages with ACL. URMA exposes the logical
interval. `mapping_size` and `actual_window_size` report its length. Each
member needs one contiguous range. Use separate domains for disjoint files.
No table-sized POSIX shared memory or source HBM copy is created.
The output and communication workspace remain separate.

The owner opens a writable regular file with `O_RDWR` and uses
`MAP_SHARED` with `PROT_READ | PROT_WRITE`. Treat the input as read-only.
Keep the file and its contents stable
until `handle.freed` is true or the Worker confirms cleanup. A callback can
call `release()` while reads are pending. Do not modify, replace or truncate
the file at that point.
Reuse checks the resolved path, device, inode, offset and logical length. It cannot
detect in-place edits to the contents. Release drops the registration and
mapping and leaves the file in place.

File-backed buffers have `access=AccessMode.READ` and `shm=None`. They require
an `INPUT` tag and an explicit `IN` argument in the callable signature.
The local `windowsOut` address is zero. Software checks cannot prevent a
kernel that writes through an input pointer from changing the file. Omit
`initializer` and `bindings`. For CPU initialization of a new allocation,
omit `sources` and use the example below.
See the [two-device file GET example](../examples/a5/tensormap_and_ringbuffer/host_comm_domain/file_get.py).

## Create and retain a table

Use the existing domain API inside the L3 orchestration callback. Select the
physical window source with `memory_source`; its default is `AddressSpace.DEVICE`.
The Worker supplies the platform, so domain creation does not take a second
platform argument. An optional `initializer(domain)` fills the Host windows
once during creation. The same orchestration then submits the model on both
its first and subsequent invocations; no separate preparation run is required.
For example, load raw rank-local float32 shard files directly into their windows:

```python
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType

state = {}

def initialize_table(domain):
    offset, nbytes = domain.buffer_range("table")
    for rank in range(2):
        buf = domain.member(rank).buffers["table"]
        with buf.shm.buf[offset : offset + nbytes] as window:
            with open(shard_paths[rank], "rb", buffering=0) as shard:
                position = 0
                while position < nbytes:
                    end = min(position + 8 * 1024 * 1024, nbytes)
                    with window[position:end] as chunk:
                        count = shard.readinto(chunk)
                    if not count:
                        raise ValueError("Engram shard is shorter than its table")
                    position += count

def infer(orch, args, config):
    domain = orch.get_or_allocate_domain(
        name="engram",
        members=[0, 1],
        memory_source=AddressSpace.HOST,
        workspace_engines=("urma",),
        window_size=256 + rows_per_rank * row_bytes,
        buffers=[
            CommBufferSpec("reserved", "uint8", 256, 256),
            CommBufferSpec("table", "float32", rows_per_rank * width,
                           rows_per_rank * row_bytes),
        ],
        retain_after_run=True,
        initializer=initialize_table,
    )
    state["table"] = domain
    submit_model(orch, domain, args, config)

entry = worker.register(infer, kind="orch")
for args in batches:
    worker.run(entry, args, config)
domain = state["table"]
```

`submit_model` is the application's task-submission code. The initializer runs
synchronously on the L3 CPU after all rank windows are mapped and registered,
before the allocation API returns. It receives the whole domain and must finish
all rank writes before returning. Chunked `readinto` avoids a second whole-table
allocation. Release temporary memoryviews and NumPy arrays on both success and
failure; do not store them in application state.

Both `allocate_domain` and `get_or_allocate_domain` accept `initializer`. On A5 it
requires an onboard L3 Host-source domain. The callback only initializes CPU
storage. It must not submit tasks, issue Worker/control operations, recursively
create or look up domains, or release the domain. Allocation and initialization
must precede the run's first task submission.

On an exact configuration reuse hit, `get_or_allocate_domain` skips the callback,
including when the caller supplies a different callback or the existing domain
was created without one. Callback identity is not part of the configuration;
the domain does not retain the callback or its checkpoint closure. Releasing and
recreating the domain invokes the initializer again. To change an existing table,
wait for all users and update its CPU bytes explicitly, or release and recreate it.

An initializer exception fails creation; a partially initialized domain cannot
be reused or submitted. Cleanup retains the existing CPU-export and device-fence
guards. If a leaked CPU view prevents release, the Worker keeps cleanup ownership;
drop that view before retrying cleanup. Initialization is once per newly created
domain instance, not once per process or model name.

As with Device-source domains, sizes must satisfy the domain's alignment
requirements. `CommBufferSpec` slices share the rank's physical allocation.
For runtime-allocated Host tables, `buf.shm` is a borrowed Python `SharedMemory` mapping. Its `.buf` exposes the
entire rank window, including page-alignment padding; use `buffer_range(name)`
to select a named slice. All named buffers on a rank share that mapping.
`buffer.tensor(...)` already names the selected slice through
its owning Device's mapping; its task argument uses the ordinary domain-buffer
path, without a per-call MAP request or a whole-table H2D copy.

Host table partitioning is a business decision. The two rank windows can hold
different shards, replicas, or independent tables. The library associates each
window with a rank and does not route table indices automatically.

## Access from a kernel

Pass `args.add_domain_context(domain, rank)` alongside the local domain
Tensor. Direct MPI resolves the CommContext at the target L2. Submit to
`domain.member(rank).local_worker_id` because the worker ID can differ
from the domain rank. For URMA, request `workspace_engines=("urma",)`
at allocation and use a dense prefix of the L3 host's communicator.

Mailbox Workers can also pass `domain.device_context(worker_id)` as a
scalar. Include `workspace_engines=("urma",)` in that lookup to check
the URMA workspace before submission.

```text
ChipWorker-owned Host DDR
  +-- L3 CPU mapping -> Buffer.shm.buf
  +-- MTE or URMA domain -> local Device mapping -> windowsIn[rankId]
  +-- MTE domain -> peer process mapping -> requesting Device registration -> peer MTE read
  +-- URMA domain -> registration -> per-domain workspace -> peer MR address
```

For a synchronous MTE domain, use `ctx.windowsIn[peer] + offset` as the source
address for MTE2, and MTE3 to write ordinary local HBM. The `peer` index follows
the domain's member order, including reordered members and subsets. The local
Tensor address minus `ctx.windowsIn[ctx.rankId]` gives the named buffer's offset.
The kernel must complete its loads and stores before returning. Normal task
dependencies then allow consumers to read the result; no deferred completion is
used and the AIV remains occupied during the transfer. Only the local
`windowsOut` entry is published; peer Host writeback is not supported.

For a URMA domain, compute the byte offset from the local table tensor address,
including its view offset. This address calculation does not read Host DDR.
Use the offset to locate the source in the peer MR.

```cpp
const uint64_t offset = reinterpret_cast<uint64_t>(local_table) - ctx->windowsIn[ctx->rankId];
const auto &urma = comm_workspace<CommWorkspaceKind::URMA>(*ctx);
auto *workspace = reinterpret_cast<__gm__ uint8_t *>(urma.addr);
auto *peer_source = simpler::urma::peer_mr_ptr<float>(workspace, peer, offset);
send_request_entry(async, UrmaTget(local_destination, peer_source_tensor, urma, peer));
```

The destination and source in `UrmaTget` are PTO GlobalTensors. The runnable
example constructs them for each requested row on a non-self peer. TMR and
HBG submit these reads through the same URMA request code. TMR's
AICPU polls the registered queue targets. HBG stores the targets
in its deferred condition group. An observing Core checks the CQ and publishes
the producer's completion once all its reads have finished.
Set `producer.launch_spec.set_may_defer(true)` in the HBG orchestration before
submitting a producer that uses deferred URMA.

A5 TMR and HBG also accept single-segment URMA Gather PUT requests. The local segment
length must be **1 byte through 256 MiB, inclusive**. Split a larger Gather PUT
into separate requests before submission. Use a pair of contiguous tensors
with `UrmaTget` to read a single remote segment.

Use the URMA descriptor published by the domain to let the request create a
session for the executing AIV. Tensor requests take the domain and peer in
their constructor. A Gather request takes the remote destination and peer,
with the local segment descriptor in GM. Pass the domain at submission.

```cpp
const auto &urma = comm_workspace<CommWorkspaceKind::URMA>(*ctx);
if (!send_request_entry(async, UrmaTput(remote_destination, local_source, 1, peer), urma)) return;
```

Build a PTO ISA session on the executing AIV to reuse it across tensor,
Gather and native ISA operations. Pass `workspace, peer, session` to
`BuildAsyncSession` to set the default peer for native tensor calls, or
`workspace, session` to use peer zero. Simpler tensor and Gather requests
select their peer explicitly.
The example below uses disjoint ranges for the two requests.

```cpp
auto *workspace = reinterpret_cast<__gm__ uint8_t *>(urma.addr);
pto::comm::AsyncSession session;
if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(workspace, session)) {
    if (async.completion_error_code != nullptr && *async.completion_error_code == SIMPLER_ERROR_NONE) {
        pto2::detail::defer_error(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    pto2::detail::defer_flush(async);
    return;
}
if (!send_request_entry(async, UrmaTput(remote_put_dst, local_put_src, urma, peer), session)) return;
if (!send_request_entry(async, UrmaTget(local_get_dst, remote_get_src, urma, peer), session)) return;
```

The host allocates the ISA workspace reported by the domain's
`CommWorkspace`. The native builder sets `session.contextGm` to its base and
selects the queue group from the physical AIV block and subblock. PTO uses
the same AIV to select Gather PUT and contiguous GET staging inside that workspace. Both
lanes of a MIX block can submit through their own queue groups and staging
slices. The domain and raw workspace forms use this same layout.

Each call submits one immediate operation. Both local and peer payload ranges
must belong to their respective registered memory regions. Keep payloads live
through completion and declare the corresponding task dependencies before
consuming the result. The AIV reserves one completion entry before submission.

A Simpler URMA domain sets each CQ to `ExternalPoller`. ISA
`event.Wait(session)` observes the published SQ and CQ tails. It cannot
advance them on its own. To wait on a published native URMA event on the
issuing AIV before returning, use
`simpler::urma::wait_native_event(async, session, event)` and check its
boolean result. Use the same live session for the post and the wait. Building
another session on that AIV changes the session epoch.

The helper accepts published `OneCqe` and `Final` events, including a
`Final` that closes an earlier `NoCqe` prefix. A successful zero-byte
operation with no completion targets returns true without retiring earlier
requests. A failed post, an unpublished target or a nonempty `NoCqe` event
returns false. Simpler deferred submissions still require immediate `OneCqe`.

The helper checks CQ entries through the native event on every active jetty,
including any earlier deferred requests on that row. It publishes the verified
prefix before calling ISA `Wait`. In TMR the caller must have exclusive use of
each row until FIN. Drain any earlier tasks using those rows before starting
the kernel. After FIN the AICPU can observe the deferred targets through the
published tails. In HBG, use a task with `set_may_defer(true)` for
`wait_native_event` so the helper can bind the live async context. The
helper takes the row lock. A deferred observer may skip the lock only
when each participating AIV has only one deferred row in its phase
and the queue has one outstanding CQE. Both paths publish the SQ tail
before the CQ tail. A timeout or CQ error returns `false`.
Simpler request descriptors support one segment per immediate submission.

The selected MTE mappings or URMA workspace belong to this communication domain. They do not replace the
workspaces of Device-source domains, and they do not use a separate global
Host workspace slot. No Host registration is performed during Worker init.

## Reuse and release

Host-source and Device-source domains have the same lifetime:

```text
first inference run: create domain -> map/register -> initialize -> submit reads -> wait
later inference runs: get retained domain -> submit reads -> wait for completion
CPU: update table only after all readers complete
shutdown: release domain -> wait for users -> unregister/unmap peers -> release own backing
```

`get_or_allocate_domain` checks the requested configuration and returns the
existing handle without clearing its data. `get_domain` looks up an existing
domain and registers the current run's use. Cached domain Tensors also participate
in the existing use tracking. A successful run retains domains marked
`retain_after_run=True`; a failed run closes its used domains under the existing
failure policy.

Call `domain.release()` after the final use, or let `Worker.close()` release it.
Do not wrap a retained domain in `with` unless leaving that scope should release
it. File windows have no L3 CPU view. The runtime unmaps them after pending
reads drain and leaves the files in place.

For runtime-allocated Host windows, keep CPU writes ordered against Device access.
`.shm.buf` is an addressable CPU view, not a synchronization operation. L2 owns
creation and unlink; L3 only borrows the mapping and does not register Python
resource-tracker ownership. Use `domain.release()`, not `buf.close()` or
`buf.shm.unlink()`.

Runtime-allocated Host windows use the owning Worker's `sp-<token>-h-<pgid>-...` namespace. Worker
teardown also unlinks orphan windows left by an abruptly terminated L2,
including allocations that never returned a reply. Other Worker trees are
outside that namespace and are not swept.
Communication handshake files follow the
[onboard generation and retirement contract](comm-domain.md#file-handshake-retirement-on-onboard-backends).

Each `.shm.buf` access returns a managed, zero-copy memoryview. NumPy arrays
created with either `np.ndarray(buffer=...)` or `np.frombuffer(...)`, including
their slices, keep the borrow alive even after the original memoryview is
released. Drop those arrays and release memoryviews before releasing the domain
or closing its Worker. Live exports cause `BufferError` before the domain is
marked released or any of its native windows are freed. Dropping the last view
allows the operation to be retried; it does not transfer allocation ownership
from L2 to L3. Each requester owns its imported registration and mapping but
never unlinks a peer's backing. Failed initialization retains partially acquired
resources until all rank initialization requests have joined and rollback can
close them. A successful release waits for device use before unregistering.

Accepted release prevents new CPU exports while it waits for Device use to
finish. After physical release, `.shm.buf` is `None`. Automatic run cleanup
uses the same export check. A cleanup refusal reports the run error and keeps
the domain owned by the Worker; drop the views and close the Worker to clean up.

```python
import numpy as np

buf = domain.member(0).buffers["table"]
array = np.ndarray((rows_per_rank, width), dtype=np.float32,
                   buffer=buf.shm.buf, offset=offset)
rows = array[1:3]
# domain.release() would raise BufferError while array or rows is alive.
del array, rows
domain.release()
```

## Runnable example

[`host_mte_domain`](../examples/a5/host_mte_domain/README.md) reads non-self Host
windows into ordinary local HBM with a dependent consumer, reversed member order,
independent domains, retained reuse and CPU updates. Its runtime selection covers
TMR and HBG. Prepare its compiled artifacts before taking a device
allocation, then use its prepared execution mode on both PR and DT.

[`host_comm_domain`](../examples/a5/tensormap_and_ringbuffer/host_comm_domain/README.md)
initializes distinct rank tables from L3 and gathers boundary and repeated rows
from the peer through URMA. The same L3 orchestration creates and initializes
the Host domain on its first invocation and reuses it on later invocations, with
an assertion that the initializer ran exactly once. URMA writes the gathered rows into HBM. A dependent consumer checks the URMA
deferred-completion contract. It reuses the table across runs, updates the Host bytes
between completed runs, and keeps a Device-source URMA domain active after the
Host-source domain is released.
The one-AIV and four-AIV variants both run in serial and staged modes. In the
four-AIV variant, resident blocks write disjoint rows while fetching from the
same peer through the domain's URMA workspace; the consumer waits for every
block's deferred completion. The HBG scene runs the same table, consumer and CPU update checks with its own
compiled kernels. Both TMR and HBG variants also check that a CPU view keeps
the Host backing alive across a release attempt, and their final Run submits
reads before requesting release and checks the data after that Run reclaims the
Host window. Run the HBG scene with
`--platform a5 --manual include` on two devices with a supported Host link.
[HBG Host gather scene](../tests/st/a5/host_build_graph/urma_host/test_urma_host.py)
