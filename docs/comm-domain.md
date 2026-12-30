# Communication Domains — Dynamic Allocation

A **communication domain** provides symmetric Device-addressable windows shared by a
subset of ranks, used for cross-rank reads/writes (collectives, SDMA, notify
protocols). Domains are allocated **dynamically from inside the orchestration
function** via `orch.allocate_domain(...)` — there is no init-time / static
declaration path.

For where the Orchestrator sits among the engine components see
[hierarchical-level-runtime.md](hierarchical-level-runtime.md); for the DAG
submission internals see [orchestrator.md](orchestrator.md).

---

## 1. API

### Caller responsibilities for asynchronous runs

> [!IMPORTANT]
> **The caller must protect the data across runs.** Simpler keeps a borrowed
> window mapped while accepted work uses it. A live mapping does not preserve
> the bytes in that window. Apply both rules before calling `Worker.submit()`,
> even if the current backend happens to serialize your submissions.

1. **Protect local inputs, outputs and copyback.** Keep caller-owned storage
   alive through its last use. Keep inputs stable while readers use them and
   give each in-flight writer exclusive access to its output, including any
   aliases and the Host copyback destination. If run 16 still needs to copy
   its output from Device to Host, run 17 must not overwrite the Device
   source or reuse the Host destination. Wait for `h16.result()` before
   submitting run 17, or use separate slots for both ends of the copy.
   If the application starts another asynchronous copy outside the run,
   wait for that copy too before reusing either end.
2. **Order reads and writes across ranks.** Two runs may read the same
   immutable Host weights. Before changing a window, ensure every peer
   using the old contents has finished. Rank 1 may still be reading
   rank 0's window after rank 0 finishes run 16. Use separate windows,
   a protocol that signals the last remote use, or wait for the parent run
   whose completion covers all those accesses. Order CPU writes to a Host
   window against device readers in exactly the same way.

Simpler orders execution on each chip, manages its slots and mapping lifetimes,
and enforces explicit dependencies, error propagation and cancellation.
For a hierarchical run, use `success_predecessor=h16` when run 17 may prepare
early but must execute only after run 16 succeeds. Its graph callback can
still run early. Do not overwrite shared inputs in that callback.
If run 16 copies data back in its `completion_callback`, that copy must
finish before an explicit success dependency is satisfied. An automatic
successor can already be executing when the callback runs.

`retain_after_run=True` preserves the allocation for reuse.
`declare_comm_domains()` describes implicit accesses. Neither operation
synchronizes application data. On A5, two adjacent local L3 runs can queue
in device order even when both use the same domain without a declaration.
Never rely on a scheduling delay to protect shared data.

### Allocating a domain

This example uses a mailbox Worker with chip-local contexts. For Direct MPI
Fabric use the domain-rank API in [Unified creation and reuse](#unified-creation-and-reuse).

```python
with orch.allocate_domain(
    name="default",                       # local label (peers need not agree)
    workers=[0, 1],                        # L2 logical IDs in domain rank order
    window_size=4096,                      # per-rank symmetric window, bytes
    buffers=[                              # named slices carved from the window
        CommBufferSpec(name="scratch", dtype="float32", count=1024, nbytes=4096),
    ],
) as handle:
    for chip_idx in handle.workers:
        domain = handle[chip_idx]          # -> ChipDomainContext
        ...
        orch.submit_next_level(chip_handle, args, cfg, worker=chip_idx)
```

Buffer sizes and `window_size` are validated on the orch thread **before** any
chip-side allocation. Each `CommBufferSpec.nbytes` is a physical allocation size
and must be a positive multiple of **64 bytes**; `window_size` must also be a
multiple of 64 covering their sum, so consecutive rank windows stay aligned.
Invalid requests raise `ValueError` without registering a backend allocation.
The caller (including pypto codegen) supplies the padding. Simpler places buffers
consecutively in declaration order and never rounds their sizes or offsets.
For example, a one-element `int32` signal uses `count=1, nbytes=64`; its tensor
view still has shape `(1,)`. This separates named buffers at cache-line boundaries;
concurrent signal slots inside one buffer still require a kernel-defined safe layout.

### Unified creation and reuse

L3 and L4 use `allocate_domain(members=...)`, `get_or_allocate_domain(...)`,
`get_domain(name)` and `release_domain(handle)`, returning the same
`CommDomainHandle`. L3 members are logical chip worker ids, such as `[1, 0]`;
L4 chip members are `(node_worker_id, chip_worker_id)` pairs. L4 can also use
[direct SubWorker members](#subworker-fabric-windows-on-a5). Order defines domain
rank. `member(rank).buffers[name]` provides the same logical Buffer and `.tensor(...)`
interface at both levels. `local_context(rank)` requires a mapping on the current node.
Legacy `handle[chip_id]` keeps chip-id semantics.

On A3 or A5 hardware with Direct MPI, an L3 Device domain without workspaces
uses Fabric across local and remote L2 ranks. A5 requires one superpod.
Pass `args.add_domain_context(handle, rank)` so the target L2 resolves
its own context. A temporary domain retires when its
Run drains. A retained Fabric domain can be used in its creating Run and
reused by later Runs. Order conflicting accesses across all peers.
Each member must acknowledge unmap before
any member releases its window.

On A3, Device-source RDMA domains use the native communicator on the L3 host
for both TMR and HBG. TMR also uses it for Host-source windows (including
peer SDMA) and Device-source SDMA domains.
On A5 TMR and HBG, the native communicator serves Device domains with SDMA
or URMA workspaces and Host domains with MTE or URMA. A5 Device RDMA
requires TMR.
Host URMA members must form a dense prefix in local communicator order.
That order excludes remote L2 ranks.
A5 TMR and HBG also support a Device window with `workspace_engines=("ccu",)`.
Register each CCU definition on the target member with `handle.get_or_register_ccu()`
and pass the resulting handles as `ccu_bindings` on a directed or group submission.
An L4 can dispatch to a remote L3 whose CCU members all run on that L3's host.
Pass `args.add_domain_context(handle, rank)` to bind the context on the target.
All native domain members must reside on the L3 host. Other L2 ranks in the same Worker
can reside on remote hosts. Direct MPI returns all slice references in
one reply per L2, so these domains accept up to 4,096 buffers per rank.

| L3 path | What L3 holds | Task context and staging |
| ------- | ------------- | ------------------------ |
| Mailbox Device | A `VMM_WINDOW` descriptor | L3 binds the scalar locally. The chip resolves the shared Host Buffer and copies to the device. |
| Native Direct MPI Device with workspaces | A `REMOTE_SIDECAR` reference to the chip's `VMM_WINDOW` | The target resolves the bound context. Ordinary Buffer copies travel over MPI in chunks of up to 1 MiB. |
| Direct MPI Fabric Device | A member reference granted at commit | The target resolves the bound context. Domain copies use bounded global-domain control operations. |
| Host source | A borrowed Host mapping | Access the window via `Buffer.shm.buf` within the slice bounds. The MPI target binds the context for the selected engine. |

For L3 member metadata, `node_worker_id=-1` denotes the creator's own node.

Handle attributes and context/buffer mappings are read-only metadata by contract;
reassigning them is unsupported. Configure domains through allocation arguments
and end ownership through `release()`. Buffer contents remain writable.

```python
# Retained L3 Fabric domain on an initialized Worker.
def stage(orch, args, cfg):
    domain = orch.get_or_allocate_domain(
        name="tp", members=members, window_size=4096,
        buffers=[CommBufferSpec("payload", "float32", 1024, 4096)],
        retain_after_run=True,
    )
    orch.copy_to_domain(domain, 0, bytes(4096), buffer="payload")

stage_entry = worker.register(stage, kind="orch")
worker.run(stage_entry)
domain = worker.live_domains["tp"]
try:
    worker.run(stage_entry)
finally:
    domain.release()
```

`allocate_domain` rejects a live name. `get_or_allocate_domain` returns the
same handle only if ordered members and target identities, requested window
size, every ordered buffer definition field, retention, and communication
topology match an immutable snapshot. A conflict reports the differing field
before device effects. A hit does not allocate, initialize or clear memory.
`get_domain(name)` performs creator-local lookup and raises `KeyError` when
missing. `allocate_global_domain` and `release_global_domain` are compatibility
wrappers; `workers=` remains the legacy L3 allocation spelling.

Domain creation and configuration reuse occur in an orchestration callback.
L3 creation and staging precede its first submission; a reuse hit performs no device control and remains valid afterwards.
A successful run preserves domains created with `retain_after_run=True`.
An L3 run that only reuses an existing retained domain can prepare ahead of
its predecessor. Per-run use records keep the backing alive through every
accepted consumer's native fence. With a live domain, a successor normally
waits for the whole parent to finish. Ordered activation and independently
declared accesses can permit earlier launch under the conditions below.
Initial allocation, nonretained domains and explicit release retain their
ordered cleanup, and Host staging/reset follows the existing direct-control
ordering. Failed uses revoke new submissions before deferred physical release.
Later runs can submit cached Buffers/Tensors directly. Submission and ordinary copies enroll
the current run. The backing stays alive through that run and its descendants. A failed run
closes its used domains.
Use `with` only when the scope should release the shared handle: context exit
releases a reused handle too. After release, callers must not submit new uses
of previously obtained Buffers; lookup, submission and local resolution reject revoked references.
Accepting a release makes the name available for a new allocation. A retained
global domain is identified by owner instance, domain ID and generation.
Each accepted consumer keeps the old allocation alive until its fence completes,
even if the caller waits for a later consumer first or reuses the name.
Retained handles can be inspected and copied through a matching Orchestrator after run completion.
Even outside a callback, `release()` can return before the last consumer reaches its fence.
If all ranks defer collective teardown
(`CommTeardownDeferred`), views stay revoked and a later `release()` or `Worker.close()`
retries teardown; after a terminal cleanup failure, subsequent `release()` returns without
re-running backend teardown. Check `handle.freed` for physical reclamation, while any
unconfirmed cleanup obligation remains tracked for `Worker.close()`.

### Declaring domains for early enqueue

Follow the [two caller obligations](#caller-responsibilities-for-asynchronous-runs)
regardless of the admission policy.

**Ordered activation on local A5 workers.** Adjacent L3 runs with
retained resources can queue early when they target the same set of
chips and submit one call per chip with no pending dependencies or
diagnostics. Submit calls individually or through
`submit_next_level_group`. L3 compares the chip sets while preserving
each group's argument order. The predecessor must have closed submission
and every chip must have accepted its dispatch without a known error.
No declaration is needed, even when both runs read the same Device or
local Host window.

When all local chips support staging a second run, L3 can authorize
each call in its initial `TASK_READY` frame. This applies to individual
calls, Groups and runs that combine both. Each chip binds and enqueues
behind its own predecessor as soon as local resources allow, even while
another chip is preparing. If the frame was staged before permission
arrived, a prepared chip can receive `ACTIVATE` independently.
An explicit `success_predecessor` holds execution until the predecessor
succeeds.

**Ordered activation on A3 and A5 Direct MPI.** With `host_build_graph`,
a standalone or parent-dispatched L3 can enqueue two adjacent runs using
one retained Fabric Device domain. Create and initialize the domain on
the L3 that owns it. Every participating L2 must negotiate staging capacity
for a successor. A5 requires a common valid superpod ID even on one host.
Use separate payloads and outputs for the two slots or explicitly wait
for every reader before reusing storage.
For two L4 submissions to the same L3, each dispatched callback can use
`orch.get_domain(name)`. The L3 pins its own window for each Run through
retirement. Domains borrowed from a parent or sibling do not qualify
for ordered activation.

Submit one task per participating chip in either form.

- For individual calls or an explicit group, bind each member with
  `args.add_domain_context(domain, rank)`.
- For a [group template](user/reference/python-api.md#grouptaskargs), use
  `template.add_domain_context(domain)`. The target worker determines the
  domain rank. The position in `workers` selects the tensors and scalars.

Adjacent runs can switch forms or reorder group members. Both runs must
target the same chips and bind the same owner, domain ID and generation.
Device references must be registered. Each L2 must acknowledge its shared
Host FD imports before native preparation. For individual submissions, a
same-host L2 with FD staging support can import a first-use FD while the
predecessor runs. Remaining imports use the ordered path at activation.
If any group member still needs to import a shared Host FD, the entire
group waits for normal FIFO dispatch.

The predecessor must have finished submitting and every participating
chip must have accepted its task without a known error. Each L2 can
then queue its successor as soon as that L2 confirms native preparation.
Other chips may still be preparing their tasks, including members of
the same group. If one member fails, the controller cancels its peers
and retains their resources until it can confirm their last use.
This MPI path excludes extra domains, communication workspaces, chunked
Host staging, diagnostics and unresolved dependencies. Explicit success
dependencies keep their existing ordering.

Each chip executes the successor after its own preceding operation.
A peer may still be reading the predecessor's data on another chip.
If the successor also requires the predecessor to succeed, pass
`success_predecessor=previous`. This holds execution through the
predecessor's completion callback and cancels the successor on failure.

**Independent activation.** This path applies to successors submitted
as singles. To enable early activation with L3 Device or local Host
domains without auxiliary workspaces, preallocate
a separate retained domain for each independent in-flight request. Inside
each request callback, call `orch.declare_comm_domains([domain, ...])` with all
domains it may access. This is an explicit contract: all implicit communication
accesses, including scalar context pointers, are confined to those domains;
every other memory access is represented by the actual TaskArgs tensors and
their access tags. Hidden global pointers outside that contract are unsupported.
Declarations accumulate within the callback and are sealed when submission
closes. Declaring a domain also retains it through this run's native fence.
The caller must still order CPU accesses to the Host windows.

For independent early activation, L3 compares each candidate against every
unfinished predecessor. It treats a shared domain as a conflict even for
read-only uses or different named buffers in that domain.
Tensor resources use their canonical allocation identities and conservative
byte ranges; shared reads are allowed, while overlapping writes retain ordering.
Undeclared accesses cannot establish independence. Unknown resources, MAP,
CCU, remote and SubWorker tasks retain conservative ordering.
Host tensors are tracked over their whole backing.
The caller must keep their backing and contents consistent with the access tags
until completion, including read-only Host control inputs.

Return a pooled domain only after the whole parent run completes, never on
submit return or one rank's local completion. Failure without confirmed device
termination must not return the domain to the pool. Pool exhaustion applies
backpressure; it does not justify aliasing an unfinished run's windows.

### Domain ownership and staging

For L3 WSE, [existing GM grants](../src/wse/docs/sram.md#worker-usage) use the same
handle and release lifecycle with `bindings=...` instead of `window_size`/`buffers`.
They expose read-only `member(rank).buffers[name]` views of exact existing pages,
not new symmetric windows or communication workspaces. Creation and reuse precede
the first task. They preserve source values and original dependency identity;
revocation waits for in-flight readers. Ordinary allocations on other platforms
retain their existing contract.

Only the creating Worker owns release. Lookup, creation, publication and release share
the callback serializer; concurrent matching requests share one transaction and conflicts fail.
`Worker.close()` attempts to free remaining owned domains after its existing lease/fence drain.
If device completion or reclamation is unconfirmed, the domain remains released
but not freed; its cleanup obligation stays tracked and is reported, while
independent worker-tree cleanup continues.
`Worker.live_domains` includes both backends.

`copy_to_domain` and `copy_from_domain` on Device-source chip domains use domain rank and the same named-buffer
bounds checks. They synchronously stage data without issuing an implicit run/DAG
fence. L3 staging precedes task submission and must stay inside the
declared slices, including when `buffer=None`. Native domains stage through
ordinary Buffer copies. Fabric domains use the global copy path.
L4 chip domains permit bounded whole-window copies. `buffer_range(name)`
returns the slice's window offset and byte size. `requested_window_size` preserves the request;
`mapping_size` reports the backend's actual mapping extent. Complete buffer definitions remain available.

For Host-source domains, use `Buffer.shm.buf` and `domain.buffer_range(name)` for CPU access.
Domain copy helpers and `Worker.copy_to` / `Worker.copy_from` reject the mapped device address.

L4 Buffer/Tensor views reach their owning chip through local or remote L3s, preserving canonical
identity without exposing remote device addresses. Pass an immutable `CommDomainRef` (creator instance,
domain id, generation) across nodes; `get_domain(domain.ref)` borrows an established domain using the
same handle type, with `release()` and `with` rejected. Pass ref/rank explicitly for kernel context
and resolve it through `local_context(rank)`. Rebuilding a name creates new domain and Buffer identities.
Scalar-only ref/context arguments require `get_domain(name_or_ref)` in the owner's current callback
to enroll that run. A child lookup alone does not enroll the owner's run:

```python
# Owner callback, before forwarding ref/rank as control scalars:
domain = orch.get_domain("tp")
ref, rank = domain.ref, 0
# Child callback, after decoding those scalars:
context = child_orch.get_domain(ref).local_context(rank)
```

Failed or unknown release keeps cleanup debt visible and `freed=False` while transport/native teardown
continues; child exit alone does not prove device reclamation.

### `ChipDomainContext` (one per participating chip, via `handle[chip_idx]`)

This view requires a local context. For Fabric, use `handle.member(rank)`
and bind the context with `args.add_domain_context(handle, rank)`.

| Field | Meaning |
| ----- | ------- |
| `name` | the domain's local label |
| `domain_rank` | this chip's dense rank within the subset (`workers.index(chip_idx)`) |
| `domain_size` | number of ranks in the subset |
| `device_ctx` | device-side `CommContext` address for this chip. Use `args.add_domain_context(handle, rank)` for MPI tasks |
| `local_window_base` | base device address of this rank's window |
| `actual_window_size` | window size actually allocated |
| `buffers` | `{buffer_name: Buffer}` for each `CommBufferSpec`, with the transport-specific representation described above |

For Device-source domains, `device_ctx` exposes the local window base. The
default domain also exposes imported peer windows. On A5, URMA and RDMA domains
leave peer window slots zero and provide peer MRs in their respective workspaces.
For Host-source domains, peer access follows the platform rules below. Use `buffers[name].tensor(shapes, dtype)` to pass a local slice to a task.

### SubWorker Fabric windows on A5

With Direct MPI on one A5 SuperPoD, an L4 can borrow existing Device allocations for
synchronous writes between direct SubWorkers. In each L3 callback, allocate
with `orch.alloc_child_tensor(..., exportable=True)` and call
`orch.export_child_buffer(buffer)`. Keep both objects on the L3. Return the
`BufferExport` metadata through a trusted application channel such as the
initialization task's Host output. The Fabric handle grants access to the
allocation. Keep it private.

Declare one `WorkerSpec(kind="sub")` on the host of each participating NPU.
For example, given two L3 children and two SubWorkers, register
`transfer` for the SubWorkers. Run the following orchestration after the
initialization Run returns. The first allocation can follow task submissions
in the same L4 Run, including a completed `TaskCompletion.wait()`. Creation
does not fence earlier accesses. Wait for any conflicting work first.

```python
def transfer(args):
    ctx = args.domain_context(0)
    ctx.batch_put(dst_rank=1, segments=[(32, 64, 4096), (8192, 16384, 4096)])


def exchange(orch, args, config):
    p_sub, d_sub = orch.topology.subworkers
    domain = orch.get_or_allocate_domain(
        name="kv",
        members=[p_sub, d_sub],
        window_buffers={p_sub: p_export, d_sub: d_export},
        retain_after_run=True,
    )
    task = TaskArgs()
    task.add_domain_context(domain, 0)
    done = TaskCompletion()
    orch.submit_sub(transfer_handle, task, worker=p_sub, completion=done)
    if not done.wait(60.0):
        raise TimeoutError("KV transfer is still pending")
```

Use 2–64 distinct SubWorker topology nodes. Their order defines rank,
independent of compute Worker IDs. For each member, `local_worker_id` is
the SubWorker ID and `node_worker_id` identifies the owning L3.
Each export must match a confirmed live
lease on the L3 owning that NPU in the same tree. Omit `window_size`,
`buffers`, `initializer`, `bindings` and `workspace_engines`. Every SubWorker
maps all windows through Fabric V2 in its own device context. For N ranks
this requires N mappings per process and no additional KV allocation.
The handle reports the minimum logical size as `requested_window_size` and
the minimum mapped extent as `mapping_size`. Writes use the actual logical
sizes of the source and destination. For example, a 32 KiB pool can send
2 KiB to offset 36 KiB in a 40 KiB pool. Only the larger pool can use
offset 36 KiB as a source or destination. Use `batch_put` for transfers.
These domains provide no named slices, chip context or domain copy helpers.

Add Host tensors before scalars. `add_domain_context` reserves a scalar slot.
Pass its index to `args.domain_context(index)` on the selected SubWorker during
the callback. Device tensor arguments remain invalid. Each nonempty batch
names a different rank and contains integer tuples of source offset,
destination offset and length in bytes. Offsets must be nonnegative, lengths
positive and destination ranges disjoint. The entire batch is checked before
the first write. Successful return makes the data readable at the destination.
A copy failure can leave completed writes visible. Use task completions to
order conflicting accesses, including computation on the original buffers.

Each process receives a distinct consumer token under the original export.
Reusing a live domain with identical members, order, exports, generations and
retention reuses those mappings. A second live domain cannot borrow the same
allocation, even through another export. Release with
`orch.release_domain(domain)`. New submissions stop immediately. Wait for
the Run to drain and `domain.freed` before asking each L3 to call
`orch.release_child_export(exported)`. After that Run, call
`worker.retire_remote_device_export(owner_l3, exported)` on L4 outside a Run
to acknowledge retirement. Each L3 can then free its original buffer in a
later Run.
The runtime waits for every unmap acknowledgement before returning any
loan. An overdue control reply keeps the original export protected.
Retry deferred cleanup
with `domain.release()` or `worker.close()` and keep the owner alive.

See the [two-device Direct MPI example and test](../tests/st/worker/test_subworker_domain.py)
for Host metadata output, bidirectional copies, guard checks and release.

### Borrow existing Host Buffers

An initialized L3 Worker can lend a whole Host Buffer to each domain member.
For example, create and populate the Buffers once, then bind them in the
Worker's orchestration callback before submitting any tasks.

```python
windows = {member: worker.create_buffer(32768) for member in (0, 1)}
for member, source in windows.items():
    with source.host_view() as data:
        data[:] = bytes([member + 1]) * len(data)

def model(orch, args, config):
    domain = orch.get_or_allocate_domain(
        name="table",
        members=[0, 1],
        window_buffers=windows,
        buffers=[CommBufferSpec("table", "float32", 8192, 32768)],
        memory_source=AddressSpace.HOST,
        retain_after_run=True,
    )
    # Submit consumers of domain.member(rank).buffers["table"] here.
```

Both allocation methods accept `window_buffers`. Keys must match the public
Worker IDs in `members` exactly. Member order determines rank. Supply distinct, live,
read/write Host Buffers from this Worker's `create_buffer()`. Their common
positive, 64-byte-aligned byte size determines `window_size`. An explicit
size must match. The same `buffers` layout applies to every rank. Reuse checks
each Buffer's identity and generation in rank order. Omit `initializer` and
`bindings` when lending storage.

Binding neither clears the data nor allocates another payload window. Each L2
imports only the windows its engine needs. The Buffer layer maps named shared
memory or a descriptor received through same-host Direct MPI. The domain keeps
these process-local mappings separate from the task import cache. The platform
registers their addresses and unregisters them before L2 returns the mappings.
ACL registration can cover full pages, while the domain exposes exactly the
Buffer's logical size. Order conflicting accesses through all aliases, including
the original Buffer. A retained domain holds the storage across Runs. Calling
`release()` inside a callback can leave readers in flight. Wait for `domain.freed`
before releasing the original Buffers with `worker.release_buffer()`.
Each domain returns only its own borrow. If another domain still holds the same
Buffer, the release error identifies that domain. Tasks and CPU views must also
finish using the Buffer. If cleanup is unconfirmed the Worker protects storage through teardown.

Without `window_buffers`, each L2 on A5 and A2/A3 reserves its POSIX backing before mapping and
registering it. If tmpfs lacks space, domain creation fails and the existing
rollback releases the partial allocation.

### A5 Host-source windows

L3 A5 `tensormap_and_ringbuffer` and `host_build_graph` domains
accept `memory_source=AddressSpace.HOST` with `workspace_engines=()` for
synchronous peer MTE reads on PR and DT.
The default remains `AddressSpace.DEVICE`. Each participating L2 maps its Host
window to its Device and optionally registers an URMA
workspace with `workspace_engines=("urma",)` on TMR or HBG. Other Host workspace engines and
L4 Host domains are rejected before allocation.

The L3 creator accesses the rank's entire Host window through
`domain.member(rank).buffers[name].shm.buf` and selects a named slice with
`domain.buffer_range(name)`. Its `.tensor(...)` already addresses the named
slice through the owning Device's mapping. L3 borrows the CPU view until
domain release. CPU access is explicit and
requires ordering against Device tasks. With an empty workspace list, each requester
imports peer Host windows and registers its own Device mappings, indexed by
domain member order in `windowsIn`. Only local `windowsOut` is populated.
A Host-source URMA domain publishes the local Host DDR device mapping in `windowsIn[rankId]` and leaves every peer entry zero.
Kernels address asynchronous reads using the peer MR in the URMA workspace and the named buffer offset. Host and Device domains
share the same retention, reuse checks, failure policy, and release fences.

See [A5 Host-source domains](a5-host-comm-domain.md) for initialization, kernel
addressing, and the retained Engram-table example.

### A2/A3 Host-source windows

Onboard L3 `tensormap_and_ringbuffer` domains use the same Host-source API.
Unless a Buffer is supplied, L2 creates and unlinks its rank's POSIX backing and L3 borrows the CPU
mapping. Worker teardown reclaims orphan windows in the startup namespace after
the relevant L2 children or enclosing process group have exited.
Local reads use MTE. Request `workspace_engines=("sdma",)` to map peer windows
and publish the local Worker's SDMA workspace in the domain's `CommContext`.
The kernel reads the source address from `windowsIn[peer]`. CPU access and
release use the same borrowed views and fences as on A5.

Both MTE and SDMA require the installed stack to register the Host mappings.
The CANN 9.0 [`aclrtHostRegister` documentation](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_1804.html)
specifies runtime-allocated page-locked memory on Linux 5.10 and earlier.
A3 onboard MTE and SDMA passed with CANN 9.0.0 on HCE kernel `5.10.0-182.0.0.95.r1941_123.hce2.aarch64`.

Pass `initializer(domain)` to `allocate_domain` or `get_or_allocate_domain` to
fill the rank windows synchronously before submitting tasks in the same
orchestration. The callback runs once per new domain instance and is skipped
on retained reuse. It follows the shared Host initializer restrictions and
rollback rules described in [A5 Host-source domains](a5-host-comm-domain.md).

### Global CommDomain across local and remote L3 nodes

An L4 Worker can build a domain across the L3 children in its tree using
Local Mailbox or [Direct MPI](direct-mpi.md).

```python
with orch.allocate_domain(
    name="tp",
    members=[(node0_worker_id, 0), (node1_worker_id, 0)],
    window_size=4096,
    buffers=[CommBufferSpec("payload", "uint8", 4096, 4096)],
) as domain:
    ...
```

Each member is `(l3_worker_id, local_l2_worker_id)`. The order defines dense
domain ranks. With `Worker(spec)`, each component is a logical ID under its
own parent. The topology assigns global device ranks in logical ID order.
For example, `members=[(25, 1), (7, 1)]` places chip 1 of node 25 first,
even if MPI launches node 7 earlier. The same member order is visible in
the L3 views and on reuse. See [Worker topology](worker-topology.md#choose-the-rank-order-of-a-communication-domain).
All participating nodes must use the same communication profile.

Global CommDomain capability follows the backend that the node actually
loads. Simulation supports the `sim` profile, real A3 supports `a3-fabric-v1`,
and real A5 supports `a5-fabric-v1` for Device HBM windows within one superpod.
Standalone L3 and L4 Direct MPI select the profile from the platform.
On A5 and A5Sim an explicit `comm_profile` must match that selection, even
when L4 infers its platform from the children. Worker construction rejects
mismatches before MPI startup. Each L3 validates the platform and profile
during `COMM_INIT`. Before mapping any peers, each A5 L2 checks that every
descriptor names its own superpod.

The control flow is:

1. L4 sends `COMM_INIT` with cluster, node, global-device, and domain-rank
   identities.
2. Each L3 asks its participating L2 children to create a local window and
   export a transport descriptor.
3. L4 validates and assembles one complete rank-ordered descriptor table.
4. L4 returns that table to every L3, which forwards it to each L2 for import.
5. L4 commits only after all imports succeed. If creation fails, rollback
   includes every node that attempted preparation, including partial allocations.

Rollback and normal teardown use `GlobalDomainReleaseCommand` in two stages.
The coordinator sends `UNMAP_DOMAIN` to remove peer mappings. Only after
every node confirms unmapping does it send `RELEASE_DOMAIN` to release owner
windows. In-flight users delay teardown. A terminal, unconfirmed cleanup
retains the affected resources and prevents reuse or repeated release.

`GlobalDomainCommand` carries `PREPARE_EXPORT`, `IMPORT` and `COMMIT`.
`COPY_TO_DOMAIN` and `COPY_FROM_DOMAIN` use `GlobalDomainCopyCommand`.

### MPI session identity and availability

A Direct MPI controller associates one job-wide `session_id` with its static
rank/worker topology and an owner-local `session_epoch`, initially one. The
nonzero session identity occupies the full uint64 range and is shared by all
executor ranks. All executor endpoints must attach successfully before that
generation becomes available. Startup rollback and Worker close retire the
session before native teardown.

The endpoint registry stores an immutable `MpiSessionView` for each executor's
host and device endpoints. It identifies the owner path, job session, epoch,
rank and worker, together with snapshot availability. Records must match the
registry's owner nonce and directory version. `session_epoch` versions the MPI
session view; `registry_epoch` versions the owner's endpoint directory. A
directory change alone does not advance the session epoch.

Registry lookup, planning and region materialization observe a coherent native
hub snapshot containing closure, failure and unavailable routes. A newly
observed change advances the session epoch and invalidates the cached registry.
Repeated observations do not advance it again. An observation captured for a
different session object or epoch cannot overwrite the current state. Hub
failure or closure makes the session unavailable; a cancelled route is refused
when selected. Native errors can still terminate the entire MPI world.

Planning and materialization recheck selected session identities and directory
versions at their validation boundaries. Old snapshots must be refreshed after
a change; an old session epoch is refused even if the directory version matches.
A standalone resolver checks snapshot availability; live validation belongs to
the owning Worker. Nested MPI configuration describes endpoints but does not
establish their availability.

Direct MPI topology accepts an optional positive finite `health_timeout_s`.
When absent or `null`, it uses `session_timeout_s`. The periodic
`heartbeat_interval_s` must be shorter than the effective health timeout. The
controller checks each initialized, uncancelled route's health independently of
pending commands, including idle periods. Command deadlines keep their own
timeout; receiving heartbeats does not extend them. Changing the health timeout
does not change startup or close wait budgets.

Native hub failure, route cancellation and closure publish transport state and
wake waiting requests independently of Python epoch observation. Region checks
do not add a transport notification path or a heartbeat loop. Task and control
admission retain their lifecycle and backend checks.

After a valid delegated `ALLOCATED` reply, region materialization binds the
release identity before rechecking session availability. A registry or session
refusal aborts materialization through that release edge; refusal alone does
not latch a fatal delegated-session error. Invalid allocation replies are
fatal; incomplete release records an unreclaimable-resource error and prevents
further work.

Session invalidation does not establish that processes, device contexts or
remote resources have been released. The epoch is an owner-local validation
boundary; transport and domain commands carry their own identities. It does
not implement same-session reconnection or cross-generation wire validation.

### Attachment axis

`GlobalDomainMember` remains the rank table: one entry and one exported window
per device rank. A host is not inserted into that table and never consumes an
HCCL rank. The version-2 `GlobalDomainCommand` carries a flattened attachment
matrix alongside `members`. Each receiving L3 node contributes one row, and
each row has one entry for every member in dense rank order. Thus a domain with
three ranks on two nodes carries six attachment records; a receiver selects
the row whose `node_worker_id` is its own. MPI and non-MPI control paths use
the same complete command bytes.

The first wire form describes host consumers for the whole rank window (all
named buffer slices); it does not create a host mapping or lease during
`PREPARE`. Attachments are immutable for the domain lifetime and are serialized
only on `PREPARE_EXPORT`; `IMPORT` and `COMMIT` carry the descriptor table but
an empty attachment field, and the receiving L3 reuses the row saved by
`PREPARE_EXPORT`. `address_space`, `role`, and the adapter fields reuse the endpoint
planner's existing vocabulary. The planner supplies an adapter when the
relation is currently supported; an unsupported relation remains an explicit
host-consumer record with no adapter instead of being mistaken for a usable
mapping. Host access still needs the separate host-window access primitive
before a consumer can dereference a device window.

The descriptor reports the backend's actual mapped size. A3 and A5 Fabric may align
the requested size to the VMM granularity. Buffer carving and bounds checks
therefore use the returned mapping size. Handles and device pointers never
cross the public Python API. Each L3 calls `orch.get_domain(ref)` to borrow its committed
contexts and passes `args.add_domain_context(domain, rank)` to its chip.

`copy_to_domain` and `copy_from_domain` provide bounded
control-plane staging and smoke checks. Normal communication still runs in
L2 kernels through the imported `CommContext`.

By default a live CommDomain at either level is swept after the current `Worker.run`
drains. Set `retain_after_run=True` when a communication kernel writes results
into the window and a second run must inspect them. The later run should
call `domain.release()` after copying the results; `Worker.close()` is the
final safety net.

Repository CI exercises the complete transaction, rollback, and local
and Direct MPI paths with the `sim` backend. For real `a3-fabric-v1` coverage,
check the executed cases in the two-machine [Network1 job](ci.md#multi-machine-network1-jobs).
It selects the L4 examples `global_tload_mixed_l3` and
`compute_then_tload_mixed_l3` and the [standalone L3 peer-read test](../tests/st/a2a3/host_build_graph/worker_async_fifo/test_mpi_retained_peer.py).
The latter pairs each of the three submission forms with every successor
form. With one L2 per host, it checks early launch, independent delivery,
peer data on both devices and deferred domain reclamation. On each chip the
first kernel publishes a completion word after its final store. The next
kernel records that word before its first peer load. The L2 checks this
record even if it polls after both kernels finish.

On A5, the same peer-read test offers manual cases for two local cards
and for one card per host in the same superpod. Local cases check the
allocated devices before launching. Network1 requires a compatible pair
of hosts and checks each rank's output and cleanup.

Both L4 examples also accept A5 machines in the same superpod. The
[compute and exchange test](../examples/workers/l4/compute_then_tload_mixed_l3/README.md)
uses one device per host and verifies peer reads at byte offset 2048 in two
rounds on one retained domain. Only real A5 devices exercise A5 Fabric.

---

## 2. Lifetime model

The handle is a context manager. Its lifecycle has **two distinct states**:

- **`released`** — set when the Worker accepts release, including on `with`
  exit. Further indexing (`handle[i]`) raises. This is the *user-visible*
  state: "do not hand this domain to any new `submit_*`."
- **`freed`** — the backend `comm_release_domain_windows` has actually run and
  the device memory is gone.

Inside an orchestration callback, `submit_next_level()` only *enqueues* DAG work;
`Worker.run()` does not wait for completion until the orch function returns.
If `release()` freed memory immediately on `with`-exit, a still-queued task that
captured the domain's `device_ctx` / `buffers` would read freed memory. So
**release inside the callback is deferred**: `release()` flips `released` and
queues the backend free; the real free runs after the run fence, when every
task that could reference the window has completed.

Outside the callback, another thread holding the owning handle can call
`release()` after submission. Coordinate which thread releases the domain.
While a run still uses the window, `released` can be true and `freed` false.
Wait for each consuming run with `RunHandle.result()` and check `handle.freed`.
Repeating `release()` does not drain those runs.

With all uses retired, a first successful release reclaims the window
synchronously, including at context-manager exit. An all-rank
`CommTeardownDeferred` remains retryable via a later `release()` or `Worker.close()`.
After a terminal cleanup failure, subsequent `release()` returns without re-running
backend teardown, while any unconfirmed cleanup obligation remains tracked for
`Worker.close()`.
Use `handle.released` to guard against accidental reuse; use `handle.freed`
to check physical teardown.

Cleanup is **failure-safe**: even if a chip task fails and the run wait
re-raises, `Worker.run` still attempts pending releases and sweeps any live
domains the orch fn forgot to release (LIFO). Failed or unconfirmed releases
remain tracked and prevent a successor run from using unresolved device state;
neither a failed wait nor child-process exit proves physical reclamation.

---

## 3. Lazy base communicator (created once, cached)

The first native domain allocation initializes the base communicator in
parallel. Mailbox sends `CTRL_COMM_INIT` to every local chip. Direct MPI
sends `INIT_CHIP_COMM` to all L2 ranks on the L3 host, including local
ranks outside the requested subset. The native runtime uses the resulting
base ranks for the RootInfo handshake and maps the requested subset to
domain ranks in member order.

L3 caches readiness in `_comm_base_ready`. Each chip keeps the handle from
a successful initialization for allocation and release. Failed initialization
leaves the previous handle unchanged. Native finalization owns teardown.
Fabric domains use the separate global `COMM_INIT` protocol.

Simulator communication paths use a private directory per startup token and
owner process group. Worker teardown scans only those owned directories after
their readers exit, without scanning `/tmp`. It also reclaims rootinfo and barrier
files left by failed initialization, including temporary files, and removes empty
directories. Failed cleanup remains tracked for retry.
Onboard communicators use the
[leased generation lifecycle](#file-handshake-retirement-on-onboard-backends).

For repeated native domain allocations on one Worker, the following rules apply.

- the **base communicator is created once** and reused — it is *not* rebuilt
  per `run` or per domain;
- only the **per-domain windows** are allocated (and freed after the run fence) on each
  `allocate_domain` / `run`. Each allocation gets a fresh `allocation_id` so
  concurrent or sequential domains never collide on IPC handshake / barrier
  names.

---

## 4. Backends

Both backends present the same `ChipDomainContext`; they differ only in how the
symmetric window is realized:

| Aspect | Sim | HCCL (onboard) |
| ------ | --- | -------------- |
| Window memory | POSIX shm + `ftruncate`, mmap'd per rank | a2a3: Fabric V2 handle exchange (`ACL_MEM_SHARE_HANDLE_TYPE_FABRIC`), falling back to VMM + shareable-handle IPC where Fabric is unsupported. a5: local mailbox Device domains use VMM shareable-handle IPC for peer mappings. Direct MPI global Device domains use Fabric V2 within one superpod. Explicit P2P enablement applies to the a2a3 IPC fallback and the a5 local IPC path. Successful a2a3 Fabric V2 imports skip this step. A5 URMA Device windows use 2 MiB VMM huge pages; A5 URMA and RDMA use peer MRs |
| Subset barrier | shm-header atomic, `allocation_id`-scoped | file barriers, `allocation_id`-scoped |
| Window init | window zeroed before the subset barrier (`memset`) | window zeroed before the handle is announced (`aclrtMemset`) |
| Async-DMA workspace | Inert scratch for address injection, no STARS streams | A2/A3 and A5 Workers own SDMA. Domains own their requested URMA (A5) or RDMA (A3 TMR/HBG and A5 TMR) resources. |

The window is zero-initialized on both backends so scratch/signal protocols see
a known starting state (matching the historical static-path contract).

The wipe happens before the window becomes reachable by any peer — before the
shareable handle is announced on HCCL, before the `ready_count` barrier on sim.
A peer that clears the subset barrier can return, launch its kernel and store a
barrier signal into this rank's window immediately; a wipe issued after that
point can erase a signal the owner has not yet waited on, and the owner then
waits on it forever. The rank skew that opens that window grows with host load,
so the resulting hang shows up only under a loaded box.

### SDMA workspace and peer access

On A2/A3 and A5, each L2 Worker that owns its onboard program context
initializes one shareable ISA SDMA workspace per device. Initialization allocates the
device memory and binds the PTO-ISA manager and its streams. It needs no
communication domain, peer addresses or inter-device connection. Borrowed
contexts do not provision this workspace. A5 [local prefetch](#a5-local-l2-prefetch) and peer SDMA use the same workspace.

A5 binds the device with `aclrtSetDevice` before the Worker issues the
ACLNN STARS query. A later communicator reuses that ACL context. Normal
Worker shutdown releases the device reference once, after all domains and
the workspace have closed.

- **Local prefetch on A2/A3 and A5.** The host publishes the address through
  `InitArgs.dma_workspace_addr`. TMR and A2/A3 HBG use each core's
  `GlobalContext`. A5 HBG uses `PercounterControl`. A kernel obtains the workspace with
  `get_dma_workspace(args, DMA_WORKSPACE_SDMA)` and can use
  `TPREFETCH_ASYNC` without a domain. See the
  [HBG prefetch example](../examples/a2a3/host_build_graph/prefetch_async_demo/).
- **Peer SDMA.** Request `workspace_engines=("sdma",)` when allocating a
  supported L3 domain. Each member maps peer windows and publishes its own
  Worker's workspace address and size in its local `CommContext`. A kernel
  reads `comm_workspace<CommWorkspaceKind::SDMA>(*ctx)` and
  `ctx->windowsIn[peer]`.

| L3 domain | Device source | Host source |
| --------- | ------------- | ----------- |
| A2/A3 TMR | SDMA | Local MTE or peer SDMA with Host mapping support |
| A5 TMR and HBG | SDMA | MTE or URMA only |

For A2/A3 TMR, standalone L3 Workers default to Direct MPI. On A5 TMR and HBG,
select `transport="mpi"` for a standalone L3 with local devices.
Direct MPI supports peer SDMA on A3 TMR and A5 TMR or HBG when all members run on
the L3 host. A5 requires Device windows. Local mailbox Workers support
peer SDMA on A2/A3 TMR and A5 TMR or HBG.

Cross-host L3 and L4 domains use Device windows without explicit workspace
engines. A2/A3 kernels that access those mapped windows can still obtain
the local workspace through `get_dma_workspace`.

A domain with no requested engines publishes no SDMA descriptor. Multiple
SDMA domains on a device borrow the same workspace. Closing one domain
releases its windows and leaves the workspace available to the others.
During normal Worker teardown the runtime destroys the manager's streams
before freeing the allocation. A failed initialization can leave streams
alive even if no address was published. Such a retained owner cannot serve
new requests. Fatal teardown avoids cleanup calls on stale device resources.

While the Worker holds SDMA streams, fatal teardown allows one force reset.
A2/A3 starts the bounded device drain without a fixed delay. Recovery
requires a successful post-reset probe. If recovery fails, the Worker
quarantines the old resources. A confirmed reset invalidates device handles.
The abandoned PTO-ISA manager remains allocated until process exit.
See [#1425](https://github.com/hw-native-sys/simpler/issues/1425) for recovery
validation and deployment status.

Both architectures warm the SDMA control path once during Worker initialization. The
vector-only `sdma_warmup_kernel.o` visits every channel to avoid cold
submit-queue publication on the first prefetch. An unavailable warmup ELF
leaves that cost to the first use. A device launch or synchronization failure
during warmup fails Worker initialization. Both simulators use inert scratch
for address injection and treat prefetch as a no-op. The [A5 HBG](../examples/a5/host_build_graph/prefetch_async_demo/)
and [A5 TMR](../examples/a5/tensormap_and_ringbuffer/prefetch_async_demo/)
examples check that kernels receive a nonzero address.

### A5 local L2 prefetch

When upgrading from a release with `RuntimeEnv(sdma_cmo=True)`, remove the
`sdma_cmo` argument and use `pto::TPREFETCH_ASYNC` as shown below.
The `RuntimeEnv` layout changed. Rebuild the Python bindings, runtimes and
cached kernels together before running the application.

An owned Program Worker provisions one PTO-ISA SDMA workspace. The Host
reads the initialized channel count from the workspace before publishing
its address. Initialization fails if the queues cannot cover the launch
width, including when a device query falls back to 48 channels on a wider
A5. Warmup visits all initialized channels, even with a smaller launch grid.

On A5 hardware, the default prefetch session uses UB bytes `[0, 256)`
and synchronization ID 0 for control data. Keep live tiles away from that
range through completion and avoid overlapping uses of the same pipeline
events. If those resources are already in use, supply a valid external
session with its own scratch tile and synchronization ID.

For a nonempty, packed 1D global tensor, issue and wait on the same AIV.
This example leaves the output untouched on failure.

```cpp
auto *ws = get_dma_workspace(args, DMA_WORKSPACE_SDMA);
pto::PrefetchAsyncContext ctx(ws);
auto event = pto::TPREFETCH_ASYNC(src, ctx);
if (!event.valid()) return;
// Independent work can run here.
if (!event.Wait(ctx.session)) {
    while (!event.Test(ctx.session)) {
    }
    return;
}
```

A bounded SDMA wait can expire while hardware still references the source.
The example drains the accepted event before reporting failure through
the untouched output. For multiple submissions keep the last valid event
until a later submission succeeds. If a post fails, drain that last valid
event before returning. A stalled device remains subject to the device
execution timeout. On the simulator, prefetch is a no-op with an empty
event. The simulator context exposes `ctx.session` only.

HBG and TMR use one queue per physical AIV. The default group is
`get_block_idx() * get_subblockdim() + get_subblockid()`.
Logical task indices select data partitions. They do not identify queues.

Within one kernel, use a single active session for a queue. To interleave
native GET or PUT with prefetch, construct `pto::PrefetchAsyncContext ctx(ws, &session)`
with the same session on hardware and wait with `ctx.GetSession()` to select
the external session. Keep it alive through the wait. Waiting for
the prefetch also covers prior SDMA work on that session. When handing
the queue to a fresh session, finish the earlier prefetch and discard its
context. A cached session cannot observe later submissions by another session.

The [full-width example](../examples/a5/host_build_graph/prefetch_full_width/)
checks the event, completion address, post ID and exact output on every AIV.
It runs on A5 hardware with both runtimes. Prepare kernels and inputs with
`python -m simpler_setup.tools.scene_test_compile examples/a5/host_build_graph/prefetch_full_width --platform a5`
before requesting a device. Match the manual selection when preparing and
running the optional timing case.

### A3 IN_DIE RDMA domains

For same-host, two-rank A3 `a2a3` L3 Workers using TMR or HBG, request a dedicated Device domain with
`workspace_engines={"rdma": RdmaConfig(qp_num=2)}` (or `("rdma",)` for defaults).
`RdmaConfig` is exported by `simpler.workspace_config`; its immutable fields are
`qp_num` (1–8), optional `base_port` (1–65535), and optional `roce_ips` in member
order, using fewer than 64 ASCII bytes per address without embedded NULs.
Invalid addresses are rejected before collective allocation. Nondefault RDMA options are rejected on A5 until that provider supports
them. RDMA cannot be combined with peer-mapping engines in the same domain.

The A3 IN_DIE provider is compiled by default. When a domain explicitly requests
RDMA, the allocator reserves a device/port lock, confirms the candidate across
the domain's members, allocates the local HBM window, and gathers member RoCE addresses,
physical device IDs and registered window bases. It builds a `WorkspaceRequest`,
sizes the workspace with `PtoCommGetWorkspaceSize`, and invokes PTO
`CreateWorkspace(DmaEngine::RDMA, ...)`. A subset Host exchange carries metadata;
it does not use the base communicator's
full-rank collective. No per-transfer Host network proxy is involved. Peer window
addresses are MR addresses for AIV RDMA and must not be dereferenced locally.

A3 RDMA AIV kernels use the IN_DIE submission-only adapter: a full SQ or CQ
returns an unsubmitted result without consuming CQEs. The AICPU scheduler alone
checks registered targets and returns successful CQ/SQ credits using the backend
CQ doorbell encoding. External PTO `Progress/Wait/Test` consumers must not share
these QPs. The standalone builtin reports an unsubmitted request as a task error;
fused callers can handle its false return before deciding whether to retry.

`get_or_allocate_domain` compares the original port request, not the chosen
automatic port. Reuse preserves the business window, MR, QPs and workspace;
`device_context(worker, workspace_engines=("rdma",))` records the domain's use in
each run, including scalar-only submissions. After producers stop, A3 RDMA
cleanup reads every local peer/QP's SQ head, SQ tail and CQ tail before entering
the release barrier. All three counters must match; unreadable or invalid queue
state retains the entire domain and returns `COMM_RECLAMATION_UNCONFIRMED`.
Run exit alone, including after a cancellation timeout, is not a drain proof.
The Host does not consume CQEs or advance queue counters. Only after every member
passes this check and the barrier may cleanup destroy PTO resources and release
external GM and the port. The current `DestroyWorkspace` API
returns void; checked provider cleanup and failure recovery are tracked separately
in [#2823](https://github.com/hw-native-sys/simpler/issues/2823).

The [HBG Direct MPI test](../tests/st/a2a3/host_build_graph/rdma_defer_wait/)
uses a `WorkerSpec` tree and a retained Device domain. Pass the domain rank to
`args.add_domain_context(domain, rank)` and the logical Worker ID to dispatch.
Mark the transfer task with `launch_spec.set_may_defer(true)`. The graph releases
a dependent consumer after the task finishes and all registered RDMA targets
complete. A failed completion stops the run with the consumer still blocked.
Each run starts with an empty AICPU cursor cache. A retained domain keeps its
hardware queues and their monotonic completion counters across runs.

The [two-rank TMR L3 example](../examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo/)
stages distinct data in each rank's domain window. The host validates the
registered windows before publishing the RDMA workspace in `CommContext`.
The A3 and A5 AIV kernels read that workspace once and submit both transfers
through the [shared request interface](../src/common/platform_comm/async/backends/rdma/request.h).

```cpp
send_request_entry(async, RdmaTput(peer_dst, local_src, scratch, workspace, peer_rank, local_rank));
send_request_entry(async, RdmaTget(local_dst, peer_src, scratch, workspace, peer_rank, local_rank));
```

`RdmaPeerTensor(slot, workspace, peer_rank, local_rank)` maps a local tensor
view to the corresponding slot in the peer's registered window. A3 accepts
packed 1-D tensors of the same element type and layout. The source determines
the byte count. IN_DIE validates the ranks, destination capacity, registered
address ranges and 64-byte alignment before posting.
Each rank posts one 256-byte PUT and one 256-byte GET on QP 0. After both
ranks complete, the host checks each rank's `put_dst` against the peer's
`put_src` and its `get_dst` against the peer's `get_src`.
CQ wrap under load, concurrent producers, controlled FIN/CQ ordering and fault
recovery remain hardware acceptance tasks.

Initialization rollback and normal teardown check the external `aclrtFree`
result. When reclamation is unconfirmed, the owner and allocation identity stay
retained, device addresses are not newly published, and later cleanup reports
the same failure without retrying device teardown.

### Selecting asynchronous engines on a domain

`allocate_domain` and `get_or_allocate_domain` create synchronous mappings
by default. Omitting `workspace_engines` and passing `()` select the same
configuration and can reuse the same retained domain. `("sdma",)` borrows
the Worker workspace on supported domains. `("urma",)` and `("rdma",)`
each request a dedicated domain with its own resources.
The same parameter also accepts a mapping from engine names to immutable
`SdmaConfig`, `UrmaConfig` or `RdmaConfig` objects, available from `simpler`:

```python
from simpler import UrmaConfig

handle = orch.allocate_domain(
    name="exchange",
    members=[0, 1],
    window_size=window_bytes,
    workspace_engines={
        "urma": UrmaConfig(jetties_per_aiv=2),
    },
)
```

A name sequence uses default configurations, so `("urma",)` and
`{"urma": UrmaConfig()}` are equivalent. Mapping values must match their engine
names. Reusing a retained domain requires both the same engine set and the same
configuration; changing queue settings requires a new domain.
The native `comm_alloc_domain_windows` receives the corresponding bitmask
and optional `CommWorkspaceConfig`. A zero mask requests synchronous mappings
only. For peer SDMA on L3 A2/A3 Host domains, each device must report
`ACL_RT_HOST_MEM_MAP_SUPPORTED` for `ACL_RT_HAC_TYPE_SDMA` through
`aclrtHostMemMapCapabilities`; unsupported or failed queries abort allocation
through the existing domain rollback path. Host registration or AIV access alone
does not establish SDMA support. Simulation and L4
domains support synchronous mappings, with no domain-owned asynchronous engines.

The domain publishes workspace descriptors in `CommContext.workspaces`,
indexed by `CommWorkspaceKind::{SDMA, URMA, RDMA}`. Kernels use
`comm_workspace<CommWorkspaceKind::URMA>(*ctx)` (or the corresponding engine),
whose template argument is checked at compile time. Host publication rejects
out-of-range enum values before indexing. An absent backend has zero address
and size.

Request `workspace_engines=("urma",)` when allocating the domain. For
Direct MPI, pass `args.add_domain_context(handle, rank)` so the target
L2 resolves its context. Use the domain rank even when members are
reordered. This binding also works with mailbox workers.

For an explicit engine check on a local mailbox Worker, use the worker ID:

```python
worker_id = handle.member(rank).local_worker_id
args.add_scalar(handle.device_context(worker_id, workspace_engines=("urma",)))
```

With `device_context()`, a missing or different engine, a released
domain, an unknown worker or a null context raises before
submission. Scalar-only context use also retains the domain for the current run.
The engine set records successful native initialization; it is not inferred from
an environment variable. Native allocation rejects a null URMA workspace address
or zero size before publishing the context, and propagates initialization failures
as host errors. Callers must treat handle/context metadata as read-only and obtain
the checked context in every orchestration run rather than caching its raw address.

A5 TMR and HBG L3 Device domains take an ordered subset of
the Worker's chips. For example, chip 1 has domain rank 0 in `[1, 2]` and domain
rank 1 in `[2, 1]`. The HCCL child communicator and the window and peer MR tables
use that same domain-rank order. Overlapping Device domains can stay live and be
used in successive runs, with each domain owning its communicator and URMA
workspace. Host-source URMA domains require ranks in dense prefix order.

On A5, the Worker associates its base communicator with its device context at creation.
HBG prepare looks up domain-context scalars in that communicator and retains each matching
domain until the Run finishes. The three native Run entry points use the 96-byte
`NativeRunDescriptor`.
PTO selects the submitting AIV's queue group in the native workspace. HBG also
allocates a separate 128-byte owner record for each physical queue row. The
domain retains these records together with its workspace. A Core that
observes the deferred condition owns the row while advancing its SQ and CQ tails
and ringing its CQ doorbell. The next Run can submit to the same domain once the
previous chip execution and its queues have drained. Domain and operand
borrows cover all outstanding transfers.

The AICore consumes CQEs on the normal path. After every core acknowledges
retirement, the last AICPU participant checks the Run's bound URMA queues
before the AICPU stream ends. It can finish a verified partial publication
and clear an abandoned row owner. For a late CQE it checks the CQE owner,
status and SQ basic-block index. It then rings the software CQ doorbell,
advances the SQ tail and publishes the CQ tail last before releasing the row.
The producer reads the CQ tail first so the SQ tail covers that CQ prefix.
The existing scheduler timeout bounds this work. A Run with no URMA bindings skips the queue check.

When all participating chips defer collective release, Worker raises
`simpler.task_interface.CommTeardownDeferred` (subclass of `RuntimeError`) and allows a later
`release()` or `close()` after active uses retire. The domain's views
and CPU exports remain revoked while the underlying resources are retained. A partial or
terminal failure keeps the existing unconfirmed-cleanup handling.

A5 HBG URMA bindings are supported by Worker and eager native runs
(`simpler_prepare_run`). Caller-owned preparation
(`simpler_prepare_caller_run`) returns `PTO_RUNTIME_ERR_UNSUPPORTED`
for a matching live URMA domain context before acquiring its queue claim or
domain lease.

Each domain reserves one 128-byte slot after its queue row owners. After
acquiring all exclusive queue claims, Host clears the first domain's 64-byte
drain report in that slot. A failed clear releases all claims before launch.
For a multi-domain Run this single report covers all claimed queues.

The last AICPU participant flushes the aggregate verdict and diagnostics,
then sets `published` to 1. The eager AICPU stream copies the report to
Run-owned Host storage ahead of its existing completion event. A physical
poll reads that copy. Only a published `READY` releases the queue claims.
Host copy-back still holds the domains and operands through their last use.

If the cores do not acknowledge retirement or AICPU cannot prove the queues
empty, the Run keeps its queue claim, domain and borrowed buffers. A missing
or unpublished report gives the same ownership outcome. The observer preserves an
earlier execution error and otherwise reports a URMA drain failure.

An AIV can stop while preparing an SQ submission. Advancing only
`submittedWqeCount` while the SQ head still matches the tail gives
`invalid-queue`, and leaving `sq_head` ahead of `sq_tail` with
`submittedWqeCount` still equal to `cq_tail` after core retirement fails
immediately with `invalid-queue`. A submitted WQE whose CQE does not arrive
stays `cqe-not-ready` until the scan deadline. The drain only rings the CQ
doorbell for verified completions. Uncertain SQ work remains owned.

Single-rank requests reach the provider, and initialization failures are
reported on the host. The currently pinned PTO URMA manager rejects single-rank
initialization. The successful
[single-device CANN Hcomm loopback probe](https://github.com/hw-native-sys/simpler/pull/2714#issuecomment-6491020508)
uses two endpoints and has not been integrated into that provider; the provider
restriction is not a hardware limitation. L4 async domains are unsupported.

URMA domains use `PER_PEER`: each resident AIV owns a separate queue group
for each remote peer. `UrmaConfig(jetties_per_aiv=1, sq_depth=0)` preserves one
jetty per AIV and the provider's default SQ depth. Increasing the jetty count
is opt-in per domain. `sq_depth` is optional: zero keeps the provider default;
an explicit value must be a positive power of two up to 65536 and supported by
the provider. A 16-bit CQE entry index can address up to 65536 SQ entries.
CQ capacity is provider-selected and checked independently.
`sq_depth` is forwarded as a provider configuration request; it is not a promise
of an identical number of hardware SQ entries. The runtime uses the returned
SQ/CQ capacities for admission, and resource comparisons must use those actual
capacities rather than the requested value.

The provider supplies the device AIV count `A`. The pinned ISA permits at most
8 jetties per AIV and 256 queue rows per peer, so `A * jetties_per_aiv <= 256`.
Configuration is checked before window allocation. With `R` ranks and `J`
jetties per AIV, workspace tables have `R * A * J` rows, including the self-rank
rows; remote send queue groups account for `(R - 1) * A * J` rows. SQ/CQ payload
storage scales with their actual depths. Workspace descriptor bytes exclude
HCCL-owned queue storage and must not be reported as total communication memory.
Different AIVs never share a producer queue.

Each GET/PUT request is split into chunks of at most 256 MiB. A fresh
session starts at jetty zero. A reused session continues from its native
`nextWqeSeq` cursor. Chunk `i` uses jetty `(start + i) % J` in the executing
AIV's group, where `start` is the initial 32-bit cursor and the addition
wraps at 32 bits. The absolute row is
`peer * rowsPerPeer + session.qpIdxBase + jetty`. Requests that require
ordering across queues must establish completion dependencies.

Before posting, the runtime checks the entire request against each queue's
actual chunk count and the task's remaining completion capacity. Each chunk
uses one completion slot. TMR provides 64 slots per task. The HBG calendar provides
64 per physical kernel invocation, shared with its other deferred conditions.
All participating queue targets must complete before dependent tasks start.
See the [multi-jetty acceptance tests](../tests/st/a5/tensormap_and_ringbuffer/urma_multi_jetty/README.md)
for real queue-counter checks, boundary cases and the timing comparison.

PTO ISA constructs the session on the executing AIV using
`pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>`. The builder
selects the queue group from the physical block and subblock, including both
AIVs in a MIX block. AIC requests are rejected before posting. Gather PUT and
contiguous GET use the same physical AIV to select their staging slice.
AIVs in one domain share the workspace base. A kernel can
supply the domain workspace with each request or reuse a native
`pto::comm::AsyncSession` built on the same AIV and workspace.

The A5 common request layer
(`src/a5/platform/include/comm/async/backends/urma/detail/request.h`) checks
workspace layout, peer and queue bounds, splits tensor transfers into chunks
and converts ISA events into workspace/queue-row/BB/CQE completion targets.
Its runtime adapter checks and reserves completion capacity before the first post,
registers each actual target, finishes the reservation on success or partial
failure, and records the first error. TMR converts these targets into its
existing completion tokens and publishes the slab at the kernel request entry.
Reservation failure posts nothing; partial posting retains the accepted targets.
The common request layer neither consumes CQEs nor advances queue tails.

`capacity_available` is checked both before reservation and before target
registration. After `reserve` succeeds, it must count unused reserved slots as
available to this request, even if reservation reduced the runtime's free pool.
A successful reservation must make valid target registration reliable. If
registration can still fail, the runtime must retain resources used by posted
requests and enter its failure-recovery path. `finish` ends the reservation;
it does not establish network completion or permit freeing resources still
used by submitted work.

The queue's submitted and completed counters persist across task switches.
TMR's AICPU publishes its queue tails. HBG's deferred Core observers
serialize updates per physical queue row and check cumulative BB and CQE targets.
An AIV can return after submission. Downstream tasks wait for all targets, and a
failed Run retains operands and domains until physical stop is confirmed.
Requests that exceed the available queue or completion capacity fail before posting.

The legacy `device_ctx` field remains a raw address for synchronous consumers;
it does not declare or validate an asynchronous engine requirement. No compiled
capability query or `enable_urma` initialization switch is needed.

The context is simpler's own 1104-byte host/device ABI. Rank metadata starts
at offset zero; there is no legacy workspace pair or PTO-compatible prefix.
PTO session builders receive the chosen workspace address explicitly and do
not parse this context.

On A5, `workspace_engines=("ccu",)` obtains the local device window's CCU token
at allocation and exchanges owner addresses, byte ranges and tokens with domain
peers. `workspaces[CCU]` points to a `SimplerCcuWorkspace` containing a
rank-ordered `CommCcuWindow` table and the active run's control-table view. These
owner addresses differ from the imported AIV peer mappings in `windowsIn`.
The table and credentials share the window lifetime; allocation does not launch
CCU work. Host windows and RDMA combinations are not supported for CCU.

Import `CcuConfig` from `simpler` and pass it through
`workspace_engines={"ccu": CcuConfig(mode="sched")}`. The accepted modes are:

| `mode` | Native CCU mode | Selection guidance |
| ------ | --------------- | ------------------ |
| `"sched"` (default) | CCU_SCHED, scheduling mode | Use on Ascend 950PR and 950DT; avoids the unsupported MS initialization path on PR boards. |
| `"ms"` | CCU_MS, Memory Slice mode | Explicit opt-in for hardware and SDKs that support MS, including the tested 950DT setup. Ascend 950PR does not support it. |

`CcuConfig()` and the name sequence `("ccu",)` both select `"sched"`.
The default prioritizes PR/DT compatibility; it is not a claim that SCHED is
the fastest mode for every workload.

This option configures native CCU communicators. It does not select the
execution engine for general HCCL collective operators: `AI_CPU`, `AICPU_TS`,
`AIV`, and the `AICPU_CacheDisable` cache policy are not accepted here.
The SDK's `CCU_MS_ONLY` and `CCU_SCHED_ONLY` variants are also not exposed by
this API. Native CCU kernels and their event/resource protocol require the
CCU engine; selecting another HCCL engine would not translate those kernels.

The immutable mode participates in same-name domain reuse checks
and reaches every rank, the domain channel communicator, and each local kernel
registration communicator. Releasing and recreating a domain permits a new mode.
Select a mode supported by the board and SDK. The runtime does not select a mode
by host name or CPU architecture, or retry initialization with another mode.
HCCL's fallback policies for collective operators do not provide an alternative
execution path for native CCU missions. Communicator initialization errors
identify the selected mode and retain the SDK error code in the native diagnostic.

The A5 CCU scene tests exercise default and explicit `sched` configuration.
Explicit `ms` execution requires a board supporting CCU_MS. Selecting SCHED
does not by itself resolve execution stalls or teardown failures.
Mixed-mode domains and mixed submissions require
separate hardware validation; selecting a mode alone does not establish that support.

The typed `submit_ccu_mission(async_ctx, comm_ctx, ccu_id, call_args)` overload
accepts positional `CcuCallArg` scalars and window references (rank, byte offset,
byte size). It validates all references before admitting completion or triggering,
then expands each window to two words: owner address plus offset, and window token.
Scalars expand to one word. The native kernel declares the resulting byte size in
its manifest. Runtime publishes those words to P; the user never supplies W
tokens. P's launch token remains independent. Native kernels consume the ordered
words and issue their own CCU instructions. Channel selection remains separate
from window resolution. Peer ranks are ordinary scalars in domain-logical order.
The kernel must validate or guarantee their range before indexing channels.

A `ChipCallable` stores CCU definitions alongside its AIV children. Domain creation
prepares communication resources without registering or launching a kernel.
`domain.get_or_register_ccu(handle, ccu_id=..., worker=...)` registers a selected
definition only on the target domain member and caches it for that Worker and
domain allocation. Repeating the same request returns the same registration.
Other domain members need not register or launch that kernel; all domain channels
remain available in logical rank order. Recreating the same
named domain produces new registrations. Definition changes cannot reuse a stale
registration.

Submit explicitly supplies `ccu_bindings`, either a sequence of registration
handles or, for a group, a worker-to-sequence dictionary. Bindings describe each
rank's actual missions; the algorithm determines which ranks must issue requests.
Repeated scalar contexts and multiple domains are permitted. The device API stays
`submit_ccu_mission(async_ctx, comm_ctx, ccu_id, args)` and resolves the selected
mission through the domain workspace. No independent execution or slot argument
is added. Duplicate references to one registration launch one mission.

Prepare creates private per-run parameters and controls. Existing L3 group dispatch,
run FIFO and L2 activation ordering govern publication and launch; a successor
cannot overwrite active controls. Every associated mission must finish cleanup
before execution completion is published. The runtime adds no cross-rank stop
barrier. Users/PyPTO serialize requests to one mission through asynchronous task
completion; runtime does not queue conflicting requests or guarantee to detect them.

CCU mission streams are created lazily at L2 activation and retained in a pool.
After AICPU/AICore and tracked requests complete, Host waits briefly for mission
exit, then aborts remaining missions and confirms their streams are complete.
Confirmed cleanup preserves successful execution and returns streams to the pool;
failed confirmation retains resources and reports failure. L2 finalization
releases the pool after HCOMM registration resources.

A failed CCU run permanently closes admission, even when stopping its missions
succeeds. Terminal Worker cleanup first checks that every participating chip's
native execution has ended, then confirms SDK stops across the participants
before discarding run storage and releasing domains and buffers. An execution
error remains the run's result; it does not by itself prevent successful close.
Missing acknowledgements and visible SDK stop/query/destroy errors retain the
affected owners and report unconfirmed cleanup.

Simpler uses public SDK results for this boundary. It releases its own memory
and public handles in ownership order; assigned CCU instances are destroyed by
their owning communicator. Physical CCU resource reclamation remains the SDK's
responsibility, with no additional driver-internal release performed by simpler.

See [the native CCU contract](design/ccu-native-abi.md) for ABI versioning,
registration ownership and stream-stop confirmation.

All runtime libraries, bindings, communication-context producers and compiled
kernels must come from the same simpler build and be updated together. This
follows the same-build contract used by `BufferDescriptor` and
`DeviceRuntimeLaunchDesc`. There is no per-context ABI version check,
layout negotiation or support for mixing old and new runtime artifacts, including
on global-domain paths. Rebuild/reinstall the complete artifact set after a
layout or C API change. The global-domain descriptor wire version is a separate
protocol field and does not establish build compatibility.

SDMA domains borrow the local Worker workspace. URMA and RDMA managers
belong to individual dynamic domains. TMR and HBG implement URMA deferred
completion, and TMR also implements RDMA deferred completion. Domain cleanup
reclaims the resources of its own domain.

Each A5 URMA domain owns an HCCL subcommunicator, including its registrations
and channels. The L2 host process keeps that owner from the first initialization
step through rollback or release. After the run fence, release checks every
active queue's BB and CQE completion counters, waits for peer quiescence, destroys
the domain communicator, and then releases its workspace and windows. A healthy
domain is reclaimed without waiting for the base communicator or Worker to close.
The additional communicator costs initialization time and HCCL resources per live
domain; synchronous and SDMA-only domains do not create it.

If any allocation participant fails before the domain is published, the parent
joins the allocation requests and locally aborts every reported A2/A3 or A5 owner,
including failed participants. Failed initialization keeps exported physical
memory alive until peers finish importing; its ownership flag does not publish
a usable domain. This rollback does not use a normal release collective.
The A2/A3 Fabric-to-IPC fallback can discard its temporary Fabric window only
before publishing the export; failed initialization after publication keeps the
window owned until abort.
Allocation IDs cannot be reused during an A5 communicator's lifetime. Used-ID
bookkeeping remains until communicator close; device windows and communication
resources do not. Python allocates fresh IDs automatically.

On both A2/A3 and A5, `comm_destroy` returns `COMM_RECLAMATION_UNCONFIRMED`
if the handshake before communicator destruction fails or times out. A5 also
returns this status for an unconfirmed drain or communicator destruction.
`ChipWorker` treats this status as terminal. It retains the affected owner,
stream and device environment, refuses new work (including allocation and
copies using previously obtained window addresses) and skips further attempts
to close the affected handles. A marker cleanup error after successful
resource release leaves the communicator handle consumed.

The workspace coverage is split by platform and execution layer:

| Platform / layer | Supported behavior | Coverage |
| ---------------- | ------------------ | -------- |
| A5 host | SDMA, URMA and RDMA in one build; URMA and RDMA each require a dedicated domain | Default-build providers, domain isolation, invalid URMA descriptors, initialization failure rollback and finalization in `tests/ut/py/a5/toolkit/test_a5_comm_workspaces.py` |
| A5 TMR | URMA peer MR addressing | Two-rank transfer with a nonzero input offset in `urma_deferred_completion_demo` |
| A5 TMR | HNS_1825 RDMA completion on the selected QP | Pinned v3 workspace, shared CQ lock, wraparound and error CQEs in `test_rdma_completion_scheduler.cpp` |
| A5 HBG | Retained Device and Host URMA domains, Core CQ observation | Device GET/PUT and row reuse in `tests/st/a5/host_build_graph/urma_device` and `urma_row_reuse`, Host table reuse and CPU updates in `urma_host` |
| A5 completion scheduler | A task waits for every registered backend condition | Controlled SDMA-first / URMA-first completion and failure in `test_urma_completion_scheduler.cpp` |
| A2/A3 | Worker-owned SDMA and peer mappings for L3 TMR Device and Host domains | SDMA and prefetch examples, and `test_a3_host_source_domain.py` for Host MTE and peer SDMA |
| A2/A3 TMR and HBG | Same-host L3 Device IN_DIE RDMA PUT and GET | `rdma_async_completion_demo` for TMR and `tests/st/a2a3/host_build_graph/rdma_defer_wait` for HBG Direct MPI, domain reuse and a dependent AIV task |
| Simulation | Communication windows and zero backend descriptors | Existing domain/window tests; explicit nonempty engine selections are rejected |

A5 URMA requires a dedicated domain. Its Device window exposes only the local
HBM base in `windowsIn[rankId]`. Every peer slot is zero. Onboard A5 URMA
Device-source windows allocate VMM storage with `ACL_HBM_MEM_HUGE` and reserve
VA with `HUGE_PAGE_TYPE`, require a 2 MiB allocation granularity with
overflow-checked alignment, and verify
`aclrtPointerGetAttributes(localBuf, &attrs).pageSize == 2 MiB` after mapping
and before `aclrtMemset` and announcement. Granularity or page-size failures do
not fall back to normal pages; any already-acquired `localBuf` and `own_handle`
remain owned by the allocation record until the parent aborts all ranks through
`comm_abort_domain_windows`. `requested_window_size` and `CommBufferSpec`
logical bounds keep the caller's requested size, while `mapping_size`,
`ctx.winSize`, `aclrtMemset`, `req.symmetricBytes`, and `actual_window_size`
use the 2 MiB-aligned size. Peer-mapped domains (which also reject zero
granularity and align-up overflow without changing their normal-page policy),
`comm_alloc_windows`, RDMA low-segment allocations, Host-source windows, and
`init_urma_workspace` (`ACL_MEM_MALLOC_HUGE_FIRST`) keep their normal-page or
existing allocation policies. URMA
kernels add the local tensor's byte offset to the peer MR base from the URMA
workspace.
Cross-rank MTE and SDMA transfers require mapped peer windows in a separate
domain. Domain allocation rejects any combination of URMA and another engine.
When migrating a mixed SDMA/URMA kernel, order the transfers so that cross-card
UBMEM access and URMA transfers never run concurrently within the same kernel,
even when they use separate domain contexts and access different addresses.

A5 RDMA selection uses the HNS1825 backend. This integration only supports `orch.allocate_domain()`
dynamic domains; it does not support `comm_derive_context()`, sim platforms,
a2a3, or `host_build_graph`. RDMA kernels derive remote WQE addresses from the
RDMA workspace peer MR base plus a local-window offset, not from
`CommContext::windowsIn[peer]` — the symmetric window is a low-GM-segment
`aclrtMalloc` buffer the HNS1825 NIC can DMA to, and peers are reached over
RoCE by rkey + VA.

**RDMA-only domain (caller precondition).** An RDMA domain's
allocation path intentionally skips peer import and mapping: `windowsIn[peer]`
stays zero for every remote rank, and there is no locally addressable mapped VA
for a peer's window. A peer MR address (`rkey` + VA) is not a substitute — only
the NIC can dereference it. Consequently, a kernel that computes
`windowsIn[peer] + offset` and issues a synchronous `TPUT`/`TGET` against that
address cannot run on an RDMA domain unchanged; it must use the asynchronous
RDMA path. The [A5 TMR L3 example](../examples/a5/tensormap_and_ringbuffer/rdma_deferred_completion_demo/)
maps the peer view with `RdmaPeerTensor`, builds a shared
`RdmaTget` or `RdmaTput` descriptor, and calls `send_request_entry` inside the
AIV kernel. The backend uses the peer MR base and rkey to post the transfer.

**Single-producer submission (caller precondition).** Simpler callers serialize
submissions to a given peer/QP. In `rdma_deferred_completion_demo`, one AIV
per rank posts a 256-byte PUT followed by a 256-byte GET on QP 0. The host
checks both destinations after `Worker.run()` completes for both ranks.
The pinned ISA reserves WQE slots through `QueueState::reserveHead` and can
poll the CQ when a reservation needs more SQ or CQ capacity.

**Completion consumption.** When registering a nonzero event, the AICore uses
the pinned ISA to decode the queue row (`peer * qpNum + qp`) and target head.
`RDMA_QUEUE_TARGET` (mailbox type 3) carries the row in `addr`, the target in
`expected_value`, and the v3 workspace in `backend_cookie`. A zero handle
completes synchronously. An ISA error handle produces a failed target with a
zero workspace and the ISA status in `expected_value`. Precompiled A5 HNS
kernels that emit raw-handle entries must be rebuilt.

The AICPU poller and the native AICore `Wait`, `Test` and capacity paths share
that QP's `QueueState::cqLock`. If the lock is busy the scheduler returns
pending. Once it acquires the lock, it reads `completedHead` and `error`, then
scans posted CQEs only as far as the target and the provider's batch limit.

For consumed CQEs the poller writes the CQ and SQ tail records and rings the
big-endian CQ software doorbell. An error CQE advances this physical consumer
index by one. `completedHead` covers the successful prefix, so earlier events
can still complete. The queue retains its first error and subsequent polls for
targets beyond that prefix fail.

---

## 5. Staging host data into a window

The `handle[chip_idx]` examples below apply to mailbox and native domains
with local chip contexts. For Direct MPI Fabric, stage by domain rank with
`orch.copy_to_domain(handle, rank, data, buffer="input")` before submission.
For a local context, use `orch.copy_to` with the named Device slice.

```python
orch.copy_to(handle[chip_idx].buffers["input"], src_buffer)
```

`copy_to(dst_handle, src)` is **synchronous**. With Direct MPI the Host mapping
stays pinned across the ordered chunks and their replies. Each chip resolves
its own reference and performs the device transfer.

With mailbox (control-mailbox round-trip +
synchronous `rtMemcpy` H2D), the bytes are in that rank's
window. `dst` is the window's `VMM_WINDOW` Buffer. `src` is a host `Buffer`. Both ends cross
the fork as buffer descriptors, and the chip child resolves each one through the same
map-once-by-identity path a task argument takes, then DMAs straight out of the
backing — no intermediate copy, and no host address ever leaves this process:

```python
src_buffer = worker.create_buffer(nbytes)
torch.frombuffer(src_buffer.shm.buf, dtype=torch.float32, count=n).copy_(src_tensor)
orch.copy_to(handle[rank].buffers["input_window"], src_buffer)
```

**Cross-rank ordering:** when a kernel reads a *peer's* staged window, stage
**all** ranks' windows before submitting any kernel — `copy_to` is synchronous
but `submit_next_level` is async, so interleaving stage/submit per rank lets one
rank's producer run before another rank has finished staging:

```python
with orch.allocate_domain(...) as handle:
    for chip_idx in handle.workers:                       # stage all first
        orch.copy_to(handle[chip_idx].buffers["input"], tensor)
    for chip_idx in handle.workers:                       # then submit
        orch.submit_next_level(chip_handle, args, cfg, worker=chip_idx)
```

---

## 6. Host tensor visibility for `worker.run`

A host tensor named in a task arg is dereferenced by the local L3 child, so its
backing must reach that child. Under the
Buffer ABI an arg is a `Tensor` carrying a self-describing descriptor; the
child materializes it lazily on first receipt (map-once, keyed by canonical
identity) — there is no eager broadcast and no host-pointer rewrite. Two sources
are legal:

| Source | How | Why it works |
| ------ | --- | ------------ |
| **fork-inherited (fork children only)** | `tensor.share_memory_()` **before `Worker.init()`**, named with `worker.make_tensor_arg(t, shapes, dtype)` (FORK_SHM) | the child inherits the MAP_SHARED page at the fork; it resolves to that same VA |
| **worker-allocated shared memory** | `worker.create_buffer(nbytes)` after the children exist, named with `handle.tensor(shapes, dtype)` (POSIX_SHM) | the child maps the shm by identity on first receipt, **zero-copy** |

For `torch.from_file(shared=False)`, the writer determines whether an output
can reach the caller.

| Execution | Access to the private mapping |
| --------- | ----------------------------- |
| Mailbox | A forked child reads the inherited contents. `TaskArgs` rejects `INOUT` and `OUTPUT_EXISTING` because child writes stay private. |
| Direct L2 | The caller accesses its own storage in process. |
| Direct MPI on Linux | The owner copies inputs at dispatch and writes back successful outputs to a verified writable file mapping. A failed SubWorker task leaves the original view unchanged. |

Keep the backing alive and stable through completion. Name aliases on the
same Worker. Torch views and their NumPy views share a Buffer identity and
use byte offsets. A separately wrapped, overlapping storage with a different
extent is ambiguous. Slice the original Tensor before calling
`make_tensor_arg` to preserve the storage origin.

Use `torch.from_file(shared=True)` to share a writable file. On Linux, Simpler
checks the fixed-size mapping in `/proc/self/maps` when naming the storage.
On other platforms, shared file outputs require Torch 2.5 or newer to
distinguish private mappings. If sharing cannot be confirmed, use
`worker.create_buffer()` for writable storage.

After direct A5 L2 device initialization has been attempted, a top-level A5/TMR
L3 Worker starts its chip children in new interpreters. Use `create_buffer` for
inputs on this path and for host tensors created after `Worker.init()`:

```python
worker = Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), platform="a5")
chip_handle = worker.register(chip)
entry = worker.register(orch, kind="orch")
worker.init()

buf_h = worker.create_buffer(tokens * hidden_size * 4)   # POSIX shm
buf_o = worker.create_buffer(batch * vocab * 4)
try:
    hidden = torch.frombuffer(buf_h.shm.buf, dtype=torch.float32, count=tokens * hidden_size)
    out    = torch.frombuffer(buf_o.shm.buf, dtype=torch.float32, count=batch * vocab)
    for step in batches:
        fill(hidden)
        # name each buffer as a ref in the task args; the child maps it once
        worker.run(entry, args)                 # the child reads and writes the same pages
        use(out)
    del hidden, out                             # drop views before close
finally:
    buf_h.close()
    buf_o.close()
```

**Create once, reuse many runs.** The first ref over a `create_buffer` handle
maps its shm into the child (map-once, cached by identity); later runs reuse the
mapping, so there is **no per-run copy**. Build the tensor over `handle.shm.buf`
(buffer protocol — `torch.frombuffer` / `np.frombuffer`) once and reuse it.
simpler stays framework-free — torch/numpy appear only on the caller's side.

### Contract / limits

- **Zero-copy is a live shared medium.** The buffer's pages are shared with the
  child; during a `run` the child is reading/writing them, so the parent must
  not read or write the buffer until `run` returns (same contract as a
  fork-inherited `.share_memory_()` tensor). In-run cross-task ordering (a
  producer task's output read by a consumer task) is enforced by the runtime's
  dependency inference, keyed on the ref's canonical identity — no host-side copy.
- **`orch.copy_to` is the low-level device path.** It moves host bytes into a
  domain window (`copy_to(dst_handle, src)`, §5); both ends are `Buffer`s, so the
  child resolves them exactly as it resolves a task argument.
- **Fork-inherited anonymous memory is copy-on-write, hence stale.** Even a
  tensor the child legitimately inherited is only useful as a *live* input if it
  is MAP_SHARED: anonymous (non-`share_memory_`) pages are COW, so writes the
  parent makes *after* fork do not reach the child. A live input must be
  file-backed (`.share_memory_()` before `init()`) or a `create_buffer` one.

---

## 7. Examples

- [`tests/st/worker/collectives/allreduce/`](../tests/st/worker/collectives/allreduce/) — single domain, PTO-ISA remote
  reads over the window (allreduce scene tests with multiple algorithm modes).
- `examples/workers/l3/domain_rank_map/` — two domains, domain-local ranks,
  missing-domain `KeyError`, per-domain allreduce.
- `examples/workers/l3/dual_domain_overlap/` — overlapping domains where one
  worker participates in both.
- `examples/a2a3/tensormap_and_ringbuffer/sdma_async_completion_demo/` — host
  staging via `copy_to` and a cross-rank `SdmaTget` on a domain with
  `workspace_engines=("sdma",)`.

### File-handshake retirement on onboard backends

A2/A3 and A5 dynamic allocation IDs increase strictly within each base
communicator. Reusing or decreasing an ID is rejected before publishing files.
The Worker allocates these IDs monotonically. Native callers serialize calls
on a communicator and use the same ordering contract.

For multi-rank A2/A3 teardown, all ranks must be able to create and rename
markers in the same local directory, including for an external rootinfo path.
The filesystem must support coherent, writable shared mappings (`MAP_SHARED`).
Network filesystems are unsupported. Keep rank 0's arrival marker intact
until cleanup. In particular, do not truncate it while mapped.

Before publishing its departure, each rank maps the single byte in rank 0's
arrival marker. A mapping failure stops that rank before departure. Once all
departures are visible, rank 0 can confirm (`C`). A timeout or peer failure
can abort (`A`). The first atomic change from the initial `1` decides the
outcome for all ranks, even if a writer stalls or rank 0 unlinks the marker
before a follower reads the result.

After the subset release barrier, every member publishes a consumption ACK and
ceases reading that allocation's handshake files. Subset domain rank zero waits
for all ACKs and deletes the exact allocation/token's announce, readiness,
release and ACK paths. A failed allocation stops admission until the parent
joins the initializers and confirms the local abort; requests rejected by every
rank before acquiring resources permit an immediate retry with a fresh
`allocation_id`. For multi-rank A5
Device-domain allocations, prepare failures (including URMA huge-page
validation and AIV-count preflight failures) publish an
`allocation_id + run_token`-scoped `device_failed` marker polled by
`domain_read_announce`, the peer-access status poll, and the `p2p_ready`
barrier so peers abort without waiting for the 30s/60s/120s timeout, without
setting `h->cleanup_failed`, and without affecting a subsequent
`allocation_id`. Abort does not enter a
marker collective. Confirmation clears only that allocation's pending failure;
bootstrap and release failures remain latched across unrelated aborts.
Failed release or retirement keeps admission stopped. On A5, a marker unlink
failure after all consumption ACKs and successful resource closure is reported
as a filesystem error; the enclosing communicator can still be destroyed.
Cleanup errors identify the path, stage and system error;
rootinfo retirement and marker-sweep diagnostics remain distinct so a sweep
error cannot strand a follower after the rootinfo fence succeeds.

Local onboard Workers use private per-user communication generation directories
on the local temporary filesystem. The parent and every native communicator
hold shared `flock` leases. A subsequent Worker reclaims a managed generation
only after obtaining its exclusive lease; a late native join validates the
lease inode after acquiring its lock and refuses an unlinked generation.
Admission permits at most 64 live managed generations per user and refuses new
generations when reclamation fails. Crash recovery therefore depends on kernel
lease lifetime, including surviving ranks, rather than PID or file age. Lease
retirement proves file-protocol quiescence, not device resource reclamation.

This recovery contract requires local POSIX filesystem locking. External rootinfo
paths retain caller ownership, and existing flat `/tmp` handshake files require
separate operator recovery. Shared-filesystem/multi-host generation recovery and
simulator shared-memory crash recovery are separate contracts.

Marker retirement removes the published marker paths. Temporary publication
files are reclaimed with an abandoned managed generation after exclusive lease
acquisition; temporary files for external rootinfo paths retain caller ownership.
Initialization rejects sweep errors even after rootinfo retirement so a new
communicator cannot start with unreported cleanup debt. During destruction,
rootinfo retirement permits the follower handoff while sweep errors remain visible.

The repeated A2/A3 allocation-retirement qualification covers Device windows.
Failed-initialization markers and A2/A3 Host-SDMA `host_window` retirement
require separate qualification. Concurrent first-time CCU registration on a
single Worker also requires separate bootstrap synchronization coverage.

### Native domain ownership and retained uses

Native domain storage is enrolled in the device context only after the communication backend attests its allocation-owned context and window extents. Mutable CommContext fields are not allocation evidence. These grants share caller-storage run loans and producer fences, but cannot be freed through the caller allocator. Explicit allocation release and implicit session close revoke new uses before checking outstanding loans; unconfirmed backend release quarantines the grants instead of retrying a possibly consumed handle.

Native joined launch accepts Device-source domains and retained local Host
domains without auxiliary communication workspaces. For Host domains, the
L3 Worker passes the retention flag to its local L2 children on allocation.
Each child must have backend records for the context and the device-visible
window of every rank, including its own. A partial mapping keeps serial launch
even when the domain is declared. For example, A2/A3 Host domains without
SDMA map each rank's own window only. A single-rank Host domain can qualify,
while a multi-rank Host domain with only local mappings cannot.

Each admitted run borrows the context and window extents of all eligible domains, including contexts passed as scalars. The successor must borrow the current resource-set generation; the predecessor retains the resources its launch borrowed. Allocation, release, or session changes invalidate older snapshots for new admission. Global domains without full allocation evidence, exported regions, ordinary Host mappings, transient or Direct MPI Host domains, legacy windows, auxiliary communication workspaces, and incomplete allocation records retain serial launch. CCU activation follows its separate protocol. Unknown spans remain ineligible for native concurrent admission.

Joined submission queues a successor behind the predecessor's local
whole-operator completion boundary. The kernels run in order on each chip.
For [ordered activation](#declaring-domains-for-early-enqueue), the
predecessor must have closed submission, all dispatches must be accepted,
and no error may be known. Both runs must retain their runtime resources.
Eligible local and Direct MPI tasks can receive FIFO permission before
any member has finished native preparation. Direct MPI authorizes launch
on each L2 after that L2's native receipt. Local completion cannot fence
a remote read.
Follow the
[two caller obligations](#caller-responsibilities-for-asynchronous-runs).

For a successor made of singles, a complete declaration can independently
authorize activation before all chips are prepared. The declaration must
establish disjoint domains and no conflicting tensor accesses against
every earlier parent. Groups require ordered activation even without a
domain fence. If neither condition for early activation holds, the
communication constraint keeps the whole-parent physical END fence.

This constraint is registered before allocation side effects and removed only after confirmed physical release (or confirmed rejection on every rank); logical release and unknown cleanup do not remove it. Multiple allocations retain independent constraints. Releasing the last one restores ordinary early activation. No Python result observation or cleanup is required to advance this execution boundary. An explicit success predecessor separately holds activation until its complete result succeeds, even when resource declarations are independent. On A2/A3, a resource-complete held successor with native owner proof can enqueue behind a device execution gate. Its private AICPU and AICore streams wait on notifications from an independent release stream. GO requires complete predecessor success and the local execution queue front; CANCEL exits both entry wrappers before user work. The private streams do not queue a predecessor event wait, so cancellation can drain independently. This path excludes caller-owned submissions, auxiliary communication workspaces and device diagnostics. Other supported paths retain preparation-only admission until activation. Executable ABI 2 symbols are verified before accepting the device binaries. Unknown partial submission retains resources and poisons admission; it is not reported as a clean cancellation. The existing failure contract remains conservative: all launched consumers must prove last use before their loans retire. Result observation retains the SDK stream synchronization verdict; a device completion record alone does not replace it. An unknown drain or partially failed launch retains storage, and poisoned communication cleanup refuses domain release, session destruction and reset. This does not promise transparent recovery after a failed communication run. Explicit domain release continues to use ordered cleanup.

The query `comm_query_domain_allocation` takes a communication session and an allocation ID and returns the address ranges for that allocation's context and windows. The Worker uses those ranges to associate a task's device span with its allocation and holds a loan through the task's last use. A supported runtime that omits all six native domain-owner entry points uses the existing serial fallback for untracked domain spans. A runtime that exports any of the six must export all six plus `comm_query_domain_allocation`. Initialization rejects an incomplete set.

### Retained-domain control ordering

An L3 Direct MPI request or an L4 callback can reuse a retained global domain
while an earlier run still uses it. A later `submit()` can return before that
run completes. Wait for all readers before overwriting shared data or resetting
signals, including when submitting from different threads. A cached domain Tensor registers the use on submission. When forwarding only
scalar identifiers, the owner must first call `orch.get_domain(ref)` in each
consuming callback.

The host can build the next graph while the device still uses the previous
one. A multi-rank global domain normally keeps the whole-parent execution
fence. [Ordered A3 and A5 Direct MPI activation](#declaring-domains-for-early-enqueue)
can enqueue the next run before its predecessor returns. This guarantees
per-chip order only. A peer may still read a prior window after its owner
finishes. Use separate payloads and outputs for in-flight slots or wait for
every reader before reusing the same bytes. Synchronous copies must wait
for run admission. A success-held callback cannot issue such a copy.
Creation, non-retained domains and explicit release still require ordered cleanup.

After successful Fabric import, each L2 queries
`comm_query_global_domain_allocation` for the context, local window and
all mapped peers. It registers the ranges together and borrows them until
native retirement, even if the only explicit domain argument is a scalar.
A backend without this query keeps serial launch. A partial or inconsistent
reply fails import and requires rollback. Unmap revokes new loans and reserves
the owner through physical release. An unconfirmed teardown prevents reuse.

An MPI L2 cannot unmap a window while it has a prepared or running task.
Even a task with only Host tensors keeps the windows on that L2 alive.
This internal hold gives the task no access to their contents and does not
qualify it for ordered activation. Work on other L2s does not extend this hold. A predecessor
can report success while a dependent task still keeps a window alive.

The final confirmed user triggers teardown after release. All participating
nodes must acknowledge unmapping before any owner window can be released.
After an unconfirmed cancellation, tree teardown retires the parent's use
records. A missing global release acknowledgement keeps `freed=False`.
Repeated `close()` reports the unresolved release without replaying it.
An unconfirmed unmap stops new allocations on the Worker.

Each allocation or release completes on every participating chip before the
next transaction starts, including failure cleanup. This ordering prevents
different ranks from entering different collectives; it does not serialize host
preparation outside the control RPC. Initialization abort retires enrolled owner
grants. A backend release or destruction exception leaves ownership unconfirmed
and stops further worker admission instead of reusing uncertain storage.
