# Direct MPI buffers

An application can allocate a buffer on a [Direct MPI](../direct-mpi.md)
executor, submit a task that names the buffer and read back the result.
The remote rank resolves the handle in its own address space.

## Buffer Handles

Remote buffers need an owner, generation, and deferred free point. The parent
tracks user-visible handle state; the remote session runner owns physical
memory and imported mappings.

Parent-side handle:

```text
RemoteBufferHandle:
  worker_id
  owner_worker_id
  buffer_id
  generation
  import_id
  address_space
  nbytes
  offset
  remote_addr
  rkey_or_token
  ub_ldst_va
  access_flags
  ref_state
  live_slot_refs
```

For an owner allocation, `worker_id == owner_worker_id` and
`import_id == 0`. For an imported peer mapping, `worker_id` is the importer
that can consume the handle, `owner_worker_id` is the endpoint that owns the
physical allocation, and `import_id` names the importer-local mapping. The
public Python object stays opaque; it may expose worker id, owner worker id, size,
address space, and release state, but not raw transport keys.

`buffer_id` may be reused only with a new `generation`. Stale completions,
imports, releases, or frees whose generation does not match are ignored or
reported as session errors.

## Public Memory API

After `w4.init()`, select the owner and importer with `worker=`. Both
`remote_malloc` and `remote_import` accept a direct Worker node or its
parent-local integer ID, including a sparse ID. In this example `node_a`
and `node_b` are Direct MPI L3 children on one host. The imported mapping
uses the owner's POSIX shared memory namespace. Only the owner unlinks the
allocation. For two hosts, use [communication domains](../comm-domain.md)
or pass ordinary Host tensors through Direct MPI staging.

```python
owner = w4.topology["node_a"]
importer = w4.topology["node_b"]
buf = w4.remote_malloc(worker=owner, nbytes=4096)
w4.remote_copy_to(buf, host_ptr, 4096)

exported = w4.remote_export(buf, offset=0, nbytes=4096, access="read")
peer = w4.remote_import(exported, worker=importer)

def submit(orch, args, cfg):
    task = TaskArgs()
    task.add_tensor(
        RemoteTensorRef(peer, offset=0, shape=(1024,), dtype=DataType.FLOAT32),
        TensorArgType.INPUT,
    )
    orch.submit_next_level(l3_handle, task, cfg, worker=importer)

try:
    w4.run(submit)
finally:
    w4.remote_release_import(peer)
    w4.remote_free(buf)
```

The binding stores a hidden remote sidecar beside the tensor metadata.
`RemoteTensorRef` is transport metadata, not an extension of the local mailbox
ABI. Local fork/shm endpoints reject it unless the buffer has first been
explicitly imported, staged, or materialized into a local-addressable
`ChipTensor`. Remote endpoints reject bare host pointers unless explicit
staging produced a handle.

`remote_export()` returns an opaque session-scoped export descriptor. It does
not expose transport keys such as remote addresses, rkeys/tokens, UB LD/ST
addresses, or transport descriptors, and it does not create a new
user-releasable allocation. `remote_import()` consumes that descriptor on a
target endpoint and returns an imported `RemoteBufferHandle`.
`remote_release_import()` releases the importer-local mapping after all slot
refs on that imported handle have drained. `remote_free()` on the owner handle
releases the owner allocation after all imports and slot refs have drained.

Python exposes `RemoteBufferHandle` and `RemoteTensorRef`.
`TaskArgs.add_tensor(RemoteTensorRef(...), tag)` stores
`ChipTensor.data == 0` in the underlying `TaskArgs` and keeps the remote
descriptor in a same-index sidecar. Public `remote_malloc`, `remote_free`,
`remote_copy_to`, `remote_copy_from`, `remote_export`, `remote_import`, and
`remote_release_import` use the Direct MPI control lane.

## TaskArgs Sidecar Contract

`ChipTensor` remains the tensor metadata ABI. Remote transport metadata
is stored in a per-`TaskArgs` sidecar keyed by tensor index.

Python-facing rules:

- `TaskArgs.add_tensor(RemoteTensorRef(...), tag)` appends one normal tensor
  metadata entry and one remote sidecar entry at the same tensor index.
- `RemoteTensorRef` is not converted to a fake integer pointer.
- `RemoteBufferHandle` is opaque to user code. Users may inspect endpoint,
  size, and release state, but not transport keys such as `rkey`.
- Submit validates the remote handle's access flags against the tensor tag:
  `INPUT` requires read, `OUTPUT` and `OUTPUT_EXISTING` require write, and
  `INOUT` and remote `NO_DEP` require read/write. `NO_DEP` skips dependency
  inference only; it does not weaken remote memory access requirements.
- A `TaskArgs` containing any remote sidecar is legal only when the final
  selected worker-id set contains remote workers that can consume every
  referenced sidecar.
- Local `submit_next_level()` rejects remote sidecars before slot commit unless
  an explicit import/staging API has converted them into local-addressable
  `ChipTensor` values and removed the remote sidecar.
- Remote submit rejects `OUTPUT` tensors with `ChipTensor.data == 0`
  unless an explicit remote allocation API has already produced a
  `RemoteTensorRef` sidecar for that tensor.

Parent C++ slot rules:

- `TaskSlotState` owns a copy of the sidecar for the slot lifetime.
- Sidecar length must equal `tensor_count`; entries can be null only for
  metadata-only tensors. `HOST_INLINE` payloads still have sidecar descriptors
  so the frame codec has one validation path for every remote data payload.
- Submit validation captures a live ref on every referenced
  `RemoteBufferHandle` before the slot becomes visible to the Scheduler.
- Validation fails before slot commit when the intersection of callable-eligible
  endpoints and data-eligible endpoints is empty, or when a remote tensor names
  an ineligible endpoint, stale generation, out-of-range offset, or released
  handle.
- Group submit stores one sidecar per group member, aligned with
  `task_args_list[i]`.

The current C++ implementation enforces these submit-time rules for
`submit_next_level()` and group submit. It captures refs for owner-side
and imported handles.

Endpoint rules:

- `LocalMailboxEndpoint` rejects non-empty sidecars. It cannot encode remote
  descriptors into the local fixed-size mailbox, and its child processes expect
  `ChipTensor.data` to be a local host/shm pointer or a local child-memory
  pointer.
- `RemoteL3Endpoint` requires a sidecar for every tensor payload that crosses
  the remote protocol, including `HOST_INLINE` payloads.
- Remote TASK frames carry each argument's `Tensor` verbatim, and that `Tensor`
  is a `REMOTE_SIDECAR` placeholder: it names the transport alias, carries the
  whole backing `nbytes`, and preserves the view's `byte_offset`; the sidecar
  remains authoritative for the remote locator. Parent virtual addresses and
  the parent's own backings never cross the remote protocol.
- A remote tensor with `child_memory=True` and no sidecar is invalid. Local
  child-memory pointers are meaningful only inside fork/shm topology.
- The remote session runner translates each `RemoteTensorDesc` into a wire
  `Tensor` over the backing its validated local mapping names, immediately
  before invoking `inner_worker.run()`. A `HOST_INLINE` payload has no
  standing backing, so the runner mints a session-scoped POSIX-shm `Buffer`
  for it, copies the payload in, and releases it once the run returns.

## Remote OUTPUT Allocation Policy

The first implementation does not mirror local HeapRing auto-allocation for
remote outputs. In the local fork/shm path, an `OUTPUT` tensor with
`ChipTensor.data == 0` is assigned a parent HeapRing pointer during
submit, and forked children can dereference that shared virtual address. A
remote L3 worker cannot use a parent-host HeapRing pointer.

Remote callers must allocate or import output storage explicitly before submit:

```python
out = w4.remote_malloc(worker=owner, nbytes=4096)

args = TaskArgs()
args.add_tensor(
    RemoteTensorRef(out, offset=0, shape=(1024,), dtype=DataType.FLOAT32),
    TensorArgType.OUTPUT_EXISTING,
)
orch.submit_next_level(l3_handle, args, cfg, worker=owner)
```

This keeps submit-time validation simple: the slot already carries complete
data eligibility, handle generation, bounds, and lifetime refs before it
becomes visible to the Scheduler.

Local `OUTPUT` tensors use HeapRing auto-allocation. Remote output
sidecars register dependency keys for existing allocations.

## Required Controls

| Command | Purpose |
| ------- | ------- |
| `ALLOC_REMOTE_BUFFER` | Allocate remote L3 host or chip memory. |
| `FREE_REMOTE_BUFFER` | Mark a handle released; physical free is deferred. |
| `COPY_TO_REMOTE` | Stage host data into a remote buffer. |
| `COPY_FROM_REMOTE` | Pull remote output data back to host. |
| `EXPORT_BUFFER` | Return RDMA key or UB mapping metadata. |
| `IMPORT_BUFFER` | Import a peer buffer into a remote worker. |
| `RELEASE_IMPORT` | Drop an imported peer mapping. |

Control commands are typed remote protocol frames. They are not the local
mailbox `CTRL_*` integers.

## Export/Import Handle Semantics

Owner allocations and imported mappings are separate handle kinds over the
same physical buffer:

```text
owner handle:
  worker_id = owner_worker_id = owner worker
  buffer_id/generation = owner allocation identity
  import_id = 0
  address_space = REMOTE_DEVICE

imported handle:
  worker_id = importer worker
  owner_worker_id = original owner worker
  buffer_id/generation = owner allocation identity
  import_id = importer-local mapping id
  address_space = REMOTE_WINDOW or UB_LDST
```

The parent builds TASK descriptors from the handle that will be consumed by
the selected worker. For owner handles, the selected worker must be the
owner. For imported handles, the selected worker must be the importer. In
both cases the descriptor preserves the original owner identity so dependency
tracking sees all views of the same buffer as the same producer/consumer key
when their logical start offset matches.

Import does not clone storage. It creates a peer-visible mapping of an owner
allocation range with a bounded access mask:

- `read` imports can be used for INPUT tensors.
- `write` imports can be used for OUTPUT tensors.
- `readwrite` imports can be used for INOUT or mixed flows.
- Submit validation rejects a tensor whose tag requires an access bit that the
  handle does not carry.

`EXPORT_BUFFER` is sent only to the owner worker and returns an opaque
transport descriptor. The parent may keep this descriptor long enough to import
the range into one or more peer workers, but Python user code must not depend
on raw `rkey`, HCOMM descriptor, or UB address values.

`IMPORT_BUFFER` is sent to each importer worker. A successful reply creates
data eligibility for that worker only. It does not make the owner worker,
other importers, or local fork/shm endpoints eligible.

`RELEASE_IMPORT` is sent only to the importer worker. It tears down the
importer-local mapping and removes that imported handle from future endpoint
eligibility. It does not free the owner allocation and does not release imports
on other endpoints.

If a multi-endpoint import setup partially fails, the parent must roll back
successful imports by sending `RELEASE_IMPORT`. If rollback is uncertain, the
affected endpoint/buffer pair is removed from eligibility for the rest of the
session. The owner allocation remains live until the owner handle is freed and
all confirmed or uncertain imports have been resolved or the session shuts
down.

## Release Policy

- Slot refs are acquired during `submit_next_level()` while walking `TaskArgs`.
- Captured buffers stay live until every capturing slot has reached a terminal
  state and every producer/consumer reference that can expose that buffer has
  reached `CONSUMED` or failed cleanup.
- Explicit buffers used only as INPUT still need slot refs. They have no
  producer slot to protect them.
- Runtime-managed OUTPUT buffers follow the producer slot's terminal cleanup.
- `remote_free(owner_handle)` marks the owner handle released.
  `FREE_REMOTE_BUFFER` physical free runs only when the owner handle has no
  live slot refs and no live imported mappings.
- `remote_release_import(imported_handle)` marks the imported handle released.
  `RELEASE_IMPORT` teardown runs only when that imported handle has no live
  slot refs.
- `FREE_REMOTE_BUFFER` is invalid for imported handles, and `RELEASE_IMPORT`
  is invalid for owner handles.
- If a run fails, the same post-drain cleanup path runs before the next run.
- Session shutdown rejects new work, releases importer mappings first, and
  then frees session-owned owner allocations after completing or failing
  in-flight tasks.

The registry therefore needs both a user-visible release state and a live
slot-ref count. Failed slots still release captured refs through the same
terminal cleanup path as successful slots.

## Dependency Keys

`TensorKey` must grow beyond the current `{ptr, int32 worker_id}` shape for
remote buffers while preserving the current exact-start lookup semantics.
Today, local dependency tracking keys only on a tensor's start pointer and
worker id; shape and byte length do not participate in lookup. Remote keys
follow the same rule:

```text
address_kind
owner_worker_id
buffer_id
offset_begin
generation
```

Local fork/shm keys remain a compatibility subset:

```text
host pointer:        (LOCAL_HOST, -1, ptr)
local child memory:  (LOCAL_CHILD, worker_id, ptr)
```

Known limitation: two remote tensors that reference overlapping byte ranges
with different `offset_begin` values do not automatically depend on each other.
For example, a producer writing `[0, 4096)` and a consumer reading
`[1024, 2048)` map to different dependency keys.

Local keys no longer share this limitation. A local key names the backing alone
and each TensorMap entry carries the view's geometry, so an overlapping pair is
ordered and a disjoint pair is not. The remote path is now the only one that
folds an offset into the key. `offset_end`/`nbytes` remains in
`RemoteTensorDesc` for bounds checks and is what an upgrade would turn into the
entry's footprint once `offset` leaves the key — noting that `HOST_INLINE` pins
`buffer_id` and `generation` to zero, so `offset` is currently the only thing
separating two inline payloads.
