# Direct MPI buffers

Use ordinary Host buffers for arguments owned by the submitting Worker.
Use a remote buffer to keep Host data on a selected child across runs.
For device data, choose a chip allocation or a [communication domain](../comm-domain.md)
when several ranks need access to device windows.

## Host task arguments

Create a buffer on the submitting Worker and pass a tensor view in `TaskArgs`.
For example, this prepares four floats for a registered L3 orchestration.

```python
import struct

from simpler.task_interface import DataType, TaskArgs, TensorArgType

source = worker.create_buffer(16)
with source.host_view() as view:
    struct.pack_into("<4f", view, 0, 1, 2, 3, 4)

args = TaskArgs()
args.add_tensor(source.tensor((4,), DataType.FLOAT32), TensorArgType.INPUT)
```

Keep the buffer alive through the last run that uses it. After that run
finishes, pass the original handle to `worker.release_buffer(source)` on
the Worker that created it. For results, provide a writable buffer and
use `OUTPUT_EXISTING` for an overwrite or `INOUT` when the callee also
needs the incoming contents. The [caller's direction](../user/reference/python-api.md#tensor-argument-directions)
determines which staged bytes move on each hop. Every remote descriptor
carries the tag and transfer request, including for resident buffers.

The selected worker must be eligible for both the registered callable and
its tensor arguments. A group is submitted only after every member passes
these checks. An invalid target in the last member prevents the entire
group from running.

For NEXT_LEVEL and SUB, the Worker checks remote handles and binds Host
arguments for the whole submission. If binding fails, it releases only the
new mappings, including those acquired for earlier group members.
Before calling the native scheduler, the Worker transfers the mappings and
remote references to the Run. Even if native submission raises, the Run
keeps them through cleanup. If completion is uncertain, they stay live
until the Worker tree shuts down.

For NEXT_LEVEL and CPU SubWorkers, Direct MPI chooses the transport
separately on each hop. The same task can mix shared and copied storage.

- **Same Linux host with an exportable backing and descriptor channel.** The parent passes a file descriptor for the anonymous
  backing over a Unix socket with `SCM_RIGHTS`. The receiving rank maps it
  once and reuses the mapping for subsequent views. A task carries the view
  offset, shape and strides. Writes can be visible even if a task fails.
- **Across hosts or when sharing is unavailable.** For NEXT_LEVEL, use
  contiguous views. CPU SubWorkers also support strided copies. The sender copies readable inputs
  after dependencies retire. The receiver returns writable views on success.
  Transfers beyond the inline budget use ordered chunks. See the
  [task protocol](protocol.md#task-payload) for limits and staging.

For a small read-only value, `RemoteTensorRef.host_inline(payload, shape=...,
dtype=...)` embeds bytes directly in a remote task. Its tag must be `INPUT`
and its byte count must match the tensor shape and element type.

## Resident remote buffers

After `init()`, a parent can allocate Host storage on a selected Direct MPI
child, even when that L3 has no devices. The parent can live on another
host. Use the same parent and MPI session for all operations on a handle.
This example uses an initialized `l4` and child 0.

```python
import ctypes

buf = l4.remote_malloc(worker=0, nbytes=8)
try:
    value = ctypes.c_uint64(42)
    result = ctypes.c_uint64()
    l4.remote_copy_to(buf, value, 8)
    l4.remote_copy_from(buf, result, 8)
    assert result.value == 42
finally:
    l4.remote_free(buf)
```

Copies accept only the owner handle. The range `[offset, offset + nbytes)`
must fit the allocation. The default offset is zero. When a callback
receives a view of that allocation, the entire copy must also fit a view
declared by the caller. The parent checks imported views at their offsets
in the owner allocation. `remote_copy_to` needs a writable declaration.
`remote_copy_from` can read a ready input or a result already produced.

The [two-host Worker example](../../examples/workers/l4/vector_add_mpi_direct_l3/README.md)
also passes `RemoteTensorRef` views of resident buffers to two L3 ranks.

`RemoteTensorRef` computes the byte count from `shape` and `dtype` by
default. An explicit `nbytes` may be larger if the range fits the handle.
Construction raises `ValueError` if it is too small to hold the view.

### Share a window between two L3 ranks on one host

For an explicit peer import, the two ranks must share a POSIX shared
memory namespace. The owner exports a named mapping and only the owner
unlinks it. Ordinary Host task arguments keep using the FD path above.

Both selection and ownership use logical IDs within the parent. Here the
L4 declares `l3_a` with ID 25 and `l3_b` with ID 7. `l3_a` owns the
allocation. Register the importable Python function `read_float` on
`l3_b` to read one float from the window.

```python
import ctypes

from simpler.task_interface import DataType, RemoteTensorRef, TaskArgs, TensorArgType

reader = l4.child("l3_b").register(read_float, kind="orch")
buf = l4.remote_malloc(worker=l4.topology["l3_a"], nbytes=4096)
try:
    l4.remote_copy_to(buf, ctypes.c_float(42), 4, offset=2052)
    window = l4.remote_export(buf, offset=2048, nbytes=2048, access="read")
    peer = l4.remote_import(window, worker=l4.topology["l3_b"])
    try:
        assert (peer.worker_id, peer.owner_worker_id) == (7, 25)
        args = TaskArgs()
        view = RemoteTensorRef(peer, offset=4, shape=(1,), dtype=DataType.FLOAT32)
        args.add_tensor(view, TensorArgType.INPUT)

        def submit(orch, _args, cfg):
            orch.submit_next_level(reader, args, cfg, worker=peer.worker_id)

        entry = l4.register(submit, kind="orch")
        l4.run(entry)
        l4.run(entry)
    finally:
        l4.remote_release_import(peer)
finally:
    l4.remote_free(buf)
```

The view starts four bytes into the imported window, at byte 2052 of
the owner allocation. Both offsets must be aligned to the element size.
`remote_export()` returns a `RemoteBufferExport` describing the window.
Export and import can narrow access. `INPUT` needs
read access, `OUTPUT` and `OUTPUT_EXISTING` need write access, and `INOUT`
needs both. These checks also apply with `no_dep=True`. For grouped submissions the parent checks every
handle against its target before publishing the group.

On worker 7, `args.tensor(0).buffer` spans the 2048-byte window. A new
view at byte offset zero starts at owner byte 2048. Re-slicing and
forwarding preserve the access granted at import, so adding this tensor
as an `INOUT` argument or extending a view past the window raises
`ValueError`.

In an L3 callback, [element access](../buffer-abi.md#reading-and-writing-host-elements-in-orchestration)
uses the local mapping. The runtime compares `INPUT` and writable Host
views in owner coordinates, including across different imports. An overlap
rejects the callback or CPU SubWorker task before execution, in either
argument order. Forwarding a slice requires a covering declaration on
that window, even when another import grants access to the same bytes.
A physical `WRITE` window permits a store but rejects
`orch.get_tensor_data` even after a store. With a private staging buffer,
an `OUTPUT` needs no upload and the callee can read its own results before
writeback.

When an L3 forwards overlapping read-only views to the same MPI SubWorker
task, they share the underlying mapping or staged bytes. Each window retains
its bounds and permissions. After failure, restore shared outputs before
reuse or supply separate outputs to preserve inputs.

For a chip task, each H2D argument has its own device copy. Overlapping
H2D views of the same allocation are allowed only when both are read-only.
This check uses byte ranges in the owner allocation, even when the views
come from separate imports.

### Release policy

Both allocation and import return a `RemoteBufferHandle`. Use the original
object with the parent and MPI session that created it. The parent checks
the allocation ID and generation, owner, consumer, range and permissions
before use.

| Handle source | Task target | Release |
| ------------- | ----------- | ------- |
| `remote_malloc()` | The allocating worker (`worker_id == owner_worker_id`) | `remote_free()` |
| `remote_import()` | The importing worker (`worker_id`), with the original `owner_worker_id` | `remote_release_import()` |

`remote_free()` retires the owner handle and prevents new imports.
Existing imports remain usable. `remote_release_import()` retires only
the selected mapping. An accepted run holds its references through
retirement. The owner reclaims the allocation after the last mapping
and the last in-flight use have retired.

If the parent cannot confirm an import, it keeps the owner alive and stops
accepting work. Close the Worker tree before starting a new session.

## Device allocations and communication domains

On a Worker with dynamic device memory, select the target chip with
`memory = worker.device_memory(worker_id=chip)`. Allocate with
`memory.malloc(nbytes)`, transfer data with `worker.copy_to` and
`worker.copy_from`, then call `memory.free(buffer)` after all uses retire.
The same API works when the L2 runs on a Direct MPI rank.

On the same host, Direct MPI reuses the selected L2's existing mapping of
a Host Buffer, including a mapping created for a task argument. When a
single copy exceeds 1 MiB, the L2 can import the Buffer's memfd on demand.
Smaller transfers without a mapping, remote transfers and transfers without
FD sharing use ordered chunks of at most 1 MiB.

A failed readback can leave partial writes. If a shared copy has no confirmed
outcome, leave the backing and its aliases untouched until Worker shutdown
confirms that the peer has drained. Retry close if the peer is still active.

Create the Host buffer and allocate device memory through the same Worker.
Two live Workers can both have a chip 0 and a buffer 1. Passing either
handle to the other Worker's Direct MPI copy raises `ValueError` before
any bytes move. Use the copy offsets and `nbytes` to select a range within
each allocation.

A communication domain owns its members' buffers. Use a named buffer on
the selected member to build a tensor view. Use `copy_to_domain` and
`copy_from_domain` for domain transfers, then release the domain when all
members have finished. See the [peer TLOAD example](../../examples/workers/l4/global_tload_mixed_l3/README.md).

## Dependency keys

Owner and imported views of one remote allocation share the owner's worker
ID, buffer ID and generation. Their offsets and strides describe which bytes each task touches.
For example, a write to bytes `[0, 16)` and a read of `[8, 24)` share a
dependency even though the views start at different offsets. See
[RemoteTensorDesc](protocol.md#remotetensordesc) for the wire representation.
