# Direct MPI buffers and transports

A Buffer identifies backing storage. A Tensor describes a typed view of a Buffer. The application chooses a logical worker, and the static topology places its executor in a process on a host and, for L2, on a device. Before execution that process must have a supported way to open, map or resolve the backing. A numeric address meaningful in the owner process does not grant access in another process.

## Host backings and task sidecars

On a shared host, an ordinary POSIX shared-memory descriptor carries a name. A named heap-slice descriptor also carries the backing-relative byte offset. The consumer opens the backing by name, validates the range and applies the Tensor view. Placement is checked at dispatch and materialization. These representations allow SUB, L2 and nested L3 to resolve the same physical bytes on that host.

When using a RemoteTensorRef, TaskArgs keeps a sidecar at the same tensor index. The sidecar names the owner, generation, address space and byte range. HOST_INLINE transports inline bytes, REMOTE_HOST names owner host storage, REMOTE_DEVICE names owner device storage, and REMOTE_WINDOW or UB_LDST carry the supported window references. Each destination validates the applicable form. A child device allocation/existing window is resolved where its native resource is held.

See the [descriptor definitions](../../src/common/task_interface/buffer.h), [wire forms](../../python/simpler/remote_l3_protocol.py) and [executor materialization](../../python/simpler/remote_l3_session.py).

## Owner allocations, imports and copies

The parent routes remote_malloc to the named worker to create owner host storage. A chip allocation uses the L2 device allocator. remote_copy_to and remote_copy_from transfer explicit byte ranges through the control lane; the owner checks their bounds and performs the host or device copy. remote_export returns an opaque descriptor for a generation and range. remote_import asks the target to establish an importer-local mapping. The importer can submit a view of that mapping and later call remote_release_import. Releasing the import relinquishes the importer's reference. The original allocation remains subject to its own free and outstanding-use rules.

Export/import requires a supported backing and a physically reachable placement. A same-host POSIX export does not provide shared memory between machines. For a concrete same-host cross-process test, see [the imported-buffer execution regression](../../tests/ut/py/test_callable_identity.py). The [Worker facade](../../python/simpler/worker.py) checks owner and import lifetimes.

## Dependencies

For a remote owner backing, TensorMap keys use the owner worker ID, buffer ID and generation. The view footprint uses the original owner's byte offset, including the origin of an imported subrange. Overlapping owner and imported views can therefore order against the same backing. HOST_INLINE retains its inline identity convention. Ordinary Buffer descriptors use canonical backing identity and view geometry. Dependency inference happens at the submitting Orchestrator. [Dependency implementation](../../src/common/hierarchical/orchestrator.cpp)

## Communication windows

The controller requests a communication domain with explicit chip members. A nested L3 resolves its logical members to L2 ranks and routes domain controls to the owning devices. Each L2 sets up local state and materializes its own window and context when dispatching chip work. A rank-local device address is kept within that rank. The communication profile and hardware topology determine whether peer access is supported.

An MPI control can request an explicit copy into or out of a window. Kernel peer loads/stores execute over the configured device fabric. MPI rank membership by itself establishes neither a device domain nor peer access. See [communication domains](../comm-domain.md) and [the directed and group TLOAD example](../../examples/workers/l4/global_tload_mixed_l3/main.py).
