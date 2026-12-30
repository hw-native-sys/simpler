# Same-domain SRAM addressing

Each default Device has its own GM domain. A single L2 can address all
144 local Core windows. With two Devices, reading another Device's KV page
requires an [explicit GM grant](sram.md). SRAM, synchronization words, Groups
and DMA stay within each Device.

The cross-Device SRAM examples below use the
[shared-domain test model](../../../tests/st/wse/configs/README.md).
For this model the physical Device ID divided by `devices_per_gm_domain`
determines the domain, independently of the L3 child order. Each L2 context maps its home GM and the application SRAM of participating
Devices in that domain. Missing Devices retain reserved address spacing with
inaccessible SRAM and Kernel Sync pages. Lookup and diagnostics expose only
active members. A standalone L2 has only its own Device. Each Device still
executes its configured number of local Cores. Host passes the configured
domain width to the PE runtime. The region table contains one complete set of
Core windows per active Device, up to that width. Each Device has [local and cross-region Group slots](groups-and-peer-dma.md).
An internal same-domain Group reserves the same cross-region slot on each participating
Device for the full submission. Local task dependencies cannot release a
slot held by a multi-Device declaration. Independent disjoint Groups retain
separate barrier instances. The shared-domain test protocol maps multi-Device
IDs 0–7 to the matching cross-region slots. A Device can skip an exchange
without shifting the slot of another exchange. Other IDs use the remaining
slots in first-use order and require matching allocation order for peers.
Single-Device declarations retain their logical ID range and can reuse
unreserved slots when their users are ordered.

The simulation requires page-aligned Core capacities and runtime reserves for
shared mappings; allocation alignment remains 128 bytes.

In a device-group session, the native backend agrees on numeric addresses under
a file lock and maps the same sparse SRAM backing in every L2. Existing unrelated
mappings are never replaced. An occupied address, incompatible model or missing
backing fails startup. Runtime reserves are private anonymous mappings, inaccessible
on peer slots. Auxiliary native contexts
must attach to the same session before using its addresses. Unrelated Workers,
including standalone L2 Workers, have isolated storage.

Each participating Device owns a distinct Kernel Sync window, mapped at the same
numeric address by every native context in its physical domain. The shared backing
is created once; attaching contexts and later runs do not clear its words. The
platform's `SramStorage::kernel_sync_window(device)` resolves only that application
synchronization window. Calendar Sync and DMA completion pages remain private to
the executing Device. A forked context protects inherited foreign private pages
before enabling its own pages. Shared synchronization capacities must be host-page
aligned; the existing local Kernel Sync context and contiguous Calendar layout
are preserved. Addressability alone establishes neither readiness nor safe reuse.

Select an L2 view, then identify the physical source Device and its local Core:

```python
memory = worker.device_memory(worker_id=1)
source = memory.get_base_addr(deviceid=0, coreid=3) + 128
input_tensor = source.tensor(shapes=(128,), dtype=DataType.FLOAT32)
```

Omitting `deviceid` selects that L2's own Device. Same-domain SRAM views retain
one source identity within their owning Worker. A consumer can receive the original
Tensor and issue PTO `TLOAD` directly from that SRAM address. No payload is copied
to GM or a local input mirror. Cross-domain SRAM queries and dispatches are refused.
For explicit local staging, [DMA](sram.md#asynchronous-dma-pulls-and-pushes)
can pull SRAM only from another Core on the executing Device. Mapped foreign GM supports direct reads only.
The session reserves distinct domain ranges. Source identity and allocation
records are keyed by session and physical Device/Core, never address equality alone.
Task dependencies must still order production, all consumers and buffer reuse.

Fixed storage operands carry a submit-side source reference for dependency
inference. It names the original storage, its owner and the operand backing's
byte origin within it. Native Tensor handles, addresses, access rights and strides
are unchanged. Raw window views and bounded allocations of the same SRAM therefore
match by their actual overlapping bytes even when they execute on different
Workers. Views of the same home GM use one source identity; native visibility
checks distinguish other domains even if their numeric addresses happen to match.

A joint submission collects every member's external predecessors before publishing
any member's outputs. Ordinary read-after-write dependencies are inferred. The
caller must explicitly connect every final reader to the next overwrite; this
does not add automatic reader tracking. Source references are local build metadata,
not new device-wire fields or additional access permission. A local argument blob
with source references is not cached for replay: the Python preparation path must
run again to rebind current storage origins.

`memory.alloc_local(cores, shape=..., dtype=..., deviceid=...)` atomically reserves
one 128-byte-aligned allocation per Core and returns bounded `FixedMemoryAddress`
objects in Core order. Views share allocation records, not separate bump cursors.
`memory.bind_input(tensor, shape=..., dtype=..., strides=...)` validates a native
Tensor and returns that same object. It performs no upload or readiness wait.
Bind all existing live input ranges before allocating other storage. Raw window
bindings conservatively protect their ranges until Worker close; allocated inputs
remain reserved until `free_local(addresses)`. Free refuses in-flight consumers,
revokes old identities and permits subsequent reuse with a fresh identity. Raw
window arithmetic remains caller-managed and must not overwrite live inputs.
The program performs any Host encoding and upload explicitly.

Peer addressing needs a stable allocation identity across views. The fixed
allocator supplies that identity and the byte extent so both direct L2 and
hierarchical submissions detect aliases with raw windows. DMA additionally restricts SRAM endpoints to the executing Device. Pull and home-GM
prefetch target the issuing Core's application SRAM. Push targets another Core's application
SRAM on the same Device. The event stays with
the issuer. The optional counter belongs to the destination Core.
The shared visibility rules prevent DMA from accessing stale or absent sources.
Kernels using direct PTO reads need no DMA staging.

The ordinary `wse_sram.json` diagnostic lists execution Cores separately from
`sram_domain_windows`, including each source Device/Core and application extent.
`tests/st/wse/host_build_graph/shared_sram/program.py` compiles and registers the
native graph, prepares its storage and uploads one complete `[8,128]` input per
Device. `register(worker, platform)` returns the native entry handle;
`prepare(worker, inputs)` returns the input/output address binding;
`submit(worker, entry, binding, run_id=..., config=...)` returns a root run handle
without waiting. The caller owns the Worker and waits before reusing a binding
with the next consecutive run ID. The test supplies inputs and checks results.
The C++ orchestration takes views of rows 0–3 and 4–7,
places producers on Core0/Core29 and consumers on Core29, and constructs both
exchange rounds. Python prepares storage and submits the four Device graphs once;
it does not slice computation inputs or submit individual Core tasks.
Explicit local task dependencies and two test-private shared-GM counters order
production, all four consumers and source-buffer reuse. These counters occupy
16 bytes, use release/acquire atomics, and consume no Group IDs. Exchange payload
stays in producer SRAM; the independent GM payload checks are separate.
`test_shared_sram.py` checks all four PEs, repeated runs and native calendar dependencies.
`test_domain_attachment.py` covers sparse slots, native attachment,
address/model conflicts, session isolation and refusal before kernel launch.
The gated dependency case submits one producer, two peer readers and a final
overwrite in one root. Different SRAM handles are used for production and reading;
the producer edge is inferred, and both reader handles explicitly protect reuse.
Pipe gates establish actual arrival/completion states without timing assumptions.

C++ orchestration binds an application synchronization address with
`rt_wse_kernel_sync_address(device, byte_offset, word_bytes=4)`. The native
selected domain, access width (1/2/4/8 bytes), alignment and range are validated
before the kernel receives the scalar address. Graph recording does not support
this binding. Address-based release/acquire protocols still own their readiness,
acknowledgement and generation rules; this API allocates no counters or Group IDs.

`shared_sync/program.py` uploads complete inputs and submits one joint root.
Its C++ orchestration deploys the producer on D0.C2.PE2 and consumer on D3.C6.PE3.
Two ready/ack rounds protect direct SRAM consumption and payload overwrite; a
second run reuses the same binding with consecutive epochs. The test rejects
foreign-domain addresses, invalid widths and misalignment. Sync-only DFX retains
the target Device of remote words separately from the executing PE.

## Bind ordered SRAM sources

The [DSv4.1 transfer program](../../../tests/st/wse/host_build_graph/dsv41/common/communication/tensor_transfer.py)
checks each source against the selected Device's native mappings. Each
`Endpoint` names an allocation, byte extent, child, physical Core and Device.
A direct reader uses the source Tensor and reserves no GM payload. Specify
separate contiguous spans for a discontiguous record. Keep the ordered
Tensors for every candidate when the Kernel selects a source at run time.

The following example prepares an existing standalone transfer on one Device.
Both addresses belong to live local allocations. The owner registers the
required batch widths, passes the handles to `plan.launch` in its L3 graph
and holds both allocations until every consumer has finished.

```python
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Edge, Endpoint, prepare

source = Endpoint(result, 128, 0, 6, device)
destination = Endpoint(arena + 128, 128, 0, 3, device)
plan = prepare(worker, [Edge(source, destination)], [memory], device_ids=(device,), global_offset=0)
```

Transfer and exchange preparation reject source and destination overlap
across all receivers, including swaps and partial overlaps. Adjacent spans
are valid. The [Indexer exchange](../../../tests/st/wse/host_build_graph/dsv41/common/communication/indexer_exchange.py)
uses an active [SRAM batch](sram.md#initialize-local-sram-before-submission).
It binds contiguous input and output ranges inside their original allocations.
The caller can supply ordered `sources` or `destinations` when those fields
already belong to the entry. Pass the same ordered Tensor views to the C++
exchange. Their dtype determines the byte offset of each view. Declare the
original writable arguments as INOUT. Each receiver supplies the lengths and
relative slices for its rows.
Orchestration validates each range on the declared Core before building
broadcast or pair operations. A producer must finish before its readers.
The next overwrite waits for all readers, including communication completion.

For mixed domains, provide a grant allocator for source-owned GM pages.
Only readers outside the source domain need grants. Each run binds the
cached domain before submitting the publication and consumption phases.
A revoked grant or a replacement allocation at the same address invalidates
the corresponding inputs. Wait for the last reader before release or rebind.
See the [mixed source tests](../../../tests/st/wse/host_build_graph/shared_sync/test_dynamic_sources.py)
and [SRAM replay tests](../../../tests/st/wse/host_build_graph/shared_sync/test_sram_peers.py).
