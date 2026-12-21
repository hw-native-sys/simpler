# WSE DMA and producer/consumer contract

Read these in the selected Simpler checkout, because the implementation is the authority:

- `src/wse/docs/sram.md` — memory domains, application and reserved windows, capture/replay.
- `src/wse/platform/include/wse/dma.h` and `dma_types.h` — event and transfer ABI.
- `tests/st/wse/host_build_graph/dma/kernels/exchange.cpp` and `kernels/orchestration.cpp` — same-device SRAM exchange and completion notifications.
- `tests/st/wse/host_build_graph/shared_gm/kernels/prefetch_kv.cpp` and `test_shared_gm.py` — home-GM DMA and shared-domain behavior.

## Addresses and domains

Use physical `device_id` for reticle identity, Core ID within that device, and child `worker_id` only for its index in the parent's configured list. A Core's private data belongs in its own application SRAM; the runtime/kernel/calendar reserved regions are not allocation space.

For the current interface, `wse::dma_submit(args, transfer)` accepts **home GM or another Core's application SRAM on the same Device or a same-domain peer Device** as source. The destination must be the issuing Core's application SRAM. The native domain is `device_id / devices_per_gm_domain` (default width four), independently of child order. Admitted peer SRAM is read directly, without a GM payload publication; foreign-domain SRAM and mapped foreign GM remain invalid DMA sources. Bind every actual source Tensor and retain producer-ready and last-consumer dependencies. Releasing an event frees only its slot. These runtime capabilities do not authorize operator-local cross-Device communication protocols or replacing original PTO reads/collectives with DMA; migration uses the common per-source access interface below.

Use the actual `DmaTransfer` fields: destination, source, rows, row bytes, source stride, destination stride, optional notification address/value. Establish tensor extents, stride units and every accessed row's bounds; a contiguous transfer does not prove a strided one is valid.

## Common transport boundary

Trace the actual function definition, include/import resolution and revision before choosing its owner; `exchange::` and `allreduce::` names do not imply common ownership. Keep private operator functions/loops at their original location. Search `common/` before adding a source-shared collective or reusable backend helper; reuse only a contract match, otherwise derive the smallest adaptation from the selected source and locked platform helpers. Distinguish platform provenance from kernel-lib. Model cross-Device access on same-Device cross-Core access with actual endpoints, views, offsets, shape/dtype and strides. See [definition-based ownership](native-composition.md#definition-based-ownership).

Use the selected native memory view to query each actual source Device/Core. Same-Device and same-domain peer-Device SRAM are directly addressable; retain their original PTO reads/writes without a GM payload mirror. Cross-domain SRAM is inaccessible. When a consumer requires a supported GM fallback, common owns its explicit mapping, bounded slot/address calculations, publication and readiness/consumption/reuse protocol. DSv4.1 peer, region and tensor-transfer bindings require an explicit native grant allocator for sources without SRAM visibility; their ordinary same-domain path creates no publication. Never substitute a consumer home-GM view for foreign storage.

Both source-shared collectives in common and operator-private reduction/gather/scatter functions build on this access interface while retaining their original definition ownership, single ordered data loop, membership, rounding and replicas. Do not move a private function because it contains `TLOAD`/`TADD`/`TSTORE` or `peer_address`. The operator calls common for actual SRAM/GM resolution, publication/consumption, movement and reuse, without implementing GM slot arithmetic or a separate GM/DMA protocol. Keep calls at their original positions and avoid whole `*_published` copies or separate local/remote passes. Native orchestration binds opaque transport storage and schedules necessary common phases; it does not rewrite payload algorithms. Future backend transport support replaces the common access implementation, not each operator's algorithm.

Retain the source access primitive: direct peer reads and directed writes remain such operations, and source collectives keep their corresponding common collective calls. Do not uniformly lower them to gather, DMA or a generic per-item copy. The common access interface resolves each operation against its admitted source/target SRAM or explicit GM transport. Keep producer completion before consumption and every consumer completion before reuse; same-domain visibility does not establish either dependency. Do not add a copy for an already addressable same-domain endpoint. An unchanged helper name alone does not establish this contract. Publication-range pruning is separate from the original ordered reduction, allreduce/gather/allgather or directed-write algorithm.

## Explicit foreign-GM authorization

Foreign hardware domains do not acquire each other's GM at Worker startup.
Before the first root task, bind existing exclusive page-aligned source-GM
Tensors with `orch.allocate_domain`/`get_or_allocate_domain(bindings=...)` and
explicit `reader_ranks` into its ordered `members`. Use the returned read-only
member Buffers as input Tensors; grants neither publish payload nor initialize
source data. Preserve producer readiness, last-consumer completion and GM reuse
as separate dependencies. A foreign raw pointer or `rt_global_tensor` call is
not authorization. Bind every dynamic table candidate, retain the domain and
declare the corresponding Tensor reads or explicit dependencies; do not guess
dependencies from pointer contents. Reject stale tables after release/recreation.
Native import addresses may differ, so tables must use each reader's bound view.
The current hierarchical TensorMap infers RAW (and INOUT's prior-writer WAW),
not WAR. Normalizing an imported Tensor to its source does not enroll it as a
future overwrite's last reader. Preserve explicit `reuse_args.add_dep(...)`:
SRAM overwrite waits for both the direct reader and publication; GM overwrite
waits for every granted reader. A compound test must gate these actual readers,
prove SRAM can be reused while GM is still being consumed, and check kernel
arrival/completion order as well as final values. Do not replace this workload
contract with a shared-runtime scheduling change or a longer timeout.
Same-domain direct SRAM and the original data loop remain preferred. Native
grant tests alone do not validate DSv4.1 integration. Its dynamic peer/region
tables and full-record transfer fan-out require their own route, lifecycle,
padding, repeated-batch and stale-binding tests. Memory authorization does not
authorize cross-domain Group membership or remove a consumer's topology limits.

For DSv4.1 `prepare_peers`, `prepare_regions` and `tensor_transfer.prepare`,
pass `grant_allocator=partial(orch.get_or_allocate_domain, name=..., retain_after_run=True)` when preparing inside the root callback.
Only peer/region metadata uploads need a caller-owned `temporary_buffers` list.
The transfer Plan uses native Tensor operands and no diagnostic buffers. Common reserves exclusive source-GM pages,
deduplicates exact source spans within the binding/Plan and grants only actual
invisible readers. Keep source low-byte alignment and real region gaps; do not
reinterpret discontiguous codes and scales as one span. The allocator owns
authorization only; the original publication tasks still write each batch's
payload before its consumers run.

Call a cached peer/region binding's `.bind(orch)` in every run before its
consumers. `Plan.launch` performs this check for transfer Plans. This retains
opaque address-table mappings even when their imported Buffers are not ordinary
Tensor operands; declare all candidate producer dependencies separately.
Release/recreation invalidates old cached bindings before any kernel starts.
Report executed GM, same-domain SRAM and local SRAM payload bytes separately;
page reservation, reader alias extents, alignment and diagnostic bytes are
different metrics, and multiple reader mappings do not multiply source capacity.

Review the complete chip-child control namespace when adding a backend command:
IDs imported from Global CommDomain share it even when defined in another module.
Keep the wire-ID uniqueness regression and rerun ordinary local/L4 domain release
alongside WSE tests. Record map/unmap identity and original source offsets in DFX;
multiple partial grants must not replace source capacity with alias size or count
that capacity repeatedly.

Create/reuse grants, query native windows and upload address metadata before the
root callback's first task submission. Direct control after submission has no
defined order against the ready queue and is rejected. Keep any temporary Host
upload Buffers alive until control returns outside the callback, then release
them after the owning run completes; `Worker.release_buffer` takes the submission
lock and must not be invoked recursively from that callback. Preserve the one-root
execution contract instead of splitting preparation into an extra compute run.

## Preserve source transfer granularity

Establish the source copy's actual definition and revision, register Tile layout, physical and valid shapes, span lengths, strides, masks, alignment and PE ownership before choosing a native implementation. Prefer existing common bounded-copy, gather/segment and `tensor_transfer` interfaces when their contracts fit. Do not recreate bulk payload movement as repeated scalar stores through default `1x1` register Tiles. Original scalar arithmetic and necessary metadata/tail accesses are distinct from a payload-copy fallback. Preserve real layout boundaries: discontiguous pieces cannot become one contiguous transfer without an explicitly justified layout change. A single API invocation is not evidence of one PTO instruction or an efficient hardware transfer.

For a ready record with fan-out, bind all destinations of the same source interval in one transfer Plan, or at least keep each source's complete fan-out in one Plan. In the current `tensor_transfer.prepare`, publication reuse is keyed by `(source.child, source.core, source.address.base, source.nbytes)` within that Plan. Same-Device and same-domain peer-Device consumers read actual source SRAM; only consumers without native SRAM visibility may require an explicitly supported GM publication. Preserve every replica, target layout and ordered target mapping. Each launch publishes that batch's current data; matching an old source address must never suppress a later batch's publication. Retain producer completion before publication, publication before consumption, and all-consumer completion before source or GM reuse. Prepare bindings before the Worker becomes busy and keep payload movement on the device.

The fixed kernel-lib revision `905c503cf3446ca451de3b11add676dc61c4757e` supplies a concrete review case. K's `models/dsv41/operators/k/pipeline.cpp::publish_records` directly writes target SRAM words and scales. C2 Index QW's `models/dsv41/operators/c2_index_qw/prepare.cpp::publish` calls source common `index_cache_tile::publish_key_bytes` and directly writes scales. Neither cache-publication path defines the migrated `peer_write` protocol or its per-target GM slots. K's separate postprocess `kernel.cpp` already demonstrates `VecTileM32` PTO copies of a completed record's 64-byte codes and 4-byte scales into local outputs; this is a copy/layout reference, not an existing remote-cache distribution phase.

For the K/C2 peer-write adaptation, prefer the following complete-record plan when consumers require the cache only after producer completion:

1. Retain projection, reduction order, normalization, RoPE, quantization, record layout, compute PE ownership and required Block/Group synchronization. Obtain real producer SRAM Endpoints, with one bounded 68-byte record per output row; do not download and re-upload records through the Host.
2. Reuse `common/index_cache_binding.py::index_target_spans` for ordered split codes, split scales, combined codes and combined scales. For each row, reuse source slices `[0,64)` and `[64,68)` for every owner's respective 64/4/64/4-byte target spans, and pass their complete edge list to `tensor_transfer.prepare`. Any new binding helper is thin metadata construction in this existing common module, not a duplicate copy algorithm or a generic operator engine. An individual PE's 16 code bytes and one scale byte are discontiguous in the source record; do not copy them as a contiguous 17-byte range.
3. Connect compute completion to the common transfer Plan and expose all target-consumer completions as the operator's cache-ready boundary. Preserve optional modes, including C2's Key-preparation enable flag independently of the removed write-table implementation. Update native Tensor/scalar ABI, registrations, final handles and GM cursors together, including the `li_frontend` and L2 callers and related whole-operator case adapters. Removing an in-core publication loop in favor of a common transfer phase is an explicit boundary change: document its source function mapping, ordering, parallelism and lifetimes rather than claiming an unchanged entry or silently moving private mathematics into common.
4. Remove unused `peer_write` descriptors, per-value store calls and dedicated writeback implementation only after all consumers use the shared transport. A specialized path needs a demonstrated missing capability in the existing bounded-range interfaces; a different helper name is insufficient justification. Keep ordinary native SRAM access and do not introduce unsupported cross-domain SRAM access or a new GM protocol in an operator.

In the earlier GM-fallback L2 placement, four record producers occupy four Devices and eight cache replicas occupy child 0. Deduplicated foreign publication payload is `3 * (64 + 4) = 204` bytes across six source intervals, instead of the per-target `3 * 8 * (64 + 4 + 64 + 4) = 3264` bytes. Six 64-byte-aligned payload slots reserve 384 bytes; diagnostic metadata is separate. All final replica/layout writes remain `4 * 8 * 136 = 4352` bytes, including 3264 foreign-consumption bytes. These are historical fallback payload counts, not current same-domain publication requirements or measured bandwidth. With all four Devices natively SRAM-visible, GM publication payload is zero while all 4352 target bytes and their ownership remain required. Count alignment and diagnostic storage separately.

Inspect the reused copy primitive as well: current `peer::copy_bytes` uses an explicit `RowMajor 1x128` byte Tile with valid-column bounds, not the deleted scalar writer's `1x1` Tile. Current four-PE splitting of a four-byte scale span still moves one valid byte per PE. Removing `1x1` copies does not establish that all RowMajor layouts or all small operations disappeared. A separate short-span optimization must preserve ownership/bounds or document an authorized change and revalidate affected consumers.

The handoff must require original full-size precision, exact code/scale and complete-replica checks, untouched neighboring cache bytes, actual SRAM/GM routing, publication cardinality/payload, page-crossing and 68-byte-stride boundaries, and repeated-batch reuse. Preserve golden mathematics and thresholds. Review the actual transfer/dispatch count and diagnostic allocation as well as payload deduplication; additional small tasks can offset a reduction in GM publication bytes. Compilation or historical results do not validate the changed phases.

## Event completion versus data lifetime

Each PE has two request slots. Keep no more than two outstanding events per PE, observe completion with `dma_wait`/`dma_test`, and `dma_release` the completed event. Releasing a request slot is **not** permission to overwrite data still needed by another consumer.

An optional aligned `notify_address` lies in the issuing device's application sync SRAM. DMA completion release-publishes the value; consumers acquire-observe it. Each Device owns its sync SRAM. Same-domain peers can address admitted Kernel Sync words, but DMA notifications still belong to the issuer; an address alone does not define a cross-Device barrier. Calendar/DMA runtime reserve pages remain private. Initialize state before use and prevent stale generation values from satisfying later waits.

## Supported inter-reticle protocol

Prefer an independent-axis partition when the invocation permits it, without changing source collective mathematics, replicas or original slicing. Otherwise preserve the original ordered payload loop and resolve each source independently in common.

1. Establish producer readiness using task dependencies, an explicitly admitted same-domain Group, or a generation-safe ready/ack protocol over admitted Kernel Sync words. Never assume a local Group includes another Device.
2. Same-domain consumers read the actual producer SRAM directly. A source without native SRAM visibility needs an explicitly supported GM grant and publication; the source and mapping lifetimes are separate.
3. Retain all consumer completions before reusing SRAM, and all granted readers before reusing a GM publication. A released DMA event slot does not release payload storage.
4. A physical-foreign observation is not a GM observation. Check the actual address and endpoint visibility, report same-Device SRAM, same-domain peer-Device SRAM and admitted cross-domain GM separately, and do not invent positive GM traffic for an unexercised path.

Shared GM does not automatically join barriers. Each Device has 16 local Group slots per 36 Cores and eight cross-region slots. The shared-domain tests reserve matching slots on participating Devices. Cross-domain Groups and DMA from foreign GM grants remain unsupported. Same-domain application SRAM is an admitted DMA source, with the destination restricted to the issuing Core and notification restricted to its Device's application sync SRAM. Keep original PTO peer reads and collective calls; this source extension does not justify rewriting them as DMA. `submit_next_level_group` establishes joint admission/completion identity, distinct from an in-kernel Group; do not put completion dependencies between kernels that must rendezvous concurrently.

C++ orchestration may bind a Kernel Sync scalar address through `rt_wse_kernel_sync_address(physical_device, byte_offset, word_bytes)`. It validates the actual native domain, range, alignment and supported 1/2/4/8-byte access. `shared_sync/program.py` prepares complete inputs and one root; its C++ orchestration places producer/consumer Cores, and the kernel demonstrates two ready/ack rounds plus repeated-binding reuse. Startup and each new protocol must reject stale generation values; don't clear words while peers still use them.

The current DMA engine uses a simulator thread per Core for functional copying; this transport does not establish hardware bandwidth or cycle-accurate WSE performance.

## Relative transfer descriptors

When a native bridge uses relative offsets, check `offset <= extent && bytes <= extent - offset`; adding two unsigned values before comparing can wrap. Validate positive lengths, contiguous views, table alignment and every strided row. Keep transfer metadata separate from payload and preserve the ordinary backing-buffer ownership. A PE SRAM guard does not establish an arbitrary address is home GM: bind it using the device memory interface and let validation verify the actual DMA domain and issuing-Core destination.
