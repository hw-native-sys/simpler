# WSE DMA and producer/consumer contract

Read these in the selected Simpler checkout, because the implementation is the authority:

- `src/wse/docs/sram.md` — memory domains, application and reserved windows, capture/replay.
- `src/wse/platform/include/wse/dma.h` and `dma_types.h` — event and transfer ABI.
- `tests/st/wse/host_build_graph/dma/kernels/exchange.cpp` and `kernels/orchestration.cpp` — same-device SRAM exchange and completion notifications.
- `tests/st/wse/host_build_graph/shared_gm/kernels/prefetch_kv.cpp` and `test_shared_gm.py` — home-GM DMA and shared-domain behavior.

## Addresses and domains

Use physical `device_id` for reticle identity, Core ID within that device, and child `worker_id` only for its index in the parent's configured list. A Core's private data belongs in its own application SRAM; the runtime/kernel/calendar reserved regions are not allocation space.

For the current interface, `wse::dma_submit(args, transfer)` accepts **home GM or another Core's application SRAM in the same device** as source. The destination must be the issuing Core's application SRAM. Home GM is shared among devices 0–3 in one L3 Worker, so it supports inter-reticle handoff followed by local DMA staging. Mapped peer GM can be read by supported PTO TLOAD paths but cannot be a DMA source. Another reticle's SRAM cannot be read by this DMA interface.

Use the actual `DmaTransfer` fields: destination, source, rows, row bytes, source stride, destination stride, optional notification address/value. Establish tensor extents, stride units and every accessed row's bounds; a contiguous transfer does not prove a strided one is valid.

## Event completion versus data lifetime

Each PE has two request slots. Keep no more than two outstanding events per PE, observe completion with `dma_wait`/`dma_test`, and `dma_release` the completed event. Releasing a request slot is **not** permission to overwrite data still needed by another consumer.

An optional aligned `notify_address` lies in the issuing device's application sync SRAM. DMA completion release-publishes the value; consumers acquire-observe it. Devices have independent sync SRAM, so this is a device-local notification, never a cross-reticle barrier. Initialize state before use and prevent stale generation values from satisfying later waits.

## Supported inter-reticle protocol

Prefer an independent-axis partition that keeps each collective within one Device. The following protocol uses [native in-kernel groups](wse-groups.md) for same-Device synchronization only:

1. Each producer writes its declared shared-GM slice, drains relevant PTO pipelines, and reaches the original lane/block readiness barrier inside the same kernel entry.
2. After group readiness, consumers explicitly DMA the necessary slices into their own Core-local staging and `dma_wait` before local calculation. Use supported TLOAD only where the original/native contract calls for it; group synchronization does not transfer payloads.
3. Preserve original rank order, BF16 conversion and result replicas. Consume communicated slices, then release completed event slots. Reach the original acknowledgement barrier after all relevant reads, before overwriting a producer region.
4. Complete the grouped invocation before reusing its leased system IDs for another invocation; retain generation-specific readiness and acknowledgement when the program reuses buffers.

For an actual inter-Device handoff, producers first publish to shared home GM and complete their producer dispatches. Explicit orchestration dependencies then release consumers, which DMA into their own Local SRAM and wait for DMA completion before reading. Wait for every consumer's completion before reusing producer storage. Maintain the original reduction order, conversions and required replicas across these phases. A barrier on Device0 cannot establish readiness on Device1, including when both use Group ID0.

`submit_next_level_group` is a Host grouped invocation/completion node, distinct from `wse::Group` and local `BlockGroup`. It carries the common identity for submission admission, not payload movement, automatic alias inference or an inter-Device kernel barrier. Never put completion dependencies between members that must rendezvous in the same local Group, or use device-local sync SRAM as a system barrier. Preserve original in-entry barriers when their participants are co-located. If required inter-Device communication prevents that mapping, document the necessary entry/phase changes and establish semantic equivalence rather than claiming an unchanged in-entry barrier.

The current DMA engine uses a simulator thread per Core for functional copying; this transport does not establish hardware bandwidth or cycle-accurate WSE performance.

## Relative transfer descriptors

When a native bridge uses relative offsets, check `offset <= extent && bytes <= extent - offset`; adding two unsigned values before comparing can wrap. Validate positive lengths, contiguous views, table alignment and every strided row. Keep transfer metadata separate from payload and preserve the ordinary backing-buffer ownership. A PE SRAM guard does not establish an arbitrary address is home GM: bind it using the device memory interface and let validation verify the actual DMA domain and issuing-Core destination.
