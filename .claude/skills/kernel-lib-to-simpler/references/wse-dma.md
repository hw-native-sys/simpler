# WSE DMA and producer/consumer contract

Read these in the selected Simpler checkout, because the implementation is the authority:

- `src/wse/docs/sram.md` — memory domains, application and reserved windows, capture/replay.
- `src/wse/platform/include/wse/dma.h` and `dma_types.h` — event and transfer ABI.
- `tests/st/wse/host_build_graph/dma/kernels/exchange.cpp` and `kernels/orchestration.cpp` — same-device SRAM exchange and completion notifications.
- `tests/st/wse/host_build_graph/shared_gm/kernels/prefetch_kv.cpp` and `test_shared_gm.py` — home-GM DMA and shared-domain behavior.

## Addresses and domains

Use physical `device_id` for reticle identity, Core ID within that device, and child `worker_id` only for its index in the parent's configured list. A Core's private data belongs in its own application SRAM; the runtime/kernel/calendar reserved regions are not allocation space.

For the current interface, `wse::dma_submit(args, transfer)` accepts **home GM or another Core's application SRAM in the same device** as source. The destination must be the issuing Core's application SRAM. Home GM is shared among devices 0–3 in one L3 Worker. Mapped peer GM can be read by supported PTO TLOAD paths but cannot be a DMA source. Another reticle's SRAM cannot be read by this DMA interface. These runtime capabilities do not authorize operator-local cross-Device communication protocols; migration uses the common TSTORE/TLOAD fallback below.

Use the actual `DmaTransfer` fields: destination, source, rows, row bytes, source stride, destination stride, optional notification address/value. Establish tensor extents, stride units and every accessed row's bounds; a contiguous transfer does not prove a strided one is valid.

## Common transport boundary

Search `operators/common/` before adding an access or collective helper. Reuse a matching implementation; otherwise derive the smallest native adaptation from the selected kernel-lib revision and its locked platform helpers. Model the cross-Device access interface on same-Device cross-Core access: describe physical Device/Core endpoints, tensor/view identity, offsets, shape, dtype and strides without requiring an operator to know the backing transport.

Current Simpler cannot directly map another Device's SRAM. Implement cross-reticle access inside common using a declared shared-home-GM region: the producer helper publishes the required data with PTO `TSTORE`, and the consumer helper reads it with PTO `TLOAD`. The access helper owns GM slot/address calculations, any layout packing and the readiness/consumption/reuse protocol. Do not return an unsupported remote-SRAM pointer or claim that this fallback is native cross-Device access.

Collective helpers such as `exchange::` and `allreduce::` build on this common access interface and preserve the original kernel-lib algorithm, ordered membership, rank/chunk iteration, rounding and required replicas. Operator kernels only call these interfaces; they must not implement GM publication/readback loops, GM-based reduction/gather or a separate GM/DMA communication protocol. Keep the original computational call sites recognizable. Native orchestration may bind opaque transport storage and schedule required common phases through completion dependencies, but it must not duplicate the payload algorithm. Future native cross-Device support should replace the common transport implementation without rewriting each operator.

## Event completion versus data lifetime

Each PE has two request slots. Keep no more than two outstanding events per PE, observe completion with `dma_wait`/`dma_test`, and `dma_release` the completed event. Releasing a request slot is **not** permission to overwrite data still needed by another consumer.

An optional aligned `notify_address` lies in the issuing device's application sync SRAM. DMA completion release-publishes the value; consumers acquire-observe it. Devices have independent sync SRAM, so this is a device-local notification, never a cross-reticle barrier. Initialize state before use and prevent stale generation values from satisfying later waits.

## Supported inter-reticle protocol

Prefer an independent-axis partition that keeps each collective within one Device when the invocation permits it. When cross-Device communication is required, the common access/collective implementation owns the following protocol; [native in-kernel groups](wse-groups.md) remain Device-local:

1. The producer helper publishes the declared shared-GM slice with PTO TSTORE and drains relevant PTO operations. Preserve required local Block/Group readiness boundaries.
2. For a real cross-Device edge, producer-dispatch completion establishes readiness before orchestration releases the consumer phase. A local Group or notification cannot establish readiness on another Device.
3. The consumer helper uses PTO TLOAD from the published GM slice, retaining original rank order, conversions, chunk ownership and required result replicas. Operators only invoke the access or collective helper.
4. Complete all relevant consumer reads before acknowledging and reusing producer storage. Keep generation-specific readiness and acknowledgement inside the common protocol. Complete a grouped invocation before reusing any leased local system IDs.

Shared home GM does not merge Device-local barriers: Group ID0 on Device0 and Group ID0 on Device1 remain unrelated. Native DMA remains available for supported same-Device/local staging uses, with the event-lifetime rules above; it is not the prescribed cross-reticle access implementation and must not leak a GM protocol into operators.

`submit_next_level_group` is a Host grouped invocation/completion node, distinct from `wse::Group` and local `BlockGroup`. It carries the common identity for submission admission, not payload movement, automatic alias inference or an inter-Device kernel barrier. Never put completion dependencies between members that must rendezvous in the same local Group, or use device-local sync SRAM as a system barrier. Preserve original in-entry barriers when their participants are co-located. If required inter-Device communication prevents that mapping, document the necessary entry/phase changes and establish semantic equivalence rather than claiming an unchanged in-entry barrier.

The current DMA engine uses a simulator thread per Core for functional copying; this transport does not establish hardware bandwidth or cycle-accurate WSE performance.

## Relative transfer descriptors

When a native bridge uses relative offsets, check `offset <= extent && bytes <= extent - offset`; adding two unsigned values before comparing can wrap. Validate positive lengths, contiguous views, table alignment and every strided row. Keep transfer metadata separate from payload and preserve the ordinary backing-buffer ownership. A PE SRAM guard does not establish an arbitrary address is home GM: bind it using the device memory interface and let validation verify the actual DMA domain and issuing-Core destination.
