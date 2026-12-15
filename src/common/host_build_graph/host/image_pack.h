/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once

#include <cstring>

#include "assert_compat.h"
#include "host_build_graph/host/image_layout.h"
#include "host_build_graph/shared_memory.h"
#include "host_build_graph/tensor.h"

namespace sm_layout {

// Where the graph heap ended up, for the image's heap addresses.
//
// The orchestrator allocates the heap out of the HEAP_VIRTUAL_BASE window,
// because the heap's device region is committed only after orchestration, from
// the byte count orchestration turned out to need. `real_base` is that region's
// device base and `used_bytes` is what the allocator handed out, so the window
// actually in play is [HEAP_VIRTUAL_BASE, HEAP_VIRTUAL_BASE + used_bytes].
struct HeapRebase {
    uint64_t real_base;
    uint64_t used_bytes;
};

// Translate one address the image carries. Anything below HEAP_VIRTUAL_BASE is a
// real device address the caller owns — a boundary tensor, or an unset field left
// at 0 — and is returned untouched. At or above it, the address came from the
// graph heap, and the committed-heap bound below rejects an address past what the
// bind actually allocated.
//
// A recording's own addresses are small integers and would pass through the first
// branch untranslated, so this function cannot be what keeps them out of the image. The
// owner test in the restack's tensor walk is.
inline uint64_t rebased_heap_addr(uint64_t addr, const HeapRebase &rebase) noexcept {
    if (addr < HEAP_VIRTUAL_BASE) {
        return addr;
    }
    const uint64_t offset = addr - HEAP_VIRTUAL_BASE;
    always_assert(offset <= rebase.used_bytes && "image address is outside the committed graph heap");
    return rebase.real_base + offset;
}

// Only global tasks or external buffers can own a live argument. A recording's
// virtual addresses must be relocated before its tensors reach this pool.
inline void pack_tensor_pool(
    const simpler::hbg::Tensor *src, simpler::hbg::KernelTensorData *dst, uint64_t count, const HeapRebase &heap
) {
    for (uint64_t i = 0; i < count; ++i) {
        const TaskId owner = src[i].owner_task_id;
        always_assert(!owner.is_valid() || owner.is_global());
        simpler::hbg::pack_kernel_tensor(src[i], dst[i]);
        dst[i].buffer.addr = rebased_heap_addr(src[i].buffer.addr, heap);
    }
}

// Restack the live prefix of every segment from the mirror the
// orchestrator wrote into an image dimensioned for what this bind holds, where the
// prefixes are contiguous and can travel as one copy.
//
// `out_base` must be CHIP_ALIGN_SIZE-aligned and hold
// `image_segment_offsets(used).end` bytes. Returns that byte count.
//
// Three things the restack has to fix up, all because the image is not the mirror:
//
//   - the task header's segment pointers name the mirror's arrays, so they leave as
//     null rather than carrying host addresses into device memory (the device
//     resolves them in attach_populated);
//   - a payload names its three argument regions by a delta from the naming field's
//     own address; the restack changed those distances, so every one is re-taken
//     against the image. A region keeps its position within its pool, so the re-take
//     is the same arithmetic with the image's bases. A task's own three records need
//     no such re-take: they share one ChipTaskStorage, so their distances are that
//     type's layout and the change of pitch cannot reach them;
//   - every heap address the orchestrator wrote is in the HEAP_VIRTUAL_BASE window,
//     so `rebase` moves it onto the device region committed after orchestration.
//     Three fields carry one: a descriptor's packed buffer bounds (read on the
//     device by the Graph expansion in graph_execution.cpp), a payload's dispatch
//     predicate (dereferenced by the scheduler), and a tensor argument's buffer
//     address — the last one per task, in one walk: every task kind holds its
//     arguments as simpler::hbg::Tensors, an outer GRAPH task's boundaries included.
//
// Those three are the whole surface: a heap address that reached the device through
// an untyped channel would not be moved, and the scalar pool cannot be swept for
// one, because a scalar's value is arbitrary and a quarter of the 64-bit range
// falls inside the window. Orchestration must therefore pass a runtime-created
// buffer as the tensor it got back, never as a scalar carrying its address.
inline uint64_t compact_live_image(
    const char *mirror_base, uint64_t max_tasks, const BindUsage &used, const HeapRebase &rebase, char *out_base
) noexcept {
    // The mirror is dimensioned for the worst case, so a live count or a cursor past
    // it reads beyond the segment it is copying from and ships a corrupt image.
    // attach_populated tests the slot bound again on the device side.
    const ImageExtents mirror = mirror_extents(max_tasks);
    always_assert(used.submitted_tasks <= mirror.slots);
    always_assert(used.fanin_elems <= mirror.fanin_elems);
    always_assert(used.tensor_elems <= mirror.tensor_elems);
    always_assert(used.scalar_elems <= mirror.scalar_elems);
    const SegmentOffsets from = segment_offsets(mirror);
    const SegmentOffsets to = image_segment_offsets(used);

    // The header and the storage offset are pitch-independent, so the header
    // lands where it already was.
    std::memcpy(out_base, mirror_base, to.storage);
    auto &out_tasks = reinterpret_cast<SharedMemoryHeader *>(out_base)->tasks;
    out_tasks.initial_storage = nullptr;
    out_tasks.task_storage = nullptr;
    out_tasks.task_states = nullptr;

    const uint64_t nt = used.submitted_tasks;
    // One copy for all three of a task's records: ChipTaskStorage is fixed-size, so
    // the mirror and the image share a stride. Each pool is likewise one copy of its
    // own prefix.
    std::memcpy(out_base + to.storage, mirror_base + from.storage, nt * sizeof(ChipTaskStorage));
    std::memcpy(out_base + to.task_states, mirror_base + from.task_states, nt * sizeof(std::atomic<ChipTaskState>));
    std::memcpy(out_base + to.fanin_pool, mirror_base + from.fanin_pool, used.fanin_elems * sizeof(int32_t));
    std::memcpy(out_base + to.scalar_pool, mirror_base + from.scalar_pool, used.scalar_elems * sizeof(uint64_t));

    auto *out_storage = reinterpret_cast<ChipTaskStorage *>(out_base + to.storage);
    const auto *mirror_storage = reinterpret_cast<const ChipTaskStorage *>(mirror_base + from.storage);
    auto *out_fanin = reinterpret_cast<int32_t *>(out_base + to.fanin_pool);
    auto *out_tensors = reinterpret_cast<simpler::hbg::KernelTensorData *>(out_base + to.tensor_pool);
    auto *out_scalars = reinterpret_cast<uint64_t *>(out_base + to.scalar_pool);
    const auto *mirror_fanin = reinterpret_cast<const int32_t *>(mirror_base + from.fanin_pool);
    const auto *mirror_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(mirror_base + from.tensor_pool);
    const auto *mirror_scalars = reinterpret_cast<const uint64_t *>(mirror_base + from.scalar_pool);
    pack_tensor_pool(mirror_tensors, out_tensors, used.tensor_elems, rebase);
    // An unbound region stays unbound: a sub-task's payload never gets a fanin
    // region, and its count is 0, so no consumer resolves it. A bound one is inside
    // its own mirror pool by construction — the only binder is a bump cursor on that
    // pool — and the translation below depends on it, so it is asserted rather than
    // re-derived.
    for (uint64_t i = 0; i < nt; ++i) {
        ChipTaskStorage &out_entry = out_storage[i];
        TaskPayload &out_payload = out_entry.payload;
        const TaskPayload &src = mirror_storage[i].payload;
        const simpler::hbg::Tensor *src_tensors = src.tensor_data();
        const uint64_t *src_scalars = src.scalar_data();
        const int32_t *src_fanin = src.fanin_data();
        debug_assert(
            src_tensors == nullptr ||
            (src_tensors >= mirror_tensors && src_tensors <= mirror_tensors + used.tensor_elems)
        );
        debug_assert(
            src_scalars == nullptr ||
            (src_scalars >= mirror_scalars && src_scalars <= mirror_scalars + used.scalar_elems)
        );
        debug_assert(
            src_fanin == nullptr || (src_fanin >= mirror_fanin && src_fanin <= mirror_fanin + used.fanin_elems)
        );
        out_payload.bind_regions(
            src_tensors == nullptr ? nullptr : out_tensors + (src_tensors - mirror_tensors),
            src_scalars == nullptr ? nullptr : out_scalars + (src_scalars - mirror_scalars),
            src_fanin == nullptr ? nullptr : out_fanin + (src_fanin - mirror_fanin)
        );
        TaskDescriptor &out_task = out_entry.task;
        out_task.packed_buffer_base = reinterpret_cast<void *>(
            rebased_heap_addr(reinterpret_cast<uint64_t>(out_task.packed_buffer_base), rebase)
        );
        out_task.packed_buffer_end =
            reinterpret_cast<void *>(rebased_heap_addr(reinterpret_cast<uint64_t>(out_task.packed_buffer_end), rebase));
        out_payload.predicate.addr = rebased_heap_addr(out_payload.predicate.addr, rebase);
    }
    return to.end;
}

}  // namespace sm_layout
