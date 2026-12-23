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
#include <wse/collective_requirements.h>
#include <cstring>
#include <tuple>

namespace dsv41::hc_ffn {
#include "../../operators/hc_ffn/kernels/orchestration/layout.h"
}
namespace dsv41::wo_input {
#include "../../operators/wo_input/kernels/orchestration/layout.h"
}

namespace {
namespace hc = dsv41::hc_ffn::layout;
namespace wo = dsv41::wo_input::layout;

// One HC table set covers all four PE lanes. WO has two independent head groups per Device.
struct Plan {
    uint32_t frame_bytes, alignment, table_offset, table_bytes, mutable_begin, state_offset, group_count, ranks, lanes;
    wse::CollectiveBuffer (*buffer)(uint32_t, unsigned);
};
constexpr Plan hc_plan{hc::INPUTS, hc::ALIGNMENT, hc::TABLE, hc::LANES *hc::TABLE_STRIDE, hc::PARTIAL, hc::NOTIFY, 1,
                       hc::RANKS,  hc::LANES,     hc::buffer};
constexpr Plan wo_plan{wo::ARENA, wo::ALIGNMENT, wo::TABLE, wo::TABLE_STRIDE, wo::SCRATCH, wo::NOTIFY,
                       2,         wo::RANKS,     1,         wo::buffer};

struct Frame {
    uint64_t device, core, window_base, window_bytes, base, bytes;
    auto key() const { return std::tie(device, core); }
};

static_assert(sizeof(wse::CollectiveBuffer) == 8 * sizeof(uint32_t));
static_assert(sizeof(Frame) == 6 * sizeof(uint64_t));
}  // namespace

// Host deployment ABI. Only the frame extent and registration spans cross into Python.
extern "C" void query_workspace(bool hc_ffn, uint32_t *spec) {
    const auto &p = hc_ffn ? hc_plan : wo_plan;
    const uint32_t fields[]{p.frame_bytes,   p.alignment,    p.table_offset, p.table_bytes,
                            p.mutable_begin, p.state_offset, p.group_count};
    std::memcpy(spec, fields, sizeof(fields));
}

extern "C" const char *
prepare_workspace(bool hc_ffn, const Frame *frames, size_t count, uint8_t *out, size_t capacity) {
    const auto &p = hc_ffn ? hc_plan : wo_plan;
    if (count != p.ranks * p.group_count || capacity != p.table_bytes * p.group_count)
        return "Invalid collective frame or table count";
    for (size_t i = 0; i < count; ++i) {
        const auto &frame = frames[i];
        if (frame.base < frame.window_base || frame.bytes > frame.window_bytes)
            return "Invalid collective SRAM allocation";
        const auto offset = frame.base - frame.window_base;
        if (offset > frame.window_bytes - frame.bytes || frame.base % p.alignment)
            return "Invalid collective SRAM allocation";
        if (offset > UINT32_MAX - p.frame_bytes || offset % p.alignment || frame.bytes < p.frame_bytes)
            return "Invalid collective frame extent or alignment";
        if (!hc_ffn && frame.device != frames[0].device) return "WO head groups must share a Device";
        // Composition sorts all parent endpoints by physical Device, Core and PE.
        uint32_t parent = 0;
        for (size_t j = 0; j < count; ++j) {
            if (j != i && frames[j].key() == frame.key()) return "Duplicate collective Core";
            if (frames[j].key() < frame.key()) ++parent;
        }
        const auto rank = i % p.ranks;
        for (unsigned pe = 0; pe < p.lanes; ++pe) {
            const auto index = 4 * parent + pe;
            const auto buffer = p.buffer(static_cast<uint32_t>(offset), pe);
            if (!wse::detail::valid_buffers(buffer, offset + p.frame_bytes, false))
                return "Invalid collective buffer layout";
            auto *table = out + (i / p.ranks) * p.table_bytes + pe * (p.table_bytes / p.lanes);
            std::memcpy(table + rank * sizeof(index), &index, sizeof(index));
            std::memcpy(table + p.ranks * sizeof(index) + rank * sizeof(buffer), &buffer, sizeof(buffer));
        }
    }
    return nullptr;
}
