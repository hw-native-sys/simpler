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
#include <functional>
#include <algorithm>
#include "orchestration_api.h"
#include "layout.h"
#include <array>
#include <vector>

namespace dsv41::qa_norm {

// ── Business Types ────────────────────

inline constexpr unsigned ReticleCount = 4;
inline constexpr unsigned LogicalCoresPerRegion = 30;
inline constexpr unsigned PhysicalCoresPerRegion = 36;

constexpr unsigned region_owner(unsigned region, unsigned local) { return region * LogicalCoresPerRegion + local; }

constexpr unsigned interleaved_owner(unsigned rank) { return region_owner(rank % ReticleCount, rank / ReticleCount); }

constexpr unsigned physical_core_id(unsigned owner) {
    if (owner >= 120) throw std::invalid_argument("logical owner outside DSv4.1 range");
    return owner / LogicalCoresPerRegion * PhysicalCoresPerRegion + owner % LogicalCoresPerRegion;
}

inline constexpr unsigned PhysicalCoreBits = 8;
inline constexpr unsigned PhysicalCoreCount = 144;
inline constexpr unsigned CoresPerWord = sizeof(uint64_t);
constexpr unsigned core_words(unsigned count) { return (count + CoresPerWord - 1) / CoresPerWord; }

template <class Args>
inline unsigned physical_core_id(const Args &args, unsigned first_word, unsigned index, unsigned owner) {
    if (unsigned(args.scalar_count()) <= first_word + index / CoresPerWord) return physical_core_id(owner);
    const auto word = args.template scalar<uint64_t>(first_word + index / CoresPerWord);
    const auto core = static_cast<unsigned>((word >> (PhysicalCoreBits * (index % CoresPerWord))) & 0xffu);
    if (core >= PhysicalCoreCount) throw std::invalid_argument("physical Core outside DSv4.1 range");
    return core;
}
inline uint32_t frame_offset(
    uint64_t window, uint64_t capacity, uint64_t address, uint64_t size, uint32_t required, uint32_t alignment
) {
    if (size < required)
        throw std::invalid_argument(
            "Operator workspace too small: required " + std::to_string(required) + " bytes, available " +
            std::to_string(size) + " bytes"
        );
    if (!alignment || address < window || size > capacity || address - window > capacity - size ||
        address - window > UINT32_MAX - required || address % alignment || (address - window) % alignment)
        throw std::invalid_argument("Invalid collective frame extent or alignment");
    return static_cast<uint32_t>(address - window);
}

using Tasks = std::vector<TaskId>;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

struct Fields {
    std::array<Tensor, 80> packet;
    std::array<unsigned, 80> cores;
    unsigned count = 80;
    bool publish = false;
    unsigned kernel = 14;

    Tensor quantized(unsigned rank) const {
        if (rank >= count) throw std::invalid_argument("missing K14 rank");
        const unsigned start = publish ? qa_norm_layout::qr_bytes : 0;
        return packet[rank].slice(0, start, start + qa_norm_layout::packet_bytes);
    }
};

using Inputs = std::array<Tensor, 80>;
inline Tasks normalize(const Fields &, const Inputs &, const Inputs &, const Tasks &);
inline void decode_fields(const ChipTaskArgs &, Fields &, Inputs &, Inputs &, unsigned &, unsigned &);

// ── Business Orchestration ────────────
inline Tasks
orchestrate(const Groups &, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, const Tasks &ready = {}) {
    Fields fields;
    Inputs qa, gamma;
    decode_fields(root, fields, qa, gamma, tensor, scalar);
    return normalize(fields, qa, gamma, ready);
}

// ── Field Decoding ────────────────────
inline void
decode_fields(const ChipTaskArgs &args, Fields &f, Inputs &qa, Inputs &gamma, unsigned &tensor, unsigned &scalar) {
    if (args.scalar_count() < scalar + 2) throw std::invalid_argument("missing K14 dimensions");
    const unsigned tokens = args.scalar<unsigned>(scalar + 1);
    if (!tokens || tokens > 8 || args.scalar<unsigned>(scalar) > 1)
        throw std::invalid_argument("invalid K14 dimensions");
    f.count = 10 * tokens;
    f.publish = args.scalar<unsigned>(scalar);
    if (args.tensor_count() < tensor + 3 * f.count || args.scalar_count() < scalar + 2 + core_words(f.count))
        throw std::invalid_argument("invalid K14 columns");
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned r = 0; r < f.count; ++r) {
        const auto c = f.cores[r] = physical_core_id(args, scalar + 2, r, interleaved_owner(r));
        if (seen[c]) throw std::invalid_argument("duplicate K14 owner");
        seen[c] = true;
        f.packet[r] = args.tensor(tensor + r).ref();
        qa[r] = args.tensor(tensor + f.count + r).ref();
        gamma[r] = args.tensor(tensor + 2 * f.count + r).ref();
    }
    tensor += 3 * f.count;
    scalar += 2 + core_words(f.count);
}

// ── Leaf Tasks ────────────────────────

// MLA orders K14 after HC projection and before QR delivery. Each of the 80 ranks
// reads the projected QA frame and its local gamma lane and writes one 132-byte packet.
inline Tasks
normalize(const Fields &f, const std::array<Tensor, 80> &qa, const std::array<Tensor, 80> &gamma, const Tasks &deps) {
    std::vector<std::array<Tensor, 3>> views(f.count);
    std::vector<CoreTaskArgs> blocks(f.count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < f.count; ++rank) {
        auto &v = views[rank];
        v = {qa[rank], f.packet[rank], gamma[rank]};
        const auto win = rt_wse_local_sram(f.cores[rank]);
        const auto local = [&](const Tensor &t, unsigned bytes) {
            if (!t.is_contiguous || t.nbytes() != bytes) throw std::invalid_argument("invalid K14 operand");
            frame_offset(
                win.base, win.bytes, t.buffer.addr + t.start_offset * get_element_size(t.dtype), bytes, bytes, 1
            );
        };
        local(v[0], 20480);
        local(v[1], qa_norm_layout::result_bytes(f.publish));
        local(v[2], qa_norm_layout::gamma_bytes);
        // The enclosing graph carries both dependencies across these sliced views.
        for (auto &x : v)
            x.manual_dep = true;
        blocks[rank].add_input(v[0]);
        blocks[rank].add_output(v[1]);
        blocks[rank].add_input(v[2]);
        blocks[rank].add_scalar(rank, unsigned(f.publish));
        launch.placement.emplace_back(f.cores[rank]);
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(f.count);
    invocation.set_dependencies(deps.data(), deps.size());
    auto task = rt_submit_wse_task(f.kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit qa_norm task");
    return {task.task_id()};
}
}  // namespace dsv41::qa_norm
