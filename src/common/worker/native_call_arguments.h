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

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "chip_run_args.h"
#include "utils/program_input_layout.h"
#include "utils/program_tensor_args.h"
#include "utils/retained_temp_transfer.h"

class RuntimeModule;

// Keep original spans for alias checks, dependency declarations and D2H. Only
// the upload source changes. A retry borrows the same immutable allocation.
struct NativeCallArguments {
    explicit NativeCallArguments(ChipRunArgs submitted) :
        args(std::move(submitted)) {}

    const ChipRunArgs args;
    // The lease's deleter is defined in the runtime DSO.
    std::shared_ptr<RuntimeModule> module;
    std::shared_ptr<void> storage;

    size_t prefilled_count{0};
    size_t copied_count{0};

    const void *const *program_inputs() const {
        if (!storage && !borrowed_inputs_) return nullptr;
        return extended_inputs_ ? extended_inputs_.get() : inline_inputs_.data();
    }

    template <class Allocate>
    void capture_inputs(
        const std::vector<ArgDirection> &signature, Allocate allocate, void *pool = nullptr, size_t pool_bytes = 0
    ) {
        using simpler::host_transfer::detail::CopySegment;
        // Validate every descriptor and writable alias before reading any source.
        // The runtime decides whether host orchestration can consume HOST/NONE.
        if (validate_entry_directions(args.tensors, args.count, signature) != 0)
            throw std::invalid_argument("Program tensor direction conflicts with callable signature");
        if (validate_program_tensor_transfers(args.tensors, args.count, true) != 0)
            throw std::invalid_argument("invalid Program tensor transfer");
        ProgramInputLayout layout;
        const auto start = reinterpret_cast<uintptr_t>(pool);
        const auto plan = args.input_pack_offset.value_or(-1);
        const bool shared = plan >= 0;
        const size_t begin = static_cast<size_t>(plan);
        if (plan < -1) throw std::invalid_argument("invalid Program input pack plan");
        if (shared && (!pool || begin >= pool_bytes || begin % RetainedTempBump::kAlignment))
            throw std::invalid_argument("invalid Program input pool offset");
        const void **inputs = inline_inputs_.data();
        for (int i = 0; i < args.count; ++i) {
            const auto &t = args.tensors[i];
            if (t.address_space != AddressSpace::HOST || t.transfer != TensorTransfer::H2D) continue;
            const size_t bytes = t.nbytes();
            if (t.direction() == ArgDirection::OUT || !bytes) continue;
            if (!t.buffer.addr) throw std::invalid_argument("HOST/H2D input has no source");
            const auto offset = layout.add(t.direction(), bytes);
            if (!offset) continue;
            if (layout.count == 1 && static_cast<size_t>(args.count) > inline_inputs_.size()) {
                extended_inputs_ = std::make_unique<const void *[]>(args.count);
                inputs = extended_inputs_.get();
            }
            inputs[i] = t.data_as<void>();
            // A ready INPUT already points at its final offset in this rank's
            // lease. Pending inputs and INOUTs still name the original buffer.
            const auto addr = reinterpret_cast<uintptr_t>(inputs[i]);
            if (pool && addr >= start && addr - start < pool_bytes) {
                if (!shared || t.direction() != ArgDirection::IN || addr - start != begin + *offset)
                    throw std::invalid_argument("inconsistent Program input pool layout");
                ++prefilled_count;
            }
        }
        if (!layout.count) return;
        if (shared && (!layout.fits_shared() || layout.span() > pool_bytes - begin))
            throw std::invalid_argument("Program input pack exceeds pool");
        if (args.input_pack_offset && !shared) {
            // No range was reserved. Bind directly from the original or
            // compact sources without copying a parent snapshot twice.
            std::fill_n(inputs, args.count, nullptr);
            borrowed_inputs_ = true;
            return;
        }
        auto *base = shared ? static_cast<uint8_t *>(pool) + begin : nullptr;
        if (!shared) {
            storage = allocate(layout.allocation_bytes());
            if (!storage) throw std::bad_alloc();
            base = static_cast<uint8_t *>(storage.get());
        }
        auto cursor = layout.cursor();
        std::vector<CopySegment> segments;
        const bool parallel =
            !shared && layout.count > 1 && layout.payload >= simpler::host_transfer::kParallelCopyMinBytes;
        if (parallel) segments.reserve(layout.count);
        for (int i = 0; i < args.count; ++i) {
            if (!inputs[i]) continue;
            const auto &t = args.tensors[i];
            const size_t bytes = t.nbytes();
            const auto offset = cursor.take(t.direction(), bytes);
            auto *dst = base + offset;
            const auto *src = static_cast<const uint8_t *>(inputs[i]);
            inputs[i] = dst;
            const size_t stride = RetainedTempBump::align_up(bytes);
            if (src != dst) {
                if (parallel) segments.push_back({dst, src, bytes});
                else std::memcpy(dst, src, bytes);
                if (offset + stride < layout.span()) std::memset(dst + bytes, 0, stride - bytes);
                ++copied_count;
            }
        }
        if (parallel)
            simpler::host_transfer::detail::parallel_copy_segments(segments.data(), segments.size(), layout.payload);
        borrowed_inputs_ = shared;
    }

private:
    // The submitting task owns shared and compact input snapshots through
    // completion. Neither form owns private storage in the receiving worker.
    bool borrowed_inputs_{false};
    // Avoid a separate pointer table allocation for short argument lists.
    std::array<const void *, 8> inline_inputs_{};
    std::unique_ptr<const void *[]> extended_inputs_;
};
