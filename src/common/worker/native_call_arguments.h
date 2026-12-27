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

#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "chip_run_args.h"
#include "task_interface/program_input.h"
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

    const void *const *program_inputs() const {
        if (!storage) return nullptr;
        return extended_inputs_ ? extended_inputs_.get() : inline_inputs_.data();
    }

    template <class Allocate>
    void capture_inputs(const std::vector<ArgDirection> &signature, Allocate allocate) {
        using simpler::host_transfer::detail::CopySegment;
        // Validate every descriptor and writable alias before reading any source.
        // The runtime decides whether host orchestration can consume HOST/NONE.
        if (validate_entry_directions(args.tensors, args.count, signature) != 0)
            throw std::invalid_argument("Program tensor direction conflicts with callable signature");
        if (validate_program_tensor_transfers(args.tensors, args.count, true) != 0)
            throw std::invalid_argument("invalid Program tensor transfer");
        // Match the device's aligned IN and INOUT bands. The entry count and
        // per-tensor limit also bound the total size of one packed allocation.
        size_t read_only = 0;
        size_t span = 0;
        size_t payload = 0;
        int count = 0;
        const void **inputs = inline_inputs_.data();
        for (int i = 0; i < args.count; ++i) {
            const auto &t = args.tensors[i];
            if (t.address_space != AddressSpace::HOST || t.transfer != TensorTransfer::H2D) continue;
            const size_t bytes = t.nbytes();
            if (t.direction() == ArgDirection::OUT || !bytes) continue;
            if (!t.buffer.addr) throw std::invalid_argument("HOST/H2D input has no source");
            if (bytes > kProgramInputMaxTensorBytes) continue;
            if (!count && static_cast<size_t>(args.count) > inline_inputs_.size()) {
                extended_inputs_ = std::make_unique<const void *[]>(args.count);
                inputs = extended_inputs_.get();
            }
            inputs[i] = t.data_as<void>();
            const auto aligned = RetainedTempBump::align_up(bytes);
            if (t.direction() == ArgDirection::IN) read_only += aligned;
            span += aligned;
            payload += bytes;
            ++count;
        }
        if (!count) return;
        storage = allocate(count == 1 ? payload : span);
        if (!storage) throw std::bad_alloc();
        auto *base = static_cast<uint8_t *>(storage.get());
        size_t in_offset = 0, inout_offset = read_only;
        std::vector<CopySegment> segments;
        const bool parallel = count > 1 && payload >= simpler::host_transfer::kParallelCopyMinBytes;
        if (parallel) segments.reserve(count);
        for (int i = 0; i < args.count; ++i) {
            if (!inputs[i]) continue;
            const auto &t = args.tensors[i];
            const size_t bytes = t.nbytes();
            auto &offset = t.direction() == ArgDirection::IN ? in_offset : inout_offset;
            auto *dst = base + offset;
            const auto *src = static_cast<const uint8_t *>(inputs[i]);
            inputs[i] = dst;
            if (parallel) segments.push_back({dst, src, bytes});
            else std::memcpy(dst, src, bytes);
            const size_t stride = RetainedTempBump::align_up(bytes);
            if (offset + stride < span) std::memset(dst + bytes, 0, stride - bytes);
            offset += stride;
        }
        if (parallel) simpler::host_transfer::detail::parallel_copy_segments(segments.data(), segments.size(), payload);
    }

private:
    // Avoid a separate pointer table allocation for short argument lists.
    std::array<const void *, 8> inline_inputs_{};
    std::unique_ptr<const void *[]> extended_inputs_;
};
