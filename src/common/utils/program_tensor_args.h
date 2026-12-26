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
#include <vector>

#include "common/entry_arg_limits.h"
#include "common/unified_log.h"
#include "task_interface/program_input.h"
#include "worker/runtime_c_api.h"

// The Worker and runtime use the same checks on the occupied descriptors.
// Worker admission reports failures to the caller. Only runtime binders
// link the platform log adapter and check platform-specific capacity.
template <bool LogErrors = false>
inline int
validate_entry_directions(const ChipTensor *tensors, int count, const ArgDirection *signature, int sig_count) {
    if (count < 0 || (count && !tensors)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (sig_count < 0 || (sig_count && !signature)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    for (int i = 0; i < count && i < sig_count; ++i) {
        const auto direction = tensors[i].direction();
        if (direction != ArgDirection::SCALAR && direction == signature[i]) continue;
        if constexpr (LogErrors) {
            LOG_ERROR(
                "bind: tensor %d direction %s conflicts with callable direction %s", i, arg_direction_name(direction),
                arg_direction_name(signature[i])
            );
        }
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    return 0;
}

template <bool LogErrors = false>
inline int validate_entry_directions(const ChipTensor *tensors, int count, const std::vector<ArgDirection> &signature) {
    return validate_entry_directions<LogErrors>(
        tensors, count, signature.empty() ? nullptr : signature.data(), static_cast<int>(signature.size())
    );
}

inline int validate_entry_directions(const PlatformChipArgs *args, const std::vector<ArgDirection> &signature) {
    // Missing storage is diagnosed by the runtime binder.
    if (!args) return 0;
    if (args->tensor_count() > EntryArgLimits::kMaxTensorArgs) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return validate_entry_directions<true>(args->tensor_data(), args->tensor_count(), signature);
}

// Whole-call preflight precedes binder allocation and copying. HBG can consume
// HOST/NONE locally; device orchestration cannot. HOST/H2D requires the layout
// the packed device allocation represents.
template <bool LogErrors = false>
inline int validate_program_tensor_transfers(const ChipTensor *tensors, int count, bool host_orchestration) {
    if (count < 0 || (count && !tensors)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    for (int i = 0; i < count; ++i) {
        const auto &t = tensors[i];
        const char *reason = tensor_transfer_error(t.address_space, t.transfer);
        int status = PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        if (t.direction() == ArgDirection::SCALAR) {
            reason = "tensor requires an invocation direction";
        } else if (t.transfer == TensorTransfer::MAP) {
            reason = "MAP requires Worker submission preparation";
            status = PTO_RUNTIME_ERR_UNSUPPORTED;
        }
        if (reason == nullptr && t.address_space == AddressSpace::HOST) {
            status = PTO_RUNTIME_ERR_UNSUPPORTED;
            if (t.transfer == TensorTransfer::NONE) {
                if (!host_orchestration) {
                    reason = "HOST/NONE requires host orchestration";
                }
            } else if (!program_h2d_range_valid(t)) {
                reason = "HOST/H2D view exceeds its backing or address range";
                status = PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            } else if (!t.is_contiguous() || t.start_offset != 0) {
                reason = "HOST/H2D requires contiguous strides and zero start_offset";
            }
        }
        if (reason == nullptr) continue;
        if constexpr (LogErrors) {
            LOG_ERROR(
                "bind: tensor %d address_space=%u transfer=%u: %s", i, static_cast<unsigned>(t.address_space),
                static_cast<unsigned>(t.transfer), reason
            );
        }
        return status;
    }
    // Independent device copies cannot preserve a writable source alias.
    struct H2dSpan {
        uint64_t start;
        uint64_t end;
        int index;
        bool is_writer;
    };
    constexpr size_t kInlineH2dSpans = 16;
    std::array<H2dSpan, kInlineH2dSpans> inline_spans{};
    std::vector<H2dSpan> heap_spans;
    size_t span_count = 0;
    for (int i = 0; i < count; ++i) {
        const auto &a = tensors[i];
        if (a.transfer != TensorTransfer::H2D || a.buffer.addr == 0) continue;
        const uint64_t bytes = a.nbytes();
        if (bytes == 0) continue;
        const H2dSpan span{a.buffer.addr, a.buffer.addr + bytes, i, a.direction() != ArgDirection::IN};
        if (heap_spans.empty()) {
            if (span_count < kInlineH2dSpans) {
                inline_spans[span_count++] = span;
                continue;
            }
            heap_spans.reserve(kInlineH2dSpans * 2);
            heap_spans.assign(inline_spans.begin(), inline_spans.end());
        }
        heap_spans.push_back(span);
        ++span_count;
    }
    if (span_count > 1) {
        H2dSpan *spans = heap_spans.empty() ? inline_spans.data() : heap_spans.data();
        std::sort(spans, spans + span_count, [](const H2dSpan &lhs, const H2dSpan &rhs) {
            if (lhs.start != rhs.start) return lhs.start < rhs.start;
            return lhs.index < rhs.index;
        });
        const H2dSpan *furthest = spans;
        const H2dSpan *furthest_writer = spans[0].is_writer ? spans : nullptr;
        for (size_t k = 1; k < span_count; ++k) {
            const H2dSpan &cur = spans[k];
            const auto *other = cur.is_writer ? furthest : furthest_writer;
            if (other && cur.start < other->end) {
                if constexpr (LogErrors) {
                    LOG_ERROR(
                        "bind: HOST/H2D arguments %d and %d overlap with a writer; use explicit device storage",
                        std::min(other->index, cur.index), std::max(other->index, cur.index)
                    );
                }
                return PTO_RUNTIME_ERR_UNSUPPORTED;
            }
            if (cur.end > furthest->end) furthest = &cur;
            if (cur.is_writer && (!furthest_writer || cur.end > furthest_writer->end)) furthest_writer = &cur;
        }
    }
    return 0;
}

inline int validate_program_tensor_transfers(const PlatformChipArgs *args, bool host_orchestration = false) {
    if (!args || args->tensor_count() > EntryArgLimits::kMaxTensorArgs) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return validate_program_tensor_transfers<true>(args->tensor_data(), args->tensor_count(), host_orchestration);
}

// Merge only adjacent slices of the same admission pack and device allocation.
// A gap, a change of arena or a borrowed source ends the synchronous transfer.
// Flush before Host orchestration can modify an alias or prepare can return.
template <class Api>
class ProgramInputCopies {
public:
    explicit ProgramInputCopies(const Api &api) :
        api_(api) {}

    int add(int index, void *dst, const void *host, size_t bytes, const void *arena = nullptr) {
        if (!bytes) return 0;
        const void *snapshot = api_.program_input(index);
        if (bytes_ && arena == arena_ && snapshot && bytes <= kProgramInputMaxSpanBytes - bytes_ &&
            reinterpret_cast<uintptr_t>(snapshot) == reinterpret_cast<uintptr_t>(src_) + bytes_ &&
            reinterpret_cast<uintptr_t>(dst) == reinterpret_cast<uintptr_t>(dst_) + bytes_) {
            bytes_ += bytes;
            return 0;
        }
        if (const int rc = flush(); rc != 0) return rc;
        if (!snapshot || bytes > kProgramInputMaxSpanBytes)
            return api_.copy_to_device(dst, snapshot ? snapshot : host, bytes);
        src_ = snapshot;
        dst_ = dst;
        bytes_ = bytes;
        arena_ = arena;
        return 0;
    }

    int flush() {
        if (!bytes_) return 0;
        const auto size = bytes_;
        bytes_ = 0;
        return api_.copy_to_device(dst_, src_, size);
    }

private:
    const Api &api_;
    const void *src_{};
    void *dst_{};
    size_t bytes_{};
    const void *arena_{};
};

// TMR stages the accepted input bytes after a successful bind. An invalid
// endpoint or a failed copy stops preparation before any work launches.
template <class RuntimeT, class Api>
int copy_in_host_inputs(const RuntimeT &runtime, const Api &api) {
    const auto &transfers = runtime.host_transfers();
    if (transfers.inputs.none()) return 0;
    const auto &args = *transfers.args;
    const auto &bound = runtime.get_orch_args();
    ProgramInputCopies copies(api);
    for (int i = 0; i < args.tensor_count(); ++i) {
        if (!transfers.inputs[i]) continue;
        const auto &host = args.tensor(i);
        void *dst = bound.tensor(i).template data_as<void>();
        if (!dst || !host.buffer.addr) return PTO_RUNTIME_ERR_INTERNAL;
        const int rc = copies.add(i, dst, host.template data_as<void>(), host.nbytes());
        if (rc != 0) return rc;
    }
    return copies.flush();
}

// The slot may already be serving a successor. Read each output from the
// original bound address, continuing after a failed copy to deliver the rest.
template <class RuntimeT, class Api>
int copy_back_host_outputs(const RuntimeT &runtime, const Api &api) {
    const auto &transfers = runtime.host_transfers();
    if (transfers.outputs.none()) return 0;
    const auto &args = *transfers.args;
    const auto &bound = runtime.get_orch_args();
    int rc = 0;
    for (int i = 0; i < args.tensor_count(); ++i) {
        if (!transfers.outputs[i]) continue;
        const auto &host = args.tensor(i);
        const int status = api.copy_from_device(
            host.template data_as<void>(), bound.tensor(i).template data_as<void>(), host.nbytes()
        );
        if (status != 0) {
            LOG_ERROR("Failed to copy tensor %d from device: %d", i, status);
            rc = status;
        }
    }
    return rc;
}
