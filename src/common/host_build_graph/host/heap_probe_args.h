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
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "common/unified_log.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host_build_graph/runtime_types.h"
#include "task_interface/arg_direction.h"
#include "task_interface/task_args.h"
#include "utils/program_tensor_args.h"
#include "worker/runtime_c_api.h"

namespace simpler::hbg {

// Owns probe-local copies of writable HOST/NONE tensors so dry-run
// orchestration (including set_tensor_data) never mutates caller memory.
struct ProbeScratchStorage {
    std::vector<std::unique_ptr<uint8_t[]>> host_none_copies;
};

// Prepare device-space orchestration arguments for a host-only heap probe.
//
// Explicit HOST/NONE tensors are first validated against their original caller
// addresses (preserving exact bounds and overlap rejection); read-only IN views
// bind directly into `tensor_access`, while non-empty writable OUT/INOUT views
// bind against probe-owned scratch copies in `scratch` so `set_tensor_data`
// cannot mutate caller host memory.
//
// Caller DEVICE tensors with non-zero addresses keep their exact addresses
// (preserving any aliasing the caller supplied), while non-empty HOST/H2D
// tensors and non-empty zero-address shape-only DEVICE placeholders receive
// distinct, non-overlapping synthetic addresses strictly below HEAP_VIRTUAL_BASE
// without staging H2D copies or allocating device memory. Empty HOST/H2D
// tensors receive addr=0 to match real runtime binding.
inline int prepare_probe_device_args(
    const ChipStorageTaskArgs &orch_args, const ArgDirection *signature, int sig_count,
    ChipStorageTaskArgs &device_args, HostTensorAccessor &tensor_access, ProbeScratchStorage &scratch,
    bool require_device_signature = false
) {
    // Normalize transfer validation errors (e.g. MAP, strided/offset HOST/H2D,
    // or overlapping HOST/H2D writers) to INVALID_ARGUMENT so UNSUPPORTED stays
    // strictly reserved for runtimes that do not implement heap probing.
    if (validate_program_tensor_transfers(&orch_args, true, signature, sig_count) != 0) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }

    const int tensor_count = orch_args.tensor_count();
    const int scalar_count = orch_args.scalar_count();
    if (scalar_count < 0 || scalar_count > CHIP_MAX_SCALAR_ARGS) {
        LOG_ERROR("host-orch probe: invalid scalar_count %d", scalar_count);
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }

    constexpr uint64_t kSyntheticAlign = 4096ULL;
    constexpr uint64_t kSyntheticFloor = 0x100000000ULL;

    auto checked_tensor_extent = [](const ChipTensor &t, uint64_t *out_view_bytes, uint64_t *out_extent,
                                    bool *out_empty) -> bool {
        if (t.ndims == 0 || t.ndims > MAX_TENSOR_DIMS) return false;
        const uint64_t elem_size = get_element_size(t.dtype);
        if (elem_size == 0) return false;
        bool is_empty = false;
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (t.shapes[d] == 0) {
                is_empty = true;
                break;
            }
        }
        uint64_t view_bytes = 0;
        if (!is_empty) {
            uint64_t numel = 1;
            uint64_t last_offset = 0;
            for (uint32_t d = 0; d < t.ndims; ++d) {
                if (t.strides[d] == 0) return false;
                if (numel > UINT64_MAX / t.shapes[d]) return false;
                numel *= t.shapes[d];
                if (t.shapes[d] > 1) {
                    const uint64_t span = static_cast<uint64_t>(t.shapes[d] - 1);
                    if (span > UINT64_MAX / t.strides[d]) return false;
                    const uint64_t contrib = span * static_cast<uint64_t>(t.strides[d]);
                    if (contrib > UINT64_MAX - last_offset) return false;
                    last_offset += contrib;
                }
            }
            if (last_offset > UINT64_MAX - 1) return false;
            const uint64_t reach_elems = last_offset + 1;
            if (t.start_offset > UINT64_MAX - reach_elems) return false;
            const uint64_t total_elems = t.start_offset + reach_elems;
            if (total_elems > UINT64_MAX / elem_size) return false;
            view_bytes = total_elems * elem_size;
        } else {
            if (t.start_offset > UINT64_MAX / elem_size) return false;
            view_bytes = t.start_offset * elem_size;
        }
        *out_empty = is_empty;
        *out_view_bytes = view_bytes;
        *out_extent = std::max<uint64_t>(view_bytes, t.buffer.size);
        return true;
    };

    auto host_none_view_span = [](const ChipTensor &t, uint64_t *out_base, uint64_t *out_size, bool *out_empty) {
        const uint64_t elem = get_element_size(t.dtype);
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (t.shapes[d] == 0) {
                *out_empty = true;
                *out_base = 0;
                *out_size = 0;
                return;
            }
        }
        uint64_t extent_elems = 1;
        for (uint32_t d = 0; d < t.ndims; ++d) {
            extent_elems += static_cast<uint64_t>(t.shapes[d] - 1) * t.strides[d];
        }
        *out_empty = false;
        *out_base = t.buffer.addr + t.start_offset * elem;
        *out_size = extent_elems * elem;
    };

    // Pass 1: validate original HOST/NONE geometry + overlap on caller
    // addresses, enforce arch DEVICE signature coverage, and collect occupied
    // caller DEVICE intervals strictly below HEAP_VIRTUAL_BASE.
    HostTensorAccessor original_host_validator;
    std::vector<std::pair<uint64_t, uint64_t>> occupied;
    occupied.reserve(static_cast<size_t>(tensor_count));

    for (int i = 0; i < tensor_count; ++i) {
        const ChipTensor &t = orch_args.tensor(i);
        if (t.address_space == AddressSpace::HOST && t.transfer == TensorTransfer::NONE) {
            if (!original_host_validator.add(t, signature[i])) {
                LOG_ERROR("host-orch probe: invalid or overlapping HOST argument %d", i);
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            continue;
        }
        uint64_t view_bytes = 0;
        uint64_t extent = 0;
        bool is_empty = false;
        if (!checked_tensor_extent(t, &view_bytes, &extent, &is_empty)) {
            LOG_ERROR("host-orch probe: invalid tensor geometry on argument %d", i);
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        if (t.is_device_memory()) {
            if (require_device_signature && (signature == nullptr || i >= sig_count)) {
                LOG_ERROR(
                    "host-orch probe: device tensor %d has no entry in this callable's %d-entry signature", i, sig_count
                );
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            if (t.buffer.addr != 0) {
                if (t.buffer.size < view_bytes) {
                    LOG_ERROR(
                        "host-orch probe: caller DEVICE tensor %d view (%llu bytes) exceeds buffer.size (%llu bytes)",
                        i, static_cast<unsigned long long>(view_bytes), static_cast<unsigned long long>(t.buffer.size)
                    );
                    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                }
                if (t.buffer.addr >= HEAP_VIRTUAL_BASE || extent > HEAP_VIRTUAL_BASE - t.buffer.addr) {
                    LOG_ERROR("host-orch probe: caller DEVICE tensor %d reaches into the virtual heap window", i);
                    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                }
                const uint64_t end = t.buffer.addr + std::max<uint64_t>(extent, 1ULL);
                occupied.emplace_back(t.buffer.addr, end);
            }
        }
    }
    original_host_validator.close();

    std::sort(occupied.begin(), occupied.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    merged.reserve(occupied.size());
    for (const auto &interval : occupied) {
        if (!merged.empty() && interval.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, interval.second);
        } else {
            merged.push_back(interval);
        }
    }

    auto align_up_checked = [](uint64_t value, uint64_t *out) -> bool {
        if (value > HEAP_VIRTUAL_BASE - (kSyntheticAlign - 1)) return false;
        *out = (value + (kSyntheticAlign - 1)) & ~(kSyntheticAlign - 1);
        return *out <= HEAP_VIRTUAL_BASE;
    };

    auto alloc_synthetic = [&](uint64_t raw_bytes, uint64_t *out_addr) -> bool {
        const uint64_t needed = std::max<uint64_t>(raw_bytes, uint64_t{CHIP_ALIGN_SIZE});
        uint64_t span = 0;
        if (!align_up_checked(needed, &span) || span == 0) return false;

        // First try placing past every occupied range from kSyntheticFloor upward.
        uint64_t tail_start = kSyntheticFloor;
        if (!merged.empty() && merged.back().second > tail_start) {
            if (!align_up_checked(merged.back().second, &tail_start)) {
                tail_start = HEAP_VIRTUAL_BASE;
            }
        }
        if (tail_start < HEAP_VIRTUAL_BASE && span <= HEAP_VIRTUAL_BASE - tail_start) {
            *out_addr = tail_start;
            merged.emplace_back(tail_start, tail_start + span);
            return true;
        }

        // Fall back to searching aligned gaps strictly below HEAP_VIRTUAL_BASE.
        uint64_t gap_start = kSyntheticAlign;
        for (size_t idx = 0; idx < merged.size(); ++idx) {
            uint64_t cand = 0;
            if (align_up_checked(gap_start, &cand) && cand < merged[idx].first && span <= merged[idx].first - cand) {
                *out_addr = cand;
                merged.insert(merged.begin() + static_cast<ptrdiff_t>(idx), {cand, cand + span});
                return true;
            }
            gap_start = std::max(gap_start, merged[idx].second);
        }
        uint64_t cand = 0;
        if (align_up_checked(gap_start, &cand) && cand < HEAP_VIRTUAL_BASE && span <= HEAP_VIRTUAL_BASE - cand) {
            *out_addr = cand;
            merged.emplace_back(cand, cand + span);
            return true;
        }
        return false;
    };

    // Pass 2: materialize probe-safe device_args and tensor_access.
    device_args.clear();
    scratch.host_none_copies.clear();
    for (int i = 0; i < tensor_count; ++i) {
        ChipTensor t = orch_args.tensor(i);

        if (t.is_device_memory()) {
            uint64_t view_bytes = 0;
            uint64_t extent = 0;
            bool is_empty = false;
            if (!checked_tensor_extent(t, &view_bytes, &extent, &is_empty)) {
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            if (t.buffer.addr == 0) {
                if (!is_empty && extent > 0) {
                    uint64_t synth = 0;
                    if (!alloc_synthetic(extent, &synth)) {
                        LOG_ERROR("host-orch probe: failed to place placeholder DEVICE tensor %d", i);
                        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                    }
                    t.buffer.addr = synth;
                }
                if (t.buffer.size < extent) t.buffer.size = extent;
            }
            device_args.add_tensor(t);
            continue;
        }

        if (t.transfer == TensorTransfer::NONE) {
            const ArgDirection dir = signature[i];
            uint64_t base = 0;
            uint64_t span_bytes = 0;
            bool is_empty = false;
            host_none_view_span(t, &base, &span_bytes, &is_empty);
            if (!is_empty && dir != ArgDirection::IN) {
                auto copy = std::make_unique<uint8_t[]>(static_cast<size_t>(span_bytes));
                if (dir == ArgDirection::INOUT) {
                    std::memcpy(copy.get(), reinterpret_cast<const void *>(static_cast<uintptr_t>(base)), span_bytes);
                } else {
                    std::memset(copy.get(), 0, span_bytes);
                }
                t.buffer.addr = reinterpret_cast<uint64_t>(copy.get());
                t.buffer.size = span_bytes;
                t.start_offset = 0;
                scratch.host_none_copies.push_back(std::move(copy));
            }
            if (!tensor_access.add(t, dir)) {
                LOG_ERROR("host-orch probe: failed to bind HOST/NONE argument %d", i);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            device_args.add_tensor(t);
            continue;
        }

        // HOST/H2D tensor: empty tensors get addr=0 (matching real binding);
        // non-empty tensors get a distinct synthetic device slice without H2D staging.
        t.address_space = AddressSpace::DEVICE;
        t.transfer = TensorTransfer::NONE;
        uint64_t view_bytes = 0;
        uint64_t extent = 0;
        bool is_empty = false;
        if (!checked_tensor_extent(t, &view_bytes, &extent, &is_empty)) {
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        if (is_empty || extent == 0) {
            t.buffer.addr = 0;
        } else {
            uint64_t synth = 0;
            if (!alloc_synthetic(extent, &synth)) {
                LOG_ERROR("host-orch probe: failed to place HOST/H2D tensor %d", i);
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            t.buffer.addr = synth;
            if (t.buffer.size < extent) t.buffer.size = extent;
        }
        device_args.add_tensor(t);
    }

    for (int i = 0; i < scalar_count; ++i) {
        device_args.add_scalar(orch_args.scalar(i));
    }
    return 0;
}

}  // namespace simpler::hbg
