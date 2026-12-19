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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "common/host_api.h"
#include "utils/retained_temp_bump.h"
#include "utils/tensor_lease.h"

namespace simpler::host_transfer {

// Small/medium retained temporary arguments are priced primarily by per-call
// rtMemcpy overhead rather than PCIe bandwidth. Grouping IN, INOUT, and OUT
// slices into contiguous bands inside the pipeline slot's RetainedTempBump
// lets multi-tensor H2D (IN + INOUT) and D2H (INOUT + OUT) execute as one
// transfer per direction through the slot's pinned host transfer staging buffer
// without changing total device staging bytes. When pinned staging is
// unavailable (e.g. simulation or allocation fallback), transfers stay on the
// direct per-tensor path to avoid an unpinned double-copy.
inline constexpr size_t kCoalesceMaxTensorBytes = 4u * 1024u * 1024u;
inline constexpr size_t kCoalesceMaxSpanBytes = 16u * 1024u * 1024u;

struct StagedTempArg {
    int arg_index = -1;
    void *host_ptr = nullptr;
    void *dev_ptr = nullptr;
    size_t size = 0;
    bool needs_copy_in = true;
    bool needs_copy_back = true;
};

class ScopedHostTransferStaging {
public:
    ScopedHostTransferStaging(const HostApi *api, size_t bytes, size_t alignment) noexcept :
        api_(api) {
        if (api_ != nullptr && bytes > 0) {
            try {
                void *ptr = nullptr;
                if (api_->acquire_host_transfer_staging(bytes, alignment, &ptr) == 0 && ptr != nullptr) {
                    data_ = static_cast<uint8_t *>(ptr);
                }
            } catch (...) {
                data_ = nullptr;
            }
        }
    }

    ~ScopedHostTransferStaging() noexcept { reset(); }

    void reset() noexcept {
        if (data_ != nullptr && api_ != nullptr) {
            api_->release_host_transfer_staging();
        }
        data_ = nullptr;
    }

    ScopedHostTransferStaging(const ScopedHostTransferStaging &) = delete;
    ScopedHostTransferStaging &operator=(const ScopedHostTransferStaging &) = delete;
    ScopedHostTransferStaging(ScopedHostTransferStaging &&other) noexcept :
        api_(other.api_),
        data_(other.data_) {
        other.api_ = nullptr;
        other.data_ = nullptr;
    }
    ScopedHostTransferStaging &operator=(ScopedHostTransferStaging &&other) noexcept {
        if (this != &other) {
            reset();
            api_ = other.api_;
            data_ = other.data_;
            other.api_ = nullptr;
            other.data_ = nullptr;
        }
        return *this;
    }

    uint8_t *data() const noexcept { return data_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    const HostApi *api_{nullptr};
    uint8_t *data_{nullptr};
};

struct NoopLeaseError {
    void operator()(int, int) const noexcept {}
};

// Matches DeviceRunnerBase::recover_failed_close: device-fatal CANN codes where
// retrying additional D2H copies against a faulted/poisoned context is unsafe.
inline bool is_fatal_device_copy_error(int rc) noexcept {
    switch (rc) {
    case 107022:  // Device task aborted.
    case 507000:  // Runtime internal error.
    case 507014:  // AICore timeout.
    case 507015:  // AICore exception.
    case 507017:  // AICPU timeout.
    case 507018:  // AICPU exception.
    case 507046:  // Stream synchronization timeout.
    case 507899:  // Driver internal error on a poisoned context.
        return true;
    default:
        return false;
    }
}

/**
 * Slice every non-empty staged host argument from `bump` in contiguous
 * direction bands (coalescable IN -> INOUT -> OUT -> direct) and copy every
 * `needs_copy_in` argument to device memory. Zero-size arguments take no bump
 * slice (`dev_ptr` remains nullptr) and issue no device copy.
 *
 * Total bump consumption matches `packed_temp_bytes` regardless of band order
 * because every non-empty slice consumes `RetainedTempBump::align_up(size)`.
 *
 * Returns 0 on success. On bump exhaustion or copy failure, populates
 * `failed_arg_index` / `bump_missed` (when non-null) and returns a non-zero
 * status code.
 */
inline int slice_and_copy_in_retained_temp_args(
    RetainedTempBump &bump, const HostApi *api, std::vector<StagedTempArg> &args, int *failed_arg_index = nullptr,
    bool *bump_missed = nullptr
) {
    if (failed_arg_index != nullptr) *failed_arg_index = -1;
    if (bump_missed != nullptr) *bump_missed = false;
    if (args.empty()) return 0;
    if (api == nullptr) return -1;

    // Single-argument fast path avoids band vector heap allocations and staging.
    if (args.size() == 1) {
        StagedTempArg &arg = args[0];
        if (arg.size == 0) {
            arg.dev_ptr = nullptr;
            return 0;
        }
        void *dev_ptr = bump.acquire(arg.size);
        if (dev_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            if (bump_missed != nullptr) *bump_missed = true;
            return -1;
        }
        arg.dev_ptr = dev_ptr;
        if (!arg.needs_copy_in) return 0;
        if (arg.host_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            return -1;
        }
        const int rc = api->copy_to_device(arg.dev_ptr, arg.host_ptr, arg.size);
        if (rc != 0 && failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
        return rc;
    }

    std::vector<size_t> in_band;
    std::vector<size_t> inout_band;
    std::vector<size_t> out_band;
    std::vector<size_t> direct_band;

    size_t h2d_planned = 0;
    size_t d2h_planned = 0;
    for (size_t idx = 0; idx < args.size(); ++idx) {
        StagedTempArg &arg = args[idx];
        if (arg.size == 0) {
            arg.dev_ptr = nullptr;
            continue;
        }
        if (arg.size > kCoalesceMaxTensorBytes) {
            direct_band.push_back(idx);
            continue;
        }
        const size_t aligned = RetainedTempBump::align_up(arg.size);
        if (arg.needs_copy_in && !arg.needs_copy_back) {
            if (aligned <= kCoalesceMaxSpanBytes - h2d_planned) {
                h2d_planned += aligned;
                in_band.push_back(idx);
                continue;
            }
        } else if (arg.needs_copy_in && arg.needs_copy_back) {
            if (aligned <= kCoalesceMaxSpanBytes - h2d_planned && aligned <= kCoalesceMaxSpanBytes - d2h_planned) {
                h2d_planned += aligned;
                d2h_planned += aligned;
                inout_band.push_back(idx);
                continue;
            }
        } else if (!arg.needs_copy_in && arg.needs_copy_back) {
            if (aligned <= kCoalesceMaxSpanBytes - d2h_planned) {
                d2h_planned += aligned;
                out_band.push_back(idx);
                continue;
            }
        }
        direct_band.push_back(idx);
    }

    auto acquire_band = [&](const std::vector<size_t> &band) -> int {
        for (size_t idx : band) {
            void *dev_ptr = bump.acquire(args[idx].size);
            if (dev_ptr == nullptr) {
                if (failed_arg_index != nullptr) *failed_arg_index = args[idx].arg_index;
                if (bump_missed != nullptr) *bump_missed = true;
                return -1;
            }
            args[idx].dev_ptr = dev_ptr;
        }
        return 0;
    };

    // Band order puts IN + INOUT contiguous for one H2D transfer and
    // INOUT + OUT contiguous for one D2H transfer during validate.
    if (acquire_band(in_band) != 0 || acquire_band(inout_band) != 0 || acquire_band(out_band) != 0 ||
        acquire_band(direct_band) != 0) {
        return -1;
    }

    for (const StagedTempArg &arg : args) {
        if (arg.needs_copy_in && arg.size > 0 && arg.host_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            return -1;
        }
    }

    const size_t coalesced_h2d_count = in_band.size() + inout_band.size();
    bool copied_h2d_coalesced = false;
    if (coalesced_h2d_count >= 2) {
        const size_t first_idx = !in_band.empty() ? in_band.front() : inout_band.front();
        const size_t last_idx = !inout_band.empty() ? inout_band.back() : in_band.back();
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(args[first_idx].dev_ptr);
        const uintptr_t last_addr = reinterpret_cast<uintptr_t>(args[last_idx].dev_ptr);
        if (last_addr >= base_addr && args[last_idx].size <= kCoalesceMaxSpanBytes &&
            static_cast<size_t>(last_addr - base_addr) <= kCoalesceMaxSpanBytes - args[last_idx].size) {
            const size_t span = static_cast<size_t>(last_addr - base_addr) + args[last_idx].size;
            if (span > 0) {
                ScopedHostTransferStaging staging(api, span, alignof(std::max_align_t));
                if (staging) {
                    uint8_t *dst = staging.data();
                    size_t cursor = 0;
                    auto pack_band = [&](const std::vector<size_t> &band) {
                        for (size_t idx : band) {
                            const StagedTempArg &arg = args[idx];
                            const size_t offset =
                                static_cast<size_t>(reinterpret_cast<uintptr_t>(arg.dev_ptr) - base_addr);
                            if (offset > cursor) {
                                std::memset(dst + cursor, 0, offset - cursor);
                            }
                            std::memcpy(dst + offset, arg.host_ptr, arg.size);
                            cursor = offset + arg.size;
                        }
                    };
                    pack_band(in_band);
                    pack_band(inout_band);
                    const int rc = api->copy_to_device(reinterpret_cast<void *>(base_addr), dst, span);
                    if (rc != 0) {
                        if (failed_arg_index != nullptr) *failed_arg_index = args[first_idx].arg_index;
                        return rc;
                    }
                    copied_h2d_coalesced = true;
                }
            }
        }
    }

    auto copy_band_direct = [&](const std::vector<size_t> &band) -> int {
        for (size_t idx : band) {
            const StagedTempArg &arg = args[idx];
            if (!arg.needs_copy_in || arg.size == 0) continue;
            const int rc = api->copy_to_device(arg.dev_ptr, arg.host_ptr, arg.size);
            if (rc != 0) {
                if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
                return rc;
            }
        }
        return 0;
    };

    if (!copied_h2d_coalesced) {
        if (const int rc = copy_band_direct(in_band); rc != 0) return rc;
        if (const int rc = copy_band_direct(inout_band); rc != 0) return rc;
    }
    if (const int rc = copy_band_direct(direct_band); rc != 0) return rc;
    return 0;
}

/**
 * Copy every non-empty copy-back-eligible `TensorLease` from device to host,
 * coalescing the largest tightly contiguous run of leases inside the run's
 * aligned retained temporary range into one `api->copy_from_device` call
 * through the slot's pinned host transfer staging buffer while replaying writes
 * to `lease.host_ptr` in exact lease index order.
 *
 * Preserves best-effort semantics across independent leases (matching the
 * per-lease loop) and returns the last failing `copy_from_device` status code,
 * or 0 if all eligible leases succeed.
 */
template <typename OnLeaseError = NoopLeaseError>
inline int copy_back_retained_temp_leases(
    const TensorLease *leases, int lease_count, const HostApi *api, void *retained_raw, size_t retained_size,
    int *last_failed_index = nullptr, OnLeaseError on_lease_error = {}
) {
    if (last_failed_index != nullptr) *last_failed_index = -1;
    if (leases == nullptr || lease_count <= 0) return 0;
    if (api == nullptr) return -1;

    struct Candidate {
        int lease_index = -1;
        size_t offset = 0;
        size_t size = 0;
    };

    std::vector<uint8_t> in_coalesced;
    std::vector<size_t> coalesced_offset;
    ScopedHostTransferStaging staging(nullptr, 0, alignof(std::max_align_t));
    bool has_coalesced_run = false;
    int coalesced_rc = 0;

    // Planning allocations must never throw out of copy-back: on std::bad_alloc,
    // drop planning state and fall through to the zero-allocation direct loop so
    // callers still record CopybackReturned and BindingsReleased cleanly.
    try {
        std::vector<Candidate> candidates;
        if (lease_count >= 2 && api->has_host_transfer_staging() && retained_raw != nullptr && retained_size != 0) {
            const uintptr_t retained_base = reinterpret_cast<uintptr_t>(retained_raw);
            for (int i = 0; i < lease_count; ++i) {
                const TensorLease &lease = leases[i];
                if (lease.dev_ptr == nullptr || lease.host_ptr == nullptr || !lease.needs_copy_back) continue;
                if (lease.size == 0 || lease.size > kCoalesceMaxTensorBytes) continue;
                const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(lease.dev_ptr);
                if (dev_addr < retained_base) continue;
                const size_t offset = static_cast<size_t>(dev_addr - retained_base);
                if (offset > retained_size || lease.size > retained_size - offset) continue;
                candidates.push_back({i, offset, lease.size});
            }
        }

        size_t best_start = 0;
        size_t best_count = 0;
        size_t best_span = 0;
        if (candidates.size() >= 2) {
            std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
                if (a.offset != b.offset) return a.offset < b.offset;
                return a.lease_index < b.lease_index;
            });
            size_t run_start = 0;
            while (run_start < candidates.size()) {
                const size_t run_base = candidates[run_start].offset;
                size_t run_end = run_base + candidates[run_start].size;
                size_t run_idx = run_start + 1;
                while (run_idx < candidates.size()) {
                    const Candidate &next = candidates[run_idx];
                    if (next.offset < run_end) break;
                    const size_t gap = next.offset - run_end;
                    if (gap >= RetainedTempBump::kAlignment) break;
                    const size_t rel_off = next.offset - run_base;
                    if (rel_off > kCoalesceMaxSpanBytes || next.size > kCoalesceMaxSpanBytes - rel_off) break;
                    run_end = next.offset + next.size;
                    ++run_idx;
                }
                const size_t run_count = run_idx - run_start;
                if (run_count > best_count) {
                    best_start = run_start;
                    best_count = run_count;
                    best_span = run_end - run_base;
                }
                run_start = run_idx;
            }
        }

        if (best_count >= 2 && best_span > 0) {
            in_coalesced.assign(static_cast<size_t>(lease_count), 0);
            coalesced_offset.assign(static_cast<size_t>(lease_count), 0);
            ScopedHostTransferStaging acquired(api, best_span, alignof(std::max_align_t));
            if (acquired) {
                const size_t run_base = candidates[best_start].offset;
                const uintptr_t dev_base = reinterpret_cast<uintptr_t>(retained_raw) + run_base;
                for (size_t k = best_start; k < best_start + best_count; ++k) {
                    const Candidate &c = candidates[k];
                    in_coalesced[static_cast<size_t>(c.lease_index)] = 1;
                    coalesced_offset[static_cast<size_t>(c.lease_index)] = c.offset - run_base;
                }
                coalesced_rc =
                    api->copy_from_device(acquired.data(), reinterpret_cast<const void *>(dev_base), best_span);
                if (coalesced_rc == 0) {
                    staging = std::move(acquired);
                    has_coalesced_run = true;
                } else if (is_fatal_device_copy_error(coalesced_rc)) {
                    // Device-fatal copy failure: do not retry per-lease copies on the
                    // failed span; surface coalesced_rc for the selected leases below.
                    acquired.reset();
                    has_coalesced_run = true;
                } else {
                    // Recoverable/per-slice copy failure: release staging and fall back
                    // to per-lease direct D2H in exact lease order so independent outputs
                    // still complete and only actually failing leases are reported.
                    acquired.reset();
                    has_coalesced_run = false;
                    coalesced_rc = 0;
                }
            }
        }
    } catch (const std::bad_alloc &) {
        staging.reset();
        in_coalesced.clear();
        coalesced_offset.clear();
        has_coalesced_run = false;
        coalesced_rc = 0;
    }

    int rc = 0;
    for (int i = 0; i < lease_count; ++i) {
        const TensorLease &lease = leases[i];
        if (lease.dev_ptr == nullptr || lease.host_ptr == nullptr || !lease.needs_copy_back || lease.size == 0) {
            continue;
        }
        if (has_coalesced_run && in_coalesced[static_cast<size_t>(i)] != 0) {
            if (coalesced_rc != 0) {
                rc = coalesced_rc;
                if (last_failed_index != nullptr) *last_failed_index = i;
                on_lease_error(i, coalesced_rc);
            } else {
                std::memcpy(lease.host_ptr, staging.data() + coalesced_offset[static_cast<size_t>(i)], lease.size);
            }
            continue;
        }
        const int copy_rc = api->copy_from_device(lease.host_ptr, lease.dev_ptr, lease.size);
        if (copy_rc != 0) {
            rc = copy_rc;
            if (last_failed_index != nullptr) *last_failed_index = i;
            on_lease_error(i, copy_rc);
        }
    }
    return rc;
}

}  // namespace simpler::host_transfer
