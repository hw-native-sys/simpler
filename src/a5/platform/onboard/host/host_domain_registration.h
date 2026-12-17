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

#include <sys/mman.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace comm_domain_onboard {

inline constexpr size_t kHostDomainNohugepageMinBytes = size_t{64} << 20;

// Ring-staggered peer index for step in [1, nranks - 1]; returns -1 on out-of-range inputs.
// Disperses initial peer registration targets across ranks without per-step barriers to reduce
// concurrent registration contention (asynchronous ranks may still overlap if progress skews).
inline int host_domain_ring_peer(int rank, int nranks, int step) {
    if (nranks <= 1 || rank < 0 || rank >= nranks || step <= 0 || step >= nranks) return -1;
    return static_cast<int>((static_cast<int64_t>(rank) + step) % nranks);
}

enum class HostDomainNohugepageStatus {
    SKIPPED_UNSUPPORTED,
    SKIPPED_INVALID_OR_SMALL,
    APPLIED,
    FAILED,
};

struct HostDomainNohugepageResult {
    HostDomainNohugepageStatus status = HostDomainNohugepageStatus::SKIPPED_UNSUPPORTED;
    int error_code = 0;

    bool applied() const { return status == HostDomainNohugepageStatus::APPLIED; }
    bool failed() const { return status == HostDomainNohugepageStatus::FAILED; }
};

template <typename AdviseFn>
inline HostDomainNohugepageResult apply_host_domain_nohugepage_with(
    void *host, size_t size, AdviseFn &&advise, size_t min_bytes = kHostDomainNohugepageMinBytes
) {
#if defined(MADV_NOHUGEPAGE)
    if (host == nullptr || host == MAP_FAILED || size == 0 || size < min_bytes) {
        return {HostDomainNohugepageStatus::SKIPPED_INVALID_OR_SMALL, 0};
    }
    errno = 0;
    if (advise(host, size, MADV_NOHUGEPAGE) == 0) {
        return {HostDomainNohugepageStatus::APPLIED, 0};
    }
    return {HostDomainNohugepageStatus::FAILED, errno};
#else
    (void)host;
    (void)size;
    (void)advise;
    (void)min_bytes;
    return {HostDomainNohugepageStatus::SKIPPED_UNSUPPORTED, 0};
#endif
}

inline HostDomainNohugepageResult
apply_host_domain_nohugepage(void *host, size_t size, size_t min_bytes = kHostDomainNohugepageMinBytes) {
    return apply_host_domain_nohugepage_with(
        host, size,
        [](void *addr, size_t len, int advice) {
            return madvise(addr, len, advice);
        },
        min_bytes
    );
}

// Non-overlapping phase timings (in milliseconds) for Host-backed domain allocation:
//   - local_prep_ms: local shm creation, fallocate, mmap, and advisory MADV_NOHUGEPAGE
//   - local_reg_ms: local aclrtHostRegisterV2 and aclrtHostGetDevicePointer
//   - local_ms(): local_prep_ms + local_reg_ms
//   - peer_wait_ms: waiting for peer window announcements (0.0 for single-rank or URMA)
//   - peer_reg_ms: peer aclrtHostRegisterV2 and aclrtHostGetDevicePointer (0.0 for single-rank or URMA)
//   - peer_import_ms: entire peer import phase excluding barrier and upload (0.0 for single-rank or URMA)
//   - barrier_ms: host_mapped (MTE) or host_ready (URMA) barrier (0.0 for single-rank)
//   - urma_init_ms: URMA workspace initialization (0.0 for MTE)
//   - upload_ms: CommContext device allocation and H2D upload
//   - total_ms: overall Host domain allocation wall duration
struct HostDomainAllocTimings {
    double local_prep_ms = 0.0;
    double local_reg_ms = 0.0;
    double peer_wait_ms = 0.0;
    double peer_reg_ms = 0.0;
    double peer_import_ms = 0.0;
    double barrier_ms = 0.0;
    double urma_init_ms = 0.0;
    double upload_ms = 0.0;
    double total_ms = 0.0;

    double local_ms() const { return local_prep_ms + local_reg_ms; }
};

inline double
host_domain_elapsed_ms(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    if (end <= start) return 0.0;
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace comm_domain_onboard
