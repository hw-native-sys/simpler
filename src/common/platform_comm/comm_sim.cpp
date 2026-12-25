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
/**
 * Simulation backend for the comm_* distributed communication API.
 *
 * Uses POSIX shared memory (shm_open + mmap) so that multiple *processes*
 * (one per rank) share the same window region. Synchronization primitives
 * (barrier counters) live in the shared region itself, using GCC __atomic
 * builtins which are lock-free-safe on mmap'd memory.
 *
 * Shared memory layout (page-aligned header + per-rank windows):
 *   [ SharedHeader (4096 bytes) ][ rank-0 window ][ rank-1 window ] ...
 *
 * HCCL backend contract alignment notes:
 *   - comm_init takes (int rank, int nranks, void *stream, const char *rootinfo_path).
 *     The sim backend ignores `stream` (no ACL/device in simulation).
 *   - nranks is bounds-checked against COMM_MAX_RANK_NUM (64) because the
 *     CommContext windowsIn/windowsOut arrays are fixed-size.
 *   - windowsOut[i] is filled (mirrors windowsIn[i] in sim since there is no
 *     separate remote-write channel).  Kernels that consume windowsOut on the
 *     HCCL backend must still compile-and-run on sim.
 *   - ftruncate wait + barrier + destroy all use an explicit timeout
 *     (SIM_COMM_TIMEOUT_SECONDS) so a dead peer cannot hang survivors forever.
 *   - extern "C" entry points allocate std::string so exceptions are wrapped
 *     in function-try-blocks to avoid escaping the C ABI.
 */

#include "platform_comm/comm.h"
#include "platform_comm/domain_allocation_views.h"
#include "platform_comm/comm_context.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t HEADER_SIZE = 4096;
constexpr int SIM_COMM_TIMEOUT_SECONDS = 120;
constexpr int FTRUNCATE_POLL_INTERVAL_US = 1000;
constexpr int BARRIER_POLL_INTERVAL_US = 50;
constexpr int DESTROY_POLL_INTERVAL_US = 1000;

// macOS's PSHMNAMLEN is 31 (name length excluding the null terminator).  Linux
// accepts up to NAME_MAX (255), but we pick the tighter value so the same
// backend runs on both.  The name layout below is fully constant-width so we
// can static_assert on it at compile time.
constexpr size_t SHM_NAME_MAX_LEN = 31;
constexpr size_t SHM_NAME_PREFIX_LEN = 9;  // "/simpler_"
constexpr size_t SHM_NAME_HEX_FIELD = 8;   // %08x: exactly 8 hex chars
constexpr size_t SHM_NAME_LEN = SHM_NAME_PREFIX_LEN + SHM_NAME_HEX_FIELD + 1 /*underscore*/ + SHM_NAME_HEX_FIELD;
static_assert(SHM_NAME_LEN <= SHM_NAME_MAX_LEN, "shm name exceeds macOS PSHMNAMLEN");

struct SharedHeader {
    volatile int nranks;
    volatile int alloc_done;
    volatile int ready_count;
    volatile int barrier_count;
    volatile int barrier_phase;
    volatile int destroy_count;
    size_t per_rank_win_size;
};

// Build a session-scoped shm name component from a caller-controlled id.
uint32_t hash_id(const char *id) {
    size_t h = std::hash<std::string>{}(id ? id : "default");
    return static_cast<uint32_t>(h ^ (h >> 32));
}

std::string make_shm_name(uint32_t process_tree_id, uint32_t session_id) {
    char buf[SHM_NAME_LEN + 1];
    int written = std::snprintf(buf, sizeof(buf), "/simpler_%08x_%08x", process_tree_id, session_id);
    // Defensive runtime check: snprintf returns -1 only on I/O / encoding
    // errors, and the static_assert above already pins the upper bound of a
    // successful write, so this is really an "impossible path" guard for the
    // libc-misbehaving edge case.
    if (written < 0 || static_cast<size_t>(written) != SHM_NAME_LEN) {
        std::fprintf(stderr, "[comm_sim] snprintf produced unexpected length %d for shm name\n", written);
        return {};
    }
    return {buf};
}

// Build a session-scoped shm name.
//
// Hashing only the rootinfo_path produces a stable name across test re-runs
// with the same path, which means a crashed prior run that left its segment
// behind in /dev/shm would collide: the new rank 0 hits EEXIST, attaches to
// the dead segment, and reads a stale alloc_done=1 / ready_count that may
// desynchronize the barrier.
//
// Mixing in getppid() disambiguates by launching process tree: every fork of
// the same parent (the canonical sim launch pattern — one driver process
// spawns N ranks) agrees on the name, while a subsequent re-launch gets a new
// parent PID and therefore a fresh name.  Cross-node / cross-parent launches
// on sim are out of scope; callers relying on those topologies must use the
// HCCL backend.
//
// Name layout is fixed-width `"/simpler_%08x_%08x"` = 26 bytes (plus NUL), well
// under macOS's PSHMNAMLEN=31.  The width is constant-propagated into
// SHM_NAME_LEN above so a future format-string change gets caught by the
// static_assert at compile time rather than by an EFILENAMEMAXEXCEEDED at
// runtime on macOS.  PID is truncated to its low 32 bits (pid_t is int32_t on
// every target we support) and the 64-bit rootinfo-path hash is xor-folded to
// 32 bits; both are still collision-resistant for the canonical
// "one driver spawns N ranks" launch pattern.
std::string make_shm_name(const char *rootinfo_path) {
    return make_shm_name(static_cast<uint32_t>(getppid()), hash_id(rootinfo_path));
}

// Per-allocation shm name = hash(base_shm_name + allocation_id).  Scoping by
// allocation_id keeps concurrent comm_alloc_domain_windows calls from
// colliding even when both use the same base communicator.
std::string make_alloc_shm_name(const std::string &base_shm_name, uint64_t allocation_id) {
    std::string id = base_shm_name + ":alloc:" + std::to_string(allocation_id);
    return make_shm_name(static_cast<uint32_t>(getppid()), hash_id(id.c_str()));
}

// Poll `check` until it returns true or the timeout elapses.  Uses steady_clock
// so wall-clock NTP adjustments cannot desynchronize the wait.
bool wait_until(const std::function<bool()> &check, int timeout_seconds, int poll_interval_us) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    while (!check()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        usleep(poll_interval_us);
    }
    return true;
}

}  // namespace

// Per-domain dynamic allocation. One of these per orch.allocate_domain call.
// Owned by the base CommHandle_; freed on comm_release_domain_windows or
// comm_destroy.  Each allocation has its own POSIX shm region sized for the
// subset, plus a heap-allocated CommContext whose address is returned to the
// caller as the device_ctx.
struct DomainAllocation {
    int rank = 0;          // this rank's index within the subset (domain_rank)
    int nranks = 0;        // subset size
    std::string shm_name;  // per-allocation shm name, scoped by allocation_id
    void *mmap_base = nullptr;
    size_t mmap_size = 0;
    bool is_creator = false;
    std::unique_ptr<CommContext> host_ctx;  // device_ctx points here on sim
};

struct GlobalPeerMapping {
    void *base = nullptr;
    size_t size = 0;

    GlobalPeerMapping() = default;
    GlobalPeerMapping(void *mapping_base, size_t mapping_size) :
        base(mapping_base),
        size(mapping_size) {}
    ~GlobalPeerMapping() {
        if (base != nullptr) {
            munmap(base, size);
        }
    }
    GlobalPeerMapping(const GlobalPeerMapping &) = delete;
    GlobalPeerMapping &operator=(const GlobalPeerMapping &) = delete;
    GlobalPeerMapping(GlobalPeerMapping &&other) noexcept :
        base(other.base),
        size(other.size) {
        other.base = nullptr;
        other.size = 0;
    }
    GlobalPeerMapping &operator=(GlobalPeerMapping &&other) noexcept {
        if (this != &other) {
            if (base != nullptr) {
                munmap(base, size);
            }
            base = other.base;
            size = other.size;
            other.base = nullptr;
            other.size = 0;
        }
        return *this;
    }
};

struct GlobalDomainAllocation {
    bool release_failed = false;
    ~GlobalDomainAllocation() {
        if (local_base != nullptr) {
            munmap(local_base, mapping_size);
        }
        if (!shm_name.empty()) {
            shm_unlink(shm_name.c_str());
        }
    }

    uint32_t rank = 0;
    uint32_t nranks = 0;
    std::string shm_name;
    void *local_base = nullptr;
    size_t mapping_size = 0;
    std::vector<GlobalPeerMapping> peer_mappings;
    std::unique_ptr<CommContext> host_ctx;
};

static_assert(sizeof(CommGlobalDomainDescriptor) == 288, "global domain descriptor ABI changed");
static std::unordered_map<uint64_t, std::unique_ptr<GlobalDomainAllocation>> global_domain_allocations;
static std::mutex global_domain_allocations_mutex;

struct CommHandle_ {
    int rank;
    int nranks;
    std::string shm_name;

    void *mmap_base = nullptr;
    size_t mmap_size = 0;
    bool is_creator = false;

    CommContext host_ctx{};
    std::vector<CommContext *> derived_contexts;
    // Domain allocations keyed by allocation_id.  Single-orch-thread access
    // pattern: alloc / release / lookup all happen on the chip child's
    // control-mailbox handler thread, so no extra synchronisation needed.
    std::unordered_map<uint64_t, std::unique_ptr<DomainAllocation>> domain_allocations;
};

extern "C" CommHandle comm_init(int rank, int nranks, void *stream, const char *rootinfo_path) try {
    (void)stream;  // sim has no ACL / stream concept

    if (rootinfo_path == nullptr) {
        std::fprintf(stderr, "[comm_sim rank %d] comm_init: rootinfo_path is null\n", rank);
        return nullptr;
    }
    if (rank < 0 || nranks <= 0 || rank >= nranks) {
        std::fprintf(stderr, "[comm_sim] comm_init: invalid rank=%d nranks=%d\n", rank, nranks);
        return nullptr;
    }
    if (static_cast<uint32_t>(nranks) > COMM_MAX_RANK_NUM) {
        std::fprintf(
            stderr, "[comm_sim rank %d] comm_init: nranks=%d exceeds COMM_MAX_RANK_NUM=%u\n", rank, nranks,
            COMM_MAX_RANK_NUM
        );
        return nullptr;
    }

    auto *h = new (std::nothrow) CommHandle_{};
    if (h == nullptr) {
        std::fprintf(stderr, "[comm_sim rank %d] comm_init: allocation failed\n", rank);
        return nullptr;
    }

    h->rank = rank;
    h->nranks = nranks;
    h->shm_name = make_shm_name(rootinfo_path);
    return h;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim rank %d] comm_init: exception: %s\n", rank, e.what());
    return nullptr;
} catch (...) {
    std::fprintf(stderr, "[comm_sim rank %d] comm_init: unknown exception\n", rank);
    return nullptr;
}

extern "C" uint32_t dma_workspace_supported_mask(void) { return uint32_t{1} << DMA_WORKSPACE_SDMA; }

extern "C" int dma_workspace_provision(uint32_t required_mask, uint64_t *addr_out, int count, void **handle_out) {
    if (!addr_out || !handle_out || count < 0) return -1;
    for (int i = 0; i < count; ++i)
        addr_out[i] = 0;
    *handle_out = nullptr;

    constexpr uint32_t kSdmaBit = uint32_t{1} << DMA_WORKSPACE_SDMA;
    if ((required_mask & ~kSdmaBit) != 0) {
        return -1;
    }
    if ((required_mask & kSdmaBit) == 0) {
        return 0;
    }
    if (count <= DMA_WORKSPACE_SDMA) return -1;

    // Simulated SDMA operations only consume an opaque workspace address.
    constexpr size_t kSimDmaWorkspaceBytes = 16 * 1024;
    void *workspace = std::calloc(1, kSimDmaWorkspaceBytes);
    if (workspace == nullptr) {
        return -1;
    }

    addr_out[DMA_WORKSPACE_SDMA] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workspace));
    *handle_out = workspace;
    return 0;
}

extern "C" int dma_workspace_release(void *handle) {
    if (handle != nullptr) {
        std::free(handle);
    }
    return 0;
}

// The simulator owns only Host scratch. No device handles survive a reset.
extern "C" void dma_workspace_abandon_after_reset(void *handle) { std::free(handle); }

extern "C" int comm_alloc_windows(CommHandle h, size_t win_size, uint64_t *device_ctx_out) try {
    if (h == nullptr || device_ctx_out == nullptr) return -1;

    size_t total = HEADER_SIZE + win_size * static_cast<size_t>(h->nranks);

    int fd = shm_open(h->shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
        h->is_creator = true;
        if (ftruncate(fd, static_cast<off_t>(total)) != 0) {
            std::fprintf(stderr, "[comm_sim rank %d] ftruncate failed: %s\n", h->rank, std::strerror(errno));
            close(fd);
            shm_unlink(h->shm_name.c_str());
            return -1;
        }
    } else if (errno == EEXIST) {
        fd = shm_open(h->shm_name.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            std::fprintf(stderr, "[comm_sim rank %d] shm_open: %s\n", h->rank, std::strerror(errno));
            return -1;
        }
        // Wait for creator to finish ftruncate by checking file size.
        bool sized = wait_until(
            [fd, total]() {
                struct stat st;
                return fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= total;
            },
            SIM_COMM_TIMEOUT_SECONDS, FTRUNCATE_POLL_INTERVAL_US
        );
        if (!sized) {
            std::fprintf(
                stderr, "[comm_sim rank %d] ftruncate wait timed out after %ds\n", h->rank, SIM_COMM_TIMEOUT_SECONDS
            );
            close(fd);
            return -1;
        }
    } else {
        std::fprintf(stderr, "[comm_sim rank %d] shm_open O_EXCL: %s\n", h->rank, std::strerror(errno));
        return -1;
    }

    void *base = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "[comm_sim rank %d] mmap: %s\n", h->rank, std::strerror(errno));
        return -1;
    }

    h->mmap_base = base;
    h->mmap_size = total;

    auto *hdr = static_cast<SharedHeader *>(base);

    if (h->is_creator) {
        hdr->per_rank_win_size = win_size;
        hdr->ready_count = 0;
        hdr->barrier_count = 0;
        hdr->barrier_phase = 0;
        hdr->destroy_count = 0;
        __atomic_store_n(&hdr->nranks, h->nranks, __ATOMIC_RELEASE);
        __atomic_store_n(&hdr->alloc_done, 1, __ATOMIC_RELEASE);
    } else {
        bool ready = wait_until(
            [hdr]() {
                return __atomic_load_n(&hdr->alloc_done, __ATOMIC_ACQUIRE) != 0;
            },
            SIM_COMM_TIMEOUT_SECONDS, FTRUNCATE_POLL_INTERVAL_US
        );
        if (!ready) {
            std::fprintf(
                stderr, "[comm_sim rank %d] alloc_done wait timed out after %ds\n", h->rank, SIM_COMM_TIMEOUT_SECONDS
            );
            return -1;
        }
    }

    auto *win_base = static_cast<uint8_t *>(base) + HEADER_SIZE;

    // Cross-process addressing contract (differs from HCCL's GVA model!):
    //
    // Each rank's CommContext.windowsIn/windowsOut[i] holds *this process's*
    // pointer to rank i's slice of the shared mmap region.  Because the
    // underlying fd is MAP_SHARED, each rank's own writes to its own slice
    // are visible to other ranks that read through *their own* windowsIn[i]
    // entry — but the numerical addresses do NOT match across processes
    // (ASLR + independent mmap placement).  This is fine as long as kernels
    // only dereference their own rank's CommContext; the hardware UT's
    // cross-rank address-agreement assert is specifically an HCCL-GVA
    // invariant and is not expected to hold (nor intended to run) under sim.
    auto &ctx = h->host_ctx;

    ctx.rankId = static_cast<uint32_t>(h->rank);
    ctx.rankNum = static_cast<uint32_t>(h->nranks);
    ctx.winSize = win_size;
    for (int i = 0; i < h->nranks; ++i) {
        uint64_t addr = reinterpret_cast<uint64_t>(win_base + static_cast<size_t>(i) * win_size);
        ctx.windowsIn[i] = addr;
        // Sim has no separate remote-write channel; mirror windowsIn so kernels
        // that read windowsOut still see a valid per-rank address.
        ctx.windowsOut[i] = addr;
    }

    *device_ctx_out = reinterpret_cast<uint64_t>(&h->host_ctx);

    __atomic_add_fetch(&hdr->ready_count, 1, __ATOMIC_ACQ_REL);
    bool all_ready = wait_until(
        [hdr, h]() {
            return __atomic_load_n(&hdr->ready_count, __ATOMIC_ACQUIRE) >= h->nranks;
        },
        SIM_COMM_TIMEOUT_SECONDS, BARRIER_POLL_INTERVAL_US
    );
    if (!all_ready) {
        std::fprintf(
            stderr, "[comm_sim rank %d] ready_count barrier timed out after %ds\n", h->rank, SIM_COMM_TIMEOUT_SECONDS
        );
        return -1;
    }

    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] comm_alloc_windows: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] comm_alloc_windows: unknown exception\n");
    return -1;
}

extern "C" int comm_get_local_window_base(CommHandle h, uint64_t *base_out) {
    if (h == nullptr || base_out == nullptr) return -1;
    *base_out = h->host_ctx.windowsIn[h->rank];
    return 0;
}

extern "C" int comm_get_window_size(CommHandle h, size_t *size_out) {
    if (h == nullptr || size_out == nullptr) return -1;
    *size_out = static_cast<size_t>(h->host_ctx.winSize);
    return 0;
}

extern "C" int comm_derive_context(
    CommHandle h, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank, size_t window_offset,
    size_t window_size, uint64_t *device_ctx_out
) try {
    if (h == nullptr || rank_ids == nullptr || device_ctx_out == nullptr) return -1;
    if (h->mmap_base == nullptr) {
        std::fprintf(stderr, "[comm_sim rank %d] comm_derive_context: base windows are not allocated\n", h->rank);
        return -1;
    }
    if (rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count) {
        std::fprintf(
            stderr, "[comm_sim rank %d] comm_derive_context: invalid rank_count=%zu domain_rank=%u\n", h->rank,
            rank_count, domain_rank
        );
        return -1;
    }
    if (window_offset + window_size > static_cast<size_t>(h->host_ctx.winSize)) {
        std::fprintf(
            stderr, "[comm_sim rank %d] comm_derive_context: window range [%zu, %zu) exceeds base window size %llu\n",
            h->rank, window_offset, window_offset + window_size, static_cast<unsigned long long>(h->host_ctx.winSize)
        );
        return -1;
    }

    auto *ctx = new (std::nothrow) CommContext{};
    if (ctx == nullptr) return -1;

    ctx->rankId = domain_rank;
    ctx->rankNum = static_cast<uint32_t>(rank_count);
    ctx->winSize = window_size;
    for (size_t i = 0; i < rank_count; ++i) {
        uint32_t base_rank = rank_ids[i];
        if (base_rank >= static_cast<uint32_t>(h->nranks)) {
            std::fprintf(
                stderr, "[comm_sim rank %d] comm_derive_context: rank_ids[%zu]=%u out of range [0, %d)\n", h->rank, i,
                base_rank, h->nranks
            );
            delete ctx;
            return -1;
        }
        ctx->windowsIn[i] = h->host_ctx.windowsIn[base_rank] + window_offset;
        ctx->windowsOut[i] = h->host_ctx.windowsOut[base_rank] + window_offset;
    }

    h->derived_contexts.push_back(ctx);
    *device_ctx_out = reinterpret_cast<uint64_t>(ctx);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] comm_derive_context: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] comm_derive_context: unknown exception\n");
    return -1;
}

extern "C" int comm_barrier(CommHandle h) {
    if (h == nullptr || h->mmap_base == nullptr) return -1;

    // Sense-reversing barrier.  Each caller snapshots `phase` before
    // incrementing `barrier_count`, then waits until `phase` advances.  This
    // ordering — snapshot → increment → wait-for-change — is what makes a
    // back-to-back re-entry race-free: a fast rank that returns from this
    // barrier and immediately re-enters for the NEXT one will read the
    // already-advanced phase as its snapshot, so its own count increment
    // is accounted for the new generation instead of the old.
    //
    // The last rank's (count=0 then phase+1) release-ordered pair ensures
    // that any rank exiting the wait on the phase change also sees the
    // reset count before it can contribute to the next barrier, so
    // concurrent re-entry cannot corrupt the pending generation.
    auto *hdr = static_cast<SharedHeader *>(h->mmap_base);
    int phase = __atomic_load_n(&hdr->barrier_phase, __ATOMIC_ACQUIRE);
    int arrived = __atomic_add_fetch(&hdr->barrier_count, 1, __ATOMIC_ACQ_REL);

    if (arrived == h->nranks) {
        __atomic_store_n(&hdr->barrier_count, 0, __ATOMIC_RELEASE);
        __atomic_add_fetch(&hdr->barrier_phase, 1, __ATOMIC_ACQ_REL);
        return 0;
    }

    bool advanced = wait_until(
        [hdr, phase]() {
            return __atomic_load_n(&hdr->barrier_phase, __ATOMIC_ACQUIRE) != phase;
        },
        SIM_COMM_TIMEOUT_SECONDS, BARRIER_POLL_INTERVAL_US
    );
    if (!advanced) {
        std::fprintf(
            stderr, "[comm_sim rank %d] barrier timed out after %ds (phase=%d arrived=%d nranks=%d)\n", h->rank,
            SIM_COMM_TIMEOUT_SECONDS, phase, arrived, h->nranks
        );
        return -1;
    }
    return 0;
}

extern "C" int comm_alloc_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, uint64_t *device_ctx_out, uint64_t *local_window_base_out,
    size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config
) try {
    if (workspace_config && (workspace_config->urma_jetties_per_aiv != 1 || workspace_config->urma_sq_depth != 0 ||
                             workspace_config->rdma_qp_num > 1 || workspace_config->rdma_base_port != 0 ||
                             workspace_config->rdma_local_ip[0] != '\0'))
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (workspace_mask != 0) return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (h == nullptr || rank_ids == nullptr || device_ctx_out == nullptr || local_window_base_out == nullptr ||
        actual_window_size_out == nullptr)
        return -1;
    if (rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count || window_size == 0) {
        std::fprintf(
            stderr, "[comm_sim rank %d] alloc_domain: bad args (rank_count=%zu domain_rank=%u window_size=%zu)\n",
            h->rank, rank_count, domain_rank, window_size
        );
        return -1;
    }
    if (h->domain_allocations.count(allocation_id) > 0) {
        std::fprintf(
            stderr, "[comm_sim rank %d] alloc_domain: allocation_id=%llu already live\n", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    // Sanity-check rank_ids[domain_rank] matches our base rank — same invariant
    // comm_alloc_windows enforces implicitly.  Without this an off-by-one in
    // the caller's domain_rank silently wires another rank's window in.
    if (rank_ids[domain_rank] != static_cast<uint32_t>(h->rank)) {
        std::fprintf(
            stderr, "[comm_sim rank %d] alloc_domain: rank_ids[%u]=%u does not match base rank\n", h->rank, domain_rank,
            rank_ids[domain_rank]
        );
        return -1;
    }

    auto alloc = std::make_unique<DomainAllocation>();
    alloc->rank = static_cast<int>(domain_rank);
    alloc->nranks = static_cast<int>(rank_count);
    alloc->shm_name = make_alloc_shm_name(h->shm_name, allocation_id);

    size_t total = HEADER_SIZE + window_size * rank_count;

    int fd = shm_open(alloc->shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
        alloc->is_creator = true;
        if (ftruncate(fd, static_cast<off_t>(total)) != 0) {
            std::fprintf(
                stderr, "[comm_sim rank %d] alloc_domain: ftruncate failed: %s\n", h->rank, std::strerror(errno)
            );
            close(fd);
            shm_unlink(alloc->shm_name.c_str());
            return -1;
        }
    } else if (errno == EEXIST) {
        fd = shm_open(alloc->shm_name.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: shm_open: %s\n", h->rank, std::strerror(errno));
            return -1;
        }
        bool sized = wait_until(
            [fd, total]() {
                struct stat st;
                return fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= total;
            },
            SIM_COMM_TIMEOUT_SECONDS, FTRUNCATE_POLL_INTERVAL_US
        );
        if (!sized) {
            std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: ftruncate wait timed out\n", h->rank);
            close(fd);
            return -1;
        }
    } else {
        std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: shm_open O_EXCL: %s\n", h->rank, std::strerror(errno));
        return -1;
    }

    void *base = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: mmap: %s\n", h->rank, std::strerror(errno));
        if (alloc->is_creator) shm_unlink(alloc->shm_name.c_str());
        return -1;
    }
    alloc->mmap_base = base;
    alloc->mmap_size = total;

    auto *hdr = static_cast<SharedHeader *>(base);
    if (alloc->is_creator) {
        hdr->per_rank_win_size = window_size;
        hdr->ready_count = 0;
        hdr->barrier_count = 0;
        hdr->barrier_phase = 0;
        hdr->destroy_count = 0;
        __atomic_store_n(&hdr->nranks, alloc->nranks, __ATOMIC_RELEASE);
        __atomic_store_n(&hdr->alloc_done, 1, __ATOMIC_RELEASE);
    } else {
        bool ready = wait_until(
            [hdr]() {
                return __atomic_load_n(&hdr->alloc_done, __ATOMIC_ACQUIRE) != 0;
            },
            SIM_COMM_TIMEOUT_SECONDS, FTRUNCATE_POLL_INTERVAL_US
        );
        if (!ready) {
            std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: alloc_done wait timed out\n", h->rank);
            munmap(alloc->mmap_base, alloc->mmap_size);
            return -1;
        }
    }

    auto *win_base = static_cast<uint8_t *>(base) + HEADER_SIZE;
    alloc->host_ctx = std::make_unique<CommContext>();
    auto &ctx = *alloc->host_ctx;

    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(rank_count);
    ctx.winSize = window_size;
    for (size_t i = 0; i < rank_count; ++i) {
        uint64_t addr = reinterpret_cast<uint64_t>(win_base + i * window_size);
        ctx.windowsIn[i] = addr;
        ctx.windowsOut[i] = addr;
    }

    // Zero this rank's local window so scratch/signal protocols see a known
    // initial state — matches the static-bootstrap contract (which zeroed
    // the base window after alloc).  Kernels on HCCL must not observe
    // stale aclrtMalloc bytes; same contract on sim for parity.
    // The wipe precedes the ready barrier below: once a peer clears that
    // barrier it may store a barrier signal into this window, and a later
    // wipe would erase a signal this rank has not yet waited on.
    uint8_t *local_window = win_base + domain_rank * window_size;
    std::memset(local_window, 0, window_size);

    // ready_count barrier on the subset so all participants finish mapping
    // before any of them returns and starts using the windows.
    __atomic_add_fetch(&hdr->ready_count, 1, __ATOMIC_ACQ_REL);
    bool all_ready = wait_until(
        [hdr, &alloc]() {
            return __atomic_load_n(&hdr->ready_count, __ATOMIC_ACQUIRE) >= alloc->nranks;
        },
        SIM_COMM_TIMEOUT_SECONDS, BARRIER_POLL_INTERVAL_US
    );
    if (!all_ready) {
        std::fprintf(stderr, "[comm_sim rank %d] alloc_domain: ready barrier timed out\n", h->rank);
        munmap(alloc->mmap_base, alloc->mmap_size);
        return -1;
    }

    *device_ctx_out = reinterpret_cast<uint64_t>(alloc->host_ctx.get());
    *local_window_base_out = reinterpret_cast<uint64_t>(local_window);
    *actual_window_size_out = window_size;
    h->domain_allocations.emplace(allocation_id, std::move(alloc));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] alloc_domain: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] alloc_domain: unknown exception\n");
    return -1;
}

extern "C" int comm_query_domain_allocation(
    CommHandle h, uint64_t allocation_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
) try {
    if (count_out == nullptr) return -1;
    *count_out = 0;
    if (h == nullptr) return -1;
    const auto found = h->domain_allocations.find(allocation_id);
    if (found == h->domain_allocations.end() || !found->second) return -1;
    const auto &owner = *found->second;
    if (!owner.host_ctx || owner.mmap_base == nullptr || owner.nranks <= 0 ||
        owner.nranks > static_cast<int>(COMM_MAX_RANK_NUM) || owner.mmap_size <= HEADER_SIZE)
        return -1;
    const size_t rank_count = static_cast<size_t>(owner.nranks);
    const size_t payload_bytes = owner.mmap_size - HEADER_SIZE;
    if (payload_bytes % rank_count != 0) return -1;
    const size_t window_bytes = payload_bytes / rank_count;
    std::vector<CommAllocationSpan> views;
    views.reserve(rank_count + 1);
    views.push_back({reinterpret_cast<uint64_t>(owner.host_ctx.get()), sizeof(CommContext)});
    const auto mapping_base = reinterpret_cast<uint64_t>(owner.mmap_base);
    if (owner.mmap_size > std::numeric_limits<uint64_t>::max() - mapping_base) return -1;
    const auto base = mapping_base + HEADER_SIZE;
    for (size_t rank = 0; rank < rank_count; ++rank) {
        views.push_back({base + rank * window_bytes, window_bytes});
    }
    return simpler::comm::publish_domain_allocation_views(views, spans, capacity, count_out);
} catch (...) {
    if (count_out != nullptr) *count_out = 0;
    return -1;
}

extern "C" int
comm_release_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) try {
    // The shm header's `destroy_count` atomic is the subset-scoped release
    // barrier — every subset member bumps it under acquire-release semantics
    // until it reaches the per-allocation `nranks`, at which point the last
    // rank unlinks the shm.  domain_rank / rank_count from the API contract
    // are therefore redundant here (each rank's identity is already
    // implicit in its mmap state), but we keep them for API symmetry with
    // HCCL, whose file_barrier needs both.  The runtime sanity-check below
    // catches a caller that mismatches the alloc-time subset size.
    if (h == nullptr) return -1;
    auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end()) {
        std::fprintf(
            stderr, "[comm_sim rank %d] release_domain: allocation_id=%llu not found\n", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    auto &alloc = it->second;
    if (static_cast<size_t>(alloc->nranks) != rank_count || static_cast<uint32_t>(alloc->rank) != domain_rank) {
        std::fprintf(
            stderr,
            "[comm_sim rank %d] release_domain: caller (rank_count=%zu, domain_rank=%u) "
            "disagrees with alloc-time (nranks=%d, rank=%d)\n",
            h->rank, rank_count, domain_rank, alloc->nranks, alloc->rank
        );
        return -1;
    }
    int rc = 0;
    if (alloc->mmap_base != nullptr) {
        auto *hdr = static_cast<SharedHeader *>(alloc->mmap_base);
        int gone = __atomic_add_fetch(&hdr->destroy_count, 1, __ATOMIC_ACQ_REL);
        if (gone >= alloc->nranks) {
            munmap(alloc->mmap_base, alloc->mmap_size);
            alloc->mmap_base = nullptr;
            shm_unlink(alloc->shm_name.c_str());
        } else {
            bool drained = wait_until(
                [hdr, &alloc]() {
                    return __atomic_load_n(&hdr->destroy_count, __ATOMIC_ACQUIRE) >= alloc->nranks;
                },
                SIM_COMM_TIMEOUT_SECONDS, DESTROY_POLL_INTERVAL_US
            );
            munmap(alloc->mmap_base, alloc->mmap_size);
            alloc->mmap_base = nullptr;
            if (!drained) {
                std::fprintf(stderr, "[comm_sim rank %d] release_domain: barrier timed out\n", h->rank);
                rc = -1;
            }
        }
    }
    h->domain_allocations.erase(it);
    return rc;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] release_domain: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] release_domain: unknown exception\n");
    return -1;
}

extern "C" int
comm_abort_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) {
    if (h == nullptr) return -1;
    const auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end()) return -1;
    auto &alloc = *it->second;
    if (static_cast<size_t>(alloc.nranks) != rank_count || static_cast<uint32_t>(alloc.rank) != domain_rank) return -1;
    // All allocation requests have joined; no member can import or use this name.
    if (alloc.mmap_base != nullptr) {
        if (munmap(alloc.mmap_base, alloc.mmap_size) != 0) return -1;
        alloc.mmap_base = nullptr;
    }
    if (shm_unlink(alloc.shm_name.c_str()) != 0 && errno != ENOENT) return -1;
    h->domain_allocations.erase(it);
    return 0;
}

extern "C" int comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile,
    CommGlobalDomainDescriptor *descriptor_out, uint64_t *local_window_base_out
) try {
    if (domain_id == 0 || rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count ||
        window_size == 0 || profile != COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM || descriptor_out == nullptr ||
        local_window_base_out == nullptr) {
        return -1;
    }
    std::scoped_lock lock(global_domain_allocations_mutex);
    if (global_domain_allocations.count(domain_id) != 0) {
        return -1;
    }

    std::string identity =
        std::to_string(static_cast<unsigned long long>(domain_id)) + ":" + std::to_string(domain_rank);
    std::string shm_name;
    int fd = -1;
    for (uint32_t attempt = 0; attempt < 64; ++attempt) {
        const auto candidate = attempt == 0 ? identity : identity + ":" + std::to_string(attempt);
        shm_name = make_shm_name(static_cast<uint32_t>(getpid()), hash_id(candidate.c_str()));
        if (shm_name.empty() || shm_name.size() > COMM_GLOBAL_DOMAIN_HANDLE_BYTES) return -1;
        fd = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        // A name held by an earlier process with a reused PID is not ours to remove.
        if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0) {
        const int error = errno;
        std::fprintf(
            stderr, "[comm_sim domain_rank=%u] global_domain_prepare: shm_open(%s) failed: errno=%d (%s)\n",
            domain_rank, shm_name.c_str(), error, std::strerror(error)
        );
        errno = error;
        return -1;
    }
    if (ftruncate(fd, static_cast<off_t>(window_size)) != 0) {
        close(fd);
        shm_unlink(shm_name.c_str());
        return -1;
    }
    void *base = mmap(nullptr, window_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        shm_unlink(shm_name.c_str());
        return -1;
    }
    std::memset(base, 0, window_size);

    auto allocation = std::make_unique<GlobalDomainAllocation>();
    allocation->rank = domain_rank;
    allocation->nranks = rank_count;
    allocation->shm_name = shm_name;
    allocation->local_base = base;
    allocation->mapping_size = window_size;

    CommGlobalDomainDescriptor descriptor{};
    descriptor.version = COMM_GLOBAL_DOMAIN_VERSION;
    descriptor.profile = COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM;
    descriptor.domain_rank = domain_rank;
    descriptor.rank_count = rank_count;
    descriptor.mapping_size = window_size;
    descriptor.handle_size = static_cast<uint32_t>(shm_name.size());
    std::memcpy(descriptor.handle, shm_name.data(), shm_name.size());

    *descriptor_out = descriptor;
    *local_window_base_out = reinterpret_cast<uint64_t>(base);
    global_domain_allocations.emplace(domain_id, std::move(allocation));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] global_domain_prepare: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] global_domain_prepare: unknown exception\n");
    return -1;
}

extern "C" int comm_global_domain_import(
    uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count, uint64_t *device_ctx_out
) try {
    std::scoped_lock lock(global_domain_allocations_mutex);
    auto it = global_domain_allocations.find(domain_id);
    if (it == global_domain_allocations.end() || descriptors == nullptr || device_ctx_out == nullptr) {
        return -1;
    }
    auto &allocation = it->second;
    if (descriptor_count != allocation->nranks || allocation->host_ctx != nullptr ||
        !allocation->peer_mappings.empty() || allocation->release_failed) {
        return -1;
    }

    std::vector<const CommGlobalDomainDescriptor *> rank_order(descriptor_count, nullptr);
    for (size_t i = 0; i < descriptor_count; ++i) {
        const auto &descriptor = descriptors[i];
        if (descriptor.version != COMM_GLOBAL_DOMAIN_VERSION ||
            descriptor.profile != COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM || descriptor.rank_count != allocation->nranks ||
            descriptor.domain_rank >= allocation->nranks || descriptor.mapping_size != allocation->mapping_size ||
            descriptor.handle_size == 0 || descriptor.handle_size > COMM_GLOBAL_DOMAIN_HANDLE_BYTES ||
            rank_order[descriptor.domain_rank] != nullptr) {
            return -1;
        }
        rank_order[descriptor.domain_rank] = &descriptor;
    }

    auto ctx = std::make_unique<CommContext>();
    ctx->rankId = allocation->rank;
    ctx->rankNum = allocation->nranks;
    ctx->winSize = allocation->mapping_size;
    auto &peer_mappings = allocation->peer_mappings;
    peer_mappings.reserve(allocation->nranks - 1);
    for (uint32_t rank = 0; rank < allocation->nranks; ++rank) {
        const auto *descriptor = rank_order[rank];
        if (descriptor == nullptr) {
            return -1;
        }
        void *base = allocation->local_base;
        if (rank != allocation->rank) {
            std::string peer_name(
                reinterpret_cast<const char *>(descriptor->handle), static_cast<size_t>(descriptor->handle_size)
            );
            int fd = shm_open(peer_name.c_str(), O_RDWR, 0600);
            if (fd < 0) {
                return -1;
            }
            base = mmap(nullptr, allocation->mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (base == MAP_FAILED) {
                return -1;
            }
            peer_mappings.emplace_back(base, allocation->mapping_size);
        }
        ctx->windowsIn[rank] = reinterpret_cast<uint64_t>(base);
        ctx->windowsOut[rank] = reinterpret_cast<uint64_t>(base);
    }

    *device_ctx_out = reinterpret_cast<uint64_t>(ctx.get());
    allocation->host_ctx = std::move(ctx);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] global_domain_import: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] global_domain_import: unknown exception\n");
    return -1;
}

extern "C" int comm_global_domain_unmap(uint64_t domain_id) try {
    std::scoped_lock lock(global_domain_allocations_mutex);
    const auto found = global_domain_allocations.find(domain_id);
    if (found == global_domain_allocations.end()) return 0;
    auto &allocation = found->second;
    if (allocation->release_failed) return -1;
    for (auto &mapping : allocation->peer_mappings) {
        if (mapping.base == nullptr) continue;
        if (munmap(mapping.base, mapping.size) != 0) {
            allocation->release_failed = true;
            return -1;
        }
        mapping.base = nullptr;
    }
    allocation->peer_mappings.clear();
    allocation->host_ctx.reset();
    return 0;
} catch (...) {
    return -1;
}

extern "C" int comm_global_domain_release(uint64_t domain_id) try {
    std::scoped_lock lock(global_domain_allocations_mutex);
    auto it = global_domain_allocations.find(domain_id);
    if (it == global_domain_allocations.end()) {
        return 0;
    }
    if (it->second->release_failed || it->second->host_ctx != nullptr || !it->second->peer_mappings.empty()) return -1;
    global_domain_allocations.erase(it);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] global_domain_release: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] global_domain_release: unknown exception\n");
    return -1;
}

extern "C" void comm_notify_cleanup_failed(CommHandle) {}

extern "C" int comm_destroy(CommHandle h) try {
    if (h == nullptr) return -1;

    int rc = 0;
    // Leftover domains use local cleanup after the caller's reclamation guard.
    // An unmapped allocation can still own a name whose unlink failed; abort
    // erases its record only after both cleanup obligations are complete.
    while (!h->domain_allocations.empty()) {
        const auto &entry = *h->domain_allocations.begin();
        if (comm_abort_domain_windows(
                h, entry.first, static_cast<size_t>(entry.second->nranks), static_cast<uint32_t>(entry.second->rank)
            ) != 0) {
            return COMM_RECLAMATION_UNCONFIRMED;
        }
    }
    for (auto *ctx : h->derived_contexts) {
        delete ctx;
    }
    h->derived_contexts.clear();
    if (h->mmap_base != nullptr) {
        auto *hdr = static_cast<SharedHeader *>(h->mmap_base);
        int gone = __atomic_add_fetch(&hdr->destroy_count, 1, __ATOMIC_ACQ_REL);

        // Last rank out unlinks the shm segment.  Earlier ranks wait a bounded
        // time so that, on the common "all ranks destroy in lockstep" path,
        // the unlink actually happens before the next test re-creates it.
        // On a dead-peer path, the timeout elapses, we still munmap and exit,
        // and the segment lingers until /dev/shm is cleared.
        if (gone >= h->nranks) {
            munmap(h->mmap_base, h->mmap_size);
            h->mmap_base = nullptr;
            shm_unlink(h->shm_name.c_str());
        } else {
            bool drained = wait_until(
                [hdr, h]() {
                    return __atomic_load_n(&hdr->destroy_count, __ATOMIC_ACQUIRE) >= h->nranks;
                },
                SIM_COMM_TIMEOUT_SECONDS, DESTROY_POLL_INTERVAL_US
            );
            munmap(h->mmap_base, h->mmap_size);
            h->mmap_base = nullptr;
            if (!drained) {
                std::fprintf(
                    stderr, "[comm_sim rank %d] destroy barrier timed out after %ds; local teardown complete\n",
                    h->rank, SIM_COMM_TIMEOUT_SECONDS
                );
                rc = -1;
            }
        }
    }

    delete h;
    return rc;
} catch (const std::exception &e) {
    std::fprintf(stderr, "[comm_sim] comm_destroy: exception: %s\n", e.what());
    return -1;
} catch (...) {
    std::fprintf(stderr, "[comm_sim] comm_destroy: unknown exception\n");
    return -1;
}
