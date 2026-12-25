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
 * HCCL backend for the comm_* distributed communication API.
 *
 * Implements the five functions declared in host/comm.h using Ascend
 * HCCL (bundled with CANN) for the bootstrap / barrier / teardown plane
 * and the public ACL VMM shareable-handle API (aclrtMallocPhysical +
 * MemExportToShareableHandle / MemImportFromShareableHandle +
 * EnablePeerAccess) for the per-rank symmetric window pool (Path D).
 *
 * Local domains use host-local IPC windows. Global domains use Fabric V2 windows prepared and
 * imported by each participating ChipWorker.
 */

#include "platform_comm/comm.h"
#include "platform_comm/domain_allocation_views.h"
#include "platform_comm/comm_context.h"
#include "platform_comm/comm_domain_onboard.h"
#include "platform_comm/urma_run_lease.h"
#include "runtime_status/error_codes.h"
#include "comm/async/backends/urma/queue_drain.h"
#include "comm/ccu/ccu_domain_owner.h"
#include "ccu_domain_backend_hcomm.h"
#include "host_domain_registration.h"
#include "urma_comm_context.h"
#include "task_interface/ccu_module_package.h"

#include "common/unified_log.h"
#include "common/platform_config.h"
#include "host/file_marker_handshake.h"
#include "host/comm_generation_lease.h"
#include "host/raii_scope_guard.h"
#include "host/runtime_timeout_config.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string_view>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cctype>
#include <climits>
#include <cerrno>
#include <limits>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <map>
#include <new>
#include <set>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>

#include "acl/acl.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_types.h"
#include "pto/comm/async/sdma/sdma_workspace_manager.hpp"
#include "pto/comm/async/urma/urma_workspace_manager.hpp"
#include "pto/comm/async/urma/urma_types.hpp"
#ifndef __gm__
#define __gm__
#endif
#include "pto/comm/async/rdma/rdma_workspace_manager.hpp"
#include "platform_comm/sdma_workspace_onboard.h"

// Thin wrappers around the HCCL public APIs we use. Kept as a translation
// layer in case we need to swap (e.g., InitConfig variant) later.
static inline HcclResult hccl_get_root_info(HcclRootInfo *ri) { return HcclGetRootInfo(ri); }
static inline HcclResult hccl_comm_init_root_info(uint32_t n, const HcclRootInfo *ri, uint32_t r, HcclComm *c) {
    return HcclCommInitRootInfo(n, ri, r, c);
}
static inline HcclResult hccl_barrier(HcclComm c, aclrtStream s) { return HcclBarrier(c, s); }
static inline HcclResult hccl_comm_destroy(HcclComm c) { return HcclCommDestroy(c); }

// ============================================================================
// Internal state
// ============================================================================

// Per-domain dynamic allocation.  One of these per orch.allocate_domain call.
// Owns either the local VMM window and peer VMM imports, or a POSIX Host
// window with local and peer device registrations. The allocation also owns its
// device CommContext and optional communication resources. Only the
// EnablePeerAccess routes are left to aclrtResetDevice at finalize: they are
// process-global and per device-pair, so releasing them per allocation would
// tear down a route a concurrent allocation still uses.
#ifdef SIMPLER_RUNTIME_NAME
static constexpr bool hbg_urma = std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph";
#else
static constexpr bool hbg_urma = false;
#endif

struct DomainPeerWindow {
    void *address = nullptr;
    aclrtDrvMemHandle handle = nullptr;
    bool mapped = false;
};

struct DomainHostPeerWindow {
    uint64_t device_base = 0;
    void *host = nullptr;
    bool registered = false;
};

struct CcuCallableRegistration {
    std::unique_ptr<simpler::ccu::DomainCcuOwner> owner;
    simpler::ccu::HcommDomainSession *session = nullptr;
    std::vector<simpler::ccu::HcommPreparedMission> controls;
    std::vector<uint8_t> package;
    std::vector<uint8_t> definition_identity;
    simpler::ccu::ExpectedBuildIdentity identity{};
    std::vector<uint32_t> rank_ids;
    uint64_t collective_id = 0;
    uint64_t allocation_id = 0;
    uint32_t ccu_id = UINT32_MAX;
    uint64_t acquisition_count = 1;
    std::map<uint64_t, uint64_t> prepared_allocations;
};

struct DomainAllocation {
    int rank = 0;                            // this rank's index within the subset (domain_rank)
    int nranks = 0;                          // subset size
    void *local_buf = nullptr;               // local window device VA
    aclrtDrvMemHandle own_handle = nullptr;  // physical handle backing local_buf
    // Per-peer imports: (mapped VA, imported physical handle).  allocate_domain
    // can cycle repeatedly within one comm handle before any device reset, so
    // these are released explicitly at domain teardown rather than left to reset.
    std::vector<DomainPeerWindow> peer_windows;
    std::vector<DomainHostPeerWindow> host_peer_windows;
    bool local_mapped = false;
    void *host_buf = nullptr;
    size_t host_mapped_bytes = 0;  // Full ACL and mmap range, including any file prefix and tail.
    std::string host_shm_name;
    bool host_shm_owned = false;
    bool host_registered = false;
    bool initialized = false;
    std::atomic<bool> cleanup_failed{false};
    CommWorkspaceConfig workspace_config{1, 0, COMM_CCU_MODE_SCHED, 1, 0, {}};
    uint32_t urma_aiv_count = pto::comm::urma::kUrmaAutoAivCount;
    CcuCallableRegistration *ccu = nullptr;
    std::shared_ptr<simpler::ccu::HcommDomainChannels> ccu_channels;
    std::map<uint64_t, CcuCallableRegistration *> registrations;
    uint64_t active_ccu_run = 0;
    std::vector<uint32_t> rank_ids;
    HcclComm urma_comm = nullptr;
    pto::comm::Workspace urma_workspace{};
    void *urma_workspace_addr = nullptr;
    void *urma_row_owner_storage = nullptr;
    uint64_t urma_row_owner = 0;
    uint64_t urma_drain_report = 0;
    uint64_t published_urma_context = 0;
    std::atomic<uint32_t> active_urma_leases{0};
    std::atomic_bool urma_run_active{false};
    pto::comm::Workspace rdma_workspace{};
    void *rdma_workspace_addr = nullptr;
    CommContext *device_ctx = nullptr;  // aclrtMalloc'd CommContext mirror
    void *ccu_windows = nullptr;
    SimplerCcuWorkspace ccu_workspace{};
    void *ccu_workspace_addr = nullptr;
    size_t mapping_size = 0;
    comm_domain_onboard::HostDomainAllocTimings host_alloc_timings{};
    uint64_t release_vote_attempt = 0;
    std::atomic_bool release_requested{false};
};

struct CcuRunSet {
    uint64_t generation{};
    std::vector<uint64_t> registrations;
    std::map<uint64_t, void *> domain_controls;
    std::map<uint64_t, uint32_t> domain_counts;
    void *ready_controls{};
    void *workspace{};
    bool activated{};
};

struct CommHandle_ {
    int rank;
    int nranks;
    std::string rootinfo_path;
    uint64_t run_token = 0;
    file_marker_handshake::GenerationLease generation_lease;
    bool domain_admission_stopped = false;
    bool domain_release_failed = false;
    // Collectives serialize with one another. Domain admission only takes the short registry lock.
    std::mutex domain_collectives_mutex;
    std::mutex urma_domains_mutex;
    std::weak_ptr<UrmaCommContext> run_context;
    std::optional<uint64_t> last_allocation_id;

    // Caller-owned: supplied to comm_init, never created or destroyed here.
    aclrtStream stream = nullptr;
    HcclComm hccl_comm = nullptr;

    CommContext host_ctx{};
    CommContext *device_ctx = nullptr;
    bool owns_device_ctx = false;
    std::vector<CommContext *> derived_contexts;
    std::map<uint64_t, std::shared_ptr<DomainAllocation>> domain_allocations;
    std::map<uint64_t, std::unique_ptr<CcuCallableRegistration>> ccu_registrations;
    uint64_t next_ccu_registration = 1;
    std::map<uint64_t, CcuRunSet> ccu_run_sets;
    uint64_t next_ccu_run_set = 1;
    simpler::ccu::HcommMissionStreamPool ccu_stream_pool;
    std::unordered_set<uint64_t> ccu_abort_pending_registrations;
    bool ccu_admission_closed = false;
    std::atomic_bool cleanup_failed{false};
    std::atomic_bool destroy_requested{false};
    uint64_t destroy_vote_attempt = 0;
    std::optional<std::chrono::milliseconds> teardown_vote_timeout_for_test;
    std::optional<size_t> host_nohugepage_min_bytes_for_test;
    std::function<int(void *, size_t, int)> host_madvise_for_test;
    CommWorkspace sdma_workspace{};  // Borrowed from the Worker until all domains have closed.
};

// ============================================================================
// Helpers
// ============================================================================

namespace {

static constexpr uint64_t ROOTINFO_MAGIC = 0x50544f5f4843434cULL;  // "PTO_HCCL"

struct RootInfoFileHeader {
    uint64_t magic = ROOTINFO_MAGIC;
    uint64_t run_token = 0;
    uint32_t payload_size = HCCL_ROOT_INFO_BYTES;
    uint32_t reserved = 0;
};

static std::string handshake_dir(const std::string &rootinfo_path) {
    auto last_slash = rootinfo_path.rfind('/');
    if (last_slash == std::string::npos) return ".";
    return rootinfo_path.substr(0, last_slash);
}

static std::string handshake_prefix(const std::string &rootinfo_path) {
    auto last_slash = rootinfo_path.rfind('/');
    return last_slash == std::string::npos ? rootinfo_path : rootinfo_path.substr(last_slash + 1);
}

static std::string run_token_hex(uint64_t run_token) {
    std::ostringstream oss;
    oss << std::hex << run_token;
    return oss.str();
}

static uint64_t make_run_token(int rank) {
    // steady_clock is monotonic and unaffected by NTP or wall-clock jumps;
    // we only need within-host uniqueness for the handshake file naming.
    auto now = std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now())
                   .time_since_epoch()
                   .count();
    uint64_t token = static_cast<uint64_t>(now);
    token ^= static_cast<uint64_t>(getpid()) << 16;
    token ^= static_cast<uint64_t>(rank & 0xFFFF);
    return token;
}

static std::string
barrier_marker_path(const std::string &rootinfo_path, uint64_t run_token, const std::string &tag, int rank) {
    return file_marker_handshake::marker_path(rootinfo_path, run_token, tag, rank);
}

static void log_marker_error(const file_marker_handshake::Result &result) {
    LOG_ERROR(
        "[comm] marker failure stage=%s rank=%d path=%s errno=%d failures=%zu",
        file_marker_handshake::stage_name(result.stage), result.rank, result.path.c_str(), result.system_error.value(),
        result.failure_count
    );
}

static bool cleanup_handshake_files(const std::string &rootinfo_path) {
    const auto result = file_marker_handshake::cleanup(rootinfo_path);
    if (!result.ok()) log_marker_error(result);
    return result.ok();
}

static bool
wait_for_rootinfo(const std::string &path, HcclRootInfo *root_info, uint64_t *run_token, int timeout_sec = 120) {
    constexpr int kLogEverySec = 5;
    for (int i = 0; i < timeout_sec * 10; ++i) {
        std::ifstream f(path, std::ios::binary);
        if (f.good()) {
            RootInfoFileHeader header{};
            f.read(reinterpret_cast<char *>(&header), sizeof(header));
            if (!f.good()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            if (header.magic != ROOTINFO_MAGIC || header.payload_size != HCCL_ROOT_INFO_BYTES) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            f.read(root_info->internal, HCCL_ROOT_INFO_BYTES);
            if (!f.good()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            *run_token = header.run_token;
            return true;
        }
        if (i > 0 && i % (kLogEverySec * 10) == 0) {
            LOG_INFO("[comm] wait_for_rootinfo: still waiting (%ds elapsed) path=%s", i / 10, path.c_str());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

static std::string host_cleanup_failure_path(CommHandle h) {
    if (!h || h->nranks < 2 || h->rootinfo_path.empty()) return {};
    return file_marker_handshake::failure_path(h->rootinfo_path, h->run_token);
}

static void publish_host_cleanup_failure(CommHandle h) noexcept try {
    if (h && !file_marker_handshake::publish_failure(host_cleanup_failure_path(h))) {
        LOG_WARN("[comm rank %d] Host cleanup failure marker could not be published: errno=%d", h->rank, errno);
    }
} catch (...) {
    LOG_WARN("Host cleanup failure marker could not be published");
}

enum class BarrierPoll { Fixed, DeviceStartup };
static constexpr auto kDomainInitialPoll = std::chrono::microseconds(200);
static constexpr auto kBarrierPollLimit = std::chrono::milliseconds(50);

struct DomainPollClock {
    static auto now() { return std::chrono::steady_clock::now(); }
    static void sleep_until(std::chrono::steady_clock::time_point wake) { std::this_thread::sleep_until(wake); }
};

template <typename Clock>
static bool wait_for_domain_poll(
    Clock &clock, std::chrono::microseconds &delay, std::chrono::microseconds limit,
    std::chrono::steady_clock::time_point deadline
) {
    const auto now = clock.now();
    if (now >= deadline) return false;
    clock.sleep_until(std::min(deadline, now + delay));
    delay = std::min(delay * 2, limit);
    return true;
}

template <typename Clock = DomainPollClock>
static bool file_barrier(
    const std::string &rootinfo_path, int rank, int nranks, const std::string &tag, uint64_t run_token,
    int timeout_sec = 120, const std::string &abort_path = {}, BarrierPoll policy = BarrierPoll::Fixed, Clock clock = {}
) {
    const std::string my_marker = barrier_marker_path(rootinfo_path, run_token, tag, rank);
    if (!file_marker_handshake::publish_marker(my_marker)) {
        LOG_ERROR("[comm rank %d] file_barrier('%s') could not publish arrival", rank, tag.c_str());
        return false;
    }

    const auto deadline = clock.now() + std::chrono::seconds(timeout_sec);
    for (int r = 0; r < nranks; ++r) {
        auto poll_delay = policy == BarrierPoll::DeviceStartup ? kDomainInitialPoll : kBarrierPollLimit;
        std::string marker = barrier_marker_path(rootinfo_path, run_token, tag, r);
        while (true) {
            if (!abort_path.empty() && std::ifstream(abort_path).good()) {
                LOG_WARN("[comm rank %d] file_barrier('%s') aborted by failure marker", rank, tag.c_str());
                return false;
            }
            std::ifstream f(marker);
            if (f.good()) break;
            if (!wait_for_domain_poll(clock, poll_delay, kBarrierPollLimit, deadline)) {
                LOG_ERROR(
                    "[comm rank %d] file_barrier('%s') timed out after %ds waiting for rank %d", rank, tag.c_str(),
                    timeout_sec, r
                );
                return false;
            }
        }
    }
    return true;
}

// Release one VMM window — either an own-rank allocation or a peer import; the
// teardown sequence is identical.  `va` must be the mapped address returned by
// aclrtMapMem and `handle` the backing physical handle (from aclrtMallocPhysical
// for an own window, or aclrtMemImportFromShareableHandle for a peer import);
// either may be nullptr before its respective step completed.  Base-comm peer
// imports (alloc_windows_via_ipc) are not tracked and remain reclaimed by
// aclrtResetDevice; per-domain peer imports are tracked and freed via this call.
static void release_own_vmm_window(void *va, aclrtDrvMemHandle handle) {
    if (va != nullptr) {
        aclrtUnmapMem(va);
        aclrtReleaseMemAddress(va);
    }
    if (handle != nullptr) {
        aclrtFreePhysical(handle);
    }
}

// A non-null physical handle identifies VMM storage; RDMA uses aclrtMalloc.
static bool release_domain_window(void *&address, aclrtDrvMemHandle &handle, bool &mapped) {
    if (handle != nullptr) {
        if (mapped) {
            if (aclrtUnmapMem(address) != ACL_SUCCESS) return false;
            mapped = false;
        }
        if (address != nullptr) {
            if (aclrtReleaseMemAddress(address) != ACL_SUCCESS) return false;
            address = nullptr;
        }
        if (aclrtFreePhysical(handle) != ACL_SUCCESS) return false;
        handle = nullptr;
    } else if (address != nullptr) {
        if (aclrtFree(address) != ACL_SUCCESS) return false;
        address = nullptr;
    }
    return true;
}

}  // namespace

// ============================================================================
// API implementation
// ============================================================================

extern "C" CommHandle comm_init(int rank, int nranks, void *stream, const char *rootinfo_path) try {
    if (stream == nullptr) {
        LOG_ERROR("[comm rank %d] comm_init: caller-supplied stream is null", rank);
        return nullptr;
    }
    if (rootinfo_path == nullptr || *rootinfo_path == '\0') {
        LOG_ERROR("[comm rank %d] comm_init: rootinfo_path is null or empty", rank);
        return nullptr;
    }
    if (nranks <= 0 || rank < 0 || rank >= nranks) {
        LOG_ERROR("[comm rank %d] comm_init: invalid rank/nranks (rank=%d, nranks=%d)", rank, rank, nranks);
        return nullptr;
    }
    if (static_cast<uint32_t>(nranks) > COMM_MAX_RANK_NUM) {
        LOG_ERROR("[comm rank %d] comm_init: nranks=%d exceeds COMM_MAX_RANK_NUM=%u", rank, nranks, COMM_MAX_RANK_NUM);
        return nullptr;
    }

    auto *h = new (std::nothrow) CommHandle_{};
    if (!h) return nullptr;

    h->rank = rank;
    h->nranks = nranks;
    h->rootinfo_path = rootinfo_path;
    h->stream = static_cast<aclrtStream>(stream);
    if (!h->generation_lease.acquire(h->rootinfo_path)) {
        LOG_ERROR("[comm rank %d] generation lease unavailable: %s", rank, rootinfo_path);
        delete h;
        return nullptr;
    }

    // NOTE: aclInit / aclrtSetDevice / stream creation are intentionally NOT
    // performed here — the caller (DeviceRunner::ensure_acl_ready + a stream
    // it owns) is responsible for them.  This keeps ACL lifecycle ownership
    // in one place (DeviceRunner) and matches HCCL's API shape, which already
    // takes a caller-supplied stream.

    // RootInfo exchange
    HcclRootInfo rootInfo{};
    if (rank == 0) {
        if (!cleanup_handshake_files(h->rootinfo_path)) {
            delete h;
            return nullptr;
        }
        h->run_token = make_run_token(rank);
        HcclResult hret = hccl_get_root_info(&rootInfo);
        if (hret != HCCL_SUCCESS) {
            LOG_ERROR("[comm rank 0] HcclGetRootInfo failed: %d", (int)hret);
            delete h;
            return nullptr;
        }
        RootInfoFileHeader header{};
        header.run_token = h->run_token;
        std::string tmp_path = h->rootinfo_path + ".tmp." + std::to_string(getpid());
        std::ofstream fout(tmp_path, std::ios::binary | std::ios::trunc);
        fout.write(reinterpret_cast<const char *>(&header), sizeof(header));
        fout.write(rootInfo.internal, HCCL_ROOT_INFO_BYTES);
        fout.close();
        if (!fout.good() || std::rename(tmp_path.c_str(), h->rootinfo_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            delete h;
            return nullptr;
        }
    } else {
        if (!wait_for_rootinfo(h->rootinfo_path, &rootInfo, &h->run_token)) {
            LOG_ERROR("[comm rank %d] Timeout waiting for rootinfo", rank);
            delete h;
            return nullptr;
        }
    }

    if (!file_barrier(h->rootinfo_path, h->rank, h->nranks, "rootinfo_ready", h->run_token)) {
        delete h;
        return nullptr;
    }

    // Init communicator
    HcclResult hret =
        hccl_comm_init_root_info(static_cast<uint32_t>(nranks), &rootInfo, static_cast<uint32_t>(rank), &h->hccl_comm);
    if (hret != HCCL_SUCCESS) {
        LOG_ERROR("[comm rank %d] HcclCommInitRootInfo failed: %d", rank, (int)hret);
        delete h;
        return nullptr;
    }

    return h;
} catch (const std::exception &e) {
    LOG_ERROR("[comm rank %d] comm_init: exception: %s", rank, e.what());
    return nullptr;
} catch (...) {
    LOG_ERROR("[comm rank %d] comm_init: unknown exception", rank);
    return nullptr;
}

namespace {

namespace urma_backend = simpler::comm::async::urma;
using PtoUrmaInfo = pto::comm::urma::UrmaInfo;
using PtoUrmaSq = pto::comm::urma::UrmaWQCtx;
using PtoUrmaCq = pto::comm::urma::UrmaCqCtx;
static_assert(sizeof(PtoUrmaInfo) == sizeof(urma_backend::DrainWorkspace));
static_assert(offsetof(PtoUrmaInfo, rowsPerPeer) == urma_backend::kInfoRows);
static_assert(offsetof(PtoUrmaInfo, rankCount) == urma_backend::kInfoRankCount);
static_assert(offsetof(PtoUrmaInfo, sqPtr) == urma_backend::kInfoSq);
static_assert(offsetof(PtoUrmaInfo, scqPtr) == urma_backend::kInfoScq);
static_assert(offsetof(PtoUrmaInfo, layout) == urma_backend::kInfoLayout);
static_assert(offsetof(PtoUrmaInfo, jettyCount) == urma_backend::kInfoJettyCount);
static_assert(offsetof(PtoUrmaInfo, jettiesPerCore) == urma_backend::kInfoJettiesPerCore);
static_assert(sizeof(PtoUrmaSq) == sizeof(urma_backend::DrainSq));
static_assert(offsetof(PtoUrmaSq, headAddr) == offsetof(urma_backend::DrainSq, head));
static_assert(offsetof(PtoUrmaSq, tailAddr) == urma_backend::kWqTail);
static_assert(offsetof(PtoUrmaSq, depth) == urma_backend::kWqDepth);
static_assert(offsetof(PtoUrmaSq, submittedWqeCount) == offsetof(urma_backend::DrainSq, submitted_cqes));
static_assert(sizeof(PtoUrmaCq) == sizeof(urma_backend::DrainCq));
static_assert(alignof(PtoUrmaCq) == alignof(urma_backend::DrainCq));
static_assert(offsetof(PtoUrmaCq, bufAddr) == urma_backend::kCqBuf);
static_assert(offsetof(PtoUrmaCq, tailAddr) == urma_backend::kCqTail);
static_assert(offsetof(PtoUrmaCq, dbAddr) == urma_backend::kCqDb);
static_assert(offsetof(PtoUrmaCq, cqeShiftSize) == urma_backend::kCqShift);
static_assert(offsetof(PtoUrmaCq, depth) == urma_backend::kCqDepth);
static_assert(offsetof(PtoUrmaCq, dbMode) == urma_backend::kCqDbMode);
static_assert(static_cast<uint32_t>(pto::comm::urma::UrmaDbMode::SW_DB) == urma_backend::kDbModeSw);
static_assert(static_cast<uint32_t>(pto::comm::urma::UrmaLayout::PER_PEER) == urma_backend::kLayoutPerPeer);
static_assert(pto::comm::urma::kUrmaMaxRowsPerPeer == urma_backend::kMaxDrainRowsPerPeer);

struct UrmaDomainReader {
    template <typename T>
    bool read(uint64_t address, T &value) const {
        return aclrtMemcpy(
                   &value, sizeof(value), reinterpret_cast<const void *>(address), sizeof(value),
                   ACL_MEMCPY_DEVICE_TO_HOST
               ) == ACL_SUCCESS;
    }
};

UrmaRunBinding urma_run_binding(const DomainAllocation &alloc) {
    const uint32_t jetties = alloc.workspace_config.urma_jetties_per_aiv;
    return {
        reinterpret_cast<uint64_t>(alloc.urma_workspace.addr),
        alloc.urma_workspace.bytes,
        alloc.urma_row_owner,
        static_cast<uint32_t>(alloc.rank),
        alloc.urma_aiv_count * jetties,
        static_cast<uint32_t>(alloc.nranks),
        jetties
    };
}

}  // namespace

// Only this Worker's published CommContext addresses can authorize queue access.
extern "C" int
acquire_hbg_urma_run(void *handle, const uint64_t *scalars, int32_t count, UrmaRunLease *use, bool allow_acquire) try {
    if constexpr (!hbg_urma) return 0;
    if (count == 0) return 0;
    if (!handle || !scalars || count < 0 || !use || !use->domains.empty()) return COMM_DOMAIN_URMA_CONFIG_INVALID;
    auto *h = static_cast<CommHandle_ *>(handle);
    std::unique_lock guard(h->urma_domains_mutex);
    UrmaRunLease acquired;
    for (auto &[id, allocation] : h->domain_allocations) {
        auto &a = *allocation;
        if (a.published_urma_context == 0 ||
            std::find(scalars, scalars + count, a.published_urma_context) == scalars + count)
            continue;
        if (!allow_acquire) return PTO_RUNTIME_ERR_UNSUPPORTED;
        if (a.cleanup_failed || h->cleanup_failed) return COMM_DOMAIN_URMA_CONFIG_INVALID;
        if (a.release_requested || h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        if (a.urma_run_active.exchange(true)) return COMM_DOMAIN_ADMISSION_STOPPED;
        std::shared_ptr<void> queue_claim(allocation.get(), [keep_alive = allocation](void *) noexcept {
            keep_alive->urma_run_active.store(false, std::memory_order_release);
        });
        a.active_urma_leases.fetch_add(1, std::memory_order_relaxed);
        std::shared_ptr<void> owner(allocation.get(), [keep_alive = allocation](void *) noexcept {
            keep_alive->active_urma_leases.fetch_sub(1, std::memory_order_release);
        });
        acquired.domains.push_back(
            {urma_run_binding(a), std::move(owner), std::move(queue_claim), a.urma_drain_report}
        );
    }
    guard.unlock();
    if (!acquired.domains.empty()) {
        // Claims pin all domains. Clear the shared verdict before handoff so even an
        // aborted launch cannot inherit the previous queue holder's READY report.
        auto *report = reinterpret_cast<UrmaDrainReport *>(acquired.report_address());
        if (!report || aclrtMemset(report, sizeof(*report), 0, sizeof(*report)) != ACL_SUCCESS) {
            LOG_ERROR("URMA Run could not clear the drain report");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    *use = std::move(acquired);
    return 0;
} catch (const std::exception &error) {
    LOG_ERROR("URMA Run could not acquire domain ownership: %s", error.what());
    return COMM_DOMAIN_URMA_CONFIG_INVALID;
} catch (...) {
    LOG_ERROR("URMA Run could not acquire domain ownership");
    return COMM_DOMAIN_URMA_CONFIG_INVALID;
}

void bind_hbg_urma_comm(CommHandle comm, const std::shared_ptr<UrmaCommContext> &context) {
    if constexpr (hbg_urma) {
        std::lock_guard lock(context->mutex);
        comm->run_context = context;
        context->handle.store(comm, std::memory_order_release);
    }
}

namespace {

// Path D: build the per-rank symmetric pool ourselves via the public ACL
// VMM shareable-handle API (aclrtMallocPhysical + ReserveMemAddress +
// MapMem + MemExportToShareableHandle / MemImportFromShareableHandle) and
// open cross-card P2P via aclrtDeviceEnablePeerAccess. aclrtIpcMem* is
// gated on the HCCS exbus capability and returns 507899 on PCIe-attached
// boxes (which report support_shmem_map_exbus=0), so the VMM path is
// the one that works across both HCCS and PCIe topologies. Cross-device
// import (alloc on devN, import onto devM) is supported. See #1037.

// Default per-rank symmetric pool size when comm_alloc_windows is called
// with win_size == 0. Picked to match the HCCL_BUFFSIZE default of the
// pre-Path-D backend so existing callers see no behavioural change.
constexpr uint64_t kDefaultIpcWinSize = 200ULL * 1024 * 1024;
constexpr uint64_t kIpcAnnounceMagic = 0x49504344334d4549ULL;  // "IPCD3MEI"

struct IpcAnnounceFile {
    uint64_t magic;
    uint64_t shareable_handle;  // aclrtMemExportToShareableHandle output
    uint64_t symmetric_addr;
    int32_t pid;
    int32_t device_id;  // ACL logic device id this rank is bound to.
    uint32_t rank;
    uint32_t phy_id;
    uint16_t roce_base_port;
    char roce_ip[64];
    CommCcuWindow ccu_window{};
    int32_t ccu_status = 0;
};

// Announce file path shares the `barrier_<prefix>_..._<rank>.ready` shape so
// cleanup_handshake_files picks it up alongside the file_barrier markers.
// Without this convention these files would accumulate across re-runs.
static std::string ipc_announce_path(const std::string &rootinfo, int rank, uint64_t run_token) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_ipc_announce_" +
           run_token_hex(run_token) + "_" + std::to_string(rank) + ".ready";
}

static bool ipc_write_announce(
    const std::string &rootinfo, int rank, uint64_t run_token, int32_t pid, int32_t device_id, uint64_t shareable_handle
) {
    IpcAnnounceFile a{};
    a.magic = kIpcAnnounceMagic;
    a.shareable_handle = shareable_handle;
    a.pid = pid;
    a.rank = static_cast<uint32_t>(rank);
    a.device_id = device_id;
    std::string p = ipc_announce_path(rootinfo, rank, run_token);
    std::string tmp = p + ".tmp." + std::to_string(getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(&a), sizeof(a));
        if (!f.good()) {
            std::remove(tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), p.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

static bool ipc_read_announce(
    const std::string &rootinfo, int peer, uint64_t run_token, IpcAnnounceFile *out, int timeout_sec = 60
) {
    std::string p = ipc_announce_path(rootinfo, peer, run_token);
    for (int i = 0; i < timeout_sec * 10; ++i) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) {
            IpcAnnounceFile a{};
            f.read(reinterpret_cast<char *>(&a), sizeof(a));
            if (f.good() && a.magic == kIpcAnnounceMagic && a.rank == static_cast<uint32_t>(peer)) {
                *out = a;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// Fills h->host_ctx with rankId/rankNum/winSize/windowsIn[] via VMM
// shareable-handle exchange.  `win_size` is the per-rank pool byte size
// requested by the caller (kDefaultIpcWinSize when 0); it is rounded up to
// the device allocation granularity before mapping, and winSize is stored
// as that aligned value so kernel window math matches the mapped range.
//
// On failure or normal exit, the device-side resources allocated here
// (the own VMM physical handle + mapped VA, peer VMM imports, and any P2P
// routes enabled) are NOT explicitly released. DeviceRunner::finalize
// calls aclrtResetDevice at Worker teardown, which reclaims VMM handles
// and mappings alongside other per-device state. simpler's current usage
// is one comm_init/destroy per Worker lifetime, so the absence of explicit
// cleanup does not accumulate across runs. If a future caller starts
// cycling comm contexts within a single Worker, explicit VMM teardown
// (aclrtUnmapMem + aclrtReleaseMemAddress + aclrtFreePhysical) will need
// to land here.
static int alloc_windows_via_ipc(CommHandle h, uint64_t win_size) {
    const int rank = h->rank;
    const int nranks = h->nranks;
    const std::string &rootinfo = h->rootinfo_path;
    const uint64_t run_token = h->run_token;

    // Discover our own device id. Rank != device in general (e.g. simpler's
    // chip_process spawns rank N on whatever device the resource pool gives
    // it). We need real device ids before any cross-rank ACL setup --
    // EnablePeerAccess takes a peer DEVICE id, not a peer rank.
    int32_t myDevice = -1;
    if (aclrtGetDevice(&myDevice) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: aclrtGetDevice failed", rank);
        return -1;
    }

    // VMM own-window allocation: allocate a physical handle, reserve a VA
    // range, and map the handle into it. MapMem grants read/write access to
    // the device that allocated the handle; this mapping relies on that
    // owner grant and issues no explicit access grant.
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_NORMAL;
    prop.location.id = static_cast<uint32_t>(myDevice);
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    size_t granularity = 0;
    aclError aret = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: GetAllocationGranularity -> %d", rank, static_cast<int>(aret));
        return -1;
    }
    const uint64_t aligned_size =
        granularity == 0 ? win_size : ((win_size + granularity - 1) / granularity) * granularity;

    aclrtDrvMemHandle handle = nullptr;
    aret = aclrtMallocPhysical(&handle, aligned_size, &prop, 0);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: MallocPhysical -> %d", rank, static_cast<int>(aret));
        return -1;
    }
    void *localBuf = nullptr;
    aret = aclrtReserveMemAddress(&localBuf, aligned_size, 0, nullptr, 0);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: ReserveMemAddress -> %d", rank, static_cast<int>(aret));
        aclrtFreePhysical(handle);
        return -1;
    }
    aret = aclrtMapMem(localBuf, aligned_size, 0, handle, 0);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: MapMem -> %d", rank, static_cast<int>(aret));
        aclrtReleaseMemAddress(localBuf);
        aclrtFreePhysical(handle);
        return -1;
    }
    // DISABLE_PID_VALIDATION drops the pid-whitelist requirement: any peer
    // process may import the handle directly, with no separate authorization
    // step or auth barrier.
    uint64_t shareableHandle = 0;
    aret = aclrtMemExportToShareableHandle(
        handle, ACL_MEM_HANDLE_TYPE_NONE, ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, &shareableHandle
    );
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: ExportToShareableHandle -> %d", rank, static_cast<int>(aret));
        release_own_vmm_window(localBuf, handle);
        return -1;
    }

    // Announce (pid, device, shareable handle) and read every peer's announcement.
    const int32_t myPid = static_cast<int32_t>(getpid());
    if (!ipc_write_announce(rootinfo, rank, run_token, myPid, myDevice, shareableHandle)) {
        LOG_ERROR("[comm rank %d] ipc: write_announce failed", rank);
        release_own_vmm_window(localBuf, handle);
        return -1;
    }
    std::vector<IpcAnnounceFile> peers(nranks);
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) {
            peers[p].magic = kIpcAnnounceMagic;
            peers[p].pid = myPid;
            peers[p].rank = static_cast<uint32_t>(rank);
            peers[p].device_id = myDevice;
            peers[p].shareable_handle = shareableHandle;
            continue;
        }
        if (!ipc_read_announce(rootinfo, p, run_token, &peers[p])) {
            LOG_ERROR("[comm rank %d] ipc: read_announce(peer=%d) timed out", rank, p);
            release_own_vmm_window(localBuf, handle);
            return -1;
        }
    }

    // Now we know every peer's device id. Enable cross-card P2P, then run a
    // best-effort confirmation poll. aclrtDeviceEnablePeerAccess is the
    // operative call: it resolves the peer's physical id via the HCCL adapter
    // and opens the HCCS route. Its success is what matters.
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        aclError r = aclrtDeviceEnablePeerAccess(peers[p].device_id, 0);
        if (r != ACL_SUCCESS) {
            // CANN 9.x has no dedicated "already enabled" code, so a non-success
            // here may be a benign re-enable. The poll below is confirmation only.
            LOG_WARN(
                "[comm rank %d] ipc: EnablePeerAccess(peer_dev=%d) -> %d", rank, peers[p].device_id, static_cast<int>(r)
            );
        }
    }
    // Confirmation poll. aclrtDevicePeerAccessStatus and EnablePeerAccess
    // interpret the peer device-id differently under ASCEND_VISIBLE_DEVICES
    // remapping: in the fork-per-chip model each process aclrtSetDevice's only
    // its own device, so the status query cannot resolve the peer's logical id
    // to a physical one and reports status=0 indefinitely even when P2P is up
    // (enable succeeded + full-HCCS topology). So confirm quickly where the API
    // is reliable (ARM/openEuler, non-remapped) and fall through with a warning
    // otherwise; the file_barrier below still synchronizes every rank's enable,
    // and a genuinely dead link surfaces as a kernel-side TWAIT hang. See #1018.
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (true) {
            int32_t status = 0;
            aclError r = aclrtDevicePeerAccessStatus(myDevice, peers[p].device_id, &status);
            if (r != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] ipc: PeerAccessStatus(local_dev=%d peer_dev=%d) -> %d", rank, myDevice,
                    peers[p].device_id, static_cast<int>(r)
                );
                release_own_vmm_window(localBuf, handle);
                return -1;
            }
            if (status == 1) break;
            if (std::chrono::steady_clock::now() >= deadline) {
                LOG_WARN(
                    "[comm rank %d] ipc: P2P status unconfirmed peer=%d peer_dev=%d status=%d "
                    "(proceeding after best-effort enable attempt, see device-remap note)",
                    rank, p, peers[p].device_id, status
                );
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Barrier so every rank has finished its outbound P2P enable+wait. With
    // DISABLE_PID_VALIDATION the import can proceed once peers have published
    // their shareable handles (read above) and P2P is up.
    if (!file_barrier(rootinfo, rank, nranks, "ipc_p2p_ready", run_token)) {
        release_own_vmm_window(localBuf, handle);
        return -1;
    }

    // Base onboard windows publish peer read mappings through windowsIn[].
    // windowsOut[] stays zero in this allocation path.
    // host_ctx was value-initialized at handle construction (CommContext{}),
    // and the idempotency guard in comm_alloc_windows prevents a second entry;
    // no re-zero needed before populating it here.
    h->host_ctx.rankId = static_cast<uint32_t>(rank);
    h->host_ctx.rankNum = static_cast<uint32_t>(nranks);
    h->host_ctx.winSize = aligned_size;
    h->host_ctx.windowsIn[rank] = reinterpret_cast<uint64_t>(localBuf);

    // Import each peer's shareable handle onto our device. The symmetric pool
    // uses one win_size across ranks and all ranks share the chip-type
    // granularity, so every peer's allocation size equals our aligned_size.
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        aclrtDrvMemHandle peerHandle = nullptr;
        aret = aclrtMemImportFromShareableHandle(peers[p].shareable_handle, myDevice, &peerHandle);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] ipc: ImportFromShareableHandle(peer=%d) -> %d", rank, p, static_cast<int>(aret));
            release_own_vmm_window(localBuf, handle);
            return -1;
        }
        void *peerVa = nullptr;
        aret = aclrtReserveMemAddress(&peerVa, aligned_size, 0, nullptr, 0);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] ipc: peer ReserveMemAddress(peer=%d) -> %d", rank, p, static_cast<int>(aret));
            aclrtFreePhysical(peerHandle);
            release_own_vmm_window(localBuf, handle);
            return -1;
        }
        aret = aclrtMapMem(peerVa, aligned_size, 0, peerHandle, 0);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] ipc: peer MapMem(peer=%d) -> %d", rank, p, static_cast<int>(aret));
            aclrtReleaseMemAddress(peerVa);
            aclrtFreePhysical(peerHandle);
            release_own_vmm_window(localBuf, handle);
            return -1;
        }
        // MapMem grants this device read/write access to the imported handle;
        // this peer mapping relies on that owner grant.
        h->host_ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peerVa);
    }

    return 0;
}

// ============================================================================
// Per-domain dynamic allocation (for orch.allocate_domain).
//
// Same Path-D VMM dance as alloc_windows_via_ipc, but on a fresh per-allocation
// local buffer.  Every barrier filename and announce filename is scoped by
// allocation_id so concurrent allocations from different orch.allocate_domain
// calls do not collide.  Participation is by subset (domain_rank within
// rank_count), so non-members of the subset are not involved.
// ============================================================================

// Announce file path scoped by allocation_id so two concurrent allocations
// from different orch calls do not collide.  Same dir + cleanup-friendly
// prefix as the base-comm IPC announce.
static std::string
domain_announce_path(const std::string &rootinfo, uint64_t allocation_id, uint32_t domain_rank, uint64_t run_token) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_alloc_" +
           std::to_string(allocation_id) + "_ipc_announce_" + run_token_hex(run_token) + "_" +
           std::to_string(domain_rank) + ".ready";
}

static bool domain_write_announce(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t domain_rank, uint64_t run_token, int32_t pid,
    int32_t device_id, uint64_t shareable_handle, uint64_t symmetric_addr = 0, uint32_t phy_id = 0,
    uint16_t roce_base_port = 0, const char *roce_ip = nullptr, const CommCcuWindow *ccu_window = nullptr,
    int32_t ccu_status = 0
) {
    IpcAnnounceFile a{};
    a.magic = kIpcAnnounceMagic;
    a.shareable_handle = shareable_handle;
    a.symmetric_addr = symmetric_addr;
    a.pid = pid;
    a.rank = domain_rank;
    a.device_id = device_id;
    a.phy_id = phy_id;
    a.roce_base_port = roce_base_port;
    if (ccu_window != nullptr) a.ccu_window = *ccu_window;
    a.ccu_status = ccu_status;
    if (roce_ip != nullptr) {
        std::snprintf(a.roce_ip, sizeof(a.roce_ip), "%s", roce_ip);
    }
    std::string p = domain_announce_path(rootinfo, allocation_id, domain_rank, run_token);
    std::string tmp = p + ".tmp." + std::to_string(getpid());
    {
        const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, S_IRUSR | S_IWUSR);
        if (fd < 0) return false;
        const auto bytes = write(fd, &a, sizeof(a));
        const int closed = close(fd);
        if (bytes != sizeof(a) || closed != 0) {
            std::remove(tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), p.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

template <typename Clock = DomainPollClock>
static bool domain_read_announce(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t peer_domain_rank, uint64_t run_token,
    IpcAnnounceFile *out, int timeout_sec = 60, const std::string &abort_path = {}, Clock clock = {}
) {
    std::string p = domain_announce_path(rootinfo, allocation_id, peer_domain_rank, run_token);
    const auto deadline = clock.now() + std::chrono::seconds(timeout_sec);
    auto poll_delay = kDomainInitialPoll;
    while (true) {
        if (!abort_path.empty() && std::ifstream(abort_path).good()) {
            LOG_WARN(
                "[comm] domain_read_announce(alloc_id=%llu peer_dr=%u) aborted by peer prepare failure",
                static_cast<unsigned long long>(allocation_id), peer_domain_rank
            );
            return false;
        }
        std::ifstream f(p, std::ios::binary);
        if (f.good()) {
            IpcAnnounceFile a{};
            f.read(reinterpret_cast<char *>(&a), sizeof(a));
            if (f.good() && a.magic == kIpcAnnounceMagic && a.rank == peer_domain_rank) {
                *out = a;
                return true;
            }
        }
        if (!wait_for_domain_poll(clock, poll_delay, std::chrono::milliseconds(100), deadline)) return false;
    }
}

// Tag helper for allocation-scoped file barriers.  Tag is fed straight into
// `file_barrier`, which already namespaces the marker filename by
// rootinfo prefix + run_token + rank, so adding allocation_id to `tag` is
// enough to keep concurrent allocations from sharing a marker file.
static std::string domain_barrier_tag(uint64_t allocation_id, const char *phase) {
    return std::string("alloc_") + std::to_string(allocation_id) + "_" + phase;
}

static std::string device_prepare_failure_path(CommHandle h, uint64_t allocation_id) {
    return barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(allocation_id, "device_failed"), 0);
}

static void publish_prepare_failure(CommHandle h, const std::string &path, const char *domain_kind) {
    if (!file_marker_handshake::publish_failure(path)) {
        LOG_WARN("[comm rank %d] %s domain preparation failure marker could not be published", h->rank, domain_kind);
    }
}

extern "C" uint32_t dma_workspace_supported_mask(void) { return uint32_t{1} << DMA_WORKSPACE_SDMA; }

extern "C" int dma_workspace_channel_count(uint64_t workspace, uint32_t *count) {
    const auto *header = reinterpret_cast<const uint8_t *>(workspace);
    return aclrtMemcpy(
        count, sizeof(*count), header + pto::comm::sdma::kSdmaTotalQueueNumOffset, sizeof(*count),
        ACL_MEMCPY_DEVICE_TO_HOST
    );
}

extern "C" int dma_workspace_provision(uint32_t required_mask, uint64_t *addr_out, int count, void **handle_out) {
    return sdma_workspace_onboard::provision(required_mask, addr_out, count, handle_out);
}

extern "C" int dma_workspace_release(void *handle) { return sdma_workspace_onboard::release(handle); }

extern "C" void dma_workspace_abandon_after_reset(void *handle) { sdma_workspace_onboard::abandon_after_reset(handle); }

extern "C" void comm_bind_sdma_workspace(CommHandle h, const void *owner) {
    h->sdma_workspace = sdma_workspace_onboard::view(owner);
}

static uint32_t compiled_comm_workspaces() {
    uint32_t mask = comm_workspace_bit(CommWorkspaceKind::SDMA);
    mask |= comm_workspace_bit(CommWorkspaceKind::CCU);
    mask |= comm_workspace_bit(CommWorkspaceKind::URMA);
    mask |= comm_workspace_bit(CommWorkspaceKind::RDMA);
    return mask;
}

static bool validate_urma_ranks(CommHandle h, const uint32_t *rank_ids, size_t rank_count, bool host_source) {
    for (size_t i = 0; i < rank_count; ++i) {
        const uint32_t rank = rank_ids[i];
        const uint32_t *previous_end = rank_ids + i;
        if (rank >= static_cast<uint32_t>(h->nranks) || std::find(rank_ids, previous_end, rank) != previous_end) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: URMA rank_ids[%zu]=%u is repeated or outside [0, %d)", h->rank, i, rank,
                h->nranks
            );
            return false;
        }
        if (host_source && rank != i) {
            LOG_ERROR("[comm rank %d] alloc_domain: Host-source URMA requires dense prefix ranks", h->rank);
            return false;
        }
    }
    return true;
}

static int init_urma_row_owners(DomainAllocation &alloc, uint32_t rank_count) {
    constexpr uint64_t mask = alignof(UrmaRowOwner) - 1;
    // Rank count and rows per peer were bounded before the HCCL allocation.
    const uint64_t rows = uint64_t{rank_count} * alloc.urma_aiv_count * alloc.workspace_config.urma_jetties_per_aiv;
    // The final contention unit holds the drain report while this domain's queues are claimed.
    static_assert(sizeof(UrmaDrainReport) <= sizeof(UrmaRowOwner));
    if (rows >= (SIZE_MAX - mask) / sizeof(UrmaRowOwner)) return COMM_DOMAIN_URMA_INIT_FAILED;
    const uint64_t bytes = (rows + 1) * sizeof(UrmaRowOwner);
    if (aclrtMalloc(&alloc.urma_row_owner_storage, bytes + mask, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return COMM_DOMAIN_URMA_INIT_FAILED;
    const auto storage = reinterpret_cast<uint64_t>(alloc.urma_row_owner_storage);
    if (storage == 0 || storage > UINT64_MAX - bytes - mask) return COMM_DOMAIN_URMA_INIT_FAILED;
    const auto owners = (storage + mask) & ~mask;
    if (aclrtMemset(reinterpret_cast<void *>(owners), bytes, 0, bytes) != ACL_SUCCESS)
        return COMM_DOMAIN_URMA_INIT_FAILED;
    alloc.urma_row_owner = owners;
    alloc.urma_drain_report = owners + rows * sizeof(UrmaRowOwner);
    return 0;
}

static int init_urma_workspace(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, uint32_t rank_count, uint32_t domain_rank,
    DomainAllocation &alloc
) try {
    if (h == nullptr || h->hccl_comm == nullptr || alloc.local_buf == nullptr || alloc.mapping_size == 0 ||
        rank_count == 0 || domain_rank >= rank_count) {
        return COMM_DOMAIN_URMA_CONFIG_INVALID;
    }
    // HCCL owns registrations and channels; its lifetime is private to this domain.
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    // HCCL assigns child ranks by position in the base-rank list.
    std::vector<uint32_t> ranks(rank_ids, rank_ids + rank_count);
    if (HcclCreateSubCommConfig == nullptr) return COMM_DOMAIN_URMA_INIT_FAILED;
    const HcclResult result = HcclCreateSubCommConfig(
        &h->hccl_comm, rank_count, ranks.data(), allocation_id, domain_rank, &config, &alloc.urma_comm
    );
    if (result != HCCL_SUCCESS || alloc.urma_comm == nullptr) {
        LOG_ERROR("[comm rank %d] URMA domain communicator init failed: %d", h->rank, static_cast<int>(result));
        return COMM_DOMAIN_URMA_INIT_FAILED;
    }
    uint64_t workspace_size = 0;
    pto::comm::WorkspaceRequest req{};
    req.hcclComm = reinterpret_cast<void *>(alloc.urma_comm);
    req.rankId = domain_rank;
    req.rankNum = rank_count;
    req.symmetricAddr = alloc.local_buf;
    req.symmetricBytes = alloc.mapping_size;
#if PTO_COMM_WORKSPACE_URMA_SUPPORTED
    pto::comm::UrmaTransportConfig urma_config{};
    urma_config.layout = pto::comm::urma::UrmaLayout::PER_PEER;
    urma_config.cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    urma_config.aivCount = alloc.urma_aiv_count;
    urma_config.jettiesPerCore = alloc.workspace_config.urma_jetties_per_aiv;
    urma_config.sqDepth = alloc.workspace_config.urma_sq_depth;
    req.urma = &urma_config;
#endif

    const aclError size_status = pto::comm::PtoCommGetWorkspaceSize(pto::comm::DmaEngine::URMA, req, &workspace_size);
    if (size_status != ACL_SUCCESS || workspace_size == 0) {
        LOG_ERROR("[comm rank %d] URMA GetWorkspaceSize rejected configuration: %d", h->rank, int(size_status));
        return COMM_DOMAIN_URMA_INIT_FAILED;
    }
    if (aclrtMalloc(&alloc.urma_workspace_addr, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return COMM_DOMAIN_URMA_INIT_FAILED;
    }
    pto::comm::Workspace workspace{};
    const aclError status = pto::comm::CreateWorkspace(
        pto::comm::DmaEngine::URMA, req, alloc.urma_workspace_addr, workspace_size, &workspace,
        pto::comm::WorkspaceFailurePolicy::Retain
    );
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] URMA workspace initialization failed: %d", h->rank, int(status));
        if (workspace.impl != nullptr) {
            // Keep the partially initialized manager with the domain allocation.
            alloc.urma_workspace = workspace;
        }
        // Leave alloc.urma_workspace_addr owned by the domain; the abort path
        // performs the only aclrtFree and reports unconfirmed reclamation.
        return COMM_DOMAIN_URMA_INIT_FAILED;
    }
    alloc.urma_workspace = workspace;
    if (workspace.addr != alloc.urma_workspace_addr || workspace.bytes < sizeof(pto::comm::urma::UrmaInfo) ||
        workspace.bytes > workspace_size ||
        reinterpret_cast<uintptr_t>(workspace.addr) % pto::comm::urma::kCacheLineSize != 0) {
        LOG_ERROR("[comm rank %d] URMA manager returned an invalid workspace descriptor", h->rank);
        return COMM_DOMAIN_URMA_WORKSPACE_INVALID;
    }
    if constexpr (hbg_urma) return init_urma_row_owners(alloc, rank_count);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] URMA workspace initialization threw: %s", e.what());
    return COMM_DOMAIN_URMA_INIT_FAILED;
} catch (...) {
    LOG_ERROR("[comm] URMA workspace initialization threw an unknown exception");
    return COMM_DOMAIN_URMA_INIT_FAILED;
}

static bool domain_drained(DomainAllocation &alloc) {
    if (alloc.cleanup_failed || alloc.active_urma_leases.load(std::memory_order_acquire) != 0 ||
        alloc.urma_run_active.load(std::memory_order_acquire))
        return false;
    if (!alloc.initialized) return true;  // Failed initialization never publishes device users.
    for (const auto &[id, registration] : alloc.registrations)
        if (!registration->prepared_allocations.empty() || !registration->owner->drained()) return false;
    return alloc.active_ccu_run == 0 && (!alloc.ccu || alloc.ccu->owner->drained()) &&
           (alloc.urma_workspace.impl == nullptr || alloc.urma_workspace.bytes == 0 ||
            urma_backend::stopped_queues_empty(UrmaDomainReader{}, urma_run_binding(alloc)));
}

// Callers establish local/peer quiescence before closing a published domain.
// Unpublished Init rollback has no device users and needs no release collective.
static bool close_domain_resources(DomainAllocation &alloc) {
    if (alloc.cleanup_failed) return false;
    alloc.cleanup_failed = true;
    if (alloc.ccu) {
        if (!alloc.ccu->owner || !alloc.ccu->owner->drained()) return false;
        alloc.ccu = nullptr;
    }
    for (auto &[id, registration] : alloc.registrations) {
        if (!registration->prepared_allocations.empty() || !registration->owner->close()) return false;
        registration->session = nullptr;
    }
    alloc.registrations.clear();
    if (alloc.ccu_channels && !alloc.ccu_channels->close()) return false;
    alloc.ccu_channels.reset();
    if (alloc.urma_comm != nullptr) {
        if (hccl_comm_destroy(alloc.urma_comm) != HCCL_SUCCESS) return false;
        alloc.urma_comm = nullptr;
    }
    pto::comm::DestroyWorkspace(&alloc.urma_workspace);
    if (alloc.urma_workspace_addr != nullptr) {
        if (aclrtFree(alloc.urma_workspace_addr) != ACL_SUCCESS) return false;
        alloc.urma_workspace_addr = nullptr;
    }
    if (alloc.urma_row_owner_storage != nullptr) {
        if (aclrtFree(alloc.urma_row_owner_storage) != ACL_SUCCESS) return false;
        alloc.urma_row_owner_storage = nullptr;
        alloc.urma_row_owner = 0;
        alloc.urma_drain_report = 0;
    }
    pto::comm::DestroyWorkspace(&alloc.rdma_workspace);
    if (alloc.rdma_workspace_addr != nullptr) {
        if (aclrtFree(alloc.rdma_workspace_addr) != ACL_SUCCESS) return false;
        alloc.rdma_workspace_addr = nullptr;
    }
    if (alloc.device_ctx != nullptr) {
        if (aclrtFree(alloc.device_ctx) != ACL_SUCCESS) return false;
        alloc.device_ctx = nullptr;
    }
    if (alloc.ccu_windows != nullptr) {
        if (aclrtFree(alloc.ccu_windows) != ACL_SUCCESS) return false;
        alloc.ccu_windows = nullptr;
    }
    if (alloc.ccu_workspace_addr != nullptr) {
        if (aclrtFree(alloc.ccu_workspace_addr) != ACL_SUCCESS) return false;
        alloc.ccu_workspace_addr = nullptr;
    }
    for (auto it = alloc.peer_windows.rbegin(); it != alloc.peer_windows.rend(); ++it) {
        if (!release_domain_window(it->address, it->handle, it->mapped)) return false;
    }
    alloc.peer_windows.clear();
    for (auto it = alloc.host_peer_windows.rbegin(); it != alloc.host_peer_windows.rend(); ++it) {
        if (it->registered) {
            if (aclrtHostUnregister(it->host) != ACL_SUCCESS) return false;
            it->registered = false;
        }
        if (it->host != nullptr) {
            if (munmap(it->host, alloc.mapping_size) != 0) return false;
            it->host = nullptr;
        }
    }
    alloc.host_peer_windows.clear();
    if (alloc.host_shm_owned || alloc.host_buf != nullptr) {
        if (alloc.host_registered) {
            if (aclrtHostUnregister(alloc.host_buf) != ACL_SUCCESS) return false;
            alloc.host_registered = false;
            alloc.local_buf = nullptr;
        }
        if (alloc.host_buf != nullptr) {
            if (munmap(alloc.host_buf, alloc.host_mapped_bytes) != 0) return false;
            alloc.host_buf = nullptr;
        }
        if (alloc.host_shm_owned) {
            if (shm_unlink(alloc.host_shm_name.c_str()) != 0 && errno != ENOENT) return false;
        } else {
            LOG_INFO(
                "[comm rank %d] file window cleanup complete: URMA released, ACL unregistered, unmapped", alloc.rank
            );
        }
        alloc.host_shm_owned = false;
    } else if (!release_domain_window(alloc.local_buf, alloc.own_handle, alloc.local_mapped)) {
        return false;
    }
    alloc.cleanup_failed = false;
    return true;
}

struct RdmaBootstrapInfo {
    uint32_t phy_id = 0;
    std::string local_ip;
    uint16_t base_port = 60032;
};

constexpr const char *kDefaultRdmaRootinfoPath = "/etc/hccl_rootinfo.json";
constexpr const char *kDefaultVirtualTopologyPath = "/var/run/ascend-topologyd/virtualTopology.xml";

static bool rdma_split_csv_env(const char *name, std::vector<std::string> &out) {
    const char *value = std::getenv(name);
    if (value == nullptr) return false;
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t b = item.find_first_not_of(" \t");
        if (b == std::string::npos) continue;
        size_t e = item.find_last_not_of(" \t");
        out.push_back(item.substr(b, e - b + 1));
    }
    return !out.empty();
}

static bool rdma_resolve_phy_id_from_runtime(uint32_t &phy_id) {
    using GetDevFn = int (*)(int32_t *);
    using MapFn = int (*)(int32_t, int32_t *);

    auto getDev = reinterpret_cast<GetDevFn>(dlsym(RTLD_DEFAULT, "aclrtGetDevice"));
    auto byUser = reinterpret_cast<MapFn>(dlsym(RTLD_DEFAULT, "aclrtGetPhyDevIdByUserDevId"));
    auto byLogic = reinterpret_cast<MapFn>(dlsym(RTLD_DEFAULT, "aclrtGetPhyDevIdByLogicDevId"));
    auto byIndex = reinterpret_cast<MapFn>(dlsym(RTLD_DEFAULT, "rtGetDevicePhyIdByIndex"));
    if (getDev == nullptr) return false;

    int32_t user_id = -1;
    if (getDev(&user_id) != 0 || user_id < 0) return false;

    int32_t phy = -1;
    if (byUser != nullptr && byUser(user_id, &phy) == 0 && phy >= 0) {
        phy_id = static_cast<uint32_t>(phy);
        return true;
    }
    if (byLogic != nullptr && byLogic(user_id, &phy) == 0 && phy >= 0) {
        phy_id = static_cast<uint32_t>(phy);
        return true;
    }
    if (byIndex != nullptr && byIndex(user_id, &phy) == 0 && phy >= 0) {
        phy_id = static_cast<uint32_t>(phy);
        return true;
    }
    return false;
}

static bool rdma_resolve_phy_id(uint32_t base_rank, uint32_t rank_count, int device_id, uint32_t &phy_id) {
    std::vector<std::string> phy_ids;
    if (rdma_split_csv_env("PTO_ROCE_PHYIDS", phy_ids) && phy_ids.size() == rank_count && base_rank < phy_ids.size()) {
        char *end = nullptr;
        unsigned long parsed = std::strtoul(phy_ids[base_rank].c_str(), &end, 10);
        if (end != phy_ids[base_rank].c_str() && *end == '\0' && parsed <= UINT_MAX) {
            phy_id = static_cast<uint32_t>(parsed);
            return true;
        }
    }
    if (rdma_resolve_phy_id_from_runtime(phy_id)) return true;
    phy_id = static_cast<uint32_t>(device_id);
    LOG_WARN("[comm] RDMA phyId resolution unavailable, falling back to device id %d", device_id);
    return true;
}

static bool parse_u16_env(const char *name, uint16_t &out) {
    const char *value = std::getenv(name);
    if (value == nullptr || *value == '\0') return true;
    char *end = nullptr;
    unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > 65535UL) return false;
    out = static_cast<uint16_t>(parsed);
    return true;
}

static bool rdma_extract_uint_after_key(
    const std::string &s, const std::string &key, size_t from, uint32_t &value, size_t &key_pos
) {
    size_t p = s.find(key, from);
    if (p == std::string::npos) return false;
    key_pos = p;
    p += key.size();
    while (p < s.size() && (s[p] == ':' || std::isspace(static_cast<unsigned char>(s[p])) || s[p] == '"'))
        ++p;
    size_t start = p;
    while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p])))
        ++p;
    if (p == start) return false;
    value = static_cast<uint32_t>(std::strtoul(s.substr(start, p - start).c_str(), nullptr, 10));
    return true;
}

static bool rdma_extract_quoted_after_key(
    const std::string &s, const std::string &key, size_t from, std::string &out, size_t limit
) {
    size_t p = s.find(key, from);
    if (p == std::string::npos || p >= limit) return false;
    p = s.find('"', p + key.size());
    if (p == std::string::npos || p >= limit) return false;
    size_t start = p + 1;
    size_t end = s.find('"', start);
    if (end == std::string::npos || end > limit) return false;
    out = s.substr(start, end - start);
    return true;
}

static bool rdma_looks_like_ipv4(const std::string &value) {
    int dots = 0;
    for (char c : value) {
        if (c == '.') {
            ++dots;
        } else if (!std::isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return dots == 3 && !value.empty();
}

static bool rdma_first_ipv4_in_line(const std::string &line, std::string &ip) {
    size_t p = 0;
    while (p < line.size()) {
        while (p < line.size() && !std::isdigit(static_cast<unsigned char>(line[p])))
            ++p;
        size_t start = p;
        while (p < line.size() && (std::isdigit(static_cast<unsigned char>(line[p])) || line[p] == '.'))
            ++p;
        if (p > start) {
            std::string candidate = line.substr(start, p - start);
            if (rdma_looks_like_ipv4(candidate) && candidate != "255.255.255.0") {
                ip = candidate;
                return true;
            }
        }
    }
    return false;
}

static bool rdma_resolve_local_ip_from_hccn_tool(int device_id, std::string &ip) {
    if (device_id < 0) return false;

    char cmd[256];
    std::snprintf(
        cmd, sizeof(cmd), "/usr/local/Ascend/driver/tools/hccn_tool -g -dev_info -i %d 2>/dev/null", device_id
    );
    std::array<char, 512> buffer{};
    std::string output;
    FILE *pipe = popen(cmd, "r");
    if (pipe != nullptr) {
        while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
            output += buffer.data();
        }
        pclose(pipe);
    }
    if (output.empty()) {
        std::snprintf(cmd, sizeof(cmd), "hccn_tool -g -dev_info -i %d 2>/dev/null", device_id);
        pipe = popen(cmd, "r");
        if (pipe != nullptr) {
            while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
                output += buffer.data();
            }
            pclose(pipe);
        }
    }

    size_t pos = 0;
    while (pos < output.size()) {
        size_t nl = output.find('\n', pos);
        if (nl == std::string::npos) nl = output.size();
        std::string line = output.substr(pos, nl - pos);
        if (line.find('|') != std::string::npos && rdma_first_ipv4_in_line(line, ip)) return true;
        pos = nl + 1;
    }
    return false;
}

static const char *rdma_rootinfo_path() {
    const char *path = std::getenv("PTO_ROCE_ROOTINFO");
    return path != nullptr && *path != '\0' ? path : kDefaultRdmaRootinfoPath;
}

static bool rdma_resolve_local_ip_from_rootinfo(uint32_t phy_id, std::string &ip, const char *rootinfo_path) {
    std::ifstream f(rootinfo_path);
    if (!f.is_open()) return false;

    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    if (s.empty()) return false;

    const std::string device_key = "\"device_id\"";
    const std::string addr_key = "\"addr\"";
    size_t scan = 0;
    while (scan < s.size()) {
        uint32_t dev = 0;
        size_t dev_key_pos = 0;
        if (!rdma_extract_uint_after_key(s, device_key, scan, dev, dev_key_pos)) break;

        size_t next_dev = s.find(device_key, dev_key_pos + device_key.size());
        size_t block_end = next_dev == std::string::npos ? s.size() : next_dev;
        if (dev == phy_id) {
            size_t clos = s.find("\"CLOS\"", dev_key_pos);
            if (clos == std::string::npos || clos >= block_end) return false;
            size_t cur = clos;
            std::string candidate;
            while (rdma_extract_quoted_after_key(s, addr_key, cur, candidate, block_end)) {
                if (rdma_looks_like_ipv4(candidate)) {
                    ip = candidate;
                    return true;
                }
                size_t adv = s.find(addr_key, cur);
                if (adv == std::string::npos || adv >= block_end) break;
                cur = adv + addr_key.size();
            }
            return false;
        }
        scan = block_end;
    }
    return false;
}

static bool rdma_resolve_local_ip_from_virtual_topology(uint32_t phy_id, std::string &ip) {
    if (phy_id > static_cast<uint32_t>(INT_MAX)) return false;
    using ResolveFn = int (*)(int, char *, size_t);

    void *topo_handle = nullptr;
    auto resolve = reinterpret_cast<ResolveFn>(dlsym(RTLD_DEFAULT, "GetRoceIpFromXml"));
    if (resolve == nullptr) {
        topo_handle = dlopen("libtopoaddrinfo.so", RTLD_NOW | RTLD_LOCAL);
        if (topo_handle == nullptr) return false;
        resolve = reinterpret_cast<ResolveFn>(dlsym(topo_handle, "GetRoceIpFromXml"));
    }

    char buffer[64] = {0};
    const bool ok = resolve != nullptr && resolve(static_cast<int>(phy_id), buffer, sizeof(buffer)) == 0 &&
                    rdma_looks_like_ipv4(buffer);
    if (ok) ip = buffer;
    if (topo_handle != nullptr) dlclose(topo_handle);
    return ok;
}

static bool rdma_resolve_local_ip_from_env(uint32_t base_rank, uint32_t rank_count, std::string &ip) {
    const char *local_ip = std::getenv("PTO_ROCE_LOCAL_IP");
    if (local_ip != nullptr && rdma_looks_like_ipv4(local_ip)) {
        ip = local_ip;
        return true;
    }
    std::vector<std::string> ips;
    if (rdma_split_csv_env("PTO_ROCE_IPS", ips) && ips.size() == rank_count && base_rank < ips.size() &&
        rdma_looks_like_ipv4(ips[base_rank])) {
        ip = ips[base_rank];
        return true;
    }
    return false;
}

static bool
resolve_rdma_bootstrap(CommHandle h, uint32_t base_rank, uint32_t rank_count, int device_id, RdmaBootstrapInfo &out) {
    if (h == nullptr || device_id < 0) {
        return false;
    }

    if (!rdma_resolve_phy_id(base_rank, rank_count, device_id, out.phy_id)) return false;
    const char *rootinfo_path = rdma_rootinfo_path();
    if (!rdma_resolve_local_ip_from_rootinfo(out.phy_id, out.local_ip, rootinfo_path) &&
        !rdma_resolve_local_ip_from_virtual_topology(out.phy_id, out.local_ip) &&
        !rdma_resolve_local_ip_from_env(base_rank, rank_count, out.local_ip) &&
        !rdma_resolve_local_ip_from_hccn_tool(device_id, out.local_ip)) {
        LOG_ERROR(
            "[comm rank %d] RDMA bootstrap failed to resolve local RoCE IP "
            "(no usable %s CLOS entry, no usable %s, and no PTO_ROCE_LOCAL_IP / PTO_ROCE_IPS)",
            h->rank, rootinfo_path, kDefaultVirtualTopologyPath
        );
        return false;
    }
    if (!parse_u16_env("PTO_ROCE_BASE_PORT", out.base_port)) {
        LOG_ERROR("[comm rank %d] invalid PTO_ROCE_BASE_PORT", h->rank);
        return false;
    }
    return !out.local_ip.empty();
}

static uint64_t rdma_workspace_bytes(uint32_t rank_count) {
    using namespace pto::comm::rdma;
    using namespace pto::comm::rdma::hns_1825;
    constexpr uint32_t qp_num = 1;
    return sizeof(RdmaInfo) +
           static_cast<uint64_t>(rank_count) *
               (2ULL * sizeof(RoceSqCtx) * qp_num + 2ULL * sizeof(RoceCqCtx) * qp_num + sizeof(RdmaMemInfo));
}

// The HNS1825 RDMA NIC can only DMA to the low GM segment. Native pto-isa
// tests aclrtMalloc(HUGE_FIRST) into 0x1200... (e.g. 0x120000017000, 0x12004c600000)
// and pass; a VMM window reserved with hint=0 lands at 0x1240...000000, which the
// NIC never reaches — WQEs are consumed but no CQE ever appears. aclrtMalloc is
// not guaranteed to avoid that high region, so retry a bounded number of times
// and reject any buffer at or above the VMM region start (0x1240...000000).
// Used only for the RDMA overlay's symmetric buffer; the non-RDMA VMM path is
// unchanged.
static bool aclrt_malloc_low_segment(void **out, size_t size) {
    constexpr uint32_t kMaxAttempts = 16;
    constexpr uintptr_t kVmmRegionStart = UINT64_C(0x124000000000);
    for (uint32_t attempt = 0; attempt < kMaxAttempts; ++attempt) {
        void *buf = nullptr;
        if (aclrtMalloc(&buf, size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || buf == nullptr) {
            continue;
        }
        if (reinterpret_cast<uintptr_t>(buf) < kVmmRegionStart) {
            *out = buf;
            return true;
        }
        aclrtFree(buf);
    }
    return false;
}

// Patch every SQ context's dbCos field in the RDMA device workspace so the
// AICore rings the SQ hardware doorbell with the NIC-configured class of
// service. The workspace is device memory (aclrtMalloc'd by the pto-isa
// workspace manager); we read it back, fix the byte at each RoceSqCtx.dbCos
// (offset 89), and write it back. Returns false if the workspace cannot be
// read or patched back — dbCos is required for the NIC to consume SQ doorbells,
// so a failed patch leaves the workspace unusable.
static bool patch_rdma_workspace_db_cos(void *workspace_addr, uint32_t rank_count) {
    using namespace pto::comm::rdma;
    using namespace pto::comm::rdma::hns_1825;
    if (workspace_addr == nullptr || rank_count == 0) return false;
    constexpr uint8_t kExpectedDbCos = 4;  // NIC-configured cos observed on native pto-isa
    const uint64_t workspace_size = rdma_workspace_bytes(rank_count);
    std::vector<uint8_t> buf(workspace_size);
    if (aclrtMemcpy(buf.data(), buf.size(), workspace_addr, buf.size(), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        LOG_ERROR("[comm] rdma workspace dbCos patch: D2H read failed");
        return false;
    }
    RdmaInfo *info = reinterpret_cast<RdmaInfo *>(buf.data());
    const uint64_t sq_ptr = info->sqPtr;
    if (sq_ptr == 0) {
        LOG_ERROR("[comm] rdma workspace dbCos patch: workspace reports no SQ pointer");
        return false;
    }
    bool patched = false;
    for (uint32_t rank = 0; rank < rank_count; ++rank) {
        const uint64_t sq_off = sq_ptr - reinterpret_cast<uint64_t>(workspace_addr) + rank * sizeof(RoceSqCtx);
        if (sq_off + sizeof(RoceSqCtx) > buf.size()) {
            LOG_ERROR("[comm] rdma workspace dbCos patch: SQ context %u lies outside workspace", rank);
            return false;
        }
        uint8_t *db_cos = buf.data() + sq_off + offsetof(RoceSqCtx, dbCos);
        if (*db_cos == 0) {
            *db_cos = kExpectedDbCos;
            patched = true;
        }
    }
    if (patched) {
        if (aclrtMemcpy(workspace_addr, buf.size(), buf.data(), buf.size(), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            LOG_ERROR("[comm] rdma workspace dbCos patch: H2D write failed");
            return false;
        }
    }
    LOG_INFO(
        "[comm] rdma workspace dbCos patch %s (rank_count=%u)", patched ? "applied" : "already-correct",
        static_cast<unsigned>(rank_count)
    );
    return true;
}

static bool init_rdma_workspace(
    CommHandle h, uint32_t domain_rank, uint32_t rank_count, const RdmaBootstrapInfo &bootstrap,
    const std::vector<IpcAnnounceFile> &peers, void *symmetric_addr, uint64_t symmetric_size,
    DomainAllocation &allocation
) {
    auto &workspace = allocation.rdma_workspace;
    void *&workspace_addr = allocation.rdma_workspace_addr;
    if (workspace.impl != nullptr) return workspace.addr != nullptr;
    if (h == nullptr || symmetric_addr == nullptr || symmetric_size == 0 || domain_rank >= rank_count ||
        peers.size() != rank_count) {
        return false;
    }

    pto::comm::rdma::WorkspaceConfig config{};
    config.rankId = domain_rank;
    config.rankCount = rank_count;
    config.phyId = bootstrap.phy_id;
    config.localIp = bootstrap.local_ip;
    config.basePort = bootstrap.base_port;
    config.symmetricAddr = symmetric_addr;
    config.symmetricSize = symmetric_size;
    config.peerIps.resize(rank_count);
    config.peerPhyIds.resize(rank_count);
    config.peerSymAddrs.resize(rank_count);
    for (uint32_t p = 0; p < rank_count; ++p) {
        if (peers[p].roce_base_port != bootstrap.base_port || peers[p].roce_ip[0] == '\0' ||
            peers[p].symmetric_addr == 0) {
            LOG_ERROR("[comm rank %d] RDMA peer metadata invalid for domain rank %u", h->rank, p);
            return false;
        }
        config.peerIps[p] = peers[p].roce_ip;
        config.peerPhyIds[p] = peers[p].phy_id;
        config.peerSymAddrs[p] = peers[p].symmetric_addr;
    }

    pto::comm::RdmaTransportConfig transport{};
    transport.phyId = config.phyId;
    transport.localIp = config.localIp;
    transport.basePort = config.basePort;
    transport.peerIps = config.peerIps;
    transport.peerPhyIds = config.peerPhyIds;
    transport.peerSymAddrs = config.peerSymAddrs;
    transport.qpNum = config.qpNum;

    pto::comm::WorkspaceRequest req{};
    req.hcclComm = reinterpret_cast<void *>(h->hccl_comm);
    req.rankId = domain_rank;
    req.rankNum = rank_count;
    req.symmetricAddr = symmetric_addr;
    req.symmetricBytes = symmetric_size;
    req.rdma = &transport;

    uint64_t workspace_size = 0;
    if (pto::comm::PtoCommGetWorkspaceSize(pto::comm::DmaEngine::RDMA, req, &workspace_size) != ACL_SUCCESS ||
        workspace_size == 0) {
        LOG_ERROR("[comm rank %d] RDMA GetWorkspaceSize returned zero", h->rank);
        return false;
    }
    if (aclrtMalloc(&workspace_addr, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    const aclError status = pto::comm::CreateWorkspace(
        pto::comm::DmaEngine::RDMA, req, workspace_addr, workspace_size, &workspace,
        pto::comm::WorkspaceFailurePolicy::Retain
    );
    if (status != ACL_SUCCESS) {
        LOG_ERROR(
            "[comm rank %d] RDMA workspace init failed (status=%d rank_id=%u rank_count=%u phy_id=%u ip=%s "
            "base_port=%u peer0_phy=%u peer0_ip=%s peer0_addr=0x%llx peer1_phy=%u peer1_ip=%s "
            "peer1_addr=0x%llx size=%llu)",
            h->rank, static_cast<int>(status), domain_rank, rank_count, bootstrap.phy_id, bootstrap.local_ip.c_str(),
            static_cast<unsigned>(bootstrap.base_port), rank_count > 0 ? peers[0].phy_id : 0,
            rank_count > 0 ? peers[0].roce_ip : "",
            static_cast<unsigned long long>(rank_count > 0 ? peers[0].symmetric_addr : 0),
            rank_count > 1 ? peers[1].phy_id : 0, rank_count > 1 ? peers[1].roce_ip : "",
            static_cast<unsigned long long>(rank_count > 1 ? peers[1].symmetric_addr : 0),
            static_cast<unsigned long long>(symmetric_size)
        );
        // Retain keeps the partially initialized manager and workspace_addr
        // with the domain allocation; close_domain_resources owns teardown.
        return false;
    }

    // The HNS1825 SQ hardware doorbell encodes the QP's class of service in a
    // cos field; if it does not match the NIC's configured value the NIC
    // silently ignores the doorbell (WQEs posted, software doorbell written,
    // but nothing is consumed). The workspace's sq context dbCos is decoded by
    // pto-isa from the HCOMM DbVendorSpecified field; on some pins it resolves
    // to 0 while the NIC expects 4 (as native pto-isa tests observe). Patch the
    // device workspace so AICore rings the doorbell with the NIC-configured cos.
    if (!patch_rdma_workspace_db_cos(workspace.addr, static_cast<uint32_t>(rank_count))) {
        LOG_ERROR("[comm rank %d] RDMA workspace dbCos patch failed", h->rank);
        // Keep the manager with the domain allocation so every rank tears down
        // through the coordinated abort path.
        return false;
    }

    return true;
}

// Performs the per-allocation Path-D dance for one subset rank.  rank_ids
// must list participating BASE-COMM rank ids in domain rank order; this
// rank's domain_rank must match its base rank for the same invariant
// alloc_windows_via_ipc relies on (rank_ids[domain_rank] == h->rank).
//
// Every acquisition is recorded on out; the caller owns commit and rollback.
static int domain_alloc_via_ipc(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    uint64_t win_size, uint32_t workspace_mask, DomainAllocation *out
) {
    const bool rdma_requested = (workspace_mask & comm_workspace_bit(CommWorkspaceKind::RDMA)) != 0;
    const bool urma_requested = (workspace_mask & comm_workspace_bit(CommWorkspaceKind::URMA)) != 0;
    const bool map_peer_windows = !rdma_requested && !urma_requested;
    const std::string &rootinfo = h->rootinfo_path;
    const uint64_t run_token = h->run_token;
    const int subset_n = static_cast<int>(rank_count);
    const int my_dr = static_cast<int>(domain_rank);
    const std::string abort_path = rank_count > 1 ? device_prepare_failure_path(h, allocation_id) : std::string{};
    RAIIScopeGuard prepare_failure([&] {
        if (!abort_path.empty()) publish_prepare_failure(h, abort_path, "Device");
    });
    aclError aret = ACL_SUCCESS;  // shared by both allocation branches and the ctx upload below

    int32_t myDevice = -1;
    if (aclrtGetDevice(&myDevice) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain: aclrtGetDevice failed", h->rank);
        return -1;
    }

    // Allocate local HBM through VMM and export its handle for domains that
    // map peer windows. URMA Device windows require 2 MiB huge pages
    // (ACL_HBM_MEM_HUGE + HUGE_PAGE_TYPE) verified after mapping and never
    // fall back to normal pages. The RDMA overlay instead aclrtMallocs a buffer
    // in the low GM segment (0x1200...) that the HNS1825 NIC can DMA to — a VMM
    // window reserved with hint=0 lands at 0x1240...000000, which the NIC never
    // reaches (WQEs consumed, no CQE).  RDMA reaches peers via rkey+VA, so no
    // shareable handle is exchanged.
    constexpr uint64_t kUrmaDomainHugePageBytes = 2ULL * 1024 * 1024;
    void *&localBuf = out->local_buf;
    uint64_t aligned_size = win_size;
    aclrtDrvMemHandle &handle = out->own_handle;
    out->rank = my_dr;
    out->nranks = subset_n;
    out->mapping_size = win_size;
    uint64_t shareableHandle = 0;
    if (rdma_requested) {
        if (!aclrt_malloc_low_segment(&localBuf, win_size)) {
            LOG_ERROR("[comm rank %d] alloc_domain: low-segment aclrtMalloc failed", h->rank);
            return -1;
        }
    } else {
        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = urma_requested ? ACL_HBM_MEM_HUGE : ACL_HBM_MEM_NORMAL;
        prop.location.id = static_cast<uint32_t>(myDevice);
        prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        const uint64_t page_type = urma_requested ? HUGE_PAGE_TYPE : NORMAL_PAGE_TYPE;
        size_t granularity = 0;
        aret = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: GetAllocationGranularity failed (alloc_id=%llu req=%llu memAttr=%d "
                "aclError=%d)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                static_cast<int>(prop.memAttr), static_cast<int>(aret)
            );
            return -1;
        }
        if (granularity == 0 || win_size > std::numeric_limits<uint64_t>::max() - (granularity - 1)) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: invalid granularity or align overflow (alloc_id=%llu req=%llu "
                "gran=%zu memAttr=%d)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                granularity, static_cast<int>(prop.memAttr)
            );
            return -1;
        }
        if (urma_requested && granularity != kUrmaDomainHugePageBytes) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: unexpected URMA huge-page granularity (alloc_id=%llu req=%llu "
                "gran=%zu expected=%llu)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                granularity, static_cast<unsigned long long>(kUrmaDomainHugePageBytes)
            );
            return -1;
        }
        aligned_size = ((win_size + granularity - 1) / granularity) * granularity;

        out->mapping_size = aligned_size;
        aclrtDrvMemHandle new_handle = nullptr;
        aret = aclrtMallocPhysical(&new_handle, aligned_size, &prop, 0);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: MallocPhysical failed (alloc_id=%llu req=%llu aligned=%llu gran=%zu "
                "memAttr=%d aclError=%d)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                static_cast<unsigned long long>(aligned_size), granularity, static_cast<int>(prop.memAttr),
                static_cast<int>(aret)
            );
            return -1;
        }
        handle = new_handle;
        void *new_va = nullptr;
        aret = aclrtReserveMemAddress(&new_va, aligned_size, 0, nullptr, page_type);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: ReserveMemAddress failed (alloc_id=%llu req=%llu aligned=%llu "
                "gran=%zu pageType=%llu aclError=%d)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                static_cast<unsigned long long>(aligned_size), granularity, static_cast<unsigned long long>(page_type),
                static_cast<int>(aret)
            );
            return -1;
        }
        localBuf = new_va;
        aret = aclrtMapMem(localBuf, aligned_size, 0, handle, 0);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: MapMem failed (alloc_id=%llu req=%llu aligned=%llu gran=%zu aclError=%d)",
                h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                static_cast<unsigned long long>(aligned_size), granularity, static_cast<int>(aret)
            );
            return -1;
        }
        out->local_mapped = true;
        if (urma_requested) {
            aclrtPtrAttributes attrs{};
            aret = aclrtPointerGetAttributes(localBuf, &attrs);
            if (aret != ACL_SUCCESS || static_cast<uint64_t>(attrs.pageSize) != kUrmaDomainHugePageBytes) {
                // Leave localBuf, own_handle, and local_mapped recorded on out so
                // allocate_domain_windows returns COMM_INITIALIZATION_ABORT_REQUIRED
                // and comm_abort_domain_windows performs the sole reclamation.
                LOG_ERROR(
                    "[comm rank %d] alloc_domain: URMA page size verification failed (alloc_id=%llu req=%llu "
                    "aligned=%llu gran=%zu pageSize=%u expected=%llu aclError=%d)",
                    h->rank, static_cast<unsigned long long>(allocation_id), static_cast<unsigned long long>(win_size),
                    static_cast<unsigned long long>(aligned_size), granularity, attrs.pageSize,
                    static_cast<unsigned long long>(kUrmaDomainHugePageBytes), static_cast<int>(aret)
                );
                return -1;
            }
        }
        if (map_peer_windows) {
            aret = aclrtMemExportToShareableHandle(
                handle, ACL_MEM_HANDLE_TYPE_NONE, ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, &shareableHandle
            );
            if (aret != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] alloc_domain: ExportToShareableHandle -> %d", h->rank, static_cast<int>(aret)
                );
                return -1;
            }
        }
    }

    // Wipe before the handle is published. Publication is the point from which
    // a peer may import this window and store into it — a barrier signal lands
    // there as soon as that peer's kernel runs — so a wipe issued any later can
    // erase a signal the owner has not yet waited on. Kernels take the zeroed
    // tail as the initial value of their barrier-signal slots. The full
    // granularity-aligned mapped range is zeroed to match ctx.winSize.
    aret = aclrtMemset(localBuf, aligned_size, 0, aligned_size);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain: aclrtMemset -> %d", h->rank, static_cast<int>(aret));
        return -1;
    }

    const int32_t myPid = static_cast<int32_t>(getpid());
    const bool ccu_requested = (workspace_mask & comm_workspace_bit(CommWorkspaceKind::CCU)) != 0;
    CommCcuWindow ccu_window{reinterpret_cast<uint64_t>(localBuf), win_size, 0, static_cast<uint32_t>(h->rank), 0};
    const int32_t ccu_status =
        ccu_requested && !simpler::ccu::query_window_token(ccu_window.address, ccu_window.size, ccu_window.token) ? -1 :
                                                                                                                    0;
    RdmaBootstrapInfo rdma_bootstrap{};
    if (rdma_requested &&
        !resolve_rdma_bootstrap(h, domain_rank, static_cast<uint32_t>(rank_count), myDevice, rdma_bootstrap)) {
        return -1;
    }
    if (rdma_requested) {
        if (!domain_write_announce(
                rootinfo, allocation_id, domain_rank, run_token, myPid, myDevice, shareableHandle,
                reinterpret_cast<uint64_t>(localBuf), rdma_bootstrap.phy_id, rdma_bootstrap.base_port,
                rdma_bootstrap.local_ip.c_str()
            )) {
            LOG_ERROR("[comm rank %d] alloc_domain: write_announce failed", h->rank);
            return -1;
        }
    } else {
        if (!domain_write_announce(
                rootinfo, allocation_id, domain_rank, run_token, myPid, myDevice, shareableHandle, 0, 0, 0, nullptr,
                ccu_requested ? &ccu_window : nullptr, ccu_status
            )) {
            LOG_ERROR("[comm rank %d] alloc_domain: write_announce failed", h->rank);
            return -1;
        }
    }
    std::vector<IpcAnnounceFile> peers(subset_n);
    if (ccu_status != 0) {
        LOG_ERROR("[comm rank %d] alloc_domain: CCU window token acquisition failed", h->rank);
        return -1;
    }
    for (int p = 0; p < subset_n; ++p) {
        if (p == my_dr) {
            peers[p].magic = kIpcAnnounceMagic;
            peers[p].pid = myPid;
            peers[p].rank = domain_rank;
            peers[p].device_id = myDevice;
            peers[p].shareable_handle = shareableHandle;
            if (ccu_requested) peers[p].ccu_window = ccu_window;
            if (rdma_requested) {
                peers[p].symmetric_addr = reinterpret_cast<uint64_t>(localBuf);
                peers[p].phy_id = rdma_bootstrap.phy_id;
                peers[p].roce_base_port = rdma_bootstrap.base_port;
                std::snprintf(peers[p].roce_ip, sizeof(peers[p].roce_ip), "%s", rdma_bootstrap.local_ip.c_str());
            }
            continue;
        }
        if (!domain_read_announce(
                rootinfo, allocation_id, static_cast<uint32_t>(p), run_token, &peers[p], 60, abort_path
            )) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: read_announce(alloc_id=%llu peer_dr=%d) failed", h->rank,
                static_cast<unsigned long long>(allocation_id), p
            );
            return -1;
        }
        if (ccu_requested &&
            (peers[p].ccu_status != 0 || peers[p].ccu_window.address == 0 || peers[p].ccu_window.size != win_size)) {
            LOG_ERROR("[comm rank %d] alloc_domain: invalid CCU window from peer %d", h->rank, p);
            return -1;
        }
    }

    // Enable cross-card P2P for every domain peer, then a best-effort
    // confirmation poll. The orch-only allocate_domain model has no base
    // comm_alloc_windows to own the P2P route, so each allocation must
    // (idempotently) ensure it. aclrtDeviceEnablePeerAccess is process-global
    // and per device-pair; once any allocation opens a pair, later ones simply
    // observe it. The enable is the operative call (resolves the peer physical
    // id via the HCCL adapter and opens the HCCS route).
    if (map_peer_windows) {
        for (int p = 0; p < subset_n; ++p) {
            if (p == my_dr) continue;
            aclError r = aclrtDeviceEnablePeerAccess(peers[p].device_id, 0);
            if (r != ACL_SUCCESS) {
                LOG_WARN(
                    "[comm rank %d] alloc_domain: EnablePeerAccess(peer_dev=%d) -> %d", h->rank, peers[p].device_id,
                    static_cast<int>(r)
                );
            }
        }
        // See the device-remap note in alloc_windows_via_ipc: under
        // ASCEND_VISIBLE_DEVICES remapping aclrtDevicePeerAccessStatus cannot
        // resolve a peer that this fork'd single-device process never set, so it
        // reports status=0 even when P2P is up. Confirm quickly where reliable,
        // else fall through with a warning; the file_barrier below synchronizes
        // every rank's enable and a dead link surfaces as a kernel-side hang.
        for (int p = 0; p < subset_n; ++p) {
            if (p == my_dr) continue;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (true) {
                if (!abort_path.empty() && std::ifstream(abort_path).good()) {
                    LOG_WARN(
                        "[comm rank %d] alloc_domain: PeerAccessStatus aborted by peer prepare failure "
                        "(alloc_id=%llu peer_dr=%d)",
                        h->rank, static_cast<unsigned long long>(allocation_id), p
                    );
                    return -1;
                }
                int32_t status = 0;
                aclError r = aclrtDevicePeerAccessStatus(myDevice, peers[p].device_id, &status);
                if (r != ACL_SUCCESS) {
                    LOG_ERROR(
                        "[comm rank %d] alloc_domain: PeerAccessStatus(local_dev=%d peer_dev=%d) -> %d", h->rank,
                        myDevice, peers[p].device_id, static_cast<int>(r)
                    );
                    return -1;
                }
                if (status == 1) break;
                if (std::chrono::steady_clock::now() >= deadline) {
                    LOG_WARN(
                        "[comm rank %d] alloc_domain: P2P status unconfirmed peer_dr=%d peer_dev=%d status=%d "
                        "(proceeding after best-effort enable attempt, see device-remap note)",
                        h->rank, p, peers[p].device_id, status
                    );
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }

    // All ranks have read the peer announcements. For mapped windows, P2P is ready
    // and DISABLE_PID_VALIDATION allows peer handle imports after this barrier.
    // URMA domains synchronize here before initializing their workspace.
    if (!file_barrier(
            rootinfo, my_dr, subset_n, domain_barrier_tag(allocation_id, "p2p_ready"), run_token, 120, abort_path,
            BarrierPoll::DeviceStartup
        )) {
        return -1;
    }
    if (ccu_requested) {
        // Every peer has consumed the credentials; keep no token-bearing bootstrap file.
        const auto path = domain_announce_path(rootinfo, allocation_id, domain_rank, run_token);
        if (std::remove(path.c_str()) != 0) return -1;
    }

    out->rank = my_dr;
    out->nranks = subset_n;
    out->local_buf = localBuf;
    out->own_handle = handle;
    CommContext ctx{};
    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(subset_n);
    ctx.winSize = aligned_size;
    if (ccu_requested) {
        simpler::ccu::create_hcomm_domain_channels(
            h->hccl_comm, allocation_id, std::vector<uint32_t>(rank_ids, rank_ids + rank_count), domain_rank,
            out->ccu_channels, static_cast<CommCcuMode>(out->workspace_config.ccu_mode)
        );
        std::vector<CommCcuWindow> windows;
        for (size_t i = 0; i < peers.size(); ++i) {
            if (peers[i].ccu_window.l2_rank != rank_ids[i] || peers[i].ccu_window.reserved != 0) return -1;
            windows.push_back(peers[i].ccu_window);
        }
        const size_t bytes = windows.size() * sizeof(CommCcuWindow);
        if (aclrtMalloc(&out->ccu_windows, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMemcpy(out->ccu_windows, bytes, windows.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
            return -1;
        auto &workspace = out->ccu_workspace;
        workspace.struct_size = sizeof(workspace);
        workspace.windows_addr = reinterpret_cast<uint64_t>(out->ccu_windows);
        workspace.window_count = windows.size();
        workspace.window_size = sizeof(CommCcuWindow);
        if (aclrtMalloc(&out->ccu_workspace_addr, sizeof(workspace), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMemcpy(
                out->ccu_workspace_addr, sizeof(workspace), &workspace, sizeof(workspace), ACL_MEMCPY_HOST_TO_DEVICE
            ) != ACL_SUCCESS)
            return -1;
        set_comm_workspace(
            ctx, CommWorkspaceKind::CCU, reinterpret_cast<uint64_t>(out->ccu_workspace_addr), sizeof(workspace)
        );
    }
    if ((workspace_mask & comm_workspace_bit(CommWorkspaceKind::SDMA)) != 0) {
        comm_workspace<CommWorkspaceKind::SDMA>(ctx) = h->sdma_workspace;
    }
    if (urma_requested) {
        const int urma_rc =
            init_urma_workspace(h, allocation_id, rank_ids, static_cast<uint32_t>(rank_count), domain_rank, *out);
        if (urma_rc != 0) return urma_rc;
        set_comm_workspace(
            ctx, CommWorkspaceKind::URMA, reinterpret_cast<uint64_t>(out->urma_workspace.addr),
            out->urma_workspace.bytes
        );
    }
    if (rdma_requested) {
        if (!init_rdma_workspace(
                h, domain_rank, static_cast<uint32_t>(rank_count), rdma_bootstrap, peers, localBuf, aligned_size, *out
            )) {
            return -1;
        }
        set_comm_workspace(
            ctx, CommWorkspaceKind::RDMA, reinterpret_cast<uint64_t>(out->rdma_workspace.addr),
            out->rdma_workspace.bytes
        );
    }
    ctx.windowsIn[my_dr] = reinterpret_cast<uint64_t>(localBuf);
    // URMA and RDMA locate remote buffers through their registered memory descriptors.
    if (map_peer_windows) {
        out->peer_windows.reserve(rank_count - 1);
        for (int p = 0; p < subset_n; ++p) {
            if (p == my_dr) continue;
            out->peer_windows.emplace_back();
            auto &peer_window = out->peer_windows.back();
            auto &peerHandle = peer_window.handle;
            aret = aclrtMemImportFromShareableHandle(peers[p].shareable_handle, myDevice, &peerHandle);
            if (aret != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] alloc_domain: ImportFromShareableHandle(peer_dr=%d) -> %d", h->rank, p,
                    static_cast<int>(aret)
                );
                return -1;
            }
            void *&peerVa = peer_window.address;
            aret = aclrtReserveMemAddress(&peerVa, aligned_size, 0, nullptr, 0);
            if (aret != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] alloc_domain: peer ReserveMemAddress(peer_dr=%d) -> %d", h->rank, p,
                    static_cast<int>(aret)
                );
                return -1;
            }
            aret = aclrtMapMem(peerVa, aligned_size, 0, peerHandle, 0);
            if (aret != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] alloc_domain: peer MapMem(peer_dr=%d) -> %d", h->rank, p, static_cast<int>(aret)
                );
                return -1;
            }
            peer_window.mapped = true;
            // MapMem grants this device read/write access to the imported handle.
            ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peerVa);
        }
    }

    if (comm_domain_onboard::upload_context(ctx, out->device_ctx, h->rank, "alloc_domain") != ACL_SUCCESS) return -1;
    out->mapping_size = aligned_size;
    prepare_failure.dismiss();
    return 0;
}

}  // namespace

extern "C" int comm_alloc_windows(CommHandle h, size_t win_size, uint64_t *device_ctx_out) try {
    if (!h || !device_ctx_out) return -1;

    // Idempotency guard: comm_alloc_windows is not re-entrant. The localBuf
    // allocated by alloc_windows_via_ipc is owned by the handle's windowsIn[]
    // entries and is only reclaimed at aclrtResetDevice; calling this twice
    // would leak a full per-rank pool. device_ctx is set on first success.
    if (h->device_ctx != nullptr) {
        LOG_ERROR("[comm rank %d] comm_alloc_windows: already allocated on this handle", h->rank);
        return -1;
    }

    // Path D: DIY symmetric pool on stable ACL VMM shareable handles +
    // EnablePeerAccess. Replaced the prior HcclAllocComResourceByTiling
    // reverse-parse path (broken on CANN 9.0 due to HcclOpResParam ABI
    // drift; see project history). One backend, works on 8.5 and 9.0
    // unchanged.
    const uint64_t effective_win_size = win_size != 0 ? static_cast<uint64_t>(win_size) : kDefaultIpcWinSize;
    if (alloc_windows_via_ipc(h, effective_win_size) != 0) return -1;

    CommContext ctx = h->host_ctx;
    for (auto &workspace : ctx.workspaces)
        workspace = {};
    void *newDevMem = nullptr;
    aclError aRet = aclrtMalloc(&newDevMem, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST);
    if (aRet != ACL_SUCCESS) return -1;
    aRet = aclrtMemcpy(newDevMem, sizeof(CommContext), &ctx, sizeof(CommContext), ACL_MEMCPY_HOST_TO_DEVICE);
    if (aRet != ACL_SUCCESS) {
        aclrtFree(newDevMem);
        return -1;
    }
    h->device_ctx = reinterpret_cast<CommContext *>(newDevMem);
    h->owns_device_ctx = true;
    *device_ctx_out = reinterpret_cast<uint64_t>(h->device_ctx);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] comm_alloc_windows: exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[comm] comm_alloc_windows: unknown exception");
    return -1;
}

extern "C" int comm_get_local_window_base(CommHandle h, uint64_t *base_out) {
    if (!h || !base_out) return -1;
    *base_out = h->host_ctx.windowsIn[h->rank];
    return 0;
}

extern "C" int comm_get_window_size(CommHandle h, size_t *size_out) {
    if (!h || !size_out) return -1;
    *size_out = static_cast<size_t>(h->host_ctx.winSize);
    return 0;
}

extern "C" int comm_derive_context(
    CommHandle h, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank, size_t window_offset,
    size_t window_size, uint64_t *device_ctx_out
) try {
    if (!h || !rank_ids || !device_ctx_out) return -1;
    if (h->host_ctx.rankNum == 0) {
        LOG_ERROR("[comm rank %d] comm_derive_context: base windows are not allocated", h->rank);
        return -1;
    }
    if (rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count) {
        LOG_ERROR(
            "[comm rank %d] comm_derive_context: invalid rank_count=%zu domain_rank=%u", h->rank, rank_count,
            domain_rank
        );
        return -1;
    }
    if (window_offset + window_size > static_cast<size_t>(h->host_ctx.winSize)) {
        LOG_ERROR(
            "[comm rank %d] comm_derive_context: window range [%zu, %zu) exceeds base window size %llu", h->rank,
            window_offset, window_offset + window_size, static_cast<unsigned long long>(h->host_ctx.winSize)
        );
        return -1;
    }

    CommContext ctx{};
    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(rank_count);
    ctx.winSize = window_size;
    for (size_t i = 0; i < rank_count; ++i) {
        uint32_t base_rank = rank_ids[i];
        if (base_rank >= static_cast<uint32_t>(h->nranks)) {
            LOG_ERROR(
                "[comm rank %d] comm_derive_context: rank_ids[%zu]=%u out of range [0, %d)", h->rank, i, base_rank,
                h->nranks
            );
            return -1;
        }
        ctx.windowsIn[i] = h->host_ctx.windowsIn[base_rank] + window_offset;
        ctx.windowsOut[i] = h->host_ctx.windowsOut[base_rank] + window_offset;
    }

    void *newDevMem = nullptr;
    aclError aRet = aclrtMalloc(&newDevMem, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] comm_derive_context: aclrtMalloc failed: %d", h->rank, static_cast<int>(aRet));
        return -1;
    }
    aRet = aclrtMemcpy(newDevMem, sizeof(CommContext), &ctx, sizeof(CommContext), ACL_MEMCPY_HOST_TO_DEVICE);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] comm_derive_context: aclrtMemcpy H2D failed: %d", h->rank, static_cast<int>(aRet));
        aclrtFree(newDevMem);
        return -1;
    }

    auto *derived = reinterpret_cast<CommContext *>(newDevMem);
    h->derived_contexts.push_back(derived);
    *device_ctx_out = reinterpret_cast<uint64_t>(derived);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] comm_derive_context: exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[comm] comm_derive_context: unknown exception");
    return -1;
}

extern "C" int comm_barrier(CommHandle h) {
    if (!h) return -1;
    if (h->cleanup_failed) return COMM_RECLAMATION_UNCONFIRMED;
    aclrtContext caller_context = nullptr;
    aclError rc = aclrtGetCurrentContext(&caller_context);
    if (rc != ACL_SUCCESS) return rc;
    HcclResult hret = hccl_barrier(h->hccl_comm, h->stream);
    // HCCL may change the calling thread's context; the stream belongs to its caller.
    rc = aclrtSetCurrentContext(caller_context);
    if (rc != ACL_SUCCESS) {
        h->cleanup_failed = true;
        publish_host_cleanup_failure(h);
        LOG_ERROR("[comm rank %d] restoring barrier context failed: %d", h->rank, static_cast<int>(rc));
        return rc;
    }
    if (hret != HCCL_SUCCESS) {
        LOG_ERROR("[comm rank %d] HcclBarrier failed: %d", h->rank, static_cast<int>(hret));
        return static_cast<int>(hret);
    }
    const auto timeouts = resolve_runtime_timeout_config(
        {PLATFORM_OP_EXECUTE_TIMEOUT_US, PLATFORM_STREAM_SYNC_TIMEOUT_MS, PLATFORM_SCHEDULER_TIMEOUT_MS}
    );
    rc = aclrtSynchronizeStreamWithTimeout(h->stream, timeouts.stream_sync_timeout_ms);
    if (rc != ACL_SUCCESS) {
        h->cleanup_failed = true;
        publish_host_cleanup_failure(h);
        LOG_ERROR("[comm rank %d] barrier stream completion is unconfirmed: %d", h->rank, static_cast<int>(rc));
    }
    return rc;
}

static void advise_host_domain_nohugepage(CommHandle h, void *host, size_t size, int peer) {
    const size_t min_bytes =
        h->host_nohugepage_min_bytes_for_test.value_or(comm_domain_onboard::kHostDomainNohugepageMinBytes);
    const auto result =
        h->host_madvise_for_test ?
            comm_domain_onboard::apply_host_domain_nohugepage_with(host, size, h->host_madvise_for_test, min_bytes) :
            comm_domain_onboard::apply_host_domain_nohugepage(host, size, min_bytes);
    if (result.failed()) {
        if (peer < 0) {
            LOG_DEBUG(
                "[comm rank %d] MADV_NOHUGEPAGE advisory failed for local window: errno=%d", h->rank, result.error_code
            );
        } else {
            LOG_DEBUG(
                "[comm rank %d] MADV_NOHUGEPAGE advisory failed for peer %d: errno=%d", h->rank, peer, result.error_code
            );
        }
    }
}

static int prepare_host_domain_window(
    CommHandle h, size_t window_size, const char *host_shm_name, DomainAllocation &alloc,
    comm_domain_onboard::HostDomainAllocTimings &timings, const CommHostFile *file
) {
    const auto local_t0 = std::chrono::steady_clock::now();
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return -1;
    const size_t page = static_cast<size_t>(page_size);
    const size_t delta = file ? file->offset % page : 0;
    if (window_size > std::numeric_limits<size_t>::max() - (page - 1) - delta) return -1;
    const size_t size = ((window_size + delta + page - 1) / page) * page;
    if (size > static_cast<size_t>(std::numeric_limits<off_t>::max())) return -1;
    alloc.host_mapped_bytes = size;
    alloc.mapping_size = file ? window_size : size;
    int fd;
    off_t start = 0;
    if (file) {
        fd = open(file->path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) {
            LOG_ERROR("[comm rank %d] file window open failed: errno=%d", h->rank, errno);
            return -1;
        }
        struct stat info{};
        if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_dev != file->device || info.st_ino != file->inode ||
            info.st_size < 0 || file->offset > static_cast<uint64_t>(info.st_size) ||
            window_size > static_cast<uint64_t>(info.st_size) - file->offset) {
            close(fd);
            LOG_ERROR("[comm rank %d] file window identity or range mismatch", h->rank);
            return -1;
        }
        start = static_cast<off_t>(file->offset - delta);
    } else {
        alloc.host_shm_name = std::string("/") + host_shm_name;
        fd = shm_open(alloc.host_shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) return -1;
        alloc.host_shm_owned = true;
        const int reserve_error = posix_fallocate(fd, 0, static_cast<off_t>(size));
        if (reserve_error != 0) {
            close(fd);
            LOG_ERROR("[comm rank %d] Host domain posix_fallocate failed: error=%d", h->rank, reserve_error);
            return -1;
        }
    }
    void *host = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, start);
    const int map_error = errno;
    close(fd);
    if (host == MAP_FAILED) {
        LOG_ERROR("[comm rank %d] Host domain mmap failed: errno=%d", h->rank, map_error);
        return -1;
    }
    alloc.host_buf = host;
    advise_host_domain_nohugepage(h, host, size, -1);
    const auto reg_t0 = std::chrono::steady_clock::now();
    aclError status = aclrtHostRegisterV2(host, size, ACL_HOST_REG_MAPPED);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] Host domain registration failed: %d", h->rank, static_cast<int>(status));
        return -1;
    }
    alloc.host_registered = true;
    status = aclrtHostGetDevicePointer(host, &alloc.local_buf, 0);
    if (status != ACL_SUCCESS || !alloc.local_buf) {
        LOG_ERROR("[comm rank %d] Host device pointer failed: %d", h->rank, static_cast<int>(status));
        return -1;
    }
    if (file) {
        auto *base = static_cast<uint8_t *>(alloc.local_buf);
        alloc.local_buf = base + delta;
        LOG_INFO(
            "[comm rank %d] file inode=%llu offset=%llu ACL register=0 get_pointer=0 base=%p bytes=%zu "
            "URMA start=%p length=%zu",
            h->rank, static_cast<unsigned long long>(file->inode), static_cast<unsigned long long>(file->offset),
            static_cast<void *>(base), size, alloc.local_buf, alloc.mapping_size
        );
    }
    const auto reg_t1 = std::chrono::steady_clock::now();
    timings.local_prep_ms = comm_domain_onboard::host_domain_elapsed_ms(local_t0, reg_t0);
    timings.local_reg_ms = comm_domain_onboard::host_domain_elapsed_ms(reg_t0, reg_t1);
    return 0;
}

static std::string host_prepare_failure_path(CommHandle h, uint64_t allocation_id) {
    return barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(allocation_id, "host_failed"), 0);
}

static void publish_host_prepare_failure(CommHandle h, const std::string &path) {
    publish_prepare_failure(h, path, "Host");
}

static int import_host_peer_window(
    CommHandle h, DomainAllocation &alloc, uint32_t peer, const std::string &name, uint64_t &device_base,
    double &peer_reg_ms
) {
    peer_reg_ms = 0.0;
    const auto path = "/" + name;
    const int fd = shm_open(path.c_str(), O_RDWR | O_CLOEXEC, 0);
    if (fd < 0) {
        LOG_ERROR("[comm rank %d] Host peer %u shm_open failed: errno=%d", h->rank, peer, errno);
        return -1;
    }
    RAIIScopeGuard close_fd([fd] {
        close(fd);
    });
    struct stat info{};
    if (fstat(fd, &info) != 0 || info.st_size != static_cast<off_t>(alloc.mapping_size)) {
        LOG_ERROR("[comm rank %d] Host peer %u backing size does not match the domain", h->rank, peer);
        return -1;
    }
    alloc.host_peer_windows.emplace_back();
    auto &window = alloc.host_peer_windows.back();
    void *host = mmap(nullptr, alloc.mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (host == MAP_FAILED) {
        LOG_ERROR("[comm rank %d] Host peer %u mmap failed: errno=%d", h->rank, peer, errno);
        return -1;
    }
    window.host = host;
    advise_host_domain_nohugepage(h, host, alloc.mapping_size, static_cast<int>(peer));
    const auto reg_t0 = std::chrono::steady_clock::now();
    aclError status = aclrtHostRegisterV2(host, alloc.mapping_size, ACL_HOST_REG_MAPPED);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] Host peer %u registration failed: %d", h->rank, peer, static_cast<int>(status));
        return -1;
    }
    window.registered = true;
    void *device = nullptr;
    status = aclrtHostGetDevicePointer(host, &device, 0);
    peer_reg_ms = comm_domain_onboard::host_domain_elapsed_ms(reg_t0, std::chrono::steady_clock::now());
    if (status != ACL_SUCCESS || device == nullptr) {
        LOG_ERROR("[comm rank %d] Host peer %u device address failed: %d", h->rank, peer, static_cast<int>(status));
        return -1;
    }
    window.device_base = reinterpret_cast<uint64_t>(device);
    device_base = window.device_base;
    return 0;
}

static int map_host_peer_windows(
    CommHandle h, uint64_t allocation_id, const char *local_name, DomainAllocation &alloc, CommContext &ctx,
    const std::string &abort_path, comm_domain_onboard::HostDomainAllocTimings &timings
) {
    if (alloc.nranks == 1) return 0;
    const auto import_t0 = std::chrono::steady_clock::now();
    alloc.host_peer_windows.reserve(alloc.nranks - 1);
    const auto tag = domain_barrier_tag(allocation_id, "host_window");
    const auto local_path = barrier_marker_path(h->rootinfo_path, h->run_token, tag, alloc.rank);
    const auto payload = std::to_string(h->rank) + " " + std::to_string(alloc.mapping_size) + " " + local_name;
    if (!file_marker_handshake::publish_marker(local_path, payload.c_str())) return -1;
    const file_marker_handshake::WaitOptions options;
    const auto deadline = std::chrono::steady_clock::now() + options.timeout;
    // Import peers in ring-staggered order without per-step barriers to disperse initial
    // registration targets across ranks and reduce concurrent registration contention.
    for (int step = 1; step < alloc.nranks; ++step) {
        const int peer = comm_domain_onboard::host_domain_ring_peer(alloc.rank, alloc.nranks, step);
        if (peer < 0) return -1;
        const auto path = barrier_marker_path(h->rootinfo_path, h->run_token, tag, peer);
        const auto wait_t0 = std::chrono::steady_clock::now();
        const auto ready = file_marker_handshake::wait_for_path(
            path, file_marker_handshake::Stage::ARRIVAL_WAIT, peer, deadline, options.poll_interval, abort_path
        );
        timings.peer_wait_ms += comm_domain_onboard::host_domain_elapsed_ms(wait_t0, std::chrono::steady_clock::now());
        if (!ready.ok()) {
            LOG_ERROR("[comm rank %d] Host peer %d window announcement failed", h->rank, peer);
            return -1;
        }
        uint32_t base_rank = UINT32_MAX;
        size_t size = 0;
        std::string name;
        std::ifstream announcement(path);
        if (!(announcement >> base_rank >> size >> name) || base_rank != alloc.rank_ids[peer] ||
            size != alloc.mapping_size || !comm_domain_onboard::valid_host_shm_name(name.c_str())) {
            LOG_ERROR("[comm rank %d] Host peer %d window announcement is invalid", h->rank, peer);
            return -1;
        }
        double peer_reg_ms = 0.0;
        if (import_host_peer_window(h, alloc, static_cast<uint32_t>(peer), name, ctx.windowsIn[peer], peer_reg_ms) != 0)
            return -1;
        timings.peer_reg_ms += peer_reg_ms;
    }
    const auto import_t1 = std::chrono::steady_clock::now();
    timings.peer_import_ms = comm_domain_onboard::host_domain_elapsed_ms(import_t0, import_t1);
    if (!file_barrier(
            h->rootinfo_path, alloc.rank, alloc.nranks, domain_barrier_tag(allocation_id, "host_mapped"), h->run_token,
            120, abort_path
        ))
        return -1;
    const auto barrier_t1 = std::chrono::steady_clock::now();
    timings.barrier_ms = comm_domain_onboard::host_domain_elapsed_ms(import_t1, barrier_t1);
    LOG_INFO(
        "[comm rank %d] Host peer windows mapped: nranks=%d bytes=%zu peer_wait_ms=%.1f peer_reg_ms=%.1f "
        "peer_import_ms=%.1f barrier_ms=%.1f",
        h->rank, alloc.nranks, alloc.mapping_size, timings.peer_wait_ms, timings.peer_reg_ms, timings.peer_import_ms,
        timings.barrier_ms
    );
    std::remove(local_path.c_str());
    return 0;
}

static bool validate_file_mrs(const DomainAllocation &alloc) {
    using pto::comm::urma::UrmaMemInfo;
    pto::comm::urma::UrmaInfo info{};
    const auto base = reinterpret_cast<uint64_t>(alloc.urma_workspace.addr);
    const auto bytes = alloc.urma_workspace.bytes;
    if (!UrmaDomainReader{}.read(base, info) || info.localMrBase != reinterpret_cast<uint64_t>(alloc.local_buf) ||
        info.localMrLength != alloc.mapping_size || info.rankCount != static_cast<uint32_t>(alloc.nranks) ||
        info.layout != pto::comm::urma::UrmaLayout::PER_PEER || !info.rowsPerPeer || info.memPtr < base ||
        info.memPtr - base > bytes)
        return false;
    const uint64_t count = uint64_t{info.rowsPerPeer} * info.rankCount;
    if (count > (bytes - (info.memPtr - base)) / sizeof(UrmaMemInfo)) return false;
    std::vector<UrmaMemInfo> regions(count);
    const auto size = count * sizeof(UrmaMemInfo);
    if (aclrtMemcpy(regions.data(), size, reinterpret_cast<void *>(info.memPtr), size, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS)
        return false;
    for (uint32_t peer = 0; peer < info.rankCount; ++peer) {
        const auto first = static_cast<size_t>(peer) * info.rowsPerPeer;
        const auto address = regions[first].addr;
        if (!address || (peer == static_cast<uint32_t>(alloc.rank) && address != info.localMrBase)) return false;
        for (size_t i = first; i < first + info.rowsPerPeer; ++i) {
            if (regions[i].addr != address || regions[i].len != alloc.mapping_size) return false;
        }
        LOG_INFO(
            "[comm rank %d] file MR peer=%u addr=%p bytes=%zu rows=%u", alloc.rank, peer,
            reinterpret_cast<void *>(address), alloc.mapping_size, info.rowsPerPeer
        );
    }
    return true;
}

static int domain_alloc_host(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const char *host_shm_name, DomainAllocation &alloc,
    const CommHostFile *file
) {
    const auto abort_path = host_prepare_failure_path(h, allocation_id);
    RAIIScopeGuard failure([&] {
        publish_host_prepare_failure(h, abort_path);
    });
    comm_domain_onboard::HostDomainAllocTimings timings{};
    const auto alloc_t0 = std::chrono::steady_clock::now();
    const bool urma = (workspace_mask & comm_workspace_bit(CommWorkspaceKind::URMA)) != 0;
    int rc = prepare_host_domain_window(h, window_size, host_shm_name, alloc, timings, file);
    if (urma && rank_count > 1) {
        // Every rank must have a local window before any rank enters the HCCL collective.
        if (rc == 0) {
            const auto ready_t0 = std::chrono::steady_clock::now();
            if (!file_barrier(
                    h->rootinfo_path, domain_rank, rank_count, domain_barrier_tag(allocation_id, "host_ready"),
                    h->run_token, 120, abort_path
                )) {
                rc = COMM_DOMAIN_URMA_INIT_FAILED;
            } else {
                timings.barrier_ms =
                    comm_domain_onboard::host_domain_elapsed_ms(ready_t0, std::chrono::steady_clock::now());
            }
        }
        if (rc != 0) publish_host_prepare_failure(h, abort_path);
    }
    if (rc != 0) return rc;

    CommContext ctx{};
    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(rank_count);
    ctx.winSize = alloc.mapping_size;
    ctx.windowsIn[domain_rank] = reinterpret_cast<uint64_t>(alloc.local_buf);
    if (!file) ctx.windowsOut[domain_rank] = ctx.windowsIn[domain_rank];
    if (urma) {
        // Remote MR addresses belong to the URMA workspace, not the local device address space.
        const auto urma_t0 = std::chrono::steady_clock::now();
        const int urma_rc = init_urma_workspace(h, allocation_id, rank_ids, rank_count, domain_rank, alloc);
        if (urma_rc != 0) return urma_rc;
        if (file && !validate_file_mrs(alloc)) {
            LOG_ERROR("[comm rank %d] invalid file MR metadata", h->rank);
            return COMM_DOMAIN_URMA_WORKSPACE_INVALID;
        }
        timings.urma_init_ms = comm_domain_onboard::host_domain_elapsed_ms(urma_t0, std::chrono::steady_clock::now());
        set_comm_workspace(
            ctx, CommWorkspaceKind::URMA, reinterpret_cast<uint64_t>(alloc.urma_workspace.addr),
            alloc.urma_workspace.bytes
        );
    } else {
        if (map_host_peer_windows(h, allocation_id, host_shm_name, alloc, ctx, abort_path, timings) != 0) return -1;
    }
    const auto upload_t0 = std::chrono::steady_clock::now();
    if (comm_domain_onboard::upload_context(ctx, alloc.device_ctx, h->rank, "Host domain") != ACL_SUCCESS) return -1;
    const auto alloc_t1 = std::chrono::steady_clock::now();
    timings.upload_ms = comm_domain_onboard::host_domain_elapsed_ms(upload_t0, alloc_t1);
    timings.total_ms = comm_domain_onboard::host_domain_elapsed_ms(alloc_t0, alloc_t1);
    alloc.host_alloc_timings = timings;
    if (urma) {
        LOG_INFO(
            "[comm rank %d] Host domain alloc ready: bytes=%zu nranks=%zu urma=1 local_ms=%.1f local_prep_ms=%.1f "
            "local_reg_ms=%.1f barrier_ms=%.1f urma_init_ms=%.1f upload_ms=%.1f total_ms=%.1f",
            h->rank, alloc.mapping_size, rank_count, timings.local_ms(), timings.local_prep_ms, timings.local_reg_ms,
            timings.barrier_ms, timings.urma_init_ms, timings.upload_ms, timings.total_ms
        );
    } else {
        LOG_INFO(
            "[comm rank %d] Host domain alloc ready: bytes=%zu nranks=%zu urma=0 local_ms=%.1f local_prep_ms=%.1f "
            "local_reg_ms=%.1f peer_wait_ms=%.1f peer_reg_ms=%.1f peer_import_ms=%.1f barrier_ms=%.1f upload_ms=%.1f "
            "total_ms=%.1f",
            h->rank, alloc.mapping_size, rank_count, timings.local_ms(), timings.local_prep_ms, timings.local_reg_ms,
            timings.peer_wait_ms, timings.peer_reg_ms, timings.peer_import_ms, timings.barrier_ms, timings.upload_ms,
            timings.total_ms
        );
    }
    failure.dismiss();
    return 0;
}

static int allocate_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const char *host_shm_name, uint64_t *device_ctx_out,
    uint64_t *local_window_base_out, size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config,
    const CommHostFile *file = nullptr
) try {
    if (!h || !rank_ids || !device_ctx_out || !local_window_base_out || !actual_window_size_out) return -1;
    std::lock_guard collective_lock(h->domain_collectives_mutex);
    if (h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
    const bool host_source = file || host_shm_name;
    if (host_source) {
        if (file) {
            if (host_shm_name || !file->path || !file->path[0] ||
                workspace_mask != comm_workspace_bit(CommWorkspaceKind::URMA))
                return -1;
        } else if (!comm_domain_onboard::valid_host_shm_name(host_shm_name)) return -1;
        if ((workspace_mask & ~comm_workspace_bit(CommWorkspaceKind::URMA)) != 0)
            return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    }
    if (rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count || window_size == 0) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: bad args (rank_count=%zu domain_rank=%u window_size=%zu)", h->rank,
            rank_count, domain_rank, window_size
        );
        return -1;
    }
    if (host_source && workspace_mask == 0) {
        for (size_t rank = 0; rank < rank_count; ++rank) {
            if (rank_ids[rank] >= static_cast<uint32_t>(h->nranks) ||
                std::find(rank_ids, rank_ids + rank, rank_ids[rank]) != rank_ids + rank)
                return -1;
        }
    }
    const bool urma_requested = (workspace_mask & comm_workspace_bit(CommWorkspaceKind::URMA)) != 0;
    if (((workspace_mask & comm_workspace_bit(CommWorkspaceKind::SDMA)) != 0 && !h->sdma_workspace.addr) ||
        (workspace_mask & ~compiled_comm_workspaces()) != 0 ||
        (urma_requested && workspace_mask != comm_workspace_bit(CommWorkspaceKind::URMA)) ||
        ((workspace_mask & comm_workspace_bit(CommWorkspaceKind::RDMA)) != 0 &&
         workspace_mask != comm_workspace_bit(CommWorkspaceKind::RDMA))) {
        LOG_ERROR("[comm rank %d] alloc_domain: unsupported workspace combination 0x%x", h->rank, workspace_mask);
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    }
    if (urma_requested && !validate_urma_ranks(h, rank_ids, rank_count, host_source)) {
        return COMM_DOMAIN_URMA_CONFIG_INVALID;
    }
    const CommWorkspaceConfig config =
        workspace_config ? *workspace_config : CommWorkspaceConfig{1, 0, COMM_CCU_MODE_SCHED, 1, 0, {}};
    if (config.rdma_qp_num > 1 || config.rdma_base_port != 0 || config.rdma_local_ip[0] != '\0') {
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    }
    if (config.ccu_mode > COMM_CCU_MODE_SCHED) {
        LOG_ERROR("[comm rank %d] alloc_domain: invalid CCU mode %u", h->rank, config.ccu_mode);
        return -1;
    }
    const uint32_t jetties = config.urma_jetties_per_aiv;
    const uint32_t depth = config.urma_sq_depth;
    if (jetties == 0 || jetties > pto::comm::urma::kUrmaMaxJettiesPerCore ||
        (depth != 0 && ((depth & (depth - 1)) != 0 || depth > simpler::comm::async::urma::kCqeEntryIdxMask + 1u)) ||
        (!urma_requested && (jetties != 1 || depth != 0))) {
        return COMM_DOMAIN_URMA_CONFIG_INVALID;
    }
    if (h->last_allocation_id && allocation_id <= *h->last_allocation_id) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: allocation_id=%llu already used", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    if (rank_ids[domain_rank] != static_cast<uint32_t>(h->rank)) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: rank_ids[%u]=%u does not match base rank", h->rank, domain_rank,
            rank_ids[domain_rank]
        );
        return urma_requested ? COMM_DOMAIN_URMA_CONFIG_INVALID : -1;
    }
    // The base communicator only needs comm_init to have run (rootinfo_path
    // + run_token are set, used to scope barrier filenames).  We do NOT
    // require comm_alloc_windows on the base in the orch-only model — the
    // dynamic alloc path does its own per-allocation aclrtMalloc + IPC dance.
    if (h->rootinfo_path.empty() || h->hccl_comm == nullptr) {
        LOG_ERROR("[comm rank %d] alloc_domain: base communicator not initialised", h->rank);
        return -1;
    }

    if (h->cleanup_failed) {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    if (h->domain_admission_stopped) return COMM_DOMAIN_ADMISSION_STOPPED;
    uint32_t aiv_count = pto::comm::urma::kUrmaAutoAivCount;
    if (urma_requested) {
        aiv_count = pto::comm::urma::UrmaWorkspaceManager::QueryDeviceAivCount();
        if (aiv_count == 0 || aiv_count > pto::comm::urma::kUrmaMaxRowsPerPeer / jetties) {
            LOG_ERROR(
                "[comm rank %d] URMA queue budget exceeds per-peer limit: AIVs=%u jetties=%u", h->rank, aiv_count,
                jetties
            );
            if (rank_count > 1) {
                if (host_source) {
                    publish_host_prepare_failure(h, host_prepare_failure_path(h, allocation_id));
                } else {
                    publish_prepare_failure(h, device_prepare_failure_path(h, allocation_id), "Device");
                }
            }
            return COMM_DOMAIN_URMA_CONFIG_INVALID;
        }
    }
    auto alloc = std::make_shared<DomainAllocation>();
    {
        std::lock_guard domain_lock(h->urma_domains_mutex);
        h->last_allocation_id = allocation_id;
        h->domain_admission_stopped = true;
        h->domain_allocations.emplace(allocation_id, alloc);
    }
    alloc->workspace_config = config;
    alloc->urma_aiv_count = aiv_count;
    alloc->rank = static_cast<int>(domain_rank);
    alloc->nranks = static_cast<int>(rank_count);
    alloc->rank_ids.assign(rank_ids, rank_ids + rank_count);
    int rc = -1;
    try {
        rc = !host_source ?
                 domain_alloc_via_ipc(
                     h, allocation_id, rank_ids, rank_count, domain_rank, window_size, workspace_mask, alloc.get()
                 ) :
                 domain_alloc_host(
                     h, allocation_id, rank_ids, rank_count, domain_rank, window_size, workspace_mask, host_shm_name,
                     *alloc, file
                 );
    } catch (const std::exception &e) {
        LOG_ERROR("[comm] alloc_domain: exception: %s", e.what());
    } catch (...) {
        LOG_ERROR("[comm] alloc_domain: unknown exception");
    }
    if (rc != 0) {
        // Another rank may not have imported our exported physical handle yet.
        // Keep even failed participants owned until the parent joins all Init
        // requests and sends the unpublished-domain abort to each owner.
        LOG_ERROR("[comm rank %d] alloc_domain: initialization failed with code %d; local abort required", h->rank, rc);
        return COMM_INITIALIZATION_ABORT_REQUIRED;
    }
    {
        std::lock_guard domain_lock(h->urma_domains_mutex);
        if (h->cleanup_failed) return COMM_RECLAMATION_UNCONFIRMED;
        alloc->initialized = true;
        if (alloc->urma_row_owner != 0) alloc->published_urma_context = reinterpret_cast<uint64_t>(alloc->device_ctx);
        h->domain_admission_stopped = false;
    }
    *device_ctx_out = reinterpret_cast<uint64_t>(alloc->device_ctx);
    *local_window_base_out = reinterpret_cast<uint64_t>(alloc->local_buf);
    *actual_window_size_out = alloc->mapping_size;
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] alloc_domain: exception: %s", e.what());
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    LOG_ERROR("[comm] alloc_domain: unknown exception");
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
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
    if (owner.device_ctx == nullptr || !owner.initialized || owner.cleanup_failed || h->cleanup_failed) return -1;
    std::vector<CommAllocationSpan> views;
    views.reserve(owner.peer_windows.size() + owner.host_peer_windows.size() + 2);
    views.push_back({reinterpret_cast<uint64_t>(owner.device_ctx), sizeof(CommContext)});
    views.push_back({reinterpret_cast<uint64_t>(owner.local_buf), owner.mapping_size});
    for (const auto &peer : owner.peer_windows) {
        views.push_back({reinterpret_cast<uint64_t>(peer.address), owner.mapping_size});
    }
    for (const auto &peer : owner.host_peer_windows) {
        if (peer.registered) views.push_back({peer.device_base, owner.mapping_size});
    }
    return simpler::comm::publish_domain_allocation_views(views, spans, capacity, count_out);
} catch (...) {
    if (count_out != nullptr) *count_out = 0;
    return -1;
}

extern "C" int comm_alloc_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, uint64_t *device_ctx_out, uint64_t *local_window_base_out,
    size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config
) {
    return allocate_domain_windows(
        h, allocation_id, rank_ids, rank_count, domain_rank, window_size, workspace_mask, nullptr, device_ctx_out,
        local_window_base_out, actual_window_size_out, workspace_config
    );
}

extern "C" int comm_alloc_host_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const char *host_shm_name, uint64_t *device_ctx_out,
    uint64_t *local_window_base_out, size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config
) {
    if (!comm_domain_onboard::valid_host_shm_name(host_shm_name)) return -1;
    return allocate_domain_windows(
        h, allocation_id, rank_ids, rank_count, domain_rank, window_size, workspace_mask, host_shm_name, device_ctx_out,
        local_window_base_out, actual_window_size_out, workspace_config
    );
}

extern "C" int comm_alloc_file_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const CommHostFile *file, uint64_t *device_ctx_out,
    uint64_t *local_window_base_out, size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config
) {
    if (!file) return -1;
    return allocate_domain_windows(
        h, allocation_id, rank_ids, rank_count, domain_rank, window_size, workspace_mask, nullptr, device_ctx_out,
        local_window_base_out, actual_window_size_out, workspace_config, file
    );
}

extern "C" int comm_register_ccu_callable(
    CommHandle h, uint32_t workspace_mask, uint64_t collective_id, const uint32_t *rank_ids, size_t rank_count,
    uint32_t domain_rank, const void *module_package, size_t module_package_size, const uint8_t sdk_build_id[32],
    const uint8_t pto_isa_build_id[32], uint64_t *registration_id
) {
    uint64_t pending_id = 0;
    try {
        if (h == nullptr || module_package == nullptr || module_package_size == 0 || sdk_build_id == nullptr ||
            pto_isa_build_id == nullptr || registration_id == nullptr || rank_ids == nullptr || rank_count < 2 ||
            domain_rank >= rank_count || rank_ids[domain_rank] != static_cast<uint32_t>(h->rank) || h->cleanup_failed ||
            h->ccu_admission_closed || (workspace_mask & comm_workspace_bit(CommWorkspaceKind::CCU)) == 0 ||
            rank_count != static_cast<size_t>(h->nranks))
            return -1;
        if (h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        const std::vector<uint32_t> ranks(rank_ids, rank_ids + rank_count);
        std::unordered_set<uint32_t> unique;
        for (size_t index = 0; index < ranks.size(); ++index)
            if (ranks[index] != index || !unique.insert(ranks[index]).second) return -1;

        simpler::ccu::ExpectedBuildIdentity identity{};
        std::copy_n(sdk_build_id, identity.sdk.size(), identity.sdk.begin());
        std::copy_n(pto_isa_build_id, identity.pto_isa.size(), identity.pto_isa.begin());
        auto modules = unpack_ccu_modules(module_package, module_package_size);
        const auto *raw_package = static_cast<const uint8_t *>(module_package);
        const std::vector<uint8_t> package(raw_package, raw_package + module_package_size);
        for (const auto &[id, cached] : h->ccu_registrations) {
            if (cached->collective_id != collective_id) continue;
            if (cached->package != package || cached->identity.sdk != identity.sdk ||
                cached->identity.pto_isa != identity.pto_isa || cached->rank_ids != ranks)
                return -1;
            if (!cached->owner) return -1;
            *registration_id = id;
            return 0;
        }
        const uint64_t id = h->next_ccu_registration++;
        auto candidate = std::make_unique<CcuCallableRegistration>();
        auto &slot = h->ccu_registrations.emplace(id, std::move(candidate)).first->second;
        pending_id = id;
        slot->package = package;
        slot->identity = identity;
        slot->rank_ids = ranks;
        slot->collective_id = collective_id;
        slot->controls = simpler::ccu::prepare_hcomm_ccu_callable(
            h->hccl_comm, collective_id, ranks, domain_rank, identity, modules, "simpler_callable", slot->owner,
            slot->session, {}, UINT32_MAX, h->ccu_stream_pool
        );
        if (!slot->owner || slot->controls.empty()) throw std::runtime_error("CCU registration produced no controls");
        *registration_id = id;
        return 0;
    } catch (const std::exception &error) {
        LOG_ERROR("[comm] register_ccu_callable failed: %s", error.what());
    } catch (...) {
        LOG_ERROR("[comm] register_ccu_callable failed with an unknown exception");
    }
    if (h && pending_id != 0) {
        auto failed = h->ccu_registrations.find(pending_id);
        if (failed != h->ccu_registrations.end()) {
            bool closed = !failed->second->owner;
            try {
                if (!closed) closed = failed->second->owner->close();
            } catch (...) {
                closed = false;
            }
            if (!closed) {
                h->cleanup_failed = true;
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            h->ccu_registrations.erase(failed);
        }
    }
    return -1;
}

extern "C" int comm_register_domain_ccu(
    CommHandle h, uint64_t allocation_id, uint64_t collective_id, uint32_t ccu_id, const void *module_package,
    size_t module_package_size, const uint8_t sdk_build_id[32], const uint8_t pto_isa_build_id[32],
    uint64_t *registration_id
) {
    uint64_t pending = 0;
    try {
        if (h && h->cleanup_failed) return COMM_RECLAMATION_UNCONFIRMED;
        if (h && h->ccu_admission_closed) return -1;
        if (!h || !module_package || !module_package_size || !sdk_build_id || !pto_isa_build_id || !registration_id ||
            ccu_id == UINT32_MAX)
            return -1;
        const auto domain = h->domain_allocations.find(allocation_id);
        if (domain == h->domain_allocations.end() || !domain->second->initialized || !domain->second->ccu_channels)
            return -1;
        if (domain->second->cleanup_failed) return COMM_RECLAMATION_UNCONFIRMED;
        if (h->destroy_requested || domain->second->release_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        auto &allocation = *domain->second;
        const auto modules = unpack_ccu_modules(module_package, module_package_size);
        simpler::ccu::ExpectedBuildIdentity identity{};
        std::copy_n(sdk_build_id, identity.sdk.size(), identity.sdk.begin());
        std::copy_n(pto_isa_build_id, identity.pto_isa.size(), identity.pto_isa.begin());
        const auto selected =
            simpler::ccu::select_native_kernel(modules, ccu_id, identity, simpler::ccu::native_module_cache());
        const auto required_ranks = selected.module->kernels()[selected.kernel_index].record.required_rank_count;
        if (required_ranks != 0 && required_ranks != allocation.rank_ids.size()) return -1;
        for (const auto &[id, cached] : allocation.registrations) {
            if (cached->ccu_id == ccu_id && cached->definition_identity == selected.cache_identity &&
                cached->identity.sdk == identity.sdk && cached->identity.pto_isa == identity.pto_isa &&
                !cached->owner->closed()) {
                if (cached->acquisition_count == UINT64_MAX) return -1;
                ++cached->acquisition_count;
                *registration_id = id;
                return 0;
            }
        }
        const auto id = h->next_ccu_registration++;
        auto slot = std::make_unique<CcuCallableRegistration>();
        slot->allocation_id = allocation_id;
        slot->ccu_id = ccu_id;
        slot->definition_identity = selected.cache_identity;
        slot->identity = identity;
        slot->rank_ids = allocation.rank_ids;
        auto &registration = *h->ccu_registrations.emplace(id, std::move(slot)).first->second;
        pending = id;
        allocation.registrations.emplace(id, &registration);
        registration.controls = simpler::ccu::prepare_hcomm_ccu_callable(
            h->hccl_comm, collective_id, allocation.rank_ids, allocation.rank, identity, modules,
            "simpler_domain_" + std::to_string(id), registration.owner, registration.session, allocation.ccu_channels,
            ccu_id, h->ccu_stream_pool
        );
        *registration_id = id;
        return 0;
    } catch (const std::exception &error) {
        LOG_ERROR("[comm] domain CCU registration failed: %s", error.what());
    } catch (...) {
        LOG_ERROR("[comm] domain CCU registration failed with an unknown exception");
    }
    try {
        if (h && pending != 0) {
            auto &registration = *h->ccu_registrations.at(pending);
            if (registration.owner && !registration.owner->close()) {
                h->cleanup_failed = true;
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            h->domain_allocations.at(allocation_id)->registrations.erase(pending);
            h->ccu_registrations.erase(pending);
        }
    } catch (...) {
        if (h) h->cleanup_failed = true;
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    return -1;
}

extern "C" int comm_release_ccu_registration(CommHandle h, uint64_t id) try {
    if (!h || h->cleanup_failed) return -1;
    if (h->ccu_abort_pending_registrations.count(id)) return COMM_RECLAMATION_UNCONFIRMED;
    auto found = h->ccu_registrations.find(id);
    if (found == h->ccu_registrations.end()) return -1;
    auto &registration = *found->second;
    if (registration.acquisition_count > 1) {
        --registration.acquisition_count;
        return 0;
    }
    if (!registration.prepared_allocations.empty()) return -1;
    if (registration.owner && !registration.owner->close()) {
        comm_notify_cleanup_failed(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    const auto domain = h->domain_allocations.find(registration.allocation_id);
    if (domain != h->domain_allocations.end()) domain->second->registrations.erase(id);
    h->ccu_registrations.erase(found);
    return 0;
} catch (...) {
    comm_notify_cleanup_failed(h);
    return COMM_RECLAMATION_UNCONFIRMED;
}

static void ccu_copy_to_device(void *target, const void *source, size_t bytes) {
    if (aclrtMemcpy(target, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        throw std::runtime_error("CCU control publication failed");
}
static void ccu_allocate_copy(void *&target, const void *source, size_t bytes) {
    if (aclrtMalloc(&target, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        throw std::runtime_error("CCU control allocation failed");
    ccu_copy_to_device(target, source, bytes);
}
static bool release_ccu_set_storage(CcuRunSet &run) {
    for (auto &[id, table] : run.domain_controls) {
        if (table && aclrtFree(table) != ACL_SUCCESS) return false;
        table = nullptr;
    }
    if (run.workspace && aclrtFree(run.workspace) != ACL_SUCCESS) return false;
    run.workspace = nullptr;
    if (run.ready_controls && aclrtFree(run.ready_controls) != ACL_SUCCESS) return false;
    run.ready_controls = nullptr;
    return true;
}

static int abort_ccu_registration(CommHandle h, uint64_t registration_id) {
    h->ccu_admission_closed = true;
    try {
        auto &session = *h->ccu_registrations.at(registration_id)->session;
        if (session.abort()) {
            h->ccu_abort_pending_registrations.erase(registration_id);
            return 0;
        }
        if (session.abort_pending()) {
            h->ccu_abort_pending_registrations.insert(registration_id);
            return 1;
        }
    } catch (const std::exception &error) {
        LOG_ERROR("[comm] CCU abort failed: %s", error.what());
    } catch (...) {}
    h->ccu_abort_pending_registrations.erase(registration_id);
    h->cleanup_failed = true;
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" int comm_prepare_ccu_run_set(
    CommHandle h, const uint64_t *ids, size_t count, uint64_t generation, uint64_t *set_id, uint64_t *workspace
) {
    uint64_t pending = 0;
    try {
        if (!h || h->cleanup_failed || h->ccu_admission_closed || !ids || !count || !generation || !set_id ||
            !workspace)
            return -1;
        if (h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        std::set<uint64_t> unique(ids, ids + count);
        std::set<std::pair<uint64_t, uint32_t>> locations;
        for (auto id : unique) {
            auto found = h->ccu_registrations.find(id);
            if (found == h->ccu_registrations.end()) return -1;
            auto &registration = *found->second;
            auto alloc_it = h->domain_allocations.find(registration.allocation_id);
            if (!registration.owner || registration.owner->closed() || registration.ccu_id == UINT32_MAX ||
                alloc_it == h->domain_allocations.end() ||
                !locations.emplace(registration.allocation_id, registration.ccu_id).second)
                return -1;
            if (alloc_it->second->release_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        }
        const auto id = h->next_ccu_run_set++;
        auto &run = h->ccu_run_sets[id];
        pending = id;
        run.generation = generation;
        std::map<uint64_t, std::vector<SimplerCcuControl>> tables;
        std::vector<SimplerCcuControl> ready;
        for (auto registration_id : unique) {
            auto &registration = *h->ccu_registrations.at(registration_id);
            if (!registration.prepared_allocations.emplace(generation, registration.allocation_id).second)
                throw std::runtime_error("duplicate CCU run generation");
            run.registrations.push_back(registration_id);
            const auto address = registration.session->prepare(registration.controls, generation);
            SimplerCcuWorkspace prepared{};
            if (aclrtMemcpy(
                    &prepared, sizeof(prepared), reinterpret_cast<void *>(address), sizeof(prepared),
                    ACL_MEMCPY_DEVICE_TO_HOST
                ) != ACL_SUCCESS)
                throw std::runtime_error("cannot read CCU preparation");
            SimplerCcuControl control{};
            const auto source = prepared.controls_addr + registration.ccu_id * sizeof(control);
            if (aclrtMemcpy(
                    &control, sizeof(control), reinterpret_cast<void *>(source), sizeof(control),
                    ACL_MEMCPY_DEVICE_TO_HOST
                ) != ACL_SUCCESS)
                throw std::runtime_error("cannot read CCU control");
            auto &table = tables[registration.allocation_id];
            if (table.size() <= registration.ccu_id) table.resize(registration.ccu_id + 1);
            table[registration.ccu_id] = control;
            control.ccu_id = ready.size();
            ready.push_back(control);
        }
        for (const auto &[allocation, table] : tables) {
            ccu_allocate_copy(run.domain_controls[allocation], table.data(), table.size() * sizeof(table.front()));
            run.domain_counts[allocation] = table.size();
        }
        ccu_allocate_copy(run.ready_controls, ready.data(), ready.size() * sizeof(ready.front()));
        SimplerCcuWorkspace combined{};
        combined.struct_size = sizeof(combined);
        combined.ccu_count = ready.size();
        combined.run_generation = generation;
        combined.controls_addr = reinterpret_cast<uint64_t>(run.ready_controls);
        combined.control_size = sizeof(SimplerCcuControl);
        ccu_allocate_copy(run.workspace, &combined, sizeof(combined));
        *set_id = id;
        *workspace = reinterpret_cast<uint64_t>(run.workspace);
        return 0;
    } catch (const std::exception &error) {
        LOG_ERROR("[comm] prepare CCU set failed: %s", error.what());
    }
    if (h && pending) {
        auto &run = h->ccu_run_sets.at(pending);
        try {
            for (auto id : run.registrations) {
                auto &registration = *h->ccu_registrations.at(id);
                registration.session->discard(generation);
                registration.prepared_allocations.erase(generation);
            }
            if (!release_ccu_set_storage(run)) return COMM_RECLAMATION_UNCONFIRMED;
            h->ccu_run_sets.erase(pending);
        } catch (...) {
            return COMM_RECLAMATION_UNCONFIRMED;
        }
    }
    return -1;
}

extern "C" int comm_control_ccu_run_set(CommHandle h, uint64_t id, uint32_t operation) try {
    if (!h) return -1;
    const auto found = h->ccu_run_sets.find(id);
    if (found == h->ccu_run_sets.end()) return -1;
    auto &run = found->second;
    if (operation == 1) {
        if (h->cleanup_failed || h->ccu_admission_closed || run.activated) return -1;
        for (const auto &[other_id, other] : h->ccu_run_sets)
            if (other_id != id && other.activated) return -1;
        for (auto registration_id : run.registrations)
            if (!h->ccu_registrations.at(registration_id)->owner->drained()) return -1;
        run.activated = true;
        for (auto registration_id : run.registrations) {
            auto &registration = *h->ccu_registrations.at(registration_id);
            registration.session->begin(
                *registration.owner, registration.controls, run.generation, registration.allocation_id
            );
        }
        for (const auto &[allocation_id, table] : run.domain_controls) {
            auto &allocation = *h->domain_allocations.at(allocation_id);
            auto &published = allocation.ccu_workspace;
            published.ccu_count = run.domain_counts.at(allocation_id);
            published.controls_addr = reinterpret_cast<uint64_t>(table);
            published.control_size = sizeof(SimplerCcuControl);
            published.run_generation = run.generation;
            allocation.active_ccu_run = id;
            ccu_copy_to_device(allocation.ccu_workspace_addr, &published, sizeof(published));
        }
        return 0;
    }
    if (operation == 3 || operation == 9) {
        bool complete = true;
        for (auto registration_id : run.registrations) {
            auto &registration = *h->ccu_registrations.at(registration_id);
            const bool stopped =
                operation == 9 ? registration.session->finish_completed_requests() : registration.session->stop();
            complete = stopped && complete;
        }
        return complete ? 0 : 1;
    }
    if (operation == 4) {
        h->ccu_admission_closed = true;
        int result = 0;
        for (auto registration_id : run.registrations) {
            const int rc = abort_ccu_registration(h, registration_id);
            if (rc < 0 || result == 0) result = rc;
        }
        return result;
    }
    if (operation == 7) {
        for (auto registration_id : run.registrations) {
            auto &registration = *h->ccu_registrations.at(registration_id);
            if ((run.activated || h->ccu_admission_closed) && !registration.owner->drained())
                return COMM_RECLAMATION_UNCONFIRMED;
        }
        for (auto &[allocation_id, table] : run.domain_controls) {
            auto &allocation = *h->domain_allocations.at(allocation_id);
            if (allocation.active_ccu_run != id) continue;
            auto &published = allocation.ccu_workspace;
            published.ccu_count = 0;
            published.controls_addr = 0;
            published.control_size = 0;
            published.run_generation = 0;
            ccu_copy_to_device(allocation.ccu_workspace_addr, &published, sizeof(published));
            allocation.active_ccu_run = 0;
        }
        for (auto registration_id : run.registrations) {
            auto &registration = *h->ccu_registrations.at(registration_id);
            registration.session->discard(run.generation);
            registration.prepared_allocations.erase(run.generation);
        }
        if (!release_ccu_set_storage(run)) return COMM_RECLAMATION_UNCONFIRMED;
        h->ccu_run_sets.erase(found);
        return 0;
    }
    return -1;
} catch (const std::exception &error) {
    LOG_ERROR("[comm] CCU set control failed: %s", error.what());
    if (h) {
        h->ccu_admission_closed = true;
        if (operation == 4 || operation == 7) h->cleanup_failed = true;
    }
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" int comm_prepare_ccu_run(
    CommHandle h, uint64_t registration_id, uint64_t generation, uint64_t allocation_id, uint64_t *workspace
) try {
    if (!h || h->cleanup_failed || h->ccu_admission_closed) return -1;
    if (h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
    auto registered = h->ccu_registrations.find(registration_id);
    if (workspace == nullptr || registered == h->ccu_registrations.end()) return -1;
    auto &registration = *registered->second;
    const auto allocation = h->domain_allocations.find(allocation_id);
    if (allocation == h->domain_allocations.end() || !allocation->second->initialized ||
        allocation->second->ccu_workspace_addr == nullptr)
        return -1;
    if (allocation->second->release_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
    for (const auto rank : allocation->second->rank_ids)
        if (std::find(registration.rank_ids.begin(), registration.rank_ids.end(), rank) == registration.rank_ids.end())
            return -1;
    auto inserted = registration.prepared_allocations.emplace(generation, allocation_id);
    if (!inserted.second) return -1;
    try {
        *workspace = registration.session->prepare(registration.controls, generation);
    } catch (...) {
        registration.prepared_allocations.erase(inserted.first);
        throw;
    }
    return 0;
} catch (const std::exception &error) {
    LOG_ERROR("[comm] prepare_ccu_run failed: %s", error.what());
    return -1;
}

extern "C" int
comm_control_ccu_run(CommHandle h, uint64_t registration_id, uint32_t operation, uint64_t generation) try {
    if (!h) return -1;
    auto found = h->ccu_registrations.find(registration_id);
    if (found == h->ccu_registrations.end() || !found->second->session) return -1;
    auto &registration = *found->second;
    switch (operation) {
    case 8:
        return static_cast<int>(h->ccu_registrations.size());
    case 1: {
        if (h->cleanup_failed || h->ccu_admission_closed) return -1;
        for (const auto &entry : h->ccu_registrations)
            if (!entry.second->owner->drained()) return -1;
        auto prepared = registration.prepared_allocations.find(generation);
        if (prepared == registration.prepared_allocations.end()) return -1;
        auto selected = h->domain_allocations.find(prepared->second);
        if (selected == h->domain_allocations.end() || !selected->second->initialized) return -1;
        const uint64_t table = registration.session->begin(*registration.owner, registration.controls, generation, 0);
        SimplerCcuWorkspace run{};
        if (aclrtMemcpy(&run, sizeof(run), reinterpret_cast<void *>(table), sizeof(run), ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS)
            throw std::runtime_error("cannot read prepared CCU workspace");
        {
            auto &allocation = *selected->second;
            auto &workspace = allocation.ccu_workspace;
            workspace.ccu_count = run.ccu_count;
            workspace.controls_addr = run.controls_addr;
            workspace.control_size = run.control_size;
            workspace.run_generation = run.run_generation;
            allocation.ccu = &registration;
            if (aclrtMemcpy(
                    allocation.ccu_workspace_addr, sizeof(workspace), &workspace, sizeof(workspace),
                    ACL_MEMCPY_HOST_TO_DEVICE
                ) != ACL_SUCCESS) {
                h->ccu_admission_closed = true;
                return COMM_RECLAMATION_UNCONFIRMED;
            }
        }
        return 0;
    }
    case 3:
        return registration.session->stop() ? 0 : 1;
    case 9:
        return registration.session->finish_completed_requests() ? 0 : 1;
    case 4:
        return abort_ccu_registration(h, registration_id);
    case 7:
        if (h->ccu_admission_closed && !registration.owner->drained()) return COMM_RECLAMATION_UNCONFIRMED;
        for (auto &entry : h->domain_allocations) {
            auto &allocation = *entry.second;
            auto &workspace = allocation.ccu_workspace;
            if (allocation.ccu != &registration || workspace.run_generation != generation) continue;
            if (!registration.owner->drained()) return COMM_RECLAMATION_UNCONFIRMED;
            workspace.ccu_count = 0;
            workspace.controls_addr = 0;
            workspace.control_size = 0;
            workspace.run_generation = 0;
            if (aclrtMemcpy(
                    allocation.ccu_workspace_addr, sizeof(workspace), &workspace, sizeof(workspace),
                    ACL_MEMCPY_HOST_TO_DEVICE
                ) != ACL_SUCCESS)
                return COMM_RECLAMATION_UNCONFIRMED;
            allocation.ccu = nullptr;
        }
        registration.session->discard(generation);
        registration.prepared_allocations.erase(generation);
        return 0;
    default:
        return -1;
    }
} catch (const std::exception &error) {
    LOG_ERROR("[comm] CCU control failed: %s", error.what());
    if (h) {
        h->ccu_admission_closed = true;
        if (operation == 4 || operation == 7) h->cleanup_failed = true;
    }
    return COMM_RECLAMATION_UNCONFIRMED;
}

static file_marker_handshake::TeardownVoteOutcome
run_teardown_vote(CommHandle h, int rank, int rank_count, const std::string &tag, uint64_t attempt, bool local_ready) {
    file_marker_handshake::WaitOptions options;
    options.abort_path = host_cleanup_failure_path(h);
    options.poll_interval = std::chrono::milliseconds(10);
    if (h->teardown_vote_timeout_for_test) options.timeout = *h->teardown_vote_timeout_for_test;
    return file_marker_handshake::coordinate_teardown_vote(
        h->rootinfo_path, rank, rank_count, h->run_token, tag, attempt, local_ready, options
    );
}

static int release_domain_windows(
    CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank, bool collective
) try {
    if (!h) return -1;
    std::lock_guard collective_lock(h->domain_collectives_mutex);
    std::unique_lock domain_lock(h->urma_domains_mutex);
    auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end()) {
        LOG_ERROR(
            "[comm rank %d] release_domain: allocation_id=%llu not found", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    auto &alloc = it->second;
    if (static_cast<size_t>(alloc->nranks) != rank_count || static_cast<uint32_t>(alloc->rank) != domain_rank) {
        LOG_ERROR(
            "[comm rank %d] release_domain: caller (rank_count=%zu, domain_rank=%u) "
            "disagrees with alloc-time (nranks=%d, rank=%d)",
            h->rank, rank_count, domain_rank, alloc->nranks, alloc->rank
        );
        return -1;
    }
    if (h->cleanup_failed) {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    const bool ccu_abort_pending = !h->ccu_abort_pending_registrations.empty();
    if (!collective && ccu_abort_pending) return COMM_RECLAMATION_UNCONFIRMED;
    if (collective && !alloc->initialized) return COMM_INITIALIZATION_ABORT_REQUIRED;
    alloc->release_requested = true;
    const bool local_ready = !ccu_abort_pending && alloc->active_urma_leases.load(std::memory_order_acquire) == 0;
    const auto attempt = collective ? alloc->release_vote_attempt++ : 0;
    domain_lock.unlock();
    const auto fail_reclaim = [&] {
        alloc->cleanup_failed = true;
        h->domain_admission_stopped = true;
        h->cleanup_failed = true;
        publish_host_cleanup_failure(h);
        LOG_ERROR("[comm rank %d] release_domain: reclamation unconfirmed; retaining owner", h->rank);
        return COMM_RECLAMATION_UNCONFIRMED;
    };
    if (local_ready && !domain_drained(*alloc)) return fail_reclaim();
    if (collective) {
        const auto vote = run_teardown_vote(
            h, static_cast<int>(domain_rank), static_cast<int>(rank_count),
            domain_barrier_tag(allocation_id, "release_vote_"), attempt, local_ready
        );
        if (vote == file_marker_handshake::TeardownVoteOutcome::DEFERRED) {
            return ccu_abort_pending ? static_cast<int>(COMM_RECLAMATION_UNCONFIRMED) :
                                       static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
        }
        if (vote != file_marker_handshake::TeardownVoteOutcome::READY) return fail_reclaim();
    } else if (!local_ready) {
        return COMM_DOMAIN_ADMISSION_STOPPED;
    }
    const bool prior_admission_stopped = h->domain_admission_stopped;
    if ((collective && !file_barrier(
                           h->rootinfo_path, static_cast<int>(domain_rank), static_cast<int>(rank_count),
                           domain_barrier_tag(allocation_id, "release"), h->run_token, 120, host_cleanup_failure_path(h)
                       )) ||
        h->cleanup_failed || !close_domain_resources(*alloc)) {
        return fail_reclaim();
    }
    for (auto entry = h->ccu_registrations.begin(); entry != h->ccu_registrations.end();) {
        if (entry->second->allocation_id == allocation_id && entry->second->ccu_id != UINT32_MAX)
            entry = h->ccu_registrations.erase(entry);
        else ++entry;
    }
    int marker_rc = 0;
    if (collective) {
        file_marker_handshake::WaitOptions options;
        options.abort_path = host_cleanup_failure_path(h);
        const auto retired = file_marker_handshake::retire_allocation(
            h->rootinfo_path, static_cast<int>(domain_rank), static_cast<int>(rank_count), h->run_token, allocation_id,
            options
        );
        if (!retired.ok()) {
            log_marker_error(retired);
            if (retired.stage != file_marker_handshake::Stage::CLEANUP) {
                h->cleanup_failed = true;
                publish_host_cleanup_failure(h);
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            h->domain_release_failed = true;
            marker_rc = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
        }
    }
    domain_lock.lock();
    h->domain_allocations.erase(it);
    h->domain_admission_stopped =
        h->domain_release_failed || (prior_admission_stopped && (collective || h->last_allocation_id != allocation_id));
    return marker_rc;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] release_domain: exception: %s", e.what());
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    LOG_ERROR("[comm] release_domain: unknown exception");
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" int
comm_release_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) {
    return release_domain_windows(h, allocation_id, rank_count, domain_rank, true);
}

extern "C" int
comm_abort_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) {
    return release_domain_windows(h, allocation_id, rank_count, domain_rank, false);
}

extern "C" int
comm_defer_domain_release_vote(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) try {
    if (!h) return -1;
    std::lock_guard collective_lock(h->domain_collectives_mutex);
    std::unique_lock domain_lock(h->urma_domains_mutex);
    auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end()) {
        LOG_ERROR(
            "[comm rank %d] defer_domain_release_vote: allocation_id=%llu not found", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    auto &alloc = it->second;
    if (static_cast<size_t>(alloc->nranks) != rank_count || static_cast<uint32_t>(alloc->rank) != domain_rank) {
        LOG_ERROR(
            "[comm rank %d] defer_domain_release_vote: caller (rank_count=%zu, domain_rank=%u) "
            "disagrees with alloc-time (nranks=%d, rank=%d)",
            h->rank, rank_count, domain_rank, alloc->nranks, alloc->rank
        );
        return -1;
    }
    if (h->cleanup_failed) {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    if (!alloc->initialized) return COMM_INITIALIZATION_ABORT_REQUIRED;
    alloc->release_requested = true;
    const auto attempt = alloc->release_vote_attempt++;
    domain_lock.unlock();
    const auto vote = run_teardown_vote(
        h, static_cast<int>(domain_rank), static_cast<int>(rank_count),
        domain_barrier_tag(allocation_id, "release_vote_"), attempt, false
    );
    if (vote == file_marker_handshake::TeardownVoteOutcome::DEFERRED) return COMM_DOMAIN_ADMISSION_STOPPED;
    alloc->cleanup_failed = true;
    h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] defer_domain_release_vote: exception: %s", e.what());
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    LOG_ERROR("[comm] defer_domain_release_vote: unknown exception");
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
}

namespace {

struct A5FabricDescriptor {
    uint64_t superpod_id;
    aclrtMemFabricHandle handle;
};
static_assert(std::is_trivially_copyable_v<A5FabricDescriptor> && std::is_standard_layout_v<A5FabricDescriptor>);
static_assert(sizeof(A5FabricDescriptor) <= COMM_GLOBAL_DOMAIN_HANDLE_BYTES);

struct A5FabricDomain {
    enum class Phase { Preparing, Prepared, Importing, Live, Unmapped, CleanupFailed };
    Phase phase = Phase::Preparing;
    uint32_t rank = 0;
    uint32_t rank_count = 0;
    size_t mapping_size = 0;
    A5FabricDescriptor exported{};
    DomainPeerWindow local_window{};
    std::vector<DomainPeerWindow> peer_windows;
    void *device_ctx = nullptr;
};

std::mutex a5_fabric_domains_mutex;
std::unordered_map<uint64_t, A5FabricDomain> a5_fabric_domains;

bool fabric_acl_ok(aclError status, const char *operation) {
    if (status == ACL_SUCCESS) return true;
    LOG_ERROR("[a5 fabric] %s -> %d", operation, static_cast<int>(status));
    return false;
}

bool map_a5_fabric_window(DomainPeerWindow &window, size_t size) {
    constexpr uint64_t kReserveHugePages = 1;
    void *address = nullptr;
    if (!fabric_acl_ok(
            aclrtReserveMemAddress(&address, size, 0, nullptr, kReserveHugePages), "aclrtReserveMemAddress"
        )) {
        return false;
    }
    window.address = address;
    if (!fabric_acl_ok(aclrtMapMem(window.address, size, 0, window.handle, 0), "aclrtMapMem")) {
        return false;
    }
    window.mapped = true;
    return true;
}

}  // namespace

extern "C" int comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile,
    CommGlobalDomainDescriptor *descriptor_out, uint64_t *local_window_base_out
) try {
    if (domain_id == 0 || rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count ||
        window_size == 0 || profile != COMM_GLOBAL_DOMAIN_PROFILE_A5_FABRIC || descriptor_out == nullptr ||
        local_window_base_out == nullptr) {
        return -1;
    }
    int32_t device = -1;
    int64_t superpod_id = -1;
    if (!fabric_acl_ok(aclrtGetDevice(&device), "aclrtGetDevice") ||
        !fabric_acl_ok(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_SUPER_POD_ID, &superpod_id), "get superpod ID")) {
        return -1;
    }
    if (superpod_id < 0 || superpod_id >= UINT32_MAX) {
        LOG_ERROR("[a5 fabric] rank %u has no valid superpod ID", domain_rank);
        return -1;
    }

    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    if (!fabric_acl_ok(
            aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity),
            "aclrtMemGetAllocationGranularity"
        ) ||
        granularity == 0 || window_size > std::numeric_limits<size_t>::max() - (granularity - 1)) {
        return -1;
    }
    const size_t size = ((window_size + (granularity - 1)) / granularity) * granularity;

    std::lock_guard<std::mutex> lock(a5_fabric_domains_mutex);
    auto [entry, inserted] = a5_fabric_domains.try_emplace(domain_id);
    if (!inserted) return -1;
    auto &domain = entry->second;
    auto &local = domain.local_window;
    aclrtDrvMemHandle handle = nullptr;
    if (!fabric_acl_ok(aclrtMallocPhysical(&handle, size, &prop, 0), "aclrtMallocPhysical(HBM)")) {
        return -1;
    }
    local.handle = handle;
    if (!map_a5_fabric_window(local, size) ||
        !fabric_acl_ok(aclrtMemset(local.address, size, 0, size), "aclrtMemset(HBM)") ||
        !fabric_acl_ok(
            aclrtMemExportToShareableHandleV2(
                local.handle, ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC,
                &domain.exported.handle
            ),
            "aclrtMemExportToShareableHandleV2"
        )) {
        // The coordinator rolls back every attempted prepare, including partial allocations.
        return -1;
    }

    domain.phase = A5FabricDomain::Phase::Prepared;
    domain.rank = domain_rank;
    domain.rank_count = rank_count;
    domain.mapping_size = size;
    domain.exported.superpod_id = static_cast<uint64_t>(superpod_id);
    CommGlobalDomainDescriptor descriptor{};
    descriptor.version = COMM_GLOBAL_DOMAIN_VERSION;
    descriptor.profile = COMM_GLOBAL_DOMAIN_PROFILE_A5_FABRIC;
    descriptor.domain_rank = domain_rank;
    descriptor.rank_count = rank_count;
    descriptor.mapping_size = size;
    descriptor.handle_size = sizeof(domain.exported);
    std::memcpy(descriptor.handle, &domain.exported, sizeof(domain.exported));
    *descriptor_out = descriptor;
    *local_window_base_out = reinterpret_cast<uint64_t>(local.address);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[a5 fabric] prepare: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[a5 fabric] prepare: unknown exception");
    return -1;
}

extern "C" int comm_global_domain_import(
    uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count, uint64_t *device_ctx_out
) try {
    std::lock_guard<std::mutex> lock(a5_fabric_domains_mutex);
    auto entry = a5_fabric_domains.find(domain_id);
    if (entry == a5_fabric_domains.end() || descriptors == nullptr || device_ctx_out == nullptr) return -1;
    auto &domain = entry->second;
    if (domain.phase != A5FabricDomain::Phase::Prepared || descriptor_count != domain.rank_count) return -1;

    std::vector<A5FabricDescriptor> rank_exports(domain.rank_count);
    std::vector<bool> seen(domain.rank_count, false);
    for (size_t i = 0; i < descriptor_count; ++i) {
        const auto &descriptor = descriptors[i];
        const uint32_t rank = descriptor.domain_rank;
        if (descriptor.version != COMM_GLOBAL_DOMAIN_VERSION ||
            descriptor.profile != COMM_GLOBAL_DOMAIN_PROFILE_A5_FABRIC || descriptor.rank_count != domain.rank_count ||
            rank >= domain.rank_count || seen[rank] || descriptor.mapping_size != domain.mapping_size ||
            descriptor.handle_size != sizeof(A5FabricDescriptor) || descriptor.reserved != 0) {
            LOG_ERROR("[a5 fabric] invalid descriptor for rank %u", rank);
            return -1;
        }
        auto &exported = rank_exports[rank];
        std::memcpy(&exported, descriptor.handle, sizeof(exported));
        if (exported.superpod_id != domain.exported.superpod_id) {
            LOG_ERROR("[a5 fabric] rank %u and rank %u are in different superpods", domain.rank, rank);
            return -1;
        }
        if (rank == domain.rank && std::memcmp(&exported.handle, &domain.exported.handle, sizeof(exported.handle))) {
            LOG_ERROR("[a5 fabric] descriptor for local rank %u changed after export", rank);
            return -1;
        }
        seen[rank] = true;
    }

    domain.phase = A5FabricDomain::Phase::Importing;
    domain.peer_windows.reserve(domain.rank_count - 1);
    CommContext ctx{};
    ctx.rankId = domain.rank;
    ctx.rankNum = domain.rank_count;
    ctx.winSize = domain.mapping_size;
    for (uint32_t rank = 0; rank < domain.rank_count; ++rank) {
        void *address = domain.local_window.address;
        if (rank != domain.rank) {
            aclrtDrvMemHandle handle = nullptr;
            if (!fabric_acl_ok(
                    aclrtMemImportFromShareableHandleV2(
                        &rank_exports[rank].handle, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0, &handle
                    ),
                    "aclrtMemImportFromShareableHandleV2"
                )) {
                return -1;
            }
            auto &peer = domain.peer_windows.emplace_back();
            peer.handle = handle;
            if (!map_a5_fabric_window(peer, domain.mapping_size)) {
                LOG_ERROR("[a5 fabric] rank %u could not map peer rank %u", domain.rank, rank);
                return -1;
            }
            address = peer.address;
        }
        ctx.windowsIn[rank] = reinterpret_cast<uint64_t>(address);
        ctx.windowsOut[rank] = ctx.windowsIn[rank];
    }
    void *device_ctx = nullptr;
    if (!fabric_acl_ok(aclrtMalloc(&device_ctx, sizeof(ctx), ACL_MEM_MALLOC_HUGE_FIRST), "allocate CommContext")) {
        return -1;
    }
    domain.device_ctx = device_ctx;
    if (!fabric_acl_ok(
            aclrtMemcpy(domain.device_ctx, sizeof(ctx), &ctx, sizeof(ctx), ACL_MEMCPY_HOST_TO_DEVICE),
            "upload CommContext"
        )) {
        return -1;
    }
    domain.phase = A5FabricDomain::Phase::Live;
    *device_ctx_out = reinterpret_cast<uint64_t>(domain.device_ctx);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[a5 fabric] import: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[a5 fabric] import: unknown exception");
    return -1;
}

extern "C" int comm_query_global_domain_allocation(
    uint64_t domain_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
) try {
    if (count_out == nullptr) return -1;
    *count_out = 0;
    std::lock_guard<std::mutex> lock(a5_fabric_domains_mutex);
    auto entry = a5_fabric_domains.find(domain_id);
    if (entry == a5_fabric_domains.end() || entry->second.phase != A5FabricDomain::Phase::Live) return -1;
    const auto &domain = entry->second;
    std::vector<CommAllocationSpan> views;
    views.reserve(domain.rank_count + 1);
    views.push_back({reinterpret_cast<uint64_t>(domain.device_ctx), sizeof(CommContext)});
    views.push_back({reinterpret_cast<uint64_t>(domain.local_window.address), domain.mapping_size});
    for (const auto &peer : domain.peer_windows) {
        views.push_back({reinterpret_cast<uint64_t>(peer.address), domain.mapping_size});
    }
    return simpler::comm::publish_domain_allocation_views(views, spans, capacity, count_out);
} catch (...) {
    if (count_out != nullptr) *count_out = 0;
    return -1;
}

extern "C" int comm_global_domain_unmap(uint64_t domain_id) try {
    std::lock_guard<std::mutex> lock(a5_fabric_domains_mutex);
    auto entry = a5_fabric_domains.find(domain_id);
    if (entry == a5_fabric_domains.end()) return 0;
    auto &domain = entry->second;
    if (domain.phase == A5FabricDomain::Phase::Unmapped) return 0;
    if (domain.phase == A5FabricDomain::Phase::CleanupFailed) return COMM_RECLAMATION_UNCONFIRMED;
    domain.phase = A5FabricDomain::Phase::CleanupFailed;
    if (domain.device_ctx != nullptr) {
        if (!fabric_acl_ok(aclrtFree(domain.device_ctx), "aclrtFree(CommContext)")) return COMM_RECLAMATION_UNCONFIRMED;
        domain.device_ctx = nullptr;
    }
    for (auto peer = domain.peer_windows.rbegin(); peer != domain.peer_windows.rend(); ++peer) {
        if (!release_domain_window(peer->address, peer->handle, peer->mapped)) return COMM_RECLAMATION_UNCONFIRMED;
    }
    domain.peer_windows.clear();
    domain.phase = A5FabricDomain::Phase::Unmapped;
    return 0;
} catch (...) {
    LOG_ERROR("[a5 fabric] peer unmap: exception");
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" int comm_global_domain_release(uint64_t domain_id) try {
    std::lock_guard<std::mutex> lock(a5_fabric_domains_mutex);
    auto entry = a5_fabric_domains.find(domain_id);
    if (entry == a5_fabric_domains.end()) return 0;
    auto &domain = entry->second;
    // Only the coordinator can confirm that every rank has unmapped its peers.
    if (domain.phase != A5FabricDomain::Phase::Unmapped) return COMM_RECLAMATION_UNCONFIRMED;
    domain.phase = A5FabricDomain::Phase::CleanupFailed;
    auto &local = domain.local_window;
    if (!release_domain_window(local.address, local.handle, local.mapped)) {
        LOG_ERROR("[a5 fabric] domain %llu reclamation unconfirmed", static_cast<unsigned long long>(domain_id));
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    a5_fabric_domains.erase(entry);
    return 0;
} catch (...) {
    LOG_ERROR("[a5 fabric] release: exception");
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" void comm_notify_cleanup_failed(CommHandle h) {
    if (!h) return;
    h->cleanup_failed = true;
    h->domain_admission_stopped = true;
    publish_host_cleanup_failure(h);
}

extern "C" int comm_destroy(CommHandle h) try {
    if (!h) return -1;
    std::unique_lock collective_lock(h->domain_collectives_mutex);
    std::unique_lock domain_lock(h->urma_domains_mutex);
    bool local_ready = true;
    for (const auto &entry : h->domain_allocations) {
        if (entry.second->active_urma_leases.load(std::memory_order_acquire) != 0) {
            local_ready = false;
            break;
        }
    }

    if (h->cleanup_failed) {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    const auto unconfirmed = [h] {
        h->cleanup_failed = true;
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    };
    const bool ccu_abort_pending = !h->ccu_abort_pending_registrations.empty();
    if (ccu_abort_pending) local_ready = false;
    h->destroy_requested = true;
    const auto attempt = h->destroy_vote_attempt++;
    domain_lock.unlock();
    file_marker_handshake::WaitOptions options;
    options.abort_path = host_cleanup_failure_path(h);
    // Every locally ready participant checks its queues before voting quiescence to peers.
    if (local_ready) {
        for (const auto &entry : h->domain_allocations) {
            if (!domain_drained(*entry.second)) return unconfirmed();
        }
        for (const auto &[id, registration] : h->ccu_registrations) {
            if (registration->owner && !registration->owner->closed() && !registration->owner->drained()) {
                return unconfirmed();
            }
        }
    }
    {
        const auto vote = run_teardown_vote(h, h->rank, h->nranks, "destroy_vote_", attempt, local_ready);
        if (vote == file_marker_handshake::TeardownVoteOutcome::DEFERRED) {
            return ccu_abort_pending ? static_cast<int>(COMM_RECLAMATION_UNCONFIRMED) :
                                       static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
        }
        if (vote != file_marker_handshake::TeardownVoteOutcome::READY) return unconfirmed();
    }
    const auto destroy_handshake =
        file_marker_handshake::destroy_barrier(h->rootinfo_path, h->rank, h->nranks, h->run_token, options);
    if (!destroy_handshake.ok() || h->cleanup_failed) return unconfirmed();

    // Allocation IDs impose the same child-communicator close order on all ranks.
    while (!h->domain_allocations.empty()) {
        auto entry = std::prev(h->domain_allocations.end());
        if (!close_domain_resources(*entry->second)) return unconfirmed();
        std::lock_guard lock(h->urma_domains_mutex);
        h->domain_allocations.erase(entry);
    }
    for (auto &[id, registration] : h->ccu_registrations)
        if (registration->owner && !registration->owner->close()) return unconfirmed();
    h->ccu_registrations.clear();
    if (!h->ccu_stream_pool.close()) return unconfirmed();
    if (h->hccl_comm != nullptr) {
        if (hccl_comm_destroy(h->hccl_comm) != HCCL_SUCCESS) return unconfirmed();
        h->hccl_comm = nullptr;
    }
    for (CommContext *&ctx : h->derived_contexts) {
        if (ctx != nullptr && aclrtFree(ctx) != ACL_SUCCESS) return unconfirmed();
        ctx = nullptr;
    }
    h->derived_contexts.clear();
    if (h->owns_device_ctx && h->device_ctx != nullptr) {
        if (aclrtFree(h->device_ctx) != ACL_SUCCESS) return unconfirmed();
        h->device_ctx = nullptr;
    }
    int rc = 0;

    // NOTE: we do NOT destroy h->stream — it is caller-owned.
    // We also do NOT call aclrtResetDevice / aclFinalize here.  Device/ACL
    // lifecycle belongs to DeviceRunner, whose finalize() releases all
    // device memory before resetting the device and running aclFinalize.

    // Do not let a faster follower return and reuse this path while rank 0
    // can still sweep the old generation. Rank 0 first retires rootinfo and
    // best-effort sweeps its token-scoped barrier markers, then publishes a
    // per-follower release outside the sweep namespace; each follower
    // consumes its own release before return.
    // This post phase runs after HcclCommDestroy, so waiting cannot hold a
    // communicator resource needed by rank 0's teardown.
    if (destroy_handshake.ok()) {
        const auto destroy_release =
            file_marker_handshake::release_after_cleanup(h->rootinfo_path, h->rank, h->nranks, h->run_token, options);
        if (!destroy_release.ok()) {
            log_marker_error(destroy_release);
            LOG_WARN(
                "[comm rank %d] comm_destroy: final release failed during %s for rank %d", h->rank,
                file_marker_handshake::stage_name(destroy_release.stage), destroy_release.rank
            );
            rc = destroy_release.is_final_release_cleanup_only_error() ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : -1;
        }
    }

    // Serialize the final detachment with a prepare that may still have loaded this handle.
    if (auto run_context = h->run_context.lock()) {
        std::lock_guard context_lock(run_context->mutex);
        if (run_context->handle.load(std::memory_order_relaxed) == h)
            run_context->handle.store(nullptr, std::memory_order_release);
    }
    collective_lock.unlock();
    delete h;
    return rc;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] comm_destroy: exception: %s", e.what());
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    LOG_ERROR("[comm] comm_destroy: unknown exception");
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
}

extern "C" int comm_defer_destroy_vote(CommHandle h) try {
    if (!h) return -1;
    std::lock_guard collective_lock(h->domain_collectives_mutex);
    std::unique_lock domain_lock(h->urma_domains_mutex);
    if (h->cleanup_failed) {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    h->destroy_requested = true;
    const auto attempt = h->destroy_vote_attempt++;
    domain_lock.unlock();
    const auto vote = run_teardown_vote(h, h->rank, h->nranks, "destroy_vote_", attempt, false);
    if (vote == file_marker_handshake::TeardownVoteOutcome::DEFERRED) return COMM_DOMAIN_ADMISSION_STOPPED;
    h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] comm_defer_destroy_vote: exception: %s", e.what());
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    LOG_ERROR("[comm] comm_defer_destroy_vote: unknown exception");
    if (h) h->cleanup_failed = true;
    publish_host_cleanup_failure(h);
    return COMM_RECLAMATION_UNCONFIRMED;
}
