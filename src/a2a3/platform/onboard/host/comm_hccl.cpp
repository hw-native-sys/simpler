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
 * and ACL VMM for the per-rank symmetric window pool. A3 uses Fabric V2
 * handles; platforms without Fabric support
 * use the legacy VMM IPC handle.
 * Scope: L3 single-host multi-card only. Cross-host (L4) deployments also need a
 * cross-host launcher and control plane.
 */

#include "platform_comm/comm.h"
#include "platform_comm/domain_allocation_views.h"
#include "platform_comm/comm_context.h"
#include "platform_comm/comm_domain_onboard.h"
#include "runtime_c_api.h"

#include "common/unified_log.h"
#include "common/platform_config.h"
#include "host/file_marker_handshake.h"
#include "host/comm_generation_lease.h"
#include "host/runtime_timeout_config.h"

#include <cerrno>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "acl/acl.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_types.h"
#include "pto/comm/async/sdma/sdma_workspace_manager.hpp"
#include "platform_comm/sdma_workspace_onboard.h"

#include <dlfcn.h>
#include "driver/ascend_hal_base.h"
#include "common/acl_hal_device.h"
#include "pto/comm/async/rdma/backends/in_die/in_die_device.hpp"
#include "pto/comm/async/rdma/backends/in_die/in_die_types.hpp"
#include "pto/comm/async/rdma/rdma_workspace_types.hpp"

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

struct VmmWindow {
    void *base = nullptr;
    aclrtDrvMemHandle handle = nullptr;
    uint64_t size = 0;
    bool mapped = false;

    VmmWindow() = default;
    ~VmmWindow();
    VmmWindow(const VmmWindow &) = delete;
    VmmWindow &operator=(const VmmWindow &) = delete;
    VmmWindow(VmmWindow &&other) noexcept;
    VmmWindow &operator=(VmmWindow &&other) noexcept;
};

struct HostWindow {
    void *cpu = nullptr;
    uint64_t device_base = 0;
    bool registered = false;
};

struct GlobalIpcHandle {
    uint64_t shareable_handle = 0;
    int32_t device_id = -1;
    uint32_t reserved = 0;
};

// Each rank owns its local Host backing and its local and peer device mappings.
struct DomainAllocation {
    ~DomainAllocation();

    int rank = 0;
    int nranks = 0;
    bool initialized = false;
    bool release_failed = false;
    VmmWindow local_window;
    std::optional<aclrtMemFabricHandle> exported_fabric_handle;
    std::optional<GlobalIpcHandle> global_ipc;
    std::vector<GlobalIpcHandle> ipc_peers;
    std::vector<VmmWindow> peer_windows;
    std::vector<HostWindow> host_windows;
    size_t host_window_size = 0;
    size_t host_registration_size = 0;
    std::string host_shm_name;
    bool host_shm_owned = false;
    bool borrowed_host = false;
    CommContext *device_ctx = nullptr;  // aclrtMalloc'd CommContext mirror
    bool rdma_domain = false;
    pto::comm::Workspace rdma_workspace{};
    pto::comm::rdma::in_die::Device *rdma_bootstrap_device = nullptr;
    void *rdma_window = nullptr;
    size_t rdma_window_size = 0;
    void *rdma_workspace_addr = nullptr;
    std::string rdma_rootinfo;
    std::string rdma_abort_path;
    uint64_t rdma_run_token = 0;
    uint64_t rdma_allocation_id = 0;
    uint32_t rdma_round = 0;
    uint32_t rdma_port = 0;
    int rdma_port_fd = -1;
    std::chrono::steady_clock::time_point rdma_deadline;
};

static_assert(sizeof(CommGlobalDomainDescriptor) == 288, "global domain descriptor ABI changed");
static_assert(
    sizeof(aclrtMemFabricHandle) <= COMM_GLOBAL_DOMAIN_HANDLE_BYTES, "Fabric handle exceeds global descriptor"
);
static std::unordered_map<uint64_t, std::unique_ptr<DomainAllocation>> global_domain_allocations;
static std::mutex global_domain_allocations_mutex;

struct CommHandle_ {
    int rank;
    int nranks;
    std::string rootinfo_path;
    uint64_t run_token = 0;
    file_marker_handshake::GenerationLease generation_lease;
    bool domain_admission_stopped = false;
    bool domain_release_failed = false;
    bool cleanup_failed = false;
    std::optional<uint64_t> last_allocation_id;

    // Caller-owned: supplied to comm_init, never created or destroyed here.
    aclrtStream stream = nullptr;
    HcclComm hccl_comm = nullptr;

    CommWorkspace sdma_workspace{};  // Borrowed from the Worker until all domains have closed.
    CommContext host_ctx{};
    CommContext *device_ctx = nullptr;
    bool owns_device_ctx = false;
    VmmWindow base_local_window;
    std::vector<VmmWindow> base_peer_windows;
    std::vector<CommContext *> derived_contexts;
    std::unordered_map<uint64_t, std::unique_ptr<DomainAllocation>> domain_allocations;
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
    const char *reason = "I/O error";
    if (result.error == file_marker_handshake::Error::ABORTED) reason = "peer abort";
    if (result.error == file_marker_handshake::Error::TIMED_OUT) reason = "timeout";
    LOG_ERROR(
        "[comm] marker failure stage=%s rank=%d reason=%s path=%s errno=%d failures=%zu",
        file_marker_handshake::stage_name(result.stage), result.rank, reason, result.path.c_str(),
        result.system_error.value(), result.failure_count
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

static bool file_barrier(
    const std::string &rootinfo_path, int rank, int nranks, const std::string &tag, uint64_t run_token,
    int timeout_sec = 120, const std::string &abort_path = {}
) {
    std::string my_marker = barrier_marker_path(rootinfo_path, run_token, tag, rank);
    { std::ofstream(my_marker) << "1"; }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    for (int r = 0; r < nranks; ++r) {
        std::string marker = barrier_marker_path(rootinfo_path, run_token, tag, r);
        while (true) {
            if (!abort_path.empty() && std::ifstream(abort_path).good()) return false;
            std::ifstream f(marker);
            if (f.good()) break;
            if (std::chrono::steady_clock::now() >= deadline) {
                LOG_ERROR(
                    "[comm rank %d] file_barrier('%s') timed out after %ds waiting for rank %d", rank, tag.c_str(),
                    timeout_sec, r
                );
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    return true;
}

static void record_first_error(aclError status, aclError *first_error) {
    if (*first_error == ACL_SUCCESS && status != ACL_SUCCESS) {
        *first_error = status;
    }
}

static aclError release_vmm_window(VmmWindow *window) {
    aclError first_error = ACL_SUCCESS;
    if (window->base != nullptr) {
        if (window->mapped) record_first_error(aclrtUnmapMem(window->base), &first_error);
        record_first_error(aclrtReleaseMemAddress(window->base), &first_error);
        window->base = nullptr;
    }
    window->mapped = false;
    if (window->handle != nullptr) {
        record_first_error(aclrtFreePhysical(window->handle), &first_error);
        window->handle = nullptr;
    }
    window->size = 0;
    return first_error;
}

static aclError release_vmm_windows(std::vector<VmmWindow> *windows) {
    aclError first_error = ACL_SUCCESS;
    for (auto &window : *windows) {
        record_first_error(release_vmm_window(&window), &first_error);
    }
    windows->clear();
    return first_error;
}

static aclError reserve_and_map_vmm_window(
    uint64_t size, aclrtDrvMemHandle handle, uint64_t page_type, VmmWindow *window, bool retain_on_failure = false
) {
    if (retain_on_failure) {
        window->handle = handle;
        window->size = size;
    }
    void *base = nullptr;
    aclError status = aclrtReserveMemAddress(&base, size, 0, nullptr, page_type);
    if (status != ACL_SUCCESS) return status;
    if (retain_on_failure) window->base = base;

    status = aclrtMapMem(base, size, 0, handle, 0);
    if (status != ACL_SUCCESS) {
        if (!retain_on_failure) aclrtReleaseMemAddress(base);
        return status;
    }

    // MapMem grants read/write access to the device that allocated or imported the handle.
    // These windows are mapped on that owner device; no additional device grant is needed.
    window->base = base;
    window->handle = handle;
    window->size = size;
    window->mapped = true;
    return ACL_SUCCESS;
}

static aclError create_local_vmm_window(
    int32_t device_id, uint64_t requested_size, decltype(aclrtPhysicalMemProp{}.memAttr) mem_attr, uint64_t page_type,
    VmmWindow *window, bool retain_on_failure = false
) {
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = static_cast<uint32_t>(device_id);
    prop.memAttr = mem_attr;

    size_t granularity = 0;
    aclError status = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
    if (status != ACL_SUCCESS) return status;
    if (granularity == 0 || requested_size > std::numeric_limits<uint64_t>::max() - (granularity - 1)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint64_t aligned_size = ((requested_size + granularity - 1) / granularity) * granularity;

    aclrtDrvMemHandle handle = nullptr;
    status = aclrtMallocPhysical(&handle, aligned_size, &prop, 0);
    if (status != ACL_SUCCESS) return status;

    status = reserve_and_map_vmm_window(aligned_size, handle, page_type, window, retain_on_failure);
    if (status != ACL_SUCCESS && !retain_on_failure) aclrtFreePhysical(handle);
    return status;
}

static aclError create_local_fabric_window(
    int32_t device_id, uint64_t requested_size, VmmWindow *window, bool retain_on_failure = false
) {
    return create_local_vmm_window(
        device_id, requested_size, ACL_HBM_MEM_HUGE, HUGE_PAGE_TYPE, window, retain_on_failure
    );
}

static aclError
create_local_ipc_window(int32_t device_id, uint64_t requested_size, VmmWindow *window, bool retain_on_failure = false) {
    return create_local_vmm_window(device_id, requested_size, ACL_HBM_MEM_NORMAL, 0, window, retain_on_failure);
}

static aclError export_fabric_window(const VmmWindow &window, aclrtMemFabricHandle *fabric_handle) {
    return aclrtMemExportToShareableHandleV2(
        window.handle, ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC,
        fabric_handle
    );
}

static aclError import_fabric_window(
    const aclrtMemFabricHandle &fabric_handle, uint64_t size, VmmWindow *window, bool retain_on_failure = false
) {
    aclrtMemFabricHandle mutable_handle = fabric_handle;
    aclrtDrvMemHandle imported_handle = nullptr;
    aclError status = aclrtMemImportFromShareableHandleV2(
        &mutable_handle, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT, &imported_handle
    );
    if (status != ACL_SUCCESS) return status;

    status = reserve_and_map_vmm_window(size, imported_handle, HUGE_PAGE_TYPE, window, retain_on_failure);
    if (status != ACL_SUCCESS && !retain_on_failure) aclrtFreePhysical(imported_handle);
    return status;
}

static aclError export_ipc_window(const VmmWindow &window, uint64_t *shareable_handle) {
    return aclrtMemExportToShareableHandle(
        window.handle, ACL_MEM_HANDLE_TYPE_NONE, ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, shareable_handle
    );
}

static aclError import_ipc_window(
    int32_t device_id, uint64_t shareable_handle, uint64_t size, VmmWindow *window, bool retain_on_failure = false
) {
    aclrtDrvMemHandle imported_handle = nullptr;
    aclError status = aclrtMemImportFromShareableHandle(shareable_handle, device_id, &imported_handle);
    if (status != ACL_SUCCESS) return status;

    status = reserve_and_map_vmm_window(size, imported_handle, 0, window, retain_on_failure);
    if (status != ACL_SUCCESS && !retain_on_failure) aclrtFreePhysical(imported_handle);
    return status;
}

static aclError release_domain_windows(DomainAllocation *alloc) {
    // DestroyWorkspace has no failure result; checked RDMA teardown is tracked in #2823.
    if (alloc->rdma_domain) {
        if (alloc->release_failed) return ACL_ERROR_FAILURE;
        pto::comm::DestroyWorkspace(&alloc->rdma_workspace);
        if (!pto::comm::rdma::in_die::ReleaseDevice(alloc->rdma_bootstrap_device)) {
            alloc->release_failed = true;
            return ACL_ERROR_FAILURE;
        }
        for (void **storage : {&alloc->rdma_workspace_addr, &alloc->rdma_window}) {
            if (*storage != nullptr) {
                const auto status = aclrtFree(*storage);
                if (status != ACL_SUCCESS) {
                    // An SDK free error does not prove that storage is still allocated.
                    alloc->release_failed = true;
                    return status;
                }
                *storage = nullptr;
            }
        }
    }
    aclError first_error = release_vmm_windows(&alloc->peer_windows);
    record_first_error(release_vmm_window(&alloc->local_window), &first_error);
    return first_error;
}

static aclError release_base_windows(CommHandle h) {
    aclError first_error = release_vmm_windows(&h->base_peer_windows);
    record_first_error(release_vmm_window(&h->base_local_window), &first_error);
    h->host_ctx = CommContext{};
    return first_error;
}

}  // namespace

VmmWindow::~VmmWindow() { release_vmm_window(this); }

VmmWindow::VmmWindow(VmmWindow &&other) noexcept :
    base(std::exchange(other.base, nullptr)),
    handle(std::exchange(other.handle, nullptr)),
    size(std::exchange(other.size, 0)),
    mapped(std::exchange(other.mapped, false)) {}

VmmWindow &VmmWindow::operator=(VmmWindow &&other) noexcept {
    if (this != &other) {
        release_vmm_window(this);
        base = std::exchange(other.base, nullptr);
        handle = std::exchange(other.handle, nullptr);
        size = std::exchange(other.size, 0);
        mapped = std::exchange(other.mapped, false);
    }
    return *this;
}

DomainAllocation::~DomainAllocation() {
    // A failed reclamation remains owned by the communicator, including its external GM.
    if (rdma_domain) {
        device_ctx = nullptr;
        return;
    }
    if (device_ctx != nullptr) {
        aclrtFree(device_ctx);
        device_ctx = nullptr;
    }
}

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

// Build the per-rank symmetric pool with ACL VMM and Fabric V2 handles.

// Default per-rank symmetric pool size when comm_alloc_windows is called
// with win_size == 0. Picked to match the HCCL_BUFFSIZE default of the
// pre-Path-D backend so existing callers see no behavioural change.
constexpr uint64_t kDefaultWinSize = 200ULL * 1024 * 1024;
constexpr uint64_t kFabricAnnounceMagic = 0x464142334c334d45ULL;  // "FAB3L3ME"
constexpr uint32_t kFabricAnnounceVersion = 1;

enum class FabricAttempt { kSuccess, kUnsupported, kError };

struct FabricAnnounceFile {
    uint64_t magic = kFabricAnnounceMagic;
    uint32_t version = kFabricAnnounceVersion;
    uint32_t rank = 0;
    int32_t pid = 0;
    int32_t device_id = -1;
    uint32_t handle_type = static_cast<uint32_t>(ACL_MEM_SHARE_HANDLE_TYPE_FABRIC);
    uint32_t handle_size = sizeof(aclrtMemFabricHandle);
    uint64_t mapping_size = 0;
    aclrtMemFabricHandle fabric_handle{};
};

constexpr uint64_t kIpcAnnounceMagic = 0x49504344334d4549ULL;  // "IPCD3MEI"
constexpr uint32_t kIpcAnnounceVersion = 1;

struct IpcAnnounceFile {
    uint64_t magic = kIpcAnnounceMagic;
    uint32_t version = kIpcAnnounceVersion;
    uint32_t rank = 0;
    int32_t pid = 0;
    int32_t device_id = -1;
    uint64_t mapping_size = 0;
    uint64_t shareable_handle = 0;
};

static bool write_ipc_announce(const std::string &path, const IpcAnnounceFile &announce) {
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(&announce), sizeof(announce));
        if (!f.good()) {
            std::remove(tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

static bool
read_ipc_announce(const std::string &path, uint32_t expected_rank, IpcAnnounceFile *out, int timeout_sec = 60) {
    for (int i = 0; i < timeout_sec * 10; ++i) {
        std::ifstream f(path, std::ios::binary);
        if (f.good()) {
            IpcAnnounceFile announce{};
            f.read(reinterpret_cast<char *>(&announce), sizeof(announce));
            if (f.good() && announce.magic == kIpcAnnounceMagic && announce.version == kIpcAnnounceVersion &&
                announce.rank == expected_rank && announce.mapping_size != 0) {
                *out = announce;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

template <typename Peer>
static void request_ipc_peer_access(int log_rank, int local_rank, const std::vector<Peer> &peers) {
    for (size_t p = 0; p < peers.size(); ++p) {
        if (static_cast<int>(p) == local_rank) continue;
        const aclError status = aclrtDeviceEnablePeerAccess(peers[p].device_id, 0);
        if (status != ACL_SUCCESS) {
            LOG_WARN(
                "[comm rank %d] ipc: EnablePeerAccess(peer_dev=%d) -> %d", log_rank, peers[p].device_id,
                static_cast<int>(status)
            );
        }
    }
}

template <typename Peer>
static bool check_ipc_peer_access(
    int log_rank, int local_rank, int32_t device_id, const std::vector<Peer> &peers, bool require_confirmation
) {
    for (size_t p = 0; p < peers.size(); ++p) {
        if (static_cast<int>(p) == local_rank) continue;
        int32_t status_peer_id = peers[p].device_id;
        if constexpr (std::is_same_v<Peer, GlobalIpcHandle>) {
            // Direct MPI announces the ACL user ID for EnablePeerAccess. PeerAccessStatus takes a physical peer ID.
            const aclError rc = aclrtGetPhyDevIdByLogicDevId(peers[p].device_id, &status_peer_id);
            if (rc != ACL_SUCCESS || status_peer_id < 0) {
                LOG_ERROR(
                    "[comm rank %d] ipc: physical ID lookup failed for peer_dev=%d -> %d", log_rank, peers[p].device_id,
                    static_cast<int>(rc)
                );
                return false;
            }
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (true) {
            int32_t enabled = 0;
            const aclError status = aclrtDevicePeerAccessStatus(device_id, status_peer_id, &enabled);
            if (status != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] ipc: PeerAccessStatus(local_dev=%d peer_dev=%d) -> %d", log_rank, device_id,
                    status_peer_id, static_cast<int>(status)
                );
                return false;
            }
            if (enabled == 1) break;
            if (std::chrono::steady_clock::now() >= deadline) {
                LOG_WARN(
                    "[comm rank %d] ipc: P2P status unconfirmed peer=%zu peer_dev=%d", log_rank, p, status_peer_id
                );
                if (require_confirmation) return false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

static bool
enable_ipc_peer_access(int log_rank, int local_rank, int32_t device_id, const std::vector<IpcAnnounceFile> &peers) {
    request_ipc_peer_access(log_rank, local_rank, peers);
    return check_ipc_peer_access(log_rank, local_rank, device_id, peers, false);
}

// Announce file path shares the `barrier_<prefix>_..._<rank>.ready` shape so
// cleanup_handshake_files picks it up alongside the file_barrier markers.
// Without this convention these files would accumulate across re-runs.
static std::string fabric_announce_path(const std::string &rootinfo, int rank, uint64_t run_token) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_fabric_announce_" +
           run_token_hex(run_token) + "_" + std::to_string(rank) + ".ready";
}

static bool fabric_write_announce(
    const std::string &rootinfo, int rank, uint64_t run_token, int32_t pid, int32_t device_id, uint64_t mapping_size,
    const aclrtMemFabricHandle &fabric_handle
) {
    FabricAnnounceFile a{};
    a.pid = pid;
    a.rank = static_cast<uint32_t>(rank);
    a.device_id = device_id;
    a.mapping_size = mapping_size;
    a.fabric_handle = fabric_handle;
    std::string p = fabric_announce_path(rootinfo, rank, run_token);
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

static bool fabric_read_announce(
    const std::string &rootinfo, int peer, uint64_t run_token, FabricAnnounceFile *out, int timeout_sec = 60
) {
    std::string p = fabric_announce_path(rootinfo, peer, run_token);
    for (int i = 0; i < timeout_sec * 10; ++i) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) {
            FabricAnnounceFile a{};
            f.read(reinterpret_cast<char *>(&a), sizeof(a));
            if (f.good() && a.magic == kFabricAnnounceMagic && a.version == kFabricAnnounceVersion &&
                a.rank == static_cast<uint32_t>(peer) &&
                a.handle_type == static_cast<uint32_t>(ACL_MEM_SHARE_HANDLE_TYPE_FABRIC) &&
                a.handle_size == sizeof(aclrtMemFabricHandle) && a.mapping_size != 0) {
                *out = a;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

static std::string ipc_announce_path(const std::string &rootinfo, int rank, uint64_t run_token) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_ipc_announce_" +
           run_token_hex(run_token) + "_" + std::to_string(rank) + ".ready";
}

static int alloc_windows_via_ipc(CommHandle h, uint64_t win_size) {
    const int rank = h->rank;
    const int nranks = h->nranks;

    int32_t device_id = -1;
    if (aclrtGetDevice(&device_id) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: aclrtGetDevice failed", rank);
        return -1;
    }

    VmmWindow local_window;
    aclError status = create_local_ipc_window(device_id, win_size, &local_window);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: create local window -> %d", rank, static_cast<int>(status));
        return -1;
    }

    uint64_t shareable_handle = 0;
    status = export_ipc_window(local_window, &shareable_handle);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] ipc: ExportToShareableHandle -> %d", rank, static_cast<int>(status));
        return -1;
    }

    IpcAnnounceFile local_announce{};
    local_announce.pid = static_cast<int32_t>(getpid());
    local_announce.rank = static_cast<uint32_t>(rank);
    local_announce.device_id = device_id;
    local_announce.mapping_size = local_window.size;
    local_announce.shareable_handle = shareable_handle;
    if (!write_ipc_announce(ipc_announce_path(h->rootinfo_path, rank, h->run_token), local_announce)) {
        LOG_ERROR("[comm rank %d] ipc: write_announce failed", rank);
        return -1;
    }

    std::vector<IpcAnnounceFile> peers(nranks);
    peers[rank] = local_announce;
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        if (!read_ipc_announce(
                ipc_announce_path(h->rootinfo_path, p, h->run_token), static_cast<uint32_t>(p), &peers[p]
            )) {
            LOG_ERROR("[comm rank %d] ipc: read_announce(peer=%d) timed out or invalid", rank, p);
            return -1;
        }
        if (peers[p].mapping_size != local_window.size) {
            LOG_ERROR(
                "[comm rank %d] ipc: peer=%d mapping_size=%llu differs from local=%llu", rank, p,
                static_cast<unsigned long long>(peers[p].mapping_size),
                static_cast<unsigned long long>(local_window.size)
            );
            return -1;
        }
    }

    if (!enable_ipc_peer_access(rank, rank, device_id, peers)) return -1;
    if (!file_barrier(h->rootinfo_path, rank, nranks, "ipc_p2p_ready", h->run_token)) return -1;

    CommContext ctx{};
    ctx.rankId = static_cast<uint32_t>(rank);
    ctx.rankNum = static_cast<uint32_t>(nranks);
    ctx.winSize = local_window.size;
    ctx.windowsIn[rank] = reinterpret_cast<uint64_t>(local_window.base);

    std::vector<VmmWindow> peer_windows;
    peer_windows.reserve(static_cast<size_t>(nranks - 1));
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        VmmWindow peer_window;
        status = import_ipc_window(device_id, peers[p].shareable_handle, peers[p].mapping_size, &peer_window);
        if (status != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] ipc: import peer=%d -> %d", rank, p, static_cast<int>(status));
            return -1;
        }
        ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peer_window.base);
        peer_windows.push_back(std::move(peer_window));
    }

    h->host_ctx = ctx;
    h->base_local_window = std::move(local_window);
    h->base_peer_windows = std::move(peer_windows);
    return 0;
}

// Fills h->host_ctx with rankId/rankNum/winSize/windowsIn[] via Fabric V2
// handle exchange. All local and imported mappings are owned by CommHandle.
static FabricAttempt alloc_windows_via_fabric(CommHandle h, uint64_t win_size) {
    const int rank = h->rank;
    const int nranks = h->nranks;
    const std::string &rootinfo = h->rootinfo_path;
    const uint64_t run_token = h->run_token;

    // Rank and logical device id can differ when workers use a device pool.
    int32_t myDevice = -1;
    if (aclrtGetDevice(&myDevice) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] fabric: aclrtGetDevice failed", rank);
        return FabricAttempt::kError;
    }

    VmmWindow local_window;
    std::vector<VmmWindow> peer_windows;
    aclError aret = create_local_fabric_window(myDevice, win_size, &local_window);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] fabric: create local window -> %d", rank, static_cast<int>(aret));
        return FabricAttempt::kError;
    }

    aclrtMemFabricHandle fabric_handle{};
    aret = export_fabric_window(local_window, &fabric_handle);
    if (aret != ACL_SUCCESS) {
        if (aret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
            release_vmm_window(&local_window);
            return FabricAttempt::kUnsupported;
        }
        LOG_ERROR("[comm rank %d] fabric: ExportToShareableHandleV2 -> %d", rank, static_cast<int>(aret));
        release_vmm_window(&local_window);
        return FabricAttempt::kError;
    }

    // Publish the full Fabric handle and mapped size before importing peers.
    const int32_t myPid = static_cast<int32_t>(getpid());
    if (!fabric_write_announce(rootinfo, rank, run_token, myPid, myDevice, local_window.size, fabric_handle)) {
        LOG_ERROR("[comm rank %d] fabric: write_announce failed", rank);
        release_vmm_window(&local_window);
        return FabricAttempt::kError;
    }
    std::vector<FabricAnnounceFile> peers(nranks);
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) {
            peers[p].pid = myPid;
            peers[p].rank = static_cast<uint32_t>(rank);
            peers[p].device_id = myDevice;
            peers[p].mapping_size = local_window.size;
            peers[p].fabric_handle = fabric_handle;
            continue;
        }
        if (!fabric_read_announce(rootinfo, p, run_token, &peers[p])) {
            LOG_ERROR("[comm rank %d] fabric: read_announce(peer=%d) timed out or invalid", rank, p);
            release_vmm_window(&local_window);
            return FabricAttempt::kError;
        }
        if (peers[p].mapping_size != local_window.size) {
            LOG_ERROR(
                "[comm rank %d] fabric: peer=%d mapping_size=%llu differs from local=%llu", rank, p,
                static_cast<unsigned long long>(peers[p].mapping_size),
                static_cast<unsigned long long>(local_window.size)
            );
            release_vmm_window(&local_window);
            return FabricAttempt::kError;
        }
    }

    if (!file_barrier(rootinfo, rank, nranks, "fabric_handles_ready", run_token)) {
        release_vmm_window(&local_window);
        return FabricAttempt::kError;
    }

    // Base onboard windows publish peer read mappings through windowsIn[].
    // windowsOut[] stays zero in this allocation path.
    // host_ctx was value-initialized at handle construction (CommContext{}),
    // and the idempotency guard in comm_alloc_windows prevents a second entry;
    // no re-zero needed before populating it here.
    CommContext ctx{};
    ctx.rankId = static_cast<uint32_t>(rank);
    ctx.rankNum = static_cast<uint32_t>(nranks);
    ctx.winSize = local_window.size;
    ctx.windowsIn[rank] = reinterpret_cast<uint64_t>(local_window.base);

    // Import each peer's shareable handle onto our device. The symmetric pool
    // uses one win_size across ranks and rejects mismatched mapped sizes.
    for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        VmmWindow peer_window;
        aret = import_fabric_window(peers[p].fabric_handle, peers[p].mapping_size, &peer_window);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] fabric: import peer=%d -> %d", rank, p, static_cast<int>(aret));
            release_vmm_windows(&peer_windows);
            release_vmm_window(&local_window);
            return FabricAttempt::kError;
        }
        ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peer_window.base);
        peer_windows.push_back(std::move(peer_window));
    }

    h->host_ctx = ctx;
    h->base_local_window = std::move(local_window);
    h->base_peer_windows = std::move(peer_windows);
    return FabricAttempt::kSuccess;
}

// ============================================================================
// Per-domain dynamic allocation (for orch.allocate_domain).
//
// Same Fabric V2 exchange as alloc_windows_via_fabric, but on a fresh per-allocation
// local buffer.  Every barrier filename and announce filename is scoped by
// allocation_id so concurrent allocations from different orch.allocate_domain
// calls do not collide.  Participation is by subset (domain_rank within
// rank_count), so non-members of the subset are not involved.
// ============================================================================

// Announce file path scoped by allocation_id so two concurrent allocations
// from different orch calls do not collide.  Same dir + cleanup-friendly
// prefix as the base-comm Fabric announce.
static std::string domain_fabric_announce_path(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t domain_rank, uint64_t run_token
) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_alloc_" +
           std::to_string(allocation_id) + "_fabric_announce_" + run_token_hex(run_token) + "_" +
           std::to_string(domain_rank) + ".ready";
}

static bool domain_write_announce(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t domain_rank, uint64_t run_token, int32_t pid,
    int32_t device_id, uint64_t mapping_size, const aclrtMemFabricHandle &fabric_handle
) {
    FabricAnnounceFile a{};
    a.pid = pid;
    a.rank = domain_rank;
    a.device_id = device_id;
    a.mapping_size = mapping_size;
    a.fabric_handle = fabric_handle;
    std::string p = domain_fabric_announce_path(rootinfo, allocation_id, domain_rank, run_token);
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

static bool domain_read_announce(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t peer_domain_rank, uint64_t run_token,
    FabricAnnounceFile *out, int timeout_sec = 60
) {
    std::string p = domain_fabric_announce_path(rootinfo, allocation_id, peer_domain_rank, run_token);
    for (int i = 0; i < timeout_sec * 10; ++i) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) {
            FabricAnnounceFile a{};
            f.read(reinterpret_cast<char *>(&a), sizeof(a));
            if (f.good() && a.magic == kFabricAnnounceMagic && a.version == kFabricAnnounceVersion &&
                a.rank == peer_domain_rank &&
                a.handle_type == static_cast<uint32_t>(ACL_MEM_SHARE_HANDLE_TYPE_FABRIC) &&
                a.handle_size == sizeof(aclrtMemFabricHandle) && a.mapping_size != 0) {
                *out = a;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// Wipes a window before its shareable handle is published. Publication is the
// point from which a peer may import the window and store into it — a barrier
// signal lands there as soon as that peer's kernel runs — so a wipe issued any
// later can erase a signal the owner has not yet waited on. Kernels take the
// zeroed tail as the initial value of their barrier-signal slots.
// The full granularity-aligned mapped range is zeroed to match ctx.winSize.
static aclError zero_local_window(const VmmWindow &window) {
    return aclrtMemset(window.base, window.size, 0, window.size);
}

// Tag helper for allocation-scoped file barriers.  Tag is fed straight into
// `file_barrier`, which already namespaces the marker filename by
// rootinfo prefix + run_token + rank, so adding allocation_id to `tag` is
// enough to keep concurrent allocations from sharing a marker file.
static std::string domain_barrier_tag(uint64_t allocation_id, const char *phase) {
    return std::string("alloc_") + std::to_string(allocation_id) + "_" + phase;
}

static std::string domain_ipc_announce_path(
    const std::string &rootinfo, uint64_t allocation_id, uint32_t domain_rank, uint64_t run_token
) {
    return handshake_dir(rootinfo) + "/barrier_" + handshake_prefix(rootinfo) + "_alloc_" +
           std::to_string(allocation_id) + "_ipc_announce_" + run_token_hex(run_token) + "_" +
           std::to_string(domain_rank) + ".ready";
}

static int domain_alloc_via_ipc(
    CommHandle h, uint64_t allocation_id, const uint32_t *, size_t rank_count, uint32_t domain_rank, uint64_t win_size,
    DomainAllocation *out, bool sdma
) {
    const int subset_n = static_cast<int>(rank_count);
    const int local_rank = static_cast<int>(domain_rank);

    int32_t device_id = -1;
    if (aclrtGetDevice(&device_id) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain ipc: aclrtGetDevice failed", h->rank);
        return -1;
    }

    VmmWindow &local_window = out->local_window;
    aclError status = create_local_ipc_window(device_id, win_size, &local_window, true);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain ipc: create local window -> %d", h->rank, static_cast<int>(status));
        return -1;
    }

    uint64_t shareable_handle = 0;
    status = export_ipc_window(local_window, &shareable_handle);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain ipc: ExportToShareableHandle -> %d", h->rank, static_cast<int>(status));
        return -1;
    }

    status = zero_local_window(local_window);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain ipc: aclrtMemset -> %d", h->rank, static_cast<int>(status));
        return -1;
    }

    IpcAnnounceFile local_announce{};
    local_announce.pid = static_cast<int32_t>(getpid());
    local_announce.rank = domain_rank;
    local_announce.device_id = device_id;
    local_announce.mapping_size = local_window.size;
    local_announce.shareable_handle = shareable_handle;
    if (!write_ipc_announce(
            domain_ipc_announce_path(h->rootinfo_path, allocation_id, domain_rank, h->run_token), local_announce
        )) {
        LOG_ERROR("[comm rank %d] alloc_domain ipc: write_announce failed", h->rank);
        return -1;
    }

    std::vector<IpcAnnounceFile> peers(static_cast<size_t>(subset_n));
    peers[static_cast<size_t>(local_rank)] = local_announce;
    for (int p = 0; p < subset_n; ++p) {
        if (p == local_rank) continue;
        if (!read_ipc_announce(
                domain_ipc_announce_path(h->rootinfo_path, allocation_id, static_cast<uint32_t>(p), h->run_token),
                static_cast<uint32_t>(p), &peers[static_cast<size_t>(p)]
            )) {
            LOG_ERROR("[comm rank %d] alloc_domain ipc: read_announce(peer_dr=%d) timed out or invalid", h->rank, p);
            return -1;
        }
        if (peers[static_cast<size_t>(p)].mapping_size != local_window.size) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain ipc: peer_dr=%d mapping_size=%llu differs from local=%llu", h->rank, p,
                static_cast<unsigned long long>(peers[static_cast<size_t>(p)].mapping_size),
                static_cast<unsigned long long>(local_window.size)
            );
            return -1;
        }
    }

    if (!enable_ipc_peer_access(h->rank, local_rank, device_id, peers)) return -1;
    if (!file_barrier(
            h->rootinfo_path, local_rank, subset_n, domain_barrier_tag(allocation_id, "ipc_p2p_ready"), h->run_token
        )) {
        return -1;
    }

    CommContext ctx{};
    if (sdma) comm_workspace<CommWorkspaceKind::SDMA>(ctx) = h->sdma_workspace;
    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(subset_n);
    ctx.winSize = local_window.size;
    ctx.windowsIn[local_rank] = reinterpret_cast<uint64_t>(local_window.base);

    auto &peer_windows = out->peer_windows;
    peer_windows.reserve(static_cast<size_t>(subset_n - 1));
    for (int p = 0; p < subset_n; ++p) {
        if (p == local_rank) continue;
        peer_windows.emplace_back();
        VmmWindow &peer_window = peer_windows.back();
        const IpcAnnounceFile &peer = peers[static_cast<size_t>(p)];
        status = import_ipc_window(device_id, peer.shareable_handle, peer.mapping_size, &peer_window, true);
        if (status != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] alloc_domain ipc: import peer_dr=%d -> %d", h->rank, p, static_cast<int>(status));
            return -1;
        }
        ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peer_window.base);
    }

    status = comm_domain_onboard::upload_context(ctx, out->device_ctx, h->rank, "alloc_domain ipc");
    return status == ACL_SUCCESS ? 0 : -1;
}

extern "C" uint32_t dma_workspace_supported_mask(void) { return uint32_t{1} << DMA_WORKSPACE_SDMA; }

extern "C" int dma_workspace_channel_count(uint64_t, uint32_t *count) {
    *count = pto::comm::sdma::kSdmaMaxChannelGroups;
    return 0;
}

extern "C" int dma_workspace_provision(uint32_t required_mask, uint64_t *addr_out, int count, void **handle_out) {
    return sdma_workspace_onboard::provision(required_mask, addr_out, count, handle_out);
}

extern "C" int dma_workspace_release(void *handle) { return sdma_workspace_onboard::release(handle); }

extern "C" void dma_workspace_abandon_after_reset(void *handle) { sdma_workspace_onboard::abandon_after_reset(handle); }

extern "C" void comm_bind_sdma_workspace(CommHandle h, const void *owner) {
    h->sdma_workspace = sdma_workspace_onboard::view(owner);
}

static std::string host_cleanup_failure_path(CommHandle h) {
    if (!h || h->nranks < 2 || h->rootinfo_path.empty()) return {};
    return file_marker_handshake::failure_path(h->rootinfo_path, h->run_token);
}

static bool host_cleanup_failed(CommHandle h) {
    if (h && h->cleanup_failed) return true;
    const auto path = host_cleanup_failure_path(h);
    return !path.empty() && std::ifstream(path).good();
}

static void publish_host_cleanup_failure(CommHandle h) noexcept try {
    const auto path = host_cleanup_failure_path(h);
    if (path.empty()) return;
    if (!file_marker_handshake::publish_failure(path)) {
        LOG_WARN("[comm rank %d] Host cleanup failure marker could not be published: errno=%d", h->rank, errno);
    }
} catch (...) {
    LOG_WARN("[comm rank %d] Host cleanup failure marker could not be published", h->rank);
}

static int release_host_domain_windows(CommHandle h, DomainAllocation &alloc) {
    const auto unconfirmed = [h] {
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    };
    if (alloc.device_ctx != nullptr) {
        const aclError status = aclrtFree(alloc.device_ctx);
        if (status != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] Host domain: aclrtFree CommContext failed: %d", h->rank, static_cast<int>(status)
            );
            return unconfirmed();
        }
        alloc.device_ctx = nullptr;
    }
    aclError first_error = ACL_SUCCESS;
    for (size_t rank = 0; rank < alloc.host_windows.size(); ++rank) {
        auto &window = alloc.host_windows[rank];
        if (window.registered) {
            const aclError status = aclrtHostUnregister(window.cpu);
            if (status != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] Host domain: aclrtHostUnregister for window %zu failed: %d", h->rank, rank,
                    static_cast<int>(status)
                );
                record_first_error(status, &first_error);
                continue;
            }
            window.registered = false;
        }
        if (window.cpu != nullptr) {
            if (!alloc.borrowed_host && munmap(window.cpu, alloc.host_window_size) != 0) {
                LOG_ERROR("[comm rank %d] Host domain: munmap for window %zu failed: errno=%d", h->rank, rank, errno);
                record_first_error(ACL_ERROR_FAILURE, &first_error);
            } else {
                window.cpu = nullptr;
            }
        }
    }
    if (first_error != ACL_SUCCESS) return unconfirmed();
    if (alloc.host_shm_owned) {
        if (shm_unlink(alloc.host_shm_name.c_str()) != 0 && errno != ENOENT) {
            LOG_ERROR("Host domain: shm_unlink failed: errno=%d", errno);
            return unconfirmed();
        }
        alloc.host_shm_owned = false;
    }
    return 0;
}

// Performs the per-allocation Fabric V2 exchange for one subset rank. rank_ids
// must list participating BASE-COMM rank ids in domain rank order; this
// rank's domain_rank must match its base rank for the same invariant
// alloc_windows_via_fabric relies on (rank_ids[domain_rank] == h->rank).
//
// The registered owner retains partial acquisitions until the parent joins
// all initializers and requests a local abort. Successful allocations use
// collective release after all domain users finish.
static FabricAttempt domain_alloc_via_fabric(
    CommHandle h, uint64_t allocation_id, const uint32_t *, size_t rank_count, uint32_t domain_rank, uint64_t win_size,
    DomainAllocation *out, bool sdma
) {
    const std::string &rootinfo = h->rootinfo_path;
    const uint64_t run_token = h->run_token;
    const int subset_n = static_cast<int>(rank_count);
    const int my_dr = static_cast<int>(domain_rank);

    int32_t myDevice = -1;
    if (aclrtGetDevice(&myDevice) != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain: aclrtGetDevice failed", h->rank);
        return FabricAttempt::kError;
    }

    aclError aret = create_local_fabric_window(myDevice, win_size, &out->local_window, true);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain: create local Fabric window -> %d", h->rank, static_cast<int>(aret));
        return FabricAttempt::kError;
    }

    aclrtMemFabricHandle fabric_handle{};
    aret = export_fabric_window(out->local_window, &fabric_handle);
    if (aret != ACL_SUCCESS) {
        if (aret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
            // No handle is published when Fabric export is unsupported.
            if (release_domain_windows(out) != ACL_SUCCESS) return FabricAttempt::kError;
            return FabricAttempt::kUnsupported;
        }
        LOG_ERROR("[comm rank %d] alloc_domain: ExportToShareableHandleV2 -> %d", h->rank, static_cast<int>(aret));
        return FabricAttempt::kError;
    }

    aret = zero_local_window(out->local_window);
    if (aret != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] alloc_domain: aclrtMemset -> %d", h->rank, static_cast<int>(aret));
        return FabricAttempt::kError;
    }

    const int32_t myPid = static_cast<int32_t>(getpid());
    if (!domain_write_announce(
            rootinfo, allocation_id, domain_rank, run_token, myPid, myDevice, out->local_window.size, fabric_handle
        )) {
        LOG_ERROR("[comm rank %d] alloc_domain: write_announce failed", h->rank);
        return FabricAttempt::kError;
    }
    std::vector<FabricAnnounceFile> peers(subset_n);
    for (int p = 0; p < subset_n; ++p) {
        if (p == my_dr) {
            peers[p].pid = myPid;
            peers[p].rank = domain_rank;
            peers[p].device_id = myDevice;
            peers[p].mapping_size = out->local_window.size;
            peers[p].fabric_handle = fabric_handle;
            continue;
        }
        if (!domain_read_announce(rootinfo, allocation_id, static_cast<uint32_t>(p), run_token, &peers[p])) {
            LOG_ERROR("[comm rank %d] alloc_domain: read_announce(peer_dr=%d) timed out or invalid", h->rank, p);
            return FabricAttempt::kError;
        }
        if (peers[p].mapping_size != out->local_window.size) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: peer_dr=%d mapping_size=%llu differs from local=%llu", h->rank, p,
                static_cast<unsigned long long>(peers[p].mapping_size),
                static_cast<unsigned long long>(out->local_window.size)
            );
            return FabricAttempt::kError;
        }
    }

    if (!file_barrier(rootinfo, my_dr, subset_n, domain_barrier_tag(allocation_id, "fabric_ready"), run_token)) {
        return FabricAttempt::kError;
    }

    // Build a host-side CommContext for the subset and upload it as device_ctx.
    // SDMA domains borrow the same Worker workspace exposed through GlobalContext.
    CommContext ctx{};
    if (sdma) comm_workspace<CommWorkspaceKind::SDMA>(ctx) = h->sdma_workspace;
    ctx.rankId = domain_rank;
    ctx.rankNum = static_cast<uint32_t>(subset_n);
    ctx.winSize = out->local_window.size;
    ctx.windowsIn[my_dr] = reinterpret_cast<uint64_t>(out->local_window.base);
    out->peer_windows.reserve(static_cast<size_t>(subset_n - 1));
    for (int p = 0; p < subset_n; ++p) {
        if (p == my_dr) continue;
        out->peer_windows.emplace_back();
        VmmWindow &peer_window = out->peer_windows.back();
        aret = import_fabric_window(peers[p].fabric_handle, peers[p].mapping_size, &peer_window, true);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR(
                "[comm rank %d] alloc_domain: import Fabric peer_dr=%d -> %d", h->rank, p, static_cast<int>(aret)
            );
            return FabricAttempt::kError;
        }
        ctx.windowsIn[p] = reinterpret_cast<uint64_t>(peer_window.base);
    }

    aret = comm_domain_onboard::upload_context(ctx, out->device_ctx, h->rank, "alloc_domain");
    if (aret != ACL_SUCCESS) return FabricAttempt::kError;
    out->exported_fabric_handle = fabric_handle;
    return FabricAttempt::kSuccess;
}

}  // namespace

extern "C" int
comm_query_domain_fabric_handle(CommHandle h, uint64_t allocation_id, uint8_t *handle, size_t handle_bytes) {
    static_assert(sizeof(aclrtMemFabricHandle) == COMM_FABRIC_HANDLE_BYTES);
    if (h == nullptr || handle == nullptr || handle_bytes != COMM_FABRIC_HANDLE_BYTES) return -1;
    const auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end() || !it->second->initialized) return -1;
    const auto &exported = it->second->exported_fabric_handle;
    if (!exported) return 0;
    std::memcpy(handle, &*exported, handle_bytes);
    return 1;
}

extern "C" int comm_alloc_windows(CommHandle h, size_t win_size, uint64_t *device_ctx_out) try {
    if (!h || !device_ctx_out) return -1;
    if (host_cleanup_failed(h)) return COMM_RECLAMATION_UNCONFIRMED;

    // A comm handle owns one base window set and one device context.
    if (h->device_ctx != nullptr) {
        LOG_ERROR("[comm rank %d] comm_alloc_windows: already allocated on this handle", h->rank);
        return -1;
    }

    const uint64_t effective_win_size = win_size != 0 ? static_cast<uint64_t>(win_size) : kDefaultWinSize;
    const FabricAttempt fabric_result = alloc_windows_via_fabric(h, effective_win_size);
    if (fabric_result == FabricAttempt::kError) return -1;
    if (fabric_result == FabricAttempt::kUnsupported) {
        LOG_INFO("[comm rank %d] Fabric V2 unsupported; using VMM IPC windows", h->rank);
        if (alloc_windows_via_ipc(h, effective_win_size) != 0) return -1;
    }

    void *newDevMem = nullptr;
    aclError aRet = aclrtMalloc(&newDevMem, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] comm_alloc_windows: ctx aclrtMalloc -> %d", h->rank, static_cast<int>(aRet));
        release_base_windows(h);
        return -1;
    }
    aRet = aclrtMemcpy(newDevMem, sizeof(CommContext), &h->host_ctx, sizeof(CommContext), ACL_MEMCPY_HOST_TO_DEVICE);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("[comm rank %d] comm_alloc_windows: ctx Memcpy H2D -> %d", h->rank, static_cast<int>(aRet));
        aclrtFree(newDevMem);
        release_base_windows(h);
        return -1;
    }
    h->device_ctx = reinterpret_cast<CommContext *>(newDevMem);
    h->owns_device_ctx = true;
    *device_ctx_out = reinterpret_cast<uint64_t>(h->device_ctx);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] comm_alloc_windows: exception: %s", e.what());
    if (h) release_base_windows(h);
    return -1;
} catch (...) {
    LOG_ERROR("[comm] comm_alloc_windows: unknown exception");
    if (h) release_base_windows(h);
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
    if (host_cleanup_failed(h)) return COMM_RECLAMATION_UNCONFIRMED;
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
    RuntimeTimeoutConfig timeouts{};
    try {
        if (host_cleanup_failed(h)) return COMM_RECLAMATION_UNCONFIRMED;
        timeouts = resolve_runtime_timeout_config(
            {PLATFORM_OP_EXECUTE_TIMEOUT_US, PLATFORM_STREAM_SYNC_TIMEOUT_MS, PLATFORM_SCHEDULER_TIMEOUT_MS}
        );
    } catch (...) {
        LOG_ERROR("[comm rank %d] failed to prepare barrier", h->rank);
        return -1;
    }
    aclrtContext caller_context = nullptr;
    aclError rc = aclrtGetCurrentContext(&caller_context);
    if (rc != ACL_SUCCESS) return rc;

    const HcclResult hret = hccl_barrier(h->hccl_comm, h->stream);
    // HCCL can change the calling thread's context even on a failed submission.
    rc = aclrtSetCurrentContext(caller_context);
    if (rc != ACL_SUCCESS) {
        comm_notify_cleanup_failed(h);
        LOG_ERROR("[comm rank %d] restoring barrier context failed: %d", h->rank, static_cast<int>(rc));
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    if (hret != HCCL_SUCCESS) {
        LOG_ERROR("[comm rank %d] HcclBarrier failed: %d", h->rank, static_cast<int>(hret));
    }
    // A failed submission does not prove that the stream has no pending work.
    rc = aclrtSynchronizeStreamWithTimeout(h->stream, timeouts.stream_sync_timeout_ms);
    if (rc != ACL_SUCCESS) {
        comm_notify_cleanup_failed(h);
        LOG_ERROR("[comm rank %d] barrier stream completion is unconfirmed: %d", h->rank, static_cast<int>(rc));
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    return static_cast<int>(hret);
}

static bool domain_host_all_gather(void *opaque, const void *source, size_t bytes, void *destination) try {
    auto &owner = *static_cast<DomainAllocation *>(opaque);
    if (!source || !destination || bytes == 0 || bytes > 4096 || owner.nranks <= 0 || owner.nranks > 64) return false;
    const auto round = owner.rdma_round++;
    const auto phase = "rdma_" + std::to_string(round);
    const auto tag = domain_barrier_tag(owner.rdma_allocation_id, phase.c_str());
    std::ostringstream record;
    record << "1 " << owner.rank << ' ' << owner.nranks << ' ' << bytes << ' ';
    constexpr char digits[] = "0123456789abcdef";
    const auto *data = static_cast<const uint8_t *>(source);
    for (size_t i = 0; i < bytes; ++i)
        record << digits[data[i] >> 4] << digits[data[i] & 15];
    const auto local_path = barrier_marker_path(owner.rdma_rootinfo, owner.rdma_run_token, tag, owner.rank);
    if (!file_marker_handshake::publish_marker(local_path, record.str().c_str())) return false;
    const file_marker_handshake::WaitOptions options;
    for (int peer = 0; peer < owner.nranks; ++peer) {
        const auto path = barrier_marker_path(owner.rdma_rootinfo, owner.rdma_run_token, tag, peer);
        if (!file_marker_handshake::wait_for_path(
                 path, file_marker_handshake::Stage::ARRIVAL_WAIT, peer, owner.rdma_deadline, options.poll_interval,
                 owner.rdma_abort_path
            )
                 .ok())
            return false;
        std::ifstream input(path);
        uint32_t version = 0;
        int rank = -1;
        int ranks = 0;
        size_t length = 0;
        std::string encoded;
        std::string extra;
        if (!(input >> version >> rank >> ranks >> length >> encoded) || (input >> extra) || version != 1 ||
            rank != peer || ranks != owner.nranks || length != bytes || encoded.size() != bytes * 2)
            return false;
        auto *output = static_cast<uint8_t *>(destination) + size_t(peer) * bytes;
        for (size_t i = 0; i < bytes; ++i) {
            const auto high = std::strchr(digits, encoded[i * 2]);
            const auto low = std::strchr(digits, encoded[i * 2 + 1]);
            if (!high || !low || encoded[i * 2] == '\0' || encoded[i * 2 + 1] == '\0') return false;
            output[i] = static_cast<uint8_t>(((high - digits) << 4) | (low - digits));
        }
    }
    return true;
} catch (...) {
    return false;
}

static bool read_rdma_workspace_info(const DomainAllocation &alloc, pto::comm::rdma::RdmaInfo &info) {
    using pto::comm::rdma::RdmaInfo;
    using pto::comm::rdma::RdmaMemInfo;
    const auto &workspace = alloc.rdma_workspace;
    const auto base = reinterpret_cast<uint64_t>(workspace.addr);
    if (base == 0 || base % alignof(RdmaInfo) != 0 || workspace.bytes < sizeof(RdmaInfo) ||
        base > UINT64_MAX - workspace.bytes)
        return false;
    if (aclrtMemcpy(&info, sizeof(info), workspace.addr, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        info.magic != pto::comm::rdma::kRdmaWorkspaceMagic || info.version != pto::comm::rdma::kRdmaWorkspaceVersion ||
        info.backend != pto::comm::RdmaBackend::IN_DIE || info.rankCount != static_cast<uint32_t>(alloc.nranks) ||
        info.rankCount == 0 || info.rankCount > COMM_MAX_RANK_NUM || alloc.rank < 0 || alloc.rank >= alloc.nranks ||
        info.qpNum == 0 || info.qpNum > 8)
        return false;
    const uint64_t queue_bytes = uint64_t(info.rankCount) * info.qpNum * sizeof(pto::comm::rdma::in_die::Queue);
    // The per-rank window registrations are followed by the notify-operand registration.
    const uint64_t memory_bytes = uint64_t(info.rankCount + 1) * sizeof(RdmaMemInfo);
    return sizeof(info) + queue_bytes + memory_bytes <= workspace.bytes && info.sqPtr == base + sizeof(info) &&
           info.scqPtr == info.sqPtr && info.memPtr == info.sqPtr + queue_bytes;
}

static int domain_alloc_via_rdma(
    CommHandle h, uint64_t allocation_id, uint32_t domain_rank, size_t rank_count, size_t window_size,
    const CommWorkspaceConfig &options, DomainAllocation *owner
) {
    owner->rdma_domain = true;
    owner->rdma_rootinfo = h->rootinfo_path;
    owner->rdma_run_token = h->run_token;
    owner->rdma_allocation_id = allocation_id;
    owner->rdma_abort_path =
        barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(allocation_id, "rdma_failed"), 0);
    owner->rdma_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    if (options.rdma_qp_num < 1 || options.rdma_qp_num > 8 || options.rdma_base_port > 65535 ||
        strnlen(options.rdma_local_ip, sizeof(options.rdma_local_ip)) == sizeof(options.rdma_local_ip) ||
        window_size == 0 || window_size % 64 != 0)
        return -1;
    int32_t device = -1;
    int32_t physical = -1;
    if (aclrtGetDevice(&device) != ACL_SUCCESS || aclrtGetPhyDevIdByLogicDevId(device, &physical) != ACL_SUCCESS ||
        physical < 0)
        return -1;
    uint32_t port = options.rdma_base_port != 0 ?
                        options.rdma_base_port :
                        49152U + static_cast<uint32_t>((h->run_token ^ allocation_id) % 16384);
    bool reserved = false;
    const uint32_t attempts = options.rdma_base_port != 0 ? 1U : 256U;
    for (uint32_t attempt = 0; attempt < attempts && !reserved; ++attempt) {
        const auto path = "/tmp/simpler-rdma-port-" + std::to_string(getuid()) + '-' + std::to_string(physical) + '-' +
                          std::to_string(port) + ".lock";
        int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        struct stat held{}, named{};
        const bool acquired = fd >= 0 && fstat(fd, &held) == 0 && lstat(path.c_str(), &named) == 0 &&
                              S_ISREG(held.st_mode) && held.st_uid == getuid() && held.st_nlink == 1 &&
                              held.st_dev == named.st_dev && held.st_ino == named.st_ino &&
                              flock(fd, LOCK_EX | LOCK_NB) == 0;
        const uint32_t local[2]{port, acquired ? 1U : 0U};
        std::vector<std::array<uint32_t, 2>> votes(rank_count);
        const bool exchanged = domain_host_all_gather(owner, local, sizeof(local), votes.data());
        reserved = exchanged;
        for (const auto &vote : votes)
            reserved = reserved && vote[0] == port && vote[1] == 1;
        if (reserved) {
            owner->rdma_port_fd = fd;
            owner->rdma_port = port;
        } else {
            if (fd >= 0) close(fd);
            if (!exchanged) return -1;
            port = port == 65535 ? 49152 : port + 1;
        }
    }
    if (!reserved) return -1;

    pto::comm::rdma::in_die::rdev address{};
    address.phyId = static_cast<uint32_t>(physical);
    if (options.rdma_local_ip[0] != '\0') {
        if (!pto::comm::rdma::in_die::ParseAddress(options.rdma_local_ip, address)) return -1;
    } else {
        // Address discovery uses an open HCCP service, also shared by the workspace manager.
        owner->rdma_bootstrap_device = pto::comm::rdma::in_die::AcquireDevice(address);
        if (owner->rdma_bootstrap_device == nullptr) return -1;
        address = owner->rdma_bootstrap_device->address;
    }
    struct Endpoint {
        uint64_t window;
        uint64_t bytes;
        uint32_t physical;
        uint32_t qp_num;
        uint32_t port;
        char ip[64];
    };
    static_assert(std::is_trivially_copyable_v<Endpoint> && std::is_standard_layout_v<Endpoint>);
    Endpoint local{};
    local.physical = static_cast<uint32_t>(physical);
    local.bytes = window_size;
    local.qp_num = options.rdma_qp_num;
    local.port = owner->rdma_port;
    if (!inet_ntop(address.family, &address.localIp, local.ip, sizeof(local.ip))) return -1;
    if (aclrtMalloc(&owner->rdma_window, window_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMemset(owner->rdma_window, window_size, 0, window_size) != ACL_SUCCESS)
        return -1;
    owner->rdma_window_size = window_size;
    local.window = reinterpret_cast<uint64_t>(owner->rdma_window);
    std::vector<Endpoint> peers(rank_count);
    if (!domain_host_all_gather(owner, &local, sizeof(local), peers.data())) return -1;
    pto::comm::RdmaTransportConfig transport{};
    transport.phyId = local.physical;
    transport.localIp = local.ip;
    transport.basePort = static_cast<uint16_t>(owner->rdma_port);
    transport.qpNum = options.rdma_qp_num;
    for (const auto &peer : peers) {
        pto::comm::rdma::in_die::rdev parsed{};
        if (peer.window == 0 || peer.window > UINT64_MAX - window_size || peer.bytes != window_size ||
            peer.qp_num != options.rdma_qp_num || peer.port != owner->rdma_port ||
            strnlen(peer.ip, sizeof(peer.ip)) == sizeof(peer.ip) ||
            !pto::comm::rdma::in_die::ParseAddress(peer.ip, parsed) || parsed.family != address.family)
            return -1;
        for (const auto &seen : transport.peerIps)
            if (seen == peer.ip) return -1;
        transport.peerIps.emplace_back(peer.ip);
        transport.peerPhyIds.push_back(peer.physical);
        transport.peerSymAddrs.push_back(peer.window);
    }
    pto::comm::WorkspaceRequest request{};
    request.hcclComm = reinterpret_cast<void *>(h->hccl_comm);
    request.rankId = domain_rank;
    request.rankNum = static_cast<uint32_t>(rank_count);
    request.symmetricAddr = owner->rdma_window;
    request.symmetricBytes = window_size;
    request.rdma = &transport;
    uint64_t workspace_size = 0;
    if (pto::comm::PtoCommGetWorkspaceSize(pto::comm::DmaEngine::RDMA, request, &workspace_size) != ACL_SUCCESS ||
        workspace_size == 0 ||
        aclrtMalloc(&owner->rdma_workspace_addr, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return -1;
    const aclError status = pto::comm::CreateWorkspace(
        pto::comm::DmaEngine::RDMA, request, owner->rdma_workspace_addr, workspace_size, &owner->rdma_workspace,
        pto::comm::WorkspaceFailurePolicy::Retain
    );
    if (status != ACL_SUCCESS) {
        LOG_ERROR("RDMA workspace initialization failed: status=%d rank=%u", static_cast<int>(status), domain_rank);
        return -1;
    }
    const auto &workspace = owner->rdma_workspace;
    if (workspace.addr != owner->rdma_workspace_addr || workspace.bytes != workspace_size) return -1;
    pto::comm::rdma::RdmaInfo header{};
    if (!read_rdma_workspace_info(*owner, header) || header.qpNum != options.rdma_qp_num) return -1;
    std::array<pto::comm::rdma::RdmaMemInfo, COMM_MAX_RANK_NUM> registrations;
    const size_t registration_bytes = rank_count * sizeof(registrations[0]);
    if (aclrtMemcpy(
            registrations.data(), sizeof(registrations), reinterpret_cast<const void *>(header.memPtr),
            registration_bytes, ACL_MEMCPY_DEVICE_TO_HOST
        ) != ACL_SUCCESS)
        return -1;
    for (size_t rank = 0; rank < rank_count; ++rank) {
        if (registrations[rank].addr != peers[rank].window || registrations[rank].size != window_size) {
            LOG_ERROR(
                "RDMA registration differs from the domain window: local rank=%u window rank=%zu", domain_rank, rank
            );
            return -1;
        }
    }
    CommContext context{};
    context.rankId = domain_rank;
    context.rankNum = static_cast<uint32_t>(rank_count);
    context.winSize = window_size;
    context.windowsIn[domain_rank] = local.window;
    context.windowsOut[domain_rank] = local.window;
    if (!set_comm_workspace(
            context, CommWorkspaceKind::RDMA, reinterpret_cast<uint64_t>(workspace.addr), workspace.bytes
        ))
        return -1;
    if (comm_domain_onboard::upload_context(context, owner->device_ctx, owner->rank, "RDMA domain") != ACL_SUCCESS)
        return -1;
    // A peer can fail its final context allocation after the MR/QP exchange succeeds.
    const uint32_t ready = 1;
    std::vector<uint32_t> prepared(rank_count);
    if (!domain_host_all_gather(owner, &ready, sizeof(ready), prepared.data())) return -1;
    for (const auto peer_ready : prepared)
        if (peer_ready != ready) return -1;
    return 0;
}

extern "C" int comm_alloc_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, uint64_t *device_ctx_out, uint64_t *local_window_base_out,
    size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config
) try {
    if (workspace_config && (workspace_config->urma_jetties_per_aiv != 1 || workspace_config->urma_sq_depth != 0))
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    const bool rdma_requested = workspace_mask == comm_workspace_bit(CommWorkspaceKind::RDMA);
    if (!rdma_requested && workspace_config &&
        (workspace_config->rdma_qp_num > 1 || workspace_config->rdma_base_port != 0 ||
         workspace_config->rdma_local_ip[0] != '\0'))
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    const bool sdma_requested = workspace_mask == comm_workspace_bit(CommWorkspaceKind::SDMA);
    if (workspace_mask != 0 && !rdma_requested && !sdma_requested) return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (!h || !rank_ids || !device_ctx_out || !local_window_base_out || !actual_window_size_out) return -1;
    if (sdma_requested && !h->sdma_workspace.addr) return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (host_cleanup_failed(h)) return COMM_RECLAMATION_UNCONFIRMED;
    if (rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count || window_size == 0) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: bad args (rank_count=%zu domain_rank=%u window_size=%zu)", h->rank,
            rank_count, domain_rank, window_size
        );
        return -1;
    }
    if (h->domain_allocations.count(allocation_id) > 0) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: allocation_id=%llu already live", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    if (rank_ids[domain_rank] != static_cast<uint32_t>(h->rank)) {
        LOG_ERROR(
            "[comm rank %d] alloc_domain: rank_ids[%u]=%u does not match base rank", h->rank, domain_rank,
            rank_ids[domain_rank]
        );
        return -1;
    }
    // The base communicator only needs comm_init to have run (rootinfo_path
    // + run_token are set, used to scope barrier filenames).  We do NOT
    // require comm_alloc_windows on the base in the orch-only model — the
    // dynamic alloc path creates its own per-allocation VMM window.
    if (h->rootinfo_path.empty() || h->hccl_comm == nullptr) {
        LOG_ERROR("[comm rank %d] alloc_domain: base communicator not initialised", h->rank);
        return -1;
    }

    if (h->domain_admission_stopped || (h->last_allocation_id && allocation_id <= *h->last_allocation_id)) {
        LOG_ERROR("[comm rank %d] domain admission stopped or allocation_id reused/out of order", h->rank);
        return -1;
    }
    h->last_allocation_id = allocation_id;
    // Admission remains stopped unless the full allocation transaction commits.
    h->domain_admission_stopped = true;
    auto alloc = std::make_unique<DomainAllocation>();
    alloc->rank = static_cast<int>(domain_rank);
    alloc->nranks = static_cast<int>(rank_count);
    auto [it, inserted] = h->domain_allocations.emplace(allocation_id, std::move(alloc));
    if (!inserted) return -1;
    DomainAllocation *owner = it->second.get();
    try {
        if (rdma_requested) {
            const CommWorkspaceConfig options =
                workspace_config ? *workspace_config : CommWorkspaceConfig{1, 0, COMM_CCU_MODE_SCHED, 1, 0, {}};
            if (domain_alloc_via_rdma(h, allocation_id, domain_rank, rank_count, window_size, options, owner) != 0) {
                file_marker_handshake::publish_failure(owner->rdma_abort_path);
                return COMM_INITIALIZATION_ABORT_REQUIRED;
            }
            owner->initialized = true;
            h->domain_admission_stopped = false;
            *device_ctx_out = reinterpret_cast<uint64_t>(owner->device_ctx);
            *local_window_base_out = reinterpret_cast<uint64_t>(owner->rdma_window);
            *actual_window_size_out = window_size;
            return 0;
        }
        const FabricAttempt fabric_result = domain_alloc_via_fabric(
            h, allocation_id, rank_ids, rank_count, domain_rank, window_size, owner, sdma_requested
        );
        if (fabric_result == FabricAttempt::kError) return COMM_INITIALIZATION_ABORT_REQUIRED;
        if (fabric_result == FabricAttempt::kUnsupported) {
            LOG_INFO("[comm rank %d] Fabric V2 unsupported; using VMM IPC domain windows", h->rank);
            const int rc = domain_alloc_via_ipc(
                h, allocation_id, rank_ids, rank_count, domain_rank, window_size, owner, sdma_requested
            );
            if (rc != 0) return COMM_INITIALIZATION_ABORT_REQUIRED;
        }

        owner->initialized = true;
        h->domain_admission_stopped = false;
        *device_ctx_out = reinterpret_cast<uint64_t>(owner->device_ctx);
        *local_window_base_out = reinterpret_cast<uint64_t>(owner->local_window.base);
        *actual_window_size_out = owner->local_window.size;
        return 0;
    } catch (const std::exception &e) {
        if (owner->rdma_domain) file_marker_handshake::publish_failure(owner->rdma_abort_path);
        LOG_ERROR("[comm] alloc_domain: pending allocation exception: %s", e.what());
        return COMM_INITIALIZATION_ABORT_REQUIRED;
    } catch (...) {
        if (owner->rdma_domain) file_marker_handshake::publish_failure(owner->rdma_abort_path);
        LOG_ERROR("[comm] alloc_domain: pending allocation unknown exception");
        return COMM_INITIALIZATION_ABORT_REQUIRED;
    }
} catch (const std::exception &e) {
    LOG_ERROR("[comm] alloc_domain: exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[comm] alloc_domain: unknown exception");
    return -1;
}

static int
query_domain_views(const DomainAllocation &owner, CommAllocationSpan *spans, size_t capacity, size_t *count_out) {
    if (owner.device_ctx == nullptr || !owner.initialized || owner.release_failed) return -1;
    std::vector<CommAllocationSpan> views;
    views.reserve(owner.peer_windows.size() + owner.host_windows.size() + 2);
    views.push_back({reinterpret_cast<uint64_t>(owner.device_ctx), sizeof(CommContext)});
    if (owner.rdma_domain) {
        // Peer MRs are NIC addresses. Only the local window has a device-accessible span on this rank.
        views.push_back({reinterpret_cast<uint64_t>(owner.rdma_window), owner.rdma_window_size});
    } else if (owner.host_window_size != 0) {
        if (!owner.host_windows.at(owner.rank).registered) return -1;
        for (const auto &window : owner.host_windows) {
            // MTE maps only the local window; SDMA also registers each peer.
            if (window.registered) views.push_back({window.device_base, owner.host_window_size});
        }
    } else {
        views.push_back({reinterpret_cast<uint64_t>(owner.local_window.base), owner.local_window.size});
        for (const auto &peer : owner.peer_windows) {
            views.push_back({reinterpret_cast<uint64_t>(peer.base), peer.size});
        }
    }
    return simpler::comm::publish_domain_allocation_views(views, spans, capacity, count_out);
}

extern "C" int comm_query_domain_allocation(
    CommHandle h, uint64_t allocation_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
) try {
    if (count_out == nullptr) return -1;
    *count_out = 0;
    if (h == nullptr || host_cleanup_failed(h)) return -1;
    const auto found = h->domain_allocations.find(allocation_id);
    if (found == h->domain_allocations.end() || !found->second) return -1;
    return query_domain_views(*found->second, spans, capacity, count_out);
} catch (...) {
    if (count_out != nullptr) *count_out = 0;
    return -1;
}

static void *map_host_domain_window(DomainAllocation &owner, uint32_t rank, const char *name, bool create) {
    const std::string path = name ? std::string("/") + name : "";
    if (create) owner.host_shm_name = path;
    const int flags = O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL : 0);
    const int fd = shm_open(path.c_str(), flags, 0600);
    if (fd < 0) {
        LOG_ERROR("Host domain: open for window %u failed: errno=%d", rank, errno);
        return nullptr;
    }
    const auto size = static_cast<off_t>(owner.host_window_size);
    if (create) {
        owner.host_shm_owned = true;
        const int error = posix_fallocate(fd, 0, size);
        if (error != 0) {
            close(fd);
            LOG_ERROR("Host domain: posix_fallocate for window %u failed: error=%d", rank, error);
            return nullptr;
        }
    } else {
        struct stat info{};
        if (fstat(fd, &info) != 0) {
            const int error = errno;
            close(fd);
            LOG_ERROR("Host domain: fstat for window %u failed: errno=%d", rank, error);
            return nullptr;
        }
        if (info.st_size != size) {
            close(fd);
            LOG_ERROR(
                "Host domain: window %u size mismatch: expected=%llu actual=%lld", rank,
                static_cast<unsigned long long>(owner.host_window_size), static_cast<long long>(info.st_size)
            );
            return nullptr;
        }
    }
    void *cpu = mmap(nullptr, owner.host_window_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int map_error = errno;
    close(fd);
    if (cpu == MAP_FAILED) {
        LOG_ERROR("Host domain: mmap for window %u failed: errno=%d", rank, map_error);
        return nullptr;
    }
    return cpu;
}

static bool register_host_domain_window(DomainAllocation &owner, uint32_t rank, void *cpu) {
    if (!cpu) return false;
    auto &window = owner.host_windows[rank];
    window.cpu = cpu;
    void *device = nullptr;
    const aclError status = aclrtHostRegister(cpu, owner.host_registration_size, ACL_HOST_REGISTER_MAPPED, &device);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("Host domain: aclrtHostRegister for window %u failed: %d", rank, static_cast<int>(status));
        return false;
    }
    window.registered = true;
    window.device_base = reinterpret_cast<uint64_t>(device);
    return device != nullptr;
}

static bool exchange_host_window_names(
    CommHandle h, uint64_t allocation_id, const DomainAllocation &owner, const char *local_name,
    std::vector<std::string> &names
) {
    const auto tag = domain_barrier_tag(allocation_id, "host_window");
    const auto local = barrier_marker_path(h->rootinfo_path, h->run_token, tag, owner.rank);
    if (!file_marker_handshake::publish_marker(local, local_name != nullptr ? local_name : "!")) return false;
    if (local_name == nullptr) return false;
    names.resize(owner.nranks);
    names[owner.rank] = local_name;
    const file_marker_handshake::WaitOptions options;
    const auto deadline = std::chrono::steady_clock::now() + options.timeout;
    for (int peer = 0; peer < owner.nranks; ++peer) {
        if (peer == owner.rank) continue;
        const auto path = barrier_marker_path(h->rootinfo_path, h->run_token, tag, peer);
        const auto ready = file_marker_handshake::wait_for_path(
            path, file_marker_handshake::Stage::ARRIVAL_WAIT, peer, deadline, options.poll_interval
        );
        if (!ready.ok()) {
            LOG_ERROR("Host domain: timed out waiting for window announcement from rank %d", peer);
            return false;
        }
        std::ifstream in(path);
        if (!(in >> names[peer]) || !comm_domain_onboard::valid_host_shm_name(names[peer].c_str())) return false;
    }
    return true;
}

static bool host_domain_sdma_supported() {
    int32_t device = -1;
    auto capability = ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED;
    aclError status = aclrtGetDevice(&device);
    if (status == ACL_SUCCESS) {
        status = aclrtHostMemMapCapabilities(static_cast<uint32_t>(device), ACL_RT_HAC_TYPE_SDMA, &capability);
    }
    if (status != ACL_SUCCESS || capability != ACL_RT_HOST_MEM_MAP_SUPPORTED) {
        LOG_ERROR(
            "Host domain SDMA unsupported: device=%d query_status=%d capability=%d", device, static_cast<int>(status),
            static_cast<int>(capability)
        );
        return false;
    }
    return true;
}

static bool init_host_domain_context(
    CommHandle h, uint64_t allocation_id, DomainAllocation &owner, const char *name, bool sdma, const uint64_t *bases
) {
    CommContext ctx{};
    ctx.rankId = static_cast<uint32_t>(owner.rank);
    ctx.rankNum = static_cast<uint32_t>(owner.nranks);
    ctx.winSize = owner.host_window_size;
    owner.host_windows.resize(ctx.rankNum);
    auto map_rank = [&](uint32_t rank, const char *shm_name) {
        void *cpu = bases ? reinterpret_cast<void *>(bases[rank]) :
                            map_host_domain_window(owner, rank, shm_name, rank == ctx.rankId);
        return register_host_domain_window(owner, rank, cpu);
    };
    const bool mapped = (!sdma || host_domain_sdma_supported()) && map_rank(ctx.rankId, name);
    if (sdma) {
        comm_workspace<CommWorkspaceKind::SDMA>(ctx) = h->sdma_workspace;
        std::vector<std::string> names;
        if (bases ? !mapped : !exchange_host_window_names(h, allocation_id, owner, mapped ? name : nullptr, names))
            return false;
        for (uint32_t peer = 0; peer < ctx.rankNum; ++peer) {
            if (peer == ctx.rankId) continue;
            if (!map_rank(peer, bases ? nullptr : names[peer].c_str())) return false;
            ctx.windowsIn[peer] = owner.host_windows[peer].device_base;
        }
    } else if (!mapped) {
        return false;
    }
    ctx.windowsIn[ctx.rankId] = ctx.windowsOut[ctx.rankId] = owner.host_windows[ctx.rankId].device_base;
    return comm_domain_onboard::upload_context(ctx, owner.device_ctx, owner.rank, "Host domain") == ACL_SUCCESS;
}

extern "C" int comm_alloc_host_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const char *host_shm_name, uint64_t *device_ctx_out,
    uint64_t *local_window_base_out, size_t *actual_window_size_out, const CommWorkspaceConfig *workspace_config,
    const uint64_t *host_window_bases
) try {
    if (workspace_config && (workspace_config->urma_jetties_per_aiv != 1 || workspace_config->urma_sq_depth != 0))
        return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    const uint32_t sdma_mask = comm_workspace_bit(CommWorkspaceKind::SDMA);
    if ((workspace_mask & ~sdma_mask) != 0) return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (!h || !rank_ids ||
        (host_window_bases ? host_shm_name != nullptr : !comm_domain_onboard::valid_host_shm_name(host_shm_name)) ||
        !device_ctx_out || !local_window_base_out || !actual_window_size_out || rank_count == 0 ||
        rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count || window_size == 0 ||
        rank_ids[domain_rank] != static_cast<uint32_t>(h->rank))
        return -1;
    if (workspace_mask && !h->sdma_workspace.addr) return COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    if (host_cleanup_failed(h)) return COMM_RECLAMATION_UNCONFIRMED;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || window_size > static_cast<size_t>(std::numeric_limits<off_t>::max()) - page_size) return -1;
    const size_t page = static_cast<size_t>(page_size);
    const size_t registration_size = ((window_size + page - 1) / page) * page;
    const size_t size = host_window_bases ? window_size : registration_size;
    auto alloc = std::make_unique<DomainAllocation>();
    alloc->rank = static_cast<int>(domain_rank);
    alloc->nranks = static_cast<int>(rank_count);
    alloc->borrowed_host = host_window_bases != nullptr;
    alloc->host_window_size = size;
    alloc->host_registration_size = registration_size;
    auto [it, inserted] = h->domain_allocations.emplace(allocation_id, std::move(alloc));
    if (!inserted) return -1;
    auto &owner = *it->second;
    try {
        if (!init_host_domain_context(h, allocation_id, owner, host_shm_name, workspace_mask != 0, host_window_bases)) {
            return COMM_INITIALIZATION_ABORT_REQUIRED;
        }
        owner.initialized = true;
        *device_ctx_out = reinterpret_cast<uint64_t>(owner.device_ctx);
        *local_window_base_out = owner.host_windows[domain_rank].device_base;
        *actual_window_size_out = size;
        return 0;
    } catch (...) {
        return COMM_INITIALIZATION_ABORT_REQUIRED;
    }
} catch (...) {
    return -1;
}

static bool rdma_queues_drained(const DomainAllocation &alloc) {
    using pto::comm::rdma::RdmaInfo;
    using pto::comm::rdma::in_die::Queue;
    RdmaInfo info{};
    if (!read_rdma_workspace_info(alloc, info)) return false;
    if (info.rankCount == 1) return true;
    static const auto copy_counter = []() -> decltype(&halMemcpy) {
        auto fn = reinterpret_cast<decltype(&halMemcpy)>(dlsym(RTLD_DEFAULT, "halMemcpy"));
        if (fn != nullptr) return fn;
        void *library = dlopen("libascend_hal.so", RTLD_NOW | RTLD_LOCAL);
        return library == nullptr ? nullptr : reinterpret_cast<decltype(&halMemcpy)>(dlsym(library, "halMemcpy"));
    }();
    int32_t logical_device = -1;
    if (copy_counter == nullptr || aclrtGetDevice(&logical_device) != ACL_SUCCESS || logical_device < 0) return false;
    const auto driver_device = pto::acl_to_hal_device_id(logical_device);
    if (driver_device < 0 || driver_device > UINT32_MAX) return false;
    const auto read_counter = [driver_device](uint64_t address, uint32_t &value) {
        // HCCP counter VAs belong to the device data plane, outside ordinary ACL
        // allocation tracking. HAL's explicit device-scoped D2H copy reads them
        // without treating the source as a directly accessible Host pointer.
        memcpy_info copy_info{};
        copy_info.dir = DRV_MEMCPY_DEVICE_TO_HOST;
        copy_info.devid = static_cast<uint32_t>(driver_device);
        return address != 0 && address % alignof(uint32_t) == 0 && address <= UINT64_MAX - sizeof(value) &&
               copy_counter(&value, sizeof(value), reinterpret_cast<void *>(address), sizeof(value), &copy_info) ==
                   DRV_ERROR_NONE;
    };
    // Producers are stopped; only the AICPU-reclaimed prefix certifies NIC completion.
    for (uint32_t peer = 0; peer < info.rankCount; ++peer) {
        if (peer == static_cast<uint32_t>(alloc.rank)) continue;
        for (uint32_t qp = 0; qp < info.qpNum; ++qp) {
            Queue queue{};
            const auto address = info.sqPtr + (uint64_t(peer) * info.qpNum + qp) * sizeof(Queue);
            if (aclrtMemcpy(
                    &queue, sizeof(queue), reinterpret_cast<const void *>(address), sizeof(queue),
                    ACL_MEMCPY_DEVICE_TO_HOST
                ) != ACL_SUCCESS ||
                queue.error != 0 || queue.sq.depth < 2 || queue.cq.depth < 2 ||
                (queue.sq.depth & (queue.sq.depth - 1)) != 0 || (queue.cq.depth & (queue.cq.depth - 1)) != 0 ||
                queue.sq.stride != 64 || queue.cq.stride != 32)
                return false;
            uint32_t head = 0, sq_tail = 0, cq_tail = 0;
            if (!read_counter(queue.sq.head, head) || !read_counter(queue.sq.tail, sq_tail) ||
                !read_counter(queue.cq.tail, cq_tail) || head != sq_tail || head != cq_tail)
                return false;
        }
    }
    return true;
}

static int release_domain_allocation(
    CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank, bool collective
) try {
    if (!h) return -1;
    auto it = h->domain_allocations.find(allocation_id);
    if (it == h->domain_allocations.end()) {
        LOG_ERROR(
            "[comm rank %d] release_domain: allocation_id=%llu not found", h->rank,
            static_cast<unsigned long long>(allocation_id)
        );
        return -1;
    }
    auto &alloc = it->second;
    if (collective && !alloc->initialized) {
        LOG_ERROR("[comm rank %d] release_domain: incomplete allocation requires local abort", h->rank);
        return COMM_INITIALIZATION_ABORT_REQUIRED;
    }
    if (static_cast<size_t>(alloc->nranks) != rank_count || static_cast<uint32_t>(alloc->rank) != domain_rank) {
        LOG_ERROR(
            "[comm rank %d] release_domain: caller (rank_count=%zu, domain_rank=%u) "
            "disagrees with alloc-time (nranks=%d, rank=%d)",
            h->rank, rank_count, domain_rank, alloc->nranks, alloc->rank
        );
        return -1;
    }
    if (alloc->host_window_size != 0) {
        // L3 has drained accepted uses; registrations can retire independently.
        if (h->cleanup_failed || (collective && host_cleanup_failed(h))) return COMM_RECLAMATION_UNCONFIRMED;
        const int rc = release_host_domain_windows(h, *alloc);
        if (rc == 0) h->domain_allocations.erase(it);
        return rc;
    }
    if (alloc->rdma_domain) {
        if (alloc->release_failed) return COMM_RECLAMATION_UNCONFIRMED;
        if (h->cleanup_failed || (collective && host_cleanup_failed(h))) return COMM_RECLAMATION_UNCONFIRMED;
        const bool prior_admission_stopped = h->domain_admission_stopped;
        h->domain_admission_stopped = true;
        if (alloc->initialized && !rdma_queues_drained(*alloc)) {
            LOG_WARN("[comm rank %d] release_domain: RDMA QP drain is unconfirmed; retaining domain", h->rank);
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        if (collective &&
            !file_barrier(
                h->rootinfo_path, static_cast<int>(domain_rank), static_cast<int>(rank_count),
                domain_barrier_tag(allocation_id, "release"), h->run_token, 120, host_cleanup_failure_path(h)
            )) {
            h->cleanup_failed = true;
            publish_host_cleanup_failure(h);
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        if (release_domain_windows(alloc.get()) != ACL_SUCCESS) {
            h->cleanup_failed = true;
            publish_host_cleanup_failure(h);
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        if (alloc->device_ctx != nullptr) {
            if (aclrtFree(alloc->device_ctx) != ACL_SUCCESS) {
                alloc->release_failed = true;
                h->cleanup_failed = true;
                publish_host_cleanup_failure(h);
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            alloc->device_ctx = nullptr;
        }
        if (alloc->rdma_port_fd >= 0) {
            const int fd = std::exchange(alloc->rdma_port_fd, -1);
            if (close(fd) != 0) {
                h->cleanup_failed = true;
                publish_host_cleanup_failure(h);
                return COMM_RECLAMATION_UNCONFIRMED;
            }
        }
        int marker_rc = 0;
        if (collective) {
            file_marker_handshake::WaitOptions options;
            options.abort_path = host_cleanup_failure_path(h);
            const auto retired = file_marker_handshake::retire_allocation(
                h->rootinfo_path, static_cast<int>(domain_rank), static_cast<int>(rank_count), h->run_token,
                allocation_id, options
            );
            if (!retired.ok()) {
                log_marker_error(retired);
                if (retired.stage != file_marker_handshake::Stage::CLEANUP) {
                    h->cleanup_failed = true;
                    h->domain_release_failed = true;
                    publish_host_cleanup_failure(h);
                    return COMM_RECLAMATION_UNCONFIRMED;
                }
                h->domain_release_failed = true;
                marker_rc = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
            }
        }
        h->domain_allocations.erase(it);
        h->domain_admission_stopped =
            h->domain_release_failed ||
            (prior_admission_stopped && (collective || h->last_allocation_id != allocation_id));
        return marker_rc;
    }
    if (h->cleanup_failed || (collective && host_cleanup_failed(h))) return COMM_RECLAMATION_UNCONFIRMED;
    int rc = 0;
    const bool prior_admission_stopped = h->domain_admission_stopped;
    h->domain_admission_stopped = true;
    // Published domains enter the subset barrier before local teardown.
    // Abort runs locally only after the parent joins every initializer.
    if (collective && !file_barrier(
                          h->rootinfo_path, static_cast<int>(domain_rank), static_cast<int>(rank_count),
                          domain_barrier_tag(allocation_id, "release"), h->run_token, 120, host_cleanup_failure_path(h)
                      )) {
        if (host_cleanup_failed(h)) {
            h->cleanup_failed = true;
            h->domain_release_failed = true;
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        LOG_WARN("[comm rank %d] release_domain: barrier timed out; releasing local state anyway", h->rank);
        rc = -1;
    }

    if (alloc->device_ctx) {
        aclError aret = aclrtFree(alloc->device_ctx);
        if (aret != ACL_SUCCESS && rc == 0) rc = -1;
        alloc->device_ctx = nullptr;
    }
    aclError release_status = release_domain_windows(alloc.get());
    if (release_status != ACL_SUCCESS) {
        LOG_ERROR(
            "[comm rank %d] release_domain: release VMM windows -> %d", h->rank, static_cast<int>(release_status)
        );
        if (rc == 0) rc = -1;
    }
    if (rc == 0 && collective) {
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
                h->domain_release_failed = true;
                publish_host_cleanup_failure(h);
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            rc = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
        }
    }
    h->domain_allocations.erase(it);
    if (rc != 0) h->domain_release_failed = true;
    h->domain_admission_stopped =
        h->domain_release_failed || (prior_admission_stopped && (collective || h->last_allocation_id != allocation_id));
    return rc;
} catch (const std::exception &e) {
    LOG_ERROR("[comm] release_domain: exception: %s", e.what());
    if (h) h->domain_release_failed = h->domain_admission_stopped = true;
    return -1;
} catch (...) {
    LOG_ERROR("[comm] release_domain: unknown exception");
    if (h) h->domain_release_failed = h->domain_admission_stopped = true;
    return -1;
}

extern "C" int
comm_release_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) {
    return release_domain_allocation(h, allocation_id, rank_count, domain_rank, true);
}

extern "C" int
comm_abort_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) {
    return release_domain_allocation(h, allocation_id, rank_count, domain_rank, false);
}

extern "C" int comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile,
    CommGlobalDomainDescriptor *descriptor_out, uint64_t *local_window_base_out
) try {
    if (domain_id == 0 || rank_count == 0 || rank_count > COMM_MAX_RANK_NUM || domain_rank >= rank_count ||
        window_size == 0 ||
        (profile != COMM_GLOBAL_DOMAIN_PROFILE_A3_FABRIC && profile != COMM_GLOBAL_DOMAIN_PROFILE_A2A3_IPC) ||
        descriptor_out == nullptr || local_window_base_out == nullptr) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    if (global_domain_allocations.count(domain_id) != 0) {
        return -1;
    }

    int32_t device_id = -1;
    if (aclrtGetDevice(&device_id) != ACL_SUCCESS) {
        return -1;
    }
    auto owner = std::make_unique<DomainAllocation>();
    owner->rank = static_cast<int>(domain_rank);
    owner->nranks = static_cast<int>(rank_count);
    auto &allocation = global_domain_allocations.emplace(domain_id, std::move(owner)).first->second;
    const bool ipc = profile == COMM_GLOBAL_DOMAIN_PROFILE_A2A3_IPC;
    auto &window = allocation->local_window;
    aclError status = ipc ? create_local_ipc_window(device_id, window_size, &window, true) :
                            create_local_fabric_window(device_id, window_size, &window, true);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[global domain rank %u] create local window -> %d", domain_rank, static_cast<int>(status));
        return static_cast<int>(status);
    }

    CommGlobalDomainDescriptor descriptor{};
    descriptor.version = COMM_GLOBAL_DOMAIN_VERSION;
    descriptor.profile = profile;
    descriptor.domain_rank = domain_rank;
    descriptor.rank_count = rank_count;
    descriptor.mapping_size = window.size;
    if (ipc) {
        auto &handle = allocation->global_ipc.emplace();
        handle.device_id = device_id;
        status = export_ipc_window(window, &handle.shareable_handle);
        descriptor.handle_size = sizeof(handle);
        std::memcpy(descriptor.handle, &handle, sizeof(handle));
    } else {
        aclrtMemFabricHandle handle{};
        status = export_fabric_window(window, &handle);
        if (status == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
            LOG_INFO(
                "[global domain rank %u] Fabric V2 export unsupported -> %d", domain_rank, static_cast<int>(status)
            );
            return COMM_GLOBAL_DOMAIN_FABRIC_UNSUPPORTED;
        }
        descriptor.handle_size = sizeof(handle);
        std::memcpy(descriptor.handle, &handle, sizeof(handle));
    }
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[global domain rank %u] export profile %u -> %d", domain_rank, profile, static_cast<int>(status));
        return static_cast<int>(status);
    }
    status = zero_local_window(window);
    if (status != ACL_SUCCESS) {
        LOG_ERROR("[global domain rank %u] zero local window -> %d", domain_rank, static_cast<int>(status));
        return static_cast<int>(status);
    }

    *descriptor_out = descriptor;
    *local_window_base_out = reinterpret_cast<uint64_t>(allocation->local_window.base);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[global domain] prepare exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[global domain] prepare unknown exception");
    return -1;
}

extern "C" int comm_global_domain_enable_ipc_peers(
    uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count
) try {
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    const auto it = global_domain_allocations.find(domain_id);
    if (it == global_domain_allocations.end() || !it->second->global_ipc || !descriptors) return -1;
    auto &allocation = *it->second;
    if (descriptor_count != static_cast<size_t>(allocation.nranks) || !allocation.ipc_peers.empty() ||
        allocation.release_failed)
        return -1;

    std::vector<GlobalIpcHandle> peers(descriptor_count);
    for (size_t rank = 0; rank < descriptor_count; ++rank) {
        const auto &descriptor = descriptors[rank];
        if (descriptor.version != COMM_GLOBAL_DOMAIN_VERSION ||
            descriptor.profile != COMM_GLOBAL_DOMAIN_PROFILE_A2A3_IPC || descriptor.domain_rank != rank ||
            descriptor.rank_count != descriptor_count || descriptor.mapping_size != allocation.local_window.size ||
            descriptor.handle_size != sizeof(GlobalIpcHandle))
            return -1;
        std::memcpy(&peers[rank], descriptor.handle, sizeof(GlobalIpcHandle));
        if (peers[rank].device_id < 0 || peers[rank].reserved != 0) return -1;
    }
    if (std::memcmp(&peers[allocation.rank], &*allocation.global_ipc, sizeof(GlobalIpcHandle)) != 0) return -1;
    // The coordinator joins every enable request before any rank checks P2P or imports.
    request_ipc_peer_access(allocation.rank, allocation.rank, peers);
    allocation.ipc_peers = std::move(peers);
    return 0;
} catch (...) {
    LOG_ERROR("[global domain] IPC peer setup failed");
    return -1;
}

extern "C" int comm_global_domain_import(
    uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count, uint64_t *device_ctx_out
) try {
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    auto it = global_domain_allocations.find(domain_id);
    if (it == global_domain_allocations.end() || descriptors == nullptr || device_ctx_out == nullptr) {
        return -1;
    }
    auto &allocation = it->second;
    if (descriptor_count != static_cast<size_t>(allocation->nranks) || allocation->device_ctx != nullptr ||
        !allocation->peer_windows.empty() || allocation->release_failed) {
        return -1;
    }

    const bool ipc = allocation->global_ipc.has_value();
    if (ipc && (allocation->ipc_peers.size() != descriptor_count ||
                !check_ipc_peer_access(
                    allocation->rank, allocation->rank, allocation->global_ipc->device_id, allocation->ipc_peers, true
                )))
        return -1;
    std::vector<const CommGlobalDomainDescriptor *> rank_order(descriptor_count, nullptr);
    for (size_t i = 0; i < descriptor_count; ++i) {
        const auto &descriptor = descriptors[i];
        if (descriptor.version != COMM_GLOBAL_DOMAIN_VERSION ||
            descriptor.profile != (ipc ? COMM_GLOBAL_DOMAIN_PROFILE_A2A3_IPC : COMM_GLOBAL_DOMAIN_PROFILE_A3_FABRIC) ||
            descriptor.rank_count != static_cast<uint32_t>(allocation->nranks) ||
            descriptor.domain_rank >= static_cast<uint32_t>(allocation->nranks) ||
            descriptor.mapping_size != allocation->local_window.size ||
            descriptor.handle_size != (ipc ? sizeof(GlobalIpcHandle) : sizeof(aclrtMemFabricHandle)) ||
            rank_order[descriptor.domain_rank] != nullptr ||
            (ipc &&
             std::memcmp(descriptor.handle, &allocation->ipc_peers[descriptor.domain_rank], sizeof(GlobalIpcHandle)) !=
                 0)) {
            return -1;
        }
        rank_order[descriptor.domain_rank] = &descriptor;
    }

    CommContext ctx{};
    ctx.rankId = static_cast<uint32_t>(allocation->rank);
    ctx.rankNum = static_cast<uint32_t>(allocation->nranks);
    ctx.winSize = allocation->local_window.size;
    auto &peer_windows = allocation->peer_windows;
    peer_windows.reserve(descriptor_count - 1);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(allocation->nranks); ++rank) {
        const auto *descriptor = rank_order[rank];
        if (descriptor == nullptr) {
            return -1;
        }
        uint64_t window_addr = reinterpret_cast<uint64_t>(allocation->local_window.base);
        if (rank != static_cast<uint32_t>(allocation->rank)) {
            peer_windows.emplace_back();
            auto &peer_window = peer_windows.back();
            aclError status;
            if (ipc) {
                status = import_ipc_window(
                    allocation->global_ipc->device_id, allocation->ipc_peers[rank].shareable_handle,
                    descriptor->mapping_size, &peer_window, true
                );
                LOG_INFO(
                    "[global domain rank %d] VMM IPC import peer rank %u -> %d", allocation->rank, rank,
                    static_cast<int>(status)
                );
            } else {
                aclrtMemFabricHandle fabric_handle{};
                std::memcpy(&fabric_handle, descriptor->handle, sizeof(fabric_handle));
                status = import_fabric_window(fabric_handle, descriptor->mapping_size, &peer_window, true);
            }
            if (status != ACL_SUCCESS) {
                LOG_ERROR(
                    "[global domain rank %d] import peer rank %u -> %d", allocation->rank, rank,
                    static_cast<int>(status)
                );
                return -1;
            }
            window_addr = reinterpret_cast<uint64_t>(peer_window.base);
        }
        ctx.windowsIn[rank] = window_addr;
        ctx.windowsOut[rank] = window_addr;
    }

    void *device_ctx = nullptr;
    aclError status = aclrtMalloc(&device_ctx, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS) {
        return -1;
    }
    allocation->device_ctx = static_cast<CommContext *>(device_ctx);
    status = aclrtMemcpy(device_ctx, sizeof(CommContext), &ctx, sizeof(CommContext), ACL_MEMCPY_HOST_TO_DEVICE);
    if (status != ACL_SUCCESS) {
        return -1;
    }
    allocation->initialized = true;
    *device_ctx_out = reinterpret_cast<uint64_t>(device_ctx);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[global domain] import exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[global domain] import unknown exception");
    return -1;
}

extern "C" int comm_query_global_domain_allocation(
    uint64_t domain_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
) try {
    if (count_out == nullptr) return -1;
    *count_out = 0;
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    const auto found = global_domain_allocations.find(domain_id);
    if (found == global_domain_allocations.end() || !found->second) return -1;
    return query_domain_views(*found->second, spans, capacity, count_out);
} catch (...) {
    if (count_out != nullptr) *count_out = 0;
    return -1;
}

extern "C" int comm_global_domain_unmap(uint64_t domain_id) try {
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    const auto found = global_domain_allocations.find(domain_id);
    if (found == global_domain_allocations.end()) return 0;
    auto &allocation = found->second;
    if (allocation->release_failed) return -1;
    allocation->initialized = false;
    int rc = 0;
    if (allocation->device_ctx != nullptr) {
        if (aclrtFree(allocation->device_ctx) != ACL_SUCCESS) rc = -1;
        else allocation->device_ctx = nullptr;
    }
    if (release_vmm_windows(&allocation->peer_windows) != ACL_SUCCESS) rc = -1;
    if (rc != 0) allocation->release_failed = true;
    return rc;
} catch (...) {
    LOG_ERROR("[global domain] peer unmap failed");
    return -1;
}

extern "C" int comm_global_domain_release(uint64_t domain_id) try {
    std::lock_guard<std::mutex> lock(global_domain_allocations_mutex);
    auto it = global_domain_allocations.find(domain_id);
    if (it == global_domain_allocations.end()) {
        return 0;
    }
    auto &allocation = it->second;
    if (allocation->device_ctx != nullptr || !allocation->peer_windows.empty()) {
        LOG_ERROR("[global domain] all peer imports must be unmapped before owner release");
        return -1;
    }
    if (allocation->release_failed) {
        LOG_ERROR(
            "[global domain] domain %llu previously failed a partial release",
            static_cast<unsigned long long>(domain_id)
        );
        return -1;
    }
    int rc = 0;
    if (release_domain_windows(allocation.get()) != ACL_SUCCESS) {
        rc = -1;
    }
    if (rc != 0) {
        // The release helpers are destructive: some fields may already be
        // cleared before a later ACL operation fails. Keep a terminal failure
        // record so a repeated call cannot falsely report success.
        allocation->release_failed = true;
        LOG_ERROR(
            "[global domain] domain %llu entered terminal partial-release state",
            static_cast<unsigned long long>(domain_id)
        );
        return rc;
    }
    global_domain_allocations.erase(it);
    return 0;
} catch (const std::exception &e) {
    LOG_ERROR("[global domain] release exception: %s", e.what());
    return -1;
} catch (...) {
    LOG_ERROR("[global domain] release unknown exception");
    return -1;
}

extern "C" void comm_notify_cleanup_failed(CommHandle h) {
    if (!h) return;
    h->cleanup_failed = true;
    h->domain_release_failed = true;
    h->domain_admission_stopped = true;
    publish_host_cleanup_failure(h);
}

extern "C" int comm_destroy(CommHandle h) try {
    if (!h) return -1;
    if (h->cleanup_failed || host_cleanup_failed(h)) {
        h->cleanup_failed = true;
        publish_host_cleanup_failure(h);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    for (const auto &item : h->domain_allocations) {
        if (item.second->rdma_domain) return COMM_RECLAMATION_UNCONFIRMED;
    }

    // Keep registration owners and the runtime alive if retirement is unconfirmed.
    for (auto it = h->domain_allocations.begin(); it != h->domain_allocations.end();) {
        auto &alloc = *it->second;
        if (alloc.host_window_size == 0) {
            ++it;
            continue;
        }
        const int status = release_host_domain_windows(h, alloc);
        if (status != 0) return status;
        it = h->domain_allocations.erase(it);
    }

    int rc = 0;
    file_marker_handshake::WaitOptions options;
    options.abort_path = host_cleanup_failure_path(h);
    const auto destroy_handshake = file_marker_handshake::destroy_barrier(
        h->rootinfo_path, h->rank, h->nranks, h->run_token, options,
        file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    if (!destroy_handshake.ok()) {
        comm_notify_cleanup_failed(h);
        log_marker_error(destroy_handshake);
        return COMM_RECLAMATION_UNCONFIRMED;
    }

    if (h->owns_device_ctx && h->device_ctx) {
        aclError aret = aclrtFree(h->device_ctx);
        if (aret != ACL_SUCCESS) {
            LOG_ERROR("[comm rank %d] comm_destroy: free base device_ctx -> %d", h->rank, static_cast<int>(aret));
            if (rc == 0) rc = -1;
        }
        h->device_ctx = nullptr;
    }
    for (CommContext *&ctx : h->derived_contexts) {
        if (ctx != nullptr) {
            aclError aret = aclrtFree(ctx);
            if (aret != ACL_SUCCESS) {
                LOG_ERROR(
                    "[comm rank %d] comm_destroy: free derived device_ctx -> %d", h->rank, static_cast<int>(aret)
                );
                if (rc == 0) rc = -1;
            }
            ctx = nullptr;
        }
    }
    h->derived_contexts.clear();
    // Reclaim any still-live domain allocations as a safety net.  Caller
    // should release them explicitly via comm_release_domain_windows; this
    // path runs only when an exception or shutdown bypassed that.
    for (auto &kv : h->domain_allocations) {
        auto &alloc = kv.second;
        if (alloc->device_ctx) {
            aclError aret = aclrtFree(alloc->device_ctx);
            if (aret != ACL_SUCCESS) {
                LOG_ERROR("[comm rank %d] comm_destroy: free domain device_ctx -> %d", h->rank, static_cast<int>(aret));
                if (rc == 0) rc = -1;
            }
            alloc->device_ctx = nullptr;
        }
        if (release_domain_windows(alloc.get()) != ACL_SUCCESS && rc == 0) rc = -1;
    }
    h->domain_allocations.clear();
    if (release_base_windows(h) != ACL_SUCCESS && rc == 0) rc = -1;
    if (h->hccl_comm) {
        HcclResult hret = hccl_comm_destroy(h->hccl_comm);
        if (hret != HCCL_SUCCESS) {
            LOG_ERROR("[comm rank %d] HcclCommDestroy failed: %d", h->rank, static_cast<int>(hret));
            if (rc == 0) rc = -1;
        }
    }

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
    const auto destroy_release =
        file_marker_handshake::release_after_cleanup(h->rootinfo_path, h->rank, h->nranks, h->run_token, options);
    if (!destroy_release.ok()) {
        log_marker_error(destroy_release);
        LOG_WARN(
            "[comm rank %d] comm_destroy: final release failed during %s for rank %d", h->rank,
            file_marker_handshake::stage_name(destroy_release.stage), destroy_release.rank
        );
        if (rc == 0) {
            rc = destroy_release.is_final_release_cleanup_only_error() ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : -1;
        }
    }

    delete h;
    return rc;
} catch (const std::exception &e) {
    comm_notify_cleanup_failed(h);
    LOG_ERROR("[comm] comm_destroy: exception: %s", e.what());
    return COMM_RECLAMATION_UNCONFIRMED;
} catch (...) {
    comm_notify_cleanup_failed(h);
    LOG_ERROR("[comm] comm_destroy: unknown exception");
    return COMM_RECLAMATION_UNCONFIRMED;
}
