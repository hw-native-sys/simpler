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
#include <fcntl.h>
#include <sys/mman.h>

#include <cassert>
#include <array>
#include <cstring>
#include <fstream>
#include <future>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
bool fail_host_unlink = false;
bool fail_host_reserve = false;
int reserve_host_window(int fd, off_t offset, off_t size);
int unlink_host_window(const char *path);
}  // namespace

#define shm_unlink unlink_host_window
#define posix_fallocate reserve_host_window
#include "comm_hccl.cpp"
#undef posix_fallocate
#undef shm_unlink

namespace {
int reserve_host_window(int fd, off_t offset, off_t size) {
    if (fail_host_reserve) return ENOSPC;
    return posix_fallocate(fd, offset, size);
}

int unlink_host_window(const char *path) {
    if (fail_host_unlink) {
        errno = EACCES;
        return -1;
    }
    return shm_unlink(path);
}

std::unordered_map<void *, size_t> mappings;
int physical_handles = 0;
std::unordered_set<void *> registered_hosts;
bool fail_host_register = false;
bool fail_host_unregister = false;
bool fail_host_capability = false;
aclrtHostMemMapCapability host_sdma_capability = ACL_RT_HOST_MEM_MAP_SUPPORTED;
int host_capability_calls = 0;
bool fail_get_device = false;
int device_calls = 0;
bool fail_physical_free = false;
int physical_free_failures = 0;
struct PhysicalAllocation {};
std::unordered_map<aclrtDrvMemHandle, std::shared_ptr<PhysicalAllocation>> physical_resources;
std::unordered_map<uint64_t, std::weak_ptr<PhysicalAllocation>> exported_resources;
uint64_t last_exported = 0;
bool fabric_supported = true;
bool export_error = false;
bool allocation_unsupported = false;
int ipc_peer_requests = 0;
int32_t ipc_peer_physical_id = 1;
int unsupported_attempts = 0;
std::weak_ptr<PhysicalAllocation> unsupported_resource;
bool fail_context_upload = false;
const void *fail_device_read = nullptr;
int device_free_calls = 0;
int fail_device_free_call = -1;
thread_local int hccl_destroy_calls = 0;
aclrtContext caller_context = reinterpret_cast<aclrtContext>(0x101);
aclrtContext current_context = caller_context;
aclrtStream caller_stream = reinterpret_cast<aclrtStream>(0x303);
bool barrier_pending = false;
int barrier_submits = 0;
std::string barrier_scenario;
int device_alloc_calls = 0;
int fail_device_alloc_call = -1;
bool fail_device_memset = false;
bool reject_explicit_access = false;
int explicit_access_calls = 0;
enum class PeerFailure { NONE, LOOKUP, IMPORT, RESERVE, MAP };
PeerFailure peer_failure = PeerFailure::NONE;
bool peer_reserve_pending = false;
int peer_import_calls = 0;
int injected_peer_failures = 0;
std::unordered_set<aclrtDrvMemHandle> imported_handles;
std::unordered_set<void *> peer_mappings;

aclError map_buffer(void **out, size_t bytes) {
    static uintptr_t hint = UINT64_C(0x1000000000);
    void *p = mmap(reinterpret_cast<void *>(hint), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return 1;
    hint += 65536;
    mappings.emplace(p, bytes);
    *out = p;
    return ACL_SUCCESS;
}
aclError unmap_buffer(void *p) {
    auto it = mappings.find(p);
    assert(it != mappings.end());
    const int rc = munmap(p, it->second);
    assert(rc == 0);
    mappings.erase(it);
    return ACL_SUCCESS;
}
}  // namespace

extern "C" aclError aclrtHostRegister(void *cpu, uint64_t, aclrtHostRegisterType, void **device) {
    if (fail_host_register) return ACL_ERROR_FAILURE;
    assert(registered_hosts.insert(cpu).second);
    *device = cpu;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtHostUnregister(void *cpu) {
    if (fail_host_unregister) return ACL_ERROR_FAILURE;
    assert(registered_hosts.erase(cpu) == 1);
    return ACL_SUCCESS;
}

extern "C" aclError aclrtGetDevice(int32_t *id) {
    ++device_calls;
    if (fail_get_device && device_calls == (fabric_supported ? 1 : 2)) return 1;
    *id = 0;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtGetPhyDevIdByLogicDevId(int32_t device, int32_t *physical) {
    if (device == 1 && peer_failure == PeerFailure::LOOKUP) {
        ++injected_peer_failures;
        return ACL_ERROR_FAILURE;
    }
    *physical = device == 1 ? ipc_peer_physical_id : static_cast<int32_t>(getpid());
    return ACL_SUCCESS;
}
extern "C" aclError aclrtHostMemMapCapabilities(uint32_t, aclrtHacType engine, aclrtHostMemMapCapability *capability) {
    ++host_capability_calls;
    assert(engine == ACL_RT_HAC_TYPE_SDMA);
    if (fail_host_capability) return ACL_ERROR_FAILURE;
    *capability = host_sdma_capability;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMalloc(void **out, size_t bytes, aclrtMemMallocPolicy) {
    if (++device_alloc_calls == fail_device_alloc_call) return ACL_ERROR_FAILURE;
    return map_buffer(out, bytes);
}
extern "C" aclError aclrtFree(void *p) {
    ++device_free_calls;
    const auto status = unmap_buffer(p);
    return device_free_calls == fail_device_free_call ? ACL_ERROR_FAILURE : status;
}
extern "C" aclError aclrtMemcpy(void *out, size_t, const void *in, size_t bytes, aclrtMemcpyKind kind) {
    if (fail_context_upload && bytes == sizeof(CommContext)) return 1;
    if (fail_device_read != nullptr && kind == ACL_MEMCPY_DEVICE_TO_HOST && in == fail_device_read)
        return ACL_ERROR_FAILURE;
    if (rdma_fixture::counter_addresses.count(reinterpret_cast<uint64_t>(in)) != 0) return ACL_ERROR_FAILURE;
    std::memcpy(out, in, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemset(void *out, size_t, int32_t value, size_t bytes) {
    if (fail_device_memset) return ACL_ERROR_FAILURE;
    std::memset(out, value, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMallocPhysical(aclrtDrvMemHandle *out, size_t, const aclrtPhysicalMemProp *, uint64_t) {
    if (allocation_unsupported) return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    *out = reinterpret_cast<aclrtDrvMemHandle>(new int(1));
    physical_resources.emplace(*out, std::make_shared<PhysicalAllocation>());
    ++physical_handles;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle handle) {
    imported_handles.erase(handle);
    assert(physical_resources.erase(handle) == 1);
    delete reinterpret_cast<int *>(handle);
    --physical_handles;
    if (fail_physical_free) {
        // Model an error reported after consumption. This only checks that
        // fallback stops on the error, not retention of an unfreed ACL handle.
        fail_physical_free = false;
        ++physical_free_failures;
        return 1;
    }
    return ACL_SUCCESS;
}
extern "C" aclError aclrtReserveMemAddress(void **out, size_t bytes, size_t, void *, uint64_t) {
    const bool peer = peer_reserve_pending;
    peer_reserve_pending = false;
    if (peer && peer_failure == PeerFailure::RESERVE) {
        ++injected_peer_failures;
        return 1;
    }
    return map_buffer(out, bytes);
}
extern "C" aclError aclrtReleaseMemAddress(void *p) { return unmap_buffer(p); }
extern "C" aclError aclrtMapMem(void *address, size_t, size_t, aclrtDrvMemHandle handle, uint64_t) {
    if (imported_handles.count(handle) != 0) {
        if (peer_failure == PeerFailure::MAP) {
            ++injected_peer_failures;
            return 1;
        }
        peer_mappings.insert(address);
    }
    return ACL_SUCCESS;
}
extern "C" aclError aclrtUnmapMem(void *address) {
    peer_mappings.erase(address);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemSetAccess(void *, size_t, aclrtMemAccessDesc *, size_t) {
    ++explicit_access_calls;
    if (reject_explicit_access) return ACL_ERROR_RT_INVALID_DEVICEID;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemGetAllocationGranularity(aclrtPhysicalMemProp *, aclrtMemGranularityOptions, size_t *n) {
    *n = 4096;
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMemExportToShareableHandle(aclrtDrvMemHandle handle, aclrtMemHandleType, uint64_t, uint64_t *out) {
    if (!fabric_supported) assert(unsupported_resource.expired());
    *out = reinterpret_cast<uint64_t>(handle);
    exported_resources[*out] = physical_resources.at(handle);
    last_exported = *out;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemImportFromShareableHandle(uint64_t exported, int32_t, aclrtDrvMemHandle *out) {
    ++peer_import_calls;
    if (peer_failure == PeerFailure::IMPORT) {
        ++injected_peer_failures;
        return 1;
    }
    auto resource = exported == 42 ? std::make_shared<PhysicalAllocation>() : exported_resources[exported].lock();
    if (!resource) return 1;
    *out = reinterpret_cast<aclrtDrvMemHandle>(new int(2));
    physical_resources.emplace(*out, std::move(resource));
    ++physical_handles;
    imported_handles.insert(*out);
    peer_reserve_pending = true;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDeviceEnablePeerAccess(int32_t peer, uint32_t) {
    assert(peer == 1);
    ++ipc_peer_requests;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDevicePeerAccessStatus(int32_t local, int32_t peer, int32_t *status) {
    assert(local == 0 && peer == ipc_peer_physical_id);
    *status = 1;
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMemExportToShareableHandleV2(aclrtDrvMemHandle handle, uint64_t, aclrtMemSharedHandleType, void *out) {
    if (export_error) return ACL_ERROR_FAILURE;
    if (!fabric_supported) {
        unsupported_resource = physical_resources.at(handle);
        ++unsupported_attempts;
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    uint64_t token = 0;
    const auto rc = aclrtMemExportToShareableHandle(handle, ACL_MEM_HANDLE_TYPE_NONE, 0, &token);
    std::memset(out, 0, sizeof(aclrtMemFabricHandle));
    std::memcpy(out, &token, sizeof(token));
    return rc;
}
extern "C" aclError
aclrtMemImportFromShareableHandleV2(void *in, aclrtMemSharedHandleType, uint64_t, aclrtDrvMemHandle *out) {
    uint64_t token = 0;
    std::memcpy(&token, in, sizeof(token));
    return aclrtMemImportFromShareableHandle(token, 0, out);
}
extern "C" aclError aclrtGetCurrentContext(aclrtContext *context) {
    if (barrier_scenario == "barrier_get_error") return ACL_ERROR_FAILURE;
    *context = current_context;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtSetCurrentContext(aclrtContext context) {
    if (barrier_scenario == "barrier_restore_error") return ACL_ERROR_FAILURE;
    current_context = context;
    return ACL_SUCCESS;
}
extern "C" HcclResult HcclBarrier(HcclComm, aclrtStream stream) {
    assert(stream == caller_stream);
    ++barrier_submits;
    if (barrier_scenario != "barrier_pending") current_context = reinterpret_cast<aclrtContext>(0x202);
    if (barrier_scenario == "barrier_submit_error") return HCCL_E_INTERNAL;
    barrier_pending = true;
    if (barrier_scenario == "barrier_partial_submit" || barrier_scenario == "barrier_partial_submit_timeout")
        return HCCL_E_INTERNAL;
    return HCCL_SUCCESS;
}
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t timeout) {
    assert(stream == caller_stream && current_context == caller_context);
    assert((barrier_pending || barrier_scenario == "barrier_submit_error") && timeout == 61234);
    if (barrier_scenario == "barrier_timeout" || barrier_scenario == "barrier_partial_submit_timeout")
        return ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
    if (barrier_scenario == "barrier_aicpu_error") return ACL_ERROR_RT_AICPU_EXCEPTION;
    barrier_pending = false;
    return ACL_SUCCESS;
}
extern "C" HcclResult HcclCommDestroy(HcclComm) {
    ++hccl_destroy_calls;
    return HCCL_SUCCESS;
}

static void prepare_peer(CommHandle h, uint64_t id, bool release_marker) {
    aclrtMemFabricHandle fabric{};
    const uint64_t token = 42;
    std::memcpy(&fabric, &token, sizeof(token));
    assert(domain_write_announce(h->rootinfo_path, id, 1, h->run_token, getpid(), 1, 4096, fabric));
    IpcAnnounceFile ipc{};
    ipc.pid = getpid();
    ipc.rank = 1;
    ipc.device_id = 1;
    ipc.mapping_size = 4096;
    ipc.shareable_handle = token;
    assert(write_ipc_announce(domain_ipc_announce_path(h->rootinfo_path, id, 1, h->run_token), ipc));
    for (const char *phase : {"fabric_ready", "ipc_p2p_ready", "release", "release_consumed"}) {
        if (!release_marker && std::strcmp(phase, "release") == 0) continue;
        std::ofstream marker(barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), 1));
        marker << "1";
    }
}

static void test_borrowed_host_windows() {
    auto h = std::make_unique<CommHandle_>();
    h->rank = 0;
    h->nranks = 2;
    h->sdma_workspace = {0x12340000, 16384};
    const uint32_t ranks[] = {0, 1};
    uint64_t bases[2]{};
    for (int rank : {0, 1}) {
        auto *cpu = static_cast<char *>(mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
        assert(cpu != MAP_FAILED);
        cpu[63] = "AB"[rank];
        bases[rank] = reinterpret_cast<uint64_t>(cpu);
    }
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    const auto mask = comm_workspace_bit(CommWorkspaceKind::SDMA);
    auto allocate = [&](int id, const uint64_t *imports) {
        return comm_alloc_host_domain_windows(
            h.get(), id, ranks, 2, 0, 64, mask, nullptr, &ctx, &base, &size, nullptr, imports
        );
    };
    const uint64_t missing[] = {bases[0], 0};
    assert(allocate(1, missing) == COMM_INITIALIZATION_ABORT_REQUIRED && registered_hosts.size() == 1);
    assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0 && registered_hosts.empty());
    assert(allocate(2, bases) == 0 && size == 64);
    auto *context = reinterpret_cast<CommContext *>(ctx);
    assert(context->winSize == 64 && context->windowsOut[0] == base && !context->windowsOut[1]);
    assert(reinterpret_cast<char *>(context->windowsIn[1])[63] == 'B');
    reinterpret_cast<char *>(base)[63] = 'X';
    assert(comm_release_domain_windows(h.get(), 2, 2, 0) == 0 && registered_hosts.empty());
    for (int rank : {0, 1}) {
        auto *cpu = reinterpret_cast<char *>(bases[rank]);
        assert(cpu[63] == (rank ? 'B' : 'X'));
        assert(munmap(cpu, 64) == 0);
    }
}

static void test_host_registration_lifecycle(const std::string &scenario) {
    const bool fail_init = scenario == "host_register_failure";
    const bool sdma = scenario == "host_borrow_sdma";
    const bool collision = scenario == "host_name_collision";
    fail_host_capability = !sdma;
    auto h = std::make_unique<CommHandle_>();
    h->rank = 0;
    h->nranks = sdma ? 1 : 2;
    h->sdma_workspace = {0x12340000, 16384};
    char folder[] = "/tmp/simpler-host-lifecycle-XXXXXX";
    if (sdma) {
        assert(mkdtemp(folder));
        h->rootinfo_path = std::string(folder) + "/root";
    }
    const auto size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto name = "simpler_host_ut_" + std::to_string(getpid());
    const auto path = "/" + name;
    if (collision) {
        const int fd = shm_open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        assert(fd >= 0 && ftruncate(fd, static_cast<off_t>(size)) == 0 && close(fd) == 0);
    }
    uint64_t ctx = 0, base = 0;
    size_t mapped = 0;
    const uint32_t ranks[] = {0, 1};
    fail_host_register = fail_init;
    fail_host_reserve = scenario == "host_reserve_failure";
    const uint32_t mask = sdma ? comm_workspace_bit(CommWorkspaceKind::SDMA) : 0;
    // A2/A3 has no URMA engine, so any non-default engine configuration is rejected.
    const CommWorkspaceConfig urma_config{2, 0, COMM_CCU_MODE_SCHED, 1, 0, {}};
    assert(
        comm_alloc_host_domain_windows(
            h.get(), 2, ranks, h->nranks, 0, size, 0, name.c_str(), &ctx, &base, &mapped, &urma_config
        ) == COMM_DOMAIN_WORKSPACE_UNSUPPORTED
    );
    const int rc =
        comm_alloc_host_domain_windows(h.get(), 1, ranks, h->nranks, 0, size, mask, name.c_str(), &ctx, &base, &mapped);
    if (fail_init || fail_host_reserve || collision) {
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && registered_hosts.empty());
        assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
    } else {
        assert(rc == 0 && mapped == size && registered_hosts.size() == 1);
        const auto *context = reinterpret_cast<const CommContext *>(ctx);
        assert(context->windowsIn[0] == base && context->windowsIn[1] == 0);
        const auto &view = comm_workspace<CommWorkspaceKind::SDMA>(*context);
        assert(view.addr == (sdma ? h->sdma_workspace.addr : 0));
        assert(view.size == (sdma ? h->sdma_workspace.size : 0));
        if (!sdma) {
            fail_host_unregister = true;
            assert(comm_destroy(h.get()) == COMM_RECLAMATION_UNCONFIRMED);
            assert(h->domain_allocations.count(1) == 1 && registered_hosts.size() == 1);
            fail_host_unregister = false;
            fail_host_unlink = true;
            assert(comm_release_domain_windows(h.get(), 1, h->nranks, 0) == COMM_RECLAMATION_UNCONFIRMED);
            assert(h->domain_allocations.count(1) == 1 && registered_hosts.empty() && mappings.empty());
            fail_host_unlink = false;
        }
        assert(comm_release_domain_windows(h.get(), 1, h->nranks, 0) == 0);
    }
    assert(h->domain_allocations.empty() && registered_hosts.empty() && mappings.empty());
    assert(host_capability_calls == (sdma ? 1 : 0));
    const int owner_fd = shm_open(path.c_str(), O_RDWR, 0);
    if (collision) {
        assert(owner_fd >= 0 && close(owner_fd) == 0 && shm_unlink(path.c_str()) == 0);
    } else {
        assert(owner_fd == -1 && errno == ENOENT);
    }
    if (sdma) {
        const auto marker =
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "host_window"), 0);
        assert(std::remove(marker.c_str()) == 0 && rmdir(folder) == 0);
    }
}

static void test_host_sdma_capability_rejection(const std::string &scenario) {
    auto folder = "/tmp/simpler-host-capability-" + std::to_string(getpid()) + "-XXXXXX";
    assert(mkdtemp(folder.data()));
    const auto size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uint32_t ranks[] = {0, 1};
    std::array<std::unique_ptr<CommHandle_>, 2> handles;
    std::array<std::string, 2> names, markers;
    for (uint32_t rank = 0; rank < 2; ++rank) {
        auto &h = handles[rank];
        h = std::make_unique<CommHandle_>();
        h->rank = static_cast<int>(rank);
        h->nranks = 2;
        h->sdma_workspace = {0x12340000, 16384};
        h->rootinfo_path = std::string(folder) + "/root";
        names[rank] = "simpler_cap_ut_" + std::to_string(getpid()) + "_" + std::to_string(rank);
        markers[rank] = barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "host_window"), rank);
    }
    std::ofstream(markers[1]) << names[1] << '\n';
    for (uint32_t rank = 0; rank < 2; ++rank) {
        host_sdma_capability = rank == 0 ? ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED : ACL_RT_HOST_MEM_MAP_SUPPORTED;
        fail_host_capability = rank == 0 && scenario == "host_sdma_capability_failure";
        fail_get_device = rank == 0 && scenario == "host_sdma_device_failure";
        uint64_t ctx = 0, base = 0;
        size_t mapped = 0;
        assert(
            comm_alloc_host_domain_windows(
                handles[rank].get(), 1, ranks, 2, rank, size, comm_workspace_bit(CommWorkspaceKind::SDMA),
                names[rank].c_str(), &ctx, &base, &mapped
            ) == COMM_INITIALIZATION_ABORT_REQUIRED
        );
        assert(ctx == 0 && base == 0 && mapped == 0 && handles[rank]->domain_allocations.count(1) == 1);
        if (rank == 0) {
            std::string announcement;
            std::ifstream(markers[0]) >> announcement;
            assert(announcement == "!" && registered_hosts.empty());
        }
    }
    assert(host_capability_calls == (scenario == "host_sdma_device_failure" ? 1 : 2));
    assert(registered_hosts.size() == 1);
    for (uint32_t rank = 0; rank < 2; ++rank) {
        assert(comm_abort_domain_windows(handles[rank].get(), 1, 2, rank) == 0);
        assert(handles[rank]->domain_allocations.empty());
        const auto path = "/" + names[rank];
        const int fd = shm_open(path.c_str(), O_RDWR, 0);
        assert(fd == -1 && errno == ENOENT);
        assert(std::remove(markers[rank].c_str()) == 0);
    }
    assert(registered_hosts.empty() && mappings.empty() && rmdir(folder.c_str()) == 0);
}

static void test_host_cleanup_failure_notifies_peer(const std::string &scenario) {
    auto folder = (std::filesystem::temp_directory_path() / "simpler-host-notify-XXXXXX").string();
    assert(mkdtemp(folder.data()));
    const auto root = folder + "/root";
    const uint32_t failed_rank = scenario == "host_notify_abort" ? 1 : 0;
    const int peer_rank = 1 - static_cast<int>(failed_rank);
    auto failed = std::make_unique<CommHandle_>();
    auto peer = std::make_unique<CommHandle_>();
    failed->rank = static_cast<int>(failed_rank);
    peer->rank = peer_rank;
    for (auto *h : {failed.get(), peer.get()}) {
        h->nranks = 2;
        h->rootinfo_path = root;
        h->run_token = 2;
    }
    const uint32_t ranks[] = {0, 1};
    const size_t size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto name = "simpler_notify_" + std::to_string(getpid());
    const auto path = "/" + name;
    uint64_t ctx = 0, base = 0;
    size_t mapped = 0;
    assert(
        comm_alloc_host_domain_windows(
            failed.get(), 1, ranks, 2, failed_rank, size, 0, name.c_str(), &ctx, &base, &mapped
        ) == 0
    );
    const auto old_failure = file_marker_handshake::failure_path(root, 1);
    assert(file_marker_handshake::publish_marker(old_failure));
    assert(!host_cleanup_failed(peer.get()));
    auto device_domain = std::make_unique<DomainAllocation>();
    device_domain->rank = peer_rank;
    device_domain->nranks = 2;
    device_domain->initialized = true;
    peer->domain_allocations.emplace(2, std::move(device_domain));
    auto result = std::async(std::launch::async, [&] {
        return comm_destroy(peer.get());
    });
    const auto arrival = barrier_marker_path(root, peer->run_token, "destroy", peer_rank);
    assert(
        file_marker_handshake::wait_for_path(
            arrival, file_marker_handshake::Stage::ARRIVAL_WAIT, peer_rank,
            std::chrono::steady_clock::now() + std::chrono::seconds(2), std::chrono::milliseconds(1)
        )
            .ok()
    );

    fail_host_unregister = true;
    int rc = COMM_RECLAMATION_UNCONFIRMED;
    if (scenario == "host_notify_release") {
        rc = comm_release_domain_windows(failed.get(), 1, 2, failed_rank);
    } else if (scenario == "host_notify_abort") {
        rc = comm_abort_domain_windows(failed.get(), 1, 2, failed_rank);
    } else {
        rc = comm_destroy(failed.get());
    }
    assert(rc == COMM_RECLAMATION_UNCONFIRMED);
    const auto peer_status = result.wait_for(std::chrono::seconds(2));
    assert(failed->domain_allocations.count(1) == 1 && registered_hosts.size() == 1);
    const int fd = shm_open(path.c_str(), O_RDWR, 0);
    assert(fd >= 0 && close(fd) == 0);

    fail_host_unregister = false;
    assert(comm_abort_domain_windows(failed.get(), 1, 2, failed_rank) == 0);
    assert(mappings.empty() && registered_hosts.empty());
    assert(shm_open(path.c_str(), O_RDWR, 0) == -1 && errno == ENOENT);
    assert(peer_status == std::future_status::ready && result.get() == COMM_RECLAMATION_UNCONFIRMED);
    assert(comm_release_domain_windows(peer.get(), 2, 2, peer_rank) == COMM_RECLAMATION_UNCONFIRMED);
    assert(peer->domain_allocations.count(2) == 1);
    assert(
        comm_alloc_domain_windows(peer.get(), 3, ranks, 2, peer_rank, size, 0, &ctx, &base, &mapped) ==
        COMM_RECLAMATION_UNCONFIRMED
    );
    assert(
        comm_alloc_host_domain_windows(
            peer.get(), 3, ranks, 2, peer_rank, size, 0, name.c_str(), &ctx, &base, &mapped
        ) == COMM_RECLAMATION_UNCONFIRMED
    );
    assert(std::filesystem::remove(old_failure));
    assert(std::filesystem::remove(host_cleanup_failure_path(peer.get())));
    assert(file_marker_handshake::cleanup(root).ok() && rmdir(folder.c_str()) == 0);
}

static void test_destroy_device_free_and_marker() {
    auto run_case = [](int free_fail_offset, bool inject_marker_dir, int expected_rc) {
        char folder[] = "/tmp/simpler-a2a3-destroy-free-XXXXXX";
        const char *tmp = std::getenv("TMPDIR");
        const std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/simpler-a2a3-destroy-free-XXXXXX";
        std::vector<char> pattern(tmpl.begin(), tmpl.end());
        pattern.push_back('\0');
        (void)folder;
        assert(mkdtemp(pattern.data()));
        const std::string dir = pattern.data();

        auto *h = new CommHandle_{};
        h->rank = 0;
        h->nranks = 1;
        h->rootinfo_path = dir + "/root";
        h->run_token = 17;
        h->hccl_comm = reinterpret_cast<HcclComm>(1);
        h->owns_device_ctx = true;

        void *base_ctx = nullptr;
        void *derived_ctx = nullptr;
        void *domain_ctx = nullptr;
        assert(aclrtMalloc(&base_ctx, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
        assert(aclrtMalloc(&derived_ctx, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
        assert(aclrtMalloc(&domain_ctx, sizeof(CommContext), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
        h->device_ctx = reinterpret_cast<CommContext *>(base_ctx);
        h->derived_contexts.push_back(reinterpret_cast<CommContext *>(derived_ctx));
        auto alloc = std::make_unique<DomainAllocation>();
        alloc->rank = 0;
        alloc->nranks = 1;
        alloc->device_ctx = reinterpret_cast<CommContext *>(domain_ctx);
        h->domain_allocations.emplace(1, std::move(alloc));

        if (inject_marker_dir) {
            const auto blocked = file_marker_handshake::marker_path(h->rootinfo_path, h->run_token, "alloc_1_ipc", 0);
            assert(std::filesystem::create_directory(blocked));
            std::ofstream(blocked + "/entry") << "occupied";
        }
        fail_device_free_call = free_fail_offset > 0 ? device_free_calls + free_fail_offset : -1;
        const int before_frees = device_free_calls;
        const int before_destroys = hccl_destroy_calls;
        const std::string failure_file = file_marker_handshake::failure_path(h->rootinfo_path, h->run_token);
        const int rc = comm_destroy(h);
        fail_device_free_call = -1;
        assert(rc == expected_rc);
        assert(device_free_calls == before_frees + 3);
        assert(hccl_destroy_calls == before_destroys + 1);
        assert(mappings.empty());
        assert(!std::filesystem::exists(failure_file));
        std::filesystem::remove_all(dir);
    };

    // Device free error only (base device_ctx, derived_ctx, domain_ctx) -> -1
    run_case(1, false, -1);
    run_case(2, false, -1);
    run_case(3, false, -1);
    // Marker unlink error only -> COMM_RECLAMATION_MARKER_CLEANUP_FAILED (-9)
    run_case(0, true, COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
    // Both device free error and marker unlink error -> must preserve -1, never -9
    run_case(1, true, -1);
    run_case(2, true, -1);
    run_case(3, true, -1);
}

// Only the root thread enables these faults. The peer uses the real filesystem.
static thread_local std::string fail_departure;
static thread_local std::string peer_departure;
static thread_local bool fail_mapping = false;

extern "C" int __real_rename(const char *, const char *);
extern "C" int __wrap_rename(const char *from, const char *to) {
    if (fail_departure != to) return __real_rename(from, to);
    // The follower must already have departed. Otherwise even the old handshake can pass.
    while (!std::filesystem::exists(peer_departure))
        std::this_thread::yield();
    fail_departure.clear();
    errno = EIO;
    return -1;
}

extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void *__wrap_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    if (fail_mapping && length == 1 && (flags & MAP_SHARED) && fd >= 0) {
        fail_mapping = false;
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return __real_mmap(addr, length, prot, flags, fd, offset);
}

static void test_destroy_handshake(const std::string &scenario) {
    char dir[] = "/tmp/simpler-a3-destroy-XXXXXX";
    assert(mkdtemp(dir));
    const std::string root = std::string(dir) + "/root";
    constexpr uint64_t token = 23;
    const bool fail = scenario != "destroy_success";
    fail_mapping = scenario == "destroy_root_mapping_failure";
    peer_departure = file_marker_handshake::marker_path(root, token, "destroy_departed", 1);
    if (scenario == "destroy_root_failure") {
        fail_departure = file_marker_handshake::marker_path(root, token, "destroy_departed", 0);
    } else if (scenario == "destroy_follower_failure") {
        assert(std::filesystem::create_directory(peer_departure + ".tmp"));
    }
    auto destroy = [&](int rank) {
        auto *h = new CommHandle_{};
        h->rank = rank;
        h->nranks = 2;
        h->run_token = token;
        h->rootinfo_path = root;
        h->hccl_comm = reinterpret_cast<HcclComm>(1);
        const int rc = comm_destroy(h);
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            assert(h->hccl_comm && h->cleanup_failed);
            assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
            delete h;
        }
        assert(hccl_destroy_calls == (fail ? 0 : 1));
        return rc;
    };
    auto peer = std::async(std::launch::async, destroy, 1);
    const int root_rc = destroy(0);
    assert(fail_departure.empty());
    assert(!fail_mapping);
    assert(root_rc == (fail ? COMM_RECLAMATION_UNCONFIRMED : 0));
    assert(peer.get() == root_rc);
    if (!fail) assert(std::filesystem::is_empty(dir));
    std::filesystem::remove_all(dir);
}

static void test_barrier(const std::string &scenario) {
    char dir[] = "/tmp/simpler-a3-barrier-XXXXXX";
    assert(mkdtemp(dir));
    auto *h = new CommHandle_{};
    h->rootinfo_path = std::string(dir) + "/root";
    h->nranks = 2;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    h->stream = caller_stream;
    barrier_scenario = scenario;
    assert(setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "61234", 1) == 0);
    const int rc = comm_barrier(h);
    if (scenario == "barrier_get_error") {
        assert(rc == ACL_ERROR_FAILURE && barrier_submits == 0);
    } else if (scenario == "barrier_submit_error" || scenario == "barrier_partial_submit") {
        assert(rc == HCCL_E_INTERNAL && current_context == caller_context && !barrier_pending);
    } else if (scenario == "barrier_pending" || scenario == "barrier_switch") {
        assert(rc == 0 && barrier_submits == 1 && !barrier_pending && current_context == caller_context);
    } else {
        assert(rc == COMM_RECLAMATION_UNCONFIRMED && barrier_pending);
        assert(std::filesystem::exists(host_cleanup_failure_path(h)));
        const uint32_t rank = 0;
        uint64_t ctx = 0;
        assert(comm_derive_context(h, &rank, 1, 0, 0, 4096, &ctx) == COMM_RECLAMATION_UNCONFIRMED);
        assert(comm_barrier(h) == COMM_RECLAMATION_UNCONFIRMED && barrier_submits == 1);
        assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED && hccl_destroy_calls == 0);
    }
    assert(host_cleanup_failed(h) == (rc == COMM_RECLAMATION_UNCONFIRMED));
    delete h;
    std::filesystem::remove_all(dir);
}

static void test_global_domain(const std::string &scenario) {
    constexpr auto fabric = COMM_GLOBAL_DOMAIN_PROFILE_A3_FABRIC;
    constexpr auto ipc = COMM_GLOBAL_DOMAIN_PROFILE_A2A3_IPC;
    CommGlobalDomainDescriptor table[2]{};
    uint64_t base = 0;
    uint64_t ctx = 0;
    allocation_unsupported = scenario == "global_alloc_error";
    export_error = scenario == "global_export_error";
    const int rc = comm_global_domain_prepare(1, 0, 2, 4096, fabric, table, &base);
    if (allocation_unsupported || export_error) {
        assert(rc == (allocation_unsupported ? ACL_ERROR_RT_FEATURE_NOT_SUPPORT : ACL_ERROR_FAILURE));
        assert(unsupported_attempts == 0);
    } else {
        assert(rc == (fabric_supported ? 0 : COMM_GLOBAL_DOMAIN_FABRIC_UNSUPPORTED));
        if (!fabric_supported) {
            assert(unsupported_attempts == 1 && !unsupported_resource.expired());
            assert(comm_global_domain_unmap(1) == 0);
            assert(comm_global_domain_release(1) == 0 && unsupported_resource.expired());
            assert(comm_global_domain_prepare(1, 0, 2, 4096, ipc, table, &base) == 0);
        }
        assert(table[0].profile == (fabric_supported ? fabric : ipc));
        table[1] = table[0];
        table[1].domain_rank = 1;
        if (!fabric_supported) {
            if (scenario == "global_remapped_peer") ipc_peer_physical_id = 5;
            GlobalIpcHandle peer{42, 1, 0};
            std::memcpy(table[1].handle, &peer, sizeof(peer));
            assert(comm_global_domain_import(1, table, 2, &ctx) != 0 && peer_import_calls == 0);
            assert(comm_global_domain_enable_ipc_peers(1, table, 2) == 0 && ipc_peer_requests == 1);
        }
        if (scenario == "global_peer_lookup_error") peer_failure = PeerFailure::LOOKUP;
        if (scenario == "global_import_error") peer_failure = PeerFailure::IMPORT;
        const int imported = comm_global_domain_import(1, table, 2, &ctx);
        assert(ipc_peer_requests == (fabric_supported ? 0 : 1));
        assert(peer_import_calls == (peer_failure == PeerFailure::LOOKUP ? 0 : 1));
        if (peer_failure != PeerFailure::NONE) {
            assert(injected_peer_failures == 1 && imported == -1 && ctx == 0);
        } else {
            assert(imported == 0 && ctx != 0);
            auto *context = reinterpret_cast<CommContext *>(ctx);
            assert(context->rankId == 0 && context->rankNum == 2 && context->windowsIn[0] == base);
            assert(peer_mappings.count(reinterpret_cast<void *>(context->windowsIn[1])) == 1);
        }
    }
    assert(comm_global_domain_unmap(1) == 0);
    assert(comm_global_domain_release(1) == 0);
    assert(physical_resources.empty() && mappings.empty() && global_domain_allocations.empty());
}

int main(int argc, char **argv) {
    assert(argc == 3);
    fabric_supported = std::string(argv[1]) == "fabric";
    reject_explicit_access = std::string(argv[2]) == "map_grants_access";
    const std::string scenario = reject_explicit_access ? "success" : argv[2];
    if (scenario.rfind("global_", 0) == 0) {
        test_global_domain(scenario);
        return 0;
    }
    if (scenario.rfind("barrier_", 0) == 0) {
        test_barrier(scenario);
        return 0;
    }
    if (scenario == "destroy_device_free_and_marker") {
        test_destroy_device_free_and_marker();
        return 0;
    }
    if (scenario.rfind("destroy_", 0) == 0) {
        test_destroy_handshake(scenario);
        return 0;
    }
    if (scenario == "host_notify_release" || scenario == "host_notify_abort" || scenario == "host_notify_destroy") {
        test_host_cleanup_failure_notifies_peer(scenario);
        return 0;
    }
    if (scenario == "host_borrowed_windows") {
        test_borrowed_host_windows();
        return 0;
    }
    if (scenario == "host_sdma_unsupported" || scenario == "host_sdma_capability_failure" ||
        scenario == "host_sdma_device_failure") {
        test_host_sdma_capability_rejection(scenario);
        return 0;
    }
    if (scenario == "host_register_failure" || scenario == "host_unregister_failure" ||
        scenario == "host_borrow_sdma" || scenario == "host_name_collision" || scenario == "host_reserve_failure") {
        test_host_registration_lifecycle(scenario);
        return 0;
    }
    fail_physical_free = scenario == "fallback_cleanup";
    fail_context_upload = scenario == "late_import";
    fail_get_device = scenario == "early_get_device";
    if (scenario == "peer_import") peer_failure = PeerFailure::IMPORT;
    if (scenario == "peer_reserve") peer_failure = PeerFailure::RESERVE;
    if (scenario == "peer_map") peer_failure = PeerFailure::MAP;
    char folder[] = "/tmp/simpler-a2a3-lifecycle-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = std::string(folder) + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    if (scenario == "abort_other_pending") {
        for (uint64_t id : {1, 2}) {
            auto allocation = std::make_unique<DomainAllocation>();
            allocation->nranks = 1;
            allocation->initialized = id == 1;
            h->domain_allocations.emplace(id, std::move(allocation));
        }
        h->last_allocation_id = 2;
        h->domain_admission_stopped = true;
        assert(comm_abort_domain_windows(h, 1, 1, 0) == 0);
        assert(h->domain_admission_stopped);
        assert(comm_abort_domain_windows(h, 2, 1, 0) == 0);
        assert(!h->domain_admission_stopped);
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "release_then_abort") {
        for (int allocation_id : {1, 2}) {
            auto allocation = std::make_unique<DomainAllocation>();
            allocation->rank = 0;
            allocation->nranks = 1;
            allocation->initialized = allocation_id == 1;
            h->domain_allocations.emplace(allocation_id, std::move(allocation));
        }
        const auto blocked = file_marker_handshake::marker_path(h->rootinfo_path, 0, "alloc_1_ipc_announce", 0);
        assert(std::filesystem::create_directory(blocked));
        std::ofstream(blocked + "/entry") << "occupied";
        assert(comm_release_domain_windows(h, 1, 1, 0) == COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
        assert(!h->cleanup_failed);
        assert(!std::filesystem::exists(file_marker_handshake::failure_path(h->rootinfo_path, h->run_token)));
        assert(comm_abort_domain_windows(h, 2, 1, 0) == 0);
        assert(h->domain_admission_stopped);
        const uint32_t rank = 0;
        uint64_t ctx = 0, base = 0;
        size_t size = 0;
        assert(comm_alloc_domain_windows(h, 3, &rank, 1, 0, 4096, 0, &ctx, &base, &size) != 0);
        assert(h->domain_allocations.empty());
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    const uint64_t id = 1;
    prepare_peer(h, id, scenario == "success");
    const uint32_t ranks[] = {0, 1};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    const CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED};
    const auto sdma = comm_workspace_bit(CommWorkspaceKind::SDMA);
    assert(
        comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, sdma, &ctx, &base, &size, &config) ==
        COMM_DOMAIN_WORKSPACE_UNSUPPORTED
    );
    h->sdma_workspace = {0x12340000, 16384};
    const int rc = comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, 0, &ctx, &base, &size, &config);
    if (scenario == "success") {
        assert(rc == 0 && ctx != 0 && base != 0 && size == 4096);
        const auto saved = mappings.size();
        assert(physical_handles == 2);
        prepare_peer(h, 2, true);
        uint64_t second_ctx = 0, second_base = 0;
        assert(!comm_workspace<CommWorkspaceKind::SDMA>(*reinterpret_cast<CommContext *>(ctx)).addr);
        assert(comm_alloc_domain_windows(h, 2, ranks, 2, 0, 4096, sdma, &second_ctx, &second_base, &size) == 0);
        const auto &view = comm_workspace<CommWorkspaceKind::SDMA>(*reinterpret_cast<CommContext *>(second_ctx));
        assert(view.addr == h->sdma_workspace.addr && view.size == h->sdma_workspace.size);
        assert(physical_handles == 4 && mappings.size() == 2 * saved);
        assert(comm_release_domain_windows(h, id, 2, 0) == 0);
        assert(physical_handles == 2 && mappings.size() == saved);
        assert(reinterpret_cast<CommContext *>(second_ctx)->rankNum == 2);
        assert(mappings.count(reinterpret_cast<void *>(second_base)) == 1);
        assert(h->hccl_comm == reinterpret_cast<HcclComm>(1));
        assert(comm_release_domain_windows(h, 2, 2, 0) == 0);
    } else {
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0);
        assert(h->domain_allocations.count(id) == 1);
        const auto held_mappings = mappings.size();
        const auto held_handles = physical_handles;
        // A failed participant must refuse normal release without waiting for its peers.
        assert(comm_release_domain_windows(h, id, 2, 0) != 0);
        assert(mappings.size() == held_mappings && physical_handles == held_handles);
        aclrtDrvMemHandle late_import = nullptr;
        if (scenario == "early_get_device") {
            assert(mappings.empty() && physical_handles == 0);
            fail_get_device = false;
        } else if (scenario == "fallback_cleanup") {
            assert(physical_free_failures == 1 && last_exported == 0);
        } else {
            assert(physical_handles > 0 && !mappings.empty());
            assert(!exported_resources.at(last_exported).expired());
            if (scenario == "late_import") {
                if (fabric_supported) {
                    aclrtMemFabricHandle handle{};
                    std::memcpy(&handle, &last_exported, sizeof(last_exported));
                    assert(
                        aclrtMemImportFromShareableHandleV2(
                            &handle, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0, &late_import
                        ) == ACL_SUCCESS
                    );
                } else {
                    assert(aclrtMemImportFromShareableHandle(last_exported, 1, &late_import) == ACL_SUCCESS);
                }
            } else {
                assert(injected_peer_failures == 1 && peer_import_calls == 1);
                // Once the peer import succeeds, even an unmapped handle belongs to the failed owner.
                assert(physical_handles == (scenario == "peer_import" ? 1 : 2));
            }
        }
        // No peer release marker exists: abort follows parent join and must not enter a collective.
        assert(comm_abort_domain_windows(h, id, 2, 0) == 0);
        if (late_import != nullptr) {
            assert(physical_handles == 1 && !exported_resources.at(last_exported).expired());
            assert(aclrtFreePhysical(late_import) == ACL_SUCCESS);
            assert(exported_resources.at(last_exported).expired());
        }
    }
    assert(h->domain_allocations.empty() && mappings.empty() && physical_handles == 0);
    assert(physical_resources.empty() && imported_handles.empty() && peer_mappings.empty());
    if (!fabric_supported && scenario != "early_get_device") {
        assert(unsupported_attempts == (scenario == "success" ? 2 : 1));
        assert(unsupported_resource.expired());
        assert(!std::filesystem::exists(domain_fabric_announce_path(h->rootinfo_path, id, 0, h->run_token)));
    }
    if (scenario != "success") {
        fail_context_upload = false;
        peer_failure = PeerFailure::NONE;
        peer_reserve_pending = false;
        prepare_peer(h, 3, true);
        assert(comm_alloc_domain_windows(h, 3, ranks, 2, 0, 4096, 0, &ctx, &base, &size) == 0);
        assert(comm_release_domain_windows(h, 3, 2, 0) == 0);
        assert(h->domain_allocations.empty() && mappings.empty() && physical_handles == 0);
    }
    assert(explicit_access_calls == 0);
    delete h;
    std::filesystem::remove_all(folder);
    return 0;
}
