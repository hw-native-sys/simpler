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
#include <sys/mman.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <future>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "comm_workspace_managers.h"
#include "comm_hccl.cpp"  // NOLINT(bugprone-suspicious-include): exercise backend owners with fake ACL

namespace {
uint8_t cmo_storage;
int cmo_error = 0;
int32_t cmo_timeout_ms = 0;
}  // namespace

// Exercise the real composite owner without an ACL device or a STARS query.
SdmaCmoWorkspaceManager::~SdmaCmoWorkspaceManager() = default;
int SdmaCmoWorkspaceManager::init(int32_t timeout_ms) noexcept {
    cmo_timeout_ms = timeout_ms;
    if (cmo_error) {
        reclamation_unconfirmed_ = cmo_error == 507018;
        return cmo_error;
    }
    workspace_ = &cmo_storage;
    return 0;
}
bool SdmaCmoWorkspaceManager::finalize() {
    if (reclamation_unconfirmed_) return false;
    workspace_ = nullptr;
    return true;
}

namespace simpler::ccu {
bool fail_window_token = false;
#ifndef SIMPLER_TEST_CCU_BACKEND
// This fixture exercises workspace ownership without allocating CCU missions or peer channels.
bool HcommMissionStreamPool::close() {
    assert(entries_.empty());
    closed_ = true;
    return true;
}
bool HcommDomainChannels::close() {
    assert(communicator == nullptr);
    return true;
}
void create_hcomm_domain_channels(
    HcclComm, uint64_t, const std::vector<uint32_t> &ranks, uint32_t rank, std::shared_ptr<HcommDomainChannels> &result,
    CommCcuMode mode
) {
    assert(ranks.size() == 1 && rank == 0 && !result);
    result = std::make_shared<HcommDomainChannels>();
    result->mode = mode;
}
bool query_window_token(uint64_t, uint64_t, uint64_t &token) {
    token = 123;
    return !fail_window_token;
}
#endif
}  // namespace simpler::ccu

namespace {
std::unordered_map<void *, size_t> mappings;
int physical_handles = 0;
void *fail_free_once = nullptr;
bool fail_rollback_free = false;
int rollback_free_attempts = 0;
int rollback_free_engine = -1;
bool throw_hccl_destroy = false;
aclrtContext barrier_context = reinterpret_cast<aclrtContext>(0x101);
const aclrtContext barrier_caller_context = barrier_context;
bool barrier_pending = false;
bool barrier_switch_context = true;
int barrier_get_context_rc = 0;
int barrier_restore_context_rc = 0;
int barrier_submit_rc = 0;
int barrier_sync_rc = 0;
int barrier_sync_calls = 0;
int barrier_submit_calls = 0;
bool fail_context_upload = false;
bool fail_fabric_context = false;
int fabric_import_calls = 0;
std::vector<std::string> injected_fabric_failures;
bool fail_dbcos_read = false;
bool fail_host_register = false;
bool unsupported_host_udma = false;
int subcomm_creates = 0;
#ifdef SIMPLER_TEST_CCU_BACKEND
bool fail_ccu_destroy = false;
std::unordered_set<HcclComm> live_ccu_communicators;
std::string ccu_communicator_name;
std::vector<std::pair<uint32_t, uint32_t>> ccu_communicator_modes;
bool fail_ccu_create = false;
#endif
bool fail_host_pointer = false;
bool fail_host_unregister = false;
void *fail_host_unregister_target = nullptr;
int host_register_calls = 0;
int host_pointer_calls = 0;
int fail_host_register_call = 0;
int fail_host_pointer_call = 0;
bool throw_host_register = false;
std::vector<void *> host_registration_addresses;
std::vector<uint32_t> host_registered_tags;
std::unordered_map<void *, int> registered_hosts;
enum class PeerFailure { NONE, IMPORT, RESERVE, MAP };
PeerFailure peer_failure = PeerFailure::NONE;
bool peer_reserve_pending = false;
int peer_import_calls = 0;
int injected_peer_failures = 0;
int explicit_access_calls = 0;
constexpr size_t kHugePageBytes = 2ULL * 1024 * 1024;
constexpr size_t kNormalPageBytes = 4096;
std::unordered_map<aclrtDrvMemHandle, size_t> physical_page_sizes;
std::unordered_map<void *, size_t> mapped_page_sizes;
std::vector<aclrtMemAttr> granularity_attrs;
std::vector<aclrtMemAttr> physical_mem_attrs;
std::vector<size_t> physical_sizes;
std::vector<uint64_t> reserve_page_types;
std::vector<size_t> reserve_sizes;
int granularity_calls = 0;
int malloc_physical_calls = 0;
int reserve_mem_calls = 0;
int map_mem_calls = 0;
int pointer_attr_calls = 0;
int export_calls = 0;
int memset_calls = 0;
size_t last_memset_bytes = 0;
int unmap_calls = 0;
int release_va_calls = 0;
int free_physical_calls = 0;
bool override_granularity = false;
size_t forced_granularity = 0;
aclError granularity_rc = ACL_SUCCESS;
bool fail_local_malloc_physical = false;
bool fail_local_reserve = false;
bool fail_local_map = false;
aclError pointer_attr_rc = ACL_SUCCESS;
bool override_pointer_page_size = false;
uint32_t forced_pointer_page_size = 0;
bool peer_access_status_zero = false;
int peer_status_polls = 0;
std::function<void()> on_peer_access_status;
std::unordered_set<aclrtDrvMemHandle> imported_handles;
std::unordered_set<void *> peer_mappings;

aclError map_buffer(void **out, size_t bytes) {
    static uintptr_t hint = UINT64_C(0x1000000000);
    void *p = mmap(reinterpret_cast<void *>(hint), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return 1;
    hint += std::max<size_t>(65536, (bytes + 65535) & ~size_t{65535});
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

extern "C" aclError aclrtHostRegisterV2(void *host, uint64_t bytes, uint32_t flags) {
    assert(bytes > 0 && bytes % static_cast<size_t>(sysconf(_SC_PAGESIZE)) == 0);
    assert(flags == ACL_HOST_REG_MAPPED);
    ++host_register_calls;
    host_registration_addresses.push_back(host);
    host_registered_tags.push_back(static_cast<const uint32_t *>(host)[0]);
    if (host_register_calls == fail_host_register_call && throw_host_register)
        throw std::runtime_error("injected Host registration failure");
    if (fail_host_register || host_register_calls == fail_host_register_call) return ACL_ERROR_FAILURE;
    assert(registered_hosts.emplace(host, workspace_fixture::live[1]).second);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtHostGetDevicePointer(void *host, void **device, uint32_t) {
    assert(registered_hosts.count(host) == 1);
    ++host_pointer_calls;
    if (fail_host_pointer || host_pointer_calls == fail_host_pointer_call) return ACL_ERROR_FAILURE;
    *device = host;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtHostUnregister(void *host) {
    assert(registered_hosts.count(host) == 1);
    if (fail_host_unregister && (fail_host_unregister_target == nullptr || host == fail_host_unregister_target)) {
        fail_host_unregister = false;
        return ACL_ERROR_FAILURE;
    }
    assert(workspace_fixture::live[1] <= registered_hosts.at(host));
    registered_hosts.erase(host);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtHostMemMapCapabilities(uint32_t, aclrtHacType engine, aclrtHostMemMapCapability *capability) {
    assert(engine == ACL_RT_HAC_TYPE_UDMA);
    *capability = unsupported_host_udma ? ACL_RT_HOST_MEM_MAP_NOT_SUPPORTED : ACL_RT_HOST_MEM_MAP_SUPPORTED;
    return ACL_SUCCESS;
}
// The fixture supplies its RoCE IP via PTO_ROCE_LOCAL_IP. Model an absent
// virtual topology without loading the host management driver.
extern "C" int GetRoceIpFromXml(int, char *, size_t) { return -1; }

extern "C" aclError aclrtGetDevice(int32_t *id) {
    *id = 0;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtGetCurrentContext(aclrtContext *context) {
    if (barrier_get_context_rc != 0) return barrier_get_context_rc;
    *context = barrier_context;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtSetCurrentContext(aclrtContext context) {
    if (barrier_restore_context_rc != 0) return barrier_restore_context_rc;
    barrier_context = context;
    return ACL_SUCCESS;
}
extern "C" HcclResult HcclBarrier(HcclComm, aclrtStream) {
    ++barrier_submit_calls;
    if (barrier_switch_context) barrier_context = reinterpret_cast<aclrtContext>(0x202);
    barrier_pending = barrier_submit_rc == 0;
    return static_cast<HcclResult>(barrier_submit_rc);
}
#ifndef SIMPLER_TEST_CCU_BACKEND
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t timeout) {
    assert(stream == reinterpret_cast<aclrtStream>(0x303));
    assert(timeout > 0 && barrier_context == barrier_caller_context);
    ++barrier_sync_calls;
    if (barrier_sync_rc == 0) barrier_pending = false;
    return barrier_sync_rc;
}
#endif
extern "C" aclError aclrtMalloc(void **out, size_t bytes, aclrtMemMallocPolicy) {
    if (fail_fabric_context && bytes == sizeof(CommContext)) {
        injected_fabric_failures.emplace_back("fabric_context");
        *out = reinterpret_cast<void *>(0xdeadbeefULL);
        return ACL_ERROR_FAILURE;
    }
    return map_buffer(out, bytes);
}
extern "C" aclError aclrtFree(void *p) {
    const int failed_engine = rollback_free_engine >= 0           ? rollback_free_engine :
                              workspace_fixture::fail_engine >= 0 ? workspace_fixture::fail_engine :
                                                                    workspace_fixture::throw_engine;
    if (fail_rollback_free && failed_engine >= 0 && p == workspace_fixture::last_workspace[failed_engine]) {
        ++rollback_free_attempts;
        return ACL_ERROR_FAILURE;
    }
    if (p == fail_free_once) {
        fail_free_once = nullptr;
        return ACL_ERROR_FAILURE;
    }
    return unmap_buffer(p);
}
extern "C" aclError aclrtMemcpy(void *out, size_t, const void *in, size_t bytes, aclrtMemcpyKind kind) {
    if (fail_context_upload && bytes == sizeof(CommContext)) return 1;
    if (fail_dbcos_read && kind == ACL_MEMCPY_DEVICE_TO_HOST) return ACL_ERROR_FAILURE;
    std::memcpy(out, in, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemset(void *out, size_t, int32_t value, size_t bytes) {
    ++memset_calls;
    last_memset_bytes = bytes;
    std::memset(out, value, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMallocPhysical(aclrtDrvMemHandle *out, size_t bytes, const aclrtPhysicalMemProp *prop, uint64_t) {
    assert(out != nullptr && prop != nullptr && bytes > 0);
    ++malloc_physical_calls;
    physical_mem_attrs.push_back(prop->memAttr);
    physical_sizes.push_back(bytes);
    if (fail_local_malloc_physical) {
        injected_fabric_failures.emplace_back("fabric_malloc");
        *out = reinterpret_cast<aclrtDrvMemHandle>(0xdeadbeefULL);
        return ACL_ERROR_FAILURE;
    }
    *out = reinterpret_cast<aclrtDrvMemHandle>(new int(1));
    physical_page_sizes.emplace(*out, prop->memAttr == ACL_HBM_MEM_HUGE ? kHugePageBytes : kNormalPageBytes);
    ++physical_handles;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle handle) {
    ++free_physical_calls;
    imported_handles.erase(handle);
    physical_page_sizes.erase(handle);
    delete reinterpret_cast<int *>(handle);
    --physical_handles;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtReserveMemAddress(void **out, size_t bytes, size_t, void *, uint64_t flags) {
    const bool peer = peer_reserve_pending;
    peer_reserve_pending = false;
    ++reserve_mem_calls;
    reserve_page_types.push_back(flags);
    reserve_sizes.push_back(bytes);
    if (peer && peer_failure == PeerFailure::RESERVE) {
        ++injected_peer_failures;
        return 1;
    }
    if (!peer && fail_local_reserve) {
        injected_fabric_failures.emplace_back("fabric_reserve");
        *out = reinterpret_cast<void *>(0xdeadbeefULL);
        return ACL_ERROR_FAILURE;
    }
    return map_buffer(out, bytes);
}
extern "C" aclError aclrtReleaseMemAddress(void *p) {
    ++release_va_calls;
    mapped_page_sizes.erase(p);
    return unmap_buffer(p);
}
extern "C" aclError aclrtMapMem(void *address, size_t, size_t, aclrtDrvMemHandle handle, uint64_t) {
    ++map_mem_calls;
    if (imported_handles.count(handle) != 0) {
        if (peer_failure == PeerFailure::MAP) {
            ++injected_peer_failures;
            return 1;
        }
        peer_mappings.insert(address);
    } else if (fail_local_map) {
        return ACL_ERROR_FAILURE;
    }
    const auto it = physical_page_sizes.find(handle);
    if (it != physical_page_sizes.end()) mapped_page_sizes[address] = it->second;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtUnmapMem(void *address) {
    ++unmap_calls;
    mapped_page_sizes.erase(address);
    peer_mappings.erase(address);
    return ACL_SUCCESS;
}
// A5 window mappings rely on MapMem's owner grant and issue no explicit access
// grant; any such call aborts the fixture.
extern "C" aclError aclrtMemSetAccess(void *, size_t, aclrtMemAccessDesc *, size_t) {
    ++explicit_access_calls;
    assert(explicit_access_calls == 0);
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMemGetAllocationGranularity(aclrtPhysicalMemProp *prop, aclrtMemGranularityOptions, size_t *n) {
    assert(prop != nullptr && n != nullptr);
    ++granularity_calls;
    granularity_attrs.push_back(prop->memAttr);
    if (granularity_rc != ACL_SUCCESS) {
        *n = kHugePageBytes;
        return granularity_rc;
    }
    if (override_granularity) {
        *n = forced_granularity;
        return ACL_SUCCESS;
    }
    *n = prop->memAttr == ACL_HBM_MEM_HUGE ? kHugePageBytes : kNormalPageBytes;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtPointerGetAttributes(const void *ptr, aclrtPtrAttributes *attrs) {
    assert(ptr != nullptr && attrs != nullptr);
    ++pointer_attr_calls;
    if (pointer_attr_rc != ACL_SUCCESS) {
        attrs->pageSize = static_cast<uint32_t>(kHugePageBytes);
        return pointer_attr_rc;
    }
    const auto it = mapped_page_sizes.find(const_cast<void *>(ptr));
    assert(it != mapped_page_sizes.end());
    attrs->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attrs->location.id = 0;
    attrs->pageSize = override_pointer_page_size ? forced_pointer_page_size : static_cast<uint32_t>(it->second);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemExportToShareableHandle(aclrtDrvMemHandle, aclrtMemHandleType, uint64_t, uint64_t *out) {
    ++export_calls;
    *out = 1;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemImportFromShareableHandle(uint64_t, int32_t, aclrtDrvMemHandle *out) {
    ++peer_import_calls;
    if (peer_failure == PeerFailure::IMPORT) {
        ++injected_peer_failures;
        return 1;
    }
    *out = reinterpret_cast<aclrtDrvMemHandle>(new int(2));
    ++physical_handles;
    imported_handles.insert(*out);
    peer_reserve_pending = true;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDeviceEnablePeerAccess(int32_t, uint32_t) { return ACL_SUCCESS; }
extern "C" aclError aclrtDevicePeerAccessStatus(int32_t, int32_t, int32_t *status) {
    *status = peer_access_status_zero ? 0 : 1;
    if (on_peer_access_status) on_peer_access_status();
    return ACL_SUCCESS;
}
extern "C" HcclResult HcclCreateSubCommConfig(
    HcclComm *, uint32_t rank_count, uint32_t *, uint64_t id, uint32_t, HcclCommConfig *config, HcclComm *out
) {
    ++subcomm_creates;
#ifdef SIMPLER_TEST_CCU_BACKEND
    ccu_communicator_modes.emplace_back(rank_count, config->hcclOpExpansionMode);
    if (fail_ccu_create) return HCCL_E_PARA;
#else
    (void)rank_count;
#endif
    *out = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(id + 2));
#ifdef SIMPLER_TEST_CCU_BACKEND
    assert(live_ccu_communicators.insert(*out).second);
    ccu_communicator_name = config->hcclCommName;
#else
    (void)config;
#endif
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclCommDestroy(HcclComm comm) {
#ifdef SIMPLER_TEST_CCU_BACKEND
    if (fail_ccu_destroy) return HCCL_E_INTERNAL;
    assert(live_ccu_communicators.erase(comm) == 1);
#else
    (void)comm;
#endif
    if (throw_hccl_destroy) throw std::runtime_error("injected HCCL destroy failure");
    return HCCL_SUCCESS;
}

static void assert_urma_workspace_allocation(const CommContext &ctx) {
    const auto &workspace = comm_workspace<CommWorkspaceKind::URMA>(ctx);
    assert(workspace.size == 8192);  // The size advertised by the fixture's ISA manager.
    assert(workspace.addr != ctx.windowsIn[ctx.rankId]);
    const auto capacity = mappings.at(reinterpret_cast<void *>(workspace.addr));
    assert(capacity == workspace.size);
    const auto *info = reinterpret_cast<const pto::comm::urma::UrmaInfo *>(workspace.addr);
    const auto *cq = reinterpret_cast<const pto::comm::urma::UrmaCqCtx *>(info->scqPtr);
    assert(cq->cqConsumer == pto::comm::urma::UrmaCqConsumer::ExternalPoller);
}

// A failed initializer keeps admission closed until its owner is aborted.
static void check_failed_admission(CommHandle h, uint64_t failed_id, uint64_t &next_id) {
    if (!h->last_allocation_id || *h->last_allocation_id != failed_id) return;
    assert(h->domain_admission_stopped);
    const uint32_t ranks[] = {0, 1};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    assert(comm_alloc_domain_windows(h, next_id++, ranks, h->nranks, 0, 4096, 0, &ctx, &base, &size) != 0);
    assert(ctx == 0 && base == 0 && size == 0);
    assert(*h->last_allocation_id == failed_id);
}

static void
assert_domain_allocation_views(CommHandle h, uint64_t id, uint64_t context, uint64_t local_base, size_t local_bytes) {
    size_t count = 0;
    assert(comm_query_domain_allocation(h, id, nullptr, 0, &count) == 0);
    const auto &owner = *h->domain_allocations.at(id);
    assert(count == owner.peer_windows.size() + owner.host_peer_windows.size() + 2);
    std::vector<CommAllocationSpan> views(count);
    assert(comm_query_domain_allocation(h, id, views.data(), views.size(), &count) == 0);
    auto contains = [&](uint64_t addr, uint64_t bytes) {
        return std::any_of(views.begin(), views.end(), [&](const auto &view) {
            return view.addr == addr && view.bytes == bytes;
        });
    };
    assert(contains(context, sizeof(CommContext)));
    assert(contains(local_base, local_bytes));
    for (const auto &peer : owner.peer_windows) {
        assert(contains(reinterpret_cast<uint64_t>(peer.address), owner.mapping_size));
    }
    if (!owner.host_peer_windows.empty()) {
        const auto &ctx = *reinterpret_cast<const CommContext *>(context);
        for (uint32_t rank = 0; rank < ctx.rankNum; ++rank) {
            if (rank != ctx.rankId) assert(contains(ctx.windowsIn[rank], local_bytes));
        }
    }
    CommAllocationSpan sentinel{123, 456};
    assert(comm_query_domain_allocation(h, id, &sentinel, 1, &count) != 0);
    assert(count == views.size() && sentinel.addr == 123 && sentinel.bytes == 456);
}

static void test_peer_import_rollback(CommHandle h, uint64_t &next_id) {
    using namespace workspace_fixture;
    const int old_nranks = h->nranks;
    h->nranks = 2;
    const uint32_t ranks[] = {0, 1};
    auto allocate = [&](uint32_t mask, uint64_t &id, uint64_t &ctx) {
        id = next_id++;
        // Rank 1 is represented by its real announce/barrier file formats;
        // rank 0 runs the production two-rank allocation and cleanup path.
        assert(domain_write_announce(h->rootinfo_path, id, 1, h->run_token, getpid(), 1, 42));
        for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
            std::ofstream marker(barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), 1));
            marker << "1";
            assert(marker.good());
        }
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "release_vote_0"), 1), "R"
            )
        );
        uint64_t base = 0;
        size_t size = 0;
        const int rc = comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, mask, &ctx, &base, &size);
        if (rc == 0) assert_domain_allocation_views(h, id, ctx, base, size);
        else check_failed_admission(h, id, next_id);
        return rc;
    };
    uint64_t held_id = 0, held_ctx = 0;
    assert(allocate(1, held_id, held_ctx) == 0);
    const auto held_mappings = mappings.size();
    const auto held_imports = imported_handles.size();
    const auto held_peers = peer_mappings.size();
    const auto held_domains = h->domain_allocations.size();
    const int held_physical = physical_handles;
    assert(held_imports == 1 && held_peers == 1);
    for (uint32_t mask : {0u, 1u}) {
        for (auto failure : {PeerFailure::IMPORT, PeerFailure::RESERVE, PeerFailure::MAP, PeerFailure::NONE}) {
            peer_failure = failure;
            fail_context_upload = failure == PeerFailure::NONE;
            const int old_calls = peer_import_calls;
            const int old_failures = injected_peer_failures;
            const std::vector<int> held_live{live[0], live[1], live[2]};
            uint64_t rejected = 0, ctx = 0;
            assert(allocate(mask, rejected, ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
            assert(peer_import_calls == old_calls + 1);
            assert(injected_peer_failures == old_failures + (failure != PeerFailure::NONE));
            assert(ctx == 0 && h->domain_allocations.count(rejected) == 1);
            assert(comm_abort_domain_windows(h, rejected, 2, 0) == 0);
            size_t rejected_count = 99;
            assert(comm_query_domain_allocation(h, rejected, nullptr, 0, &rejected_count) != 0);
            assert(rejected_count == 0);
            assert(h->domain_allocations.size() == held_domains);
            assert(mappings.size() == held_mappings && physical_handles == held_physical);
            assert(imported_handles.size() == held_imports && peer_mappings.size() == held_peers);
            for (int engine = 0; engine < 3; ++engine)
                assert(live[engine] == held_live[engine]);
        }
        peer_failure = PeerFailure::NONE;
        fail_context_upload = false;
        uint64_t id = 0, ctx = 0;
        assert(allocate(mask, id, ctx) == 0);
        const auto *view = reinterpret_cast<const CommContext *>(ctx);
        assert(view->rankNum == 2 && view->windowsIn[0] != 0 && view->windowsIn[1] != 0);
        assert(view->windowsIn[0] != view->windowsIn[1]);
        assert(h->domain_allocations.at(id)->peer_windows.size() == 1);
        assert(comm_release_domain_windows(h, id, 2, 0) == 0);
        assert(mappings.size() == held_mappings && physical_handles == held_physical);
        assert(imported_handles.size() == held_imports && peer_mappings.size() == held_peers);
    }
    assert(comm_release_domain_windows(h, held_id, 2, 0) == 0);
    assert(
        mappings.size() == 1 &&
        mappings.count(reinterpret_cast<void *>(h->sdma_workspace.addr - kA5SdmaPrefixBytes)) == 1
    );
    assert(physical_handles == 0 && imported_handles.empty() && peer_mappings.empty());
    h->nranks = old_nranks;
}

static void *provision_worker_sdma(CommHandle h) {
    void *owner = nullptr;
    uint64_t addresses[DMA_WORKSPACE_KIND_COUNT]{};
    assert(dma_workspace_provision(kSdmaWorkspaceBit, addresses, DMA_WORKSPACE_KIND_COUNT, &owner, 6000) == 0);
    assert(owner && addresses[DMA_WORKSPACE_SDMA]);
    assert(*reinterpret_cast<uint64_t *>(addresses[DMA_WORKSPACE_SDMA] - kA5SdmaPrefixBytes) == 0);
    comm_bind_sdma_workspace(h, owner);
    assert(h->sdma_workspace.addr == addresses[DMA_WORKSPACE_SDMA]);
    assert(h->sdma_workspace.size == pto::comm::sdma::kSdmaWorkspaceBytes);
    return owner;
}

static void test_cleanup_failure(const std::string &scenario) {
    using namespace workspace_fixture;
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);
    char folder[] = "/tmp/simpler-workspace-cleanup-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 1;
    h->rootinfo_path = std::string(folder) + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const int engine = scenario == "urma_release" || scenario == "urma_destroy" ? 1 :
                       scenario == "rdma_release"                               ? 2 :
                                                                                  0;
    const uint32_t ranks[] = {0};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    void *sdma_owner = engine == 0 ? provision_worker_sdma(h) : nullptr;
    assert(comm_alloc_domain_windows(h, 1, ranks, 1, 0, 4096, 1U << engine, &ctx, &base, &size) == 0);
    void *workspace = reinterpret_cast<void *>(reinterpret_cast<CommContext *>(ctx)->workspaces[engine].addr);
    if (engine == 0) workspace = static_cast<uint8_t *>(workspace) - kA5SdmaPrefixBytes;
    assert(workspace != nullptr && mappings.count(workspace) == 1);
    if (scenario == "sdma_destroy") {
        assert(comm_release_domain_windows(h, 1, 1, 0) == 0);
        assert(comm_destroy(h) == 0 && live[0] == 1);
        fail_free_once = workspace;
        assert(dma_workspace_release(sdma_owner) == COMM_RECLAMATION_UNCONFIRMED);
        assert(fail_free_once == nullptr && live[0] == 0 && mappings.count(workspace) == 1);
        assert(dma_workspace_release(sdma_owner) == COMM_RECLAMATION_UNCONFIRMED);
        assert(mappings.count(workspace) == 1);
        std::filesystem::remove_all(folder);
        return;
    }
    const bool destroy = scenario == "urma_destroy" || scenario == "destroy_exception";
    if (engine == 0) assert(comm_release_domain_windows(h, 1, 1, 0) == 0);
    const bool exception = scenario == "destroy_exception";
    throw_hccl_destroy = exception;
    if (!exception) fail_free_once = workspace;
    const auto held_mappings = mappings.size();
    assert((destroy ? comm_destroy(h) : comm_release_domain_windows(h, 1, 1, 0)) == COMM_RECLAMATION_UNCONFIRMED);
    assert(h->cleanup_failed && mappings.count(workspace) == 1);
    assert(fail_free_once == nullptr);
    if (exception) {
        assert(mappings.size() == held_mappings && live[0] == 1);
    } else {
        assert(live[engine] == 0);
        {
            const auto &alloc = *h->domain_allocations.at(1);
            assert(alloc.cleanup_failed);
            if (engine == 1) assert(alloc.urma_workspace_addr == workspace);
            else assert(alloc.rdma_workspace_addr == workspace);
        }
    }
    const auto retained_mappings = mappings.size();
    assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
    assert(mappings.size() == retained_mappings);
    std::filesystem::remove_all(folder);
}

static void test_init_rollback_failure(const std::string &scenario) {
    using namespace workspace_fixture;
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);
    char folder[] = "/tmp/simpler-workspace-init-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 1;
    h->rootinfo_path = std::string(folder) + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const int engine = scenario.find("sdma") != std::string::npos ? 0 :
                       scenario.find("urma") != std::string::npos ? 1 :
                                                                    2;
    if (scenario == "init_sdma_cmo_query") cmo_error = 507018;
    else if (scenario.find("throw") != std::string::npos) throw_engine = engine;
    else fail_engine = engine;
    if (engine == 0) {
        uint64_t addresses[DMA_WORKSPACE_KIND_COUNT]{};
        void *owner = nullptr;
        const auto mask = sdma_workspace_mask(cmo_error != 0);
        const int rc = dma_workspace_provision(mask, addresses, DMA_WORKSPACE_KIND_COUNT, &owner, 6000);
        assert(rc == (cmo_error ? cmo_error : COMM_RECLAMATION_UNCONFIRMED));
        assert(!addresses[DMA_WORKSPACE_SDMA] && owner && live[0] == 1);
        comm_bind_sdma_workspace(h, owner);
        assert(!h->sdma_workspace.addr && !h->sdma_workspace.size);
        assert(dma_workspace_release(owner) == COMM_RECLAMATION_UNCONFIRMED);
        assert(
            comm_destroy(h) == 0 &&
            mappings.count(static_cast<uint8_t *>(last_workspace[0]) - kA5SdmaPrefixBytes) == 1 && live[0] == 1
        );
        std::filesystem::remove_all(folder);
        return;
    }
    fail_rollback_free = true;
    const uint32_t ranks[] = {0};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    assert(
        comm_alloc_domain_windows(h, 1, ranks, 1, 0, 4096, 1U << engine, &ctx, &base, &size) ==
        COMM_INITIALIZATION_ABORT_REQUIRED
    );
    assert(ctx == 0 && base == 0 && size == 0);
    // URMA and RDMA retain the manager with the domain until the coordinated abort.
    assert(live[engine] == 1);
    assert(comm_abort_domain_windows(h, 1, 1, 0) == COMM_RECLAMATION_UNCONFIRMED);
    assert(h->cleanup_failed && rollback_free_attempts == 1);
    void *workspace = last_workspace[engine];
    assert(workspace != nullptr && mappings.count(workspace) == 1 && live[engine] == 0);
    {
        const auto &allocation = *h->domain_allocations.at(1);
        if (engine == 1) assert(allocation.urma_workspace_addr == workspace);
        else assert(allocation.rdma_workspace_addr == workspace);
    }
    assert(comm_abort_domain_windows(h, 1, 1, 0) == COMM_RECLAMATION_UNCONFIRMED);
    assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
    assert(rollback_free_attempts == 1 && mappings.count(workspace) == 1);
    std::filesystem::remove_all(folder);
}

static void test_init_partial_failure(const std::string &scenario) {
    using namespace workspace_fixture;
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);
    char folder[] = "/tmp/simpler-workspace-partial-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 1;
    h->rootinfo_path = std::string(folder) + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const uint32_t ranks[] = {0};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;

    if (scenario == "init_rdma_dbcos_fail") {
        // Init succeeds; the dbCos device-to-host read fails.
        fail_dbcos_read = true;
        fail_rollback_free = true;
        rollback_free_engine = 2;
        assert(
            comm_alloc_domain_windows(h, 1, ranks, 1, 0, 4096, 1U << 2, &ctx, &base, &size) ==
            COMM_INITIALIZATION_ABORT_REQUIRED
        );
        assert(ctx == 0 && base == 0 && size == 0);
        assert(live[2] == 1 && rollback_free_attempts == 0);
        const auto &allocation = *h->domain_allocations.at(1);
        assert(allocation.rdma_workspace_addr != nullptr && mappings.count(allocation.rdma_workspace_addr) == 1);
        assert(comm_abort_domain_windows(h, 1, 1, 0) == COMM_RECLAMATION_UNCONFIRMED);
        assert(live[2] == 0 && rollback_free_attempts == 1);
        assert(mappings.count(allocation.rdma_workspace_addr) == 1);
    } else {
        assert(scenario == "init_urma_alloc_fail");
        // Device allocation succeeds; the host manager allocation fails.
        pto::comm::urma::UrmaWorkspaceManager::fail_alloc = true;
        assert(
            comm_alloc_domain_windows(h, 1, ranks, 1, 0, 4096, 1U << 1, &ctx, &base, &size) ==
            COMM_INITIALIZATION_ABORT_REQUIRED
        );
        assert(ctx == 0 && base == 0 && size == 0);
        assert(live[1] == 0 && rollback_free_attempts == 0);
        const auto &allocation = *h->domain_allocations.at(1);
        void *workspace = allocation.urma_workspace_addr;
        assert(workspace != nullptr && mappings.count(workspace) == 1);
        assert(comm_abort_domain_windows(h, 1, 1, 0) == 0);
        assert(mappings.empty() && h->domain_allocations.empty());
    }
    std::filesystem::remove_all(folder);
}

struct HostPeerBacking {
    std::string name;
    size_t size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void *cpu = nullptr;

    HostPeerBacking(CommHandle h, uint64_t id, uint32_t rank) {
        name = "host_peer_" + std::to_string(getpid()) + "_" + std::to_string(id) + "_" + std::to_string(rank);
        const int fd = shm_open(("/" + name).c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        assert(fd >= 0 && ftruncate(fd, static_cast<off_t>(size)) == 0);
        cpu = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        assert(cpu != MAP_FAILED);
        static_cast<uint32_t *>(cpu)[7] = 0x76543210;
        const auto payload = std::to_string(rank) + " " + std::to_string(size) + " " + name;
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "host_window"), rank),
                payload.c_str()
            )
        );
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "host_mapped"), rank)
            )
        );
    }

    ~HostPeerBacking() {
        const int fd = shm_open(("/" + name).c_str(), O_RDWR, 0);
        assert(fd >= 0);
        close(fd);
        assert(static_cast<const uint32_t *>(cpu)[7] == 0x76543210);
        assert(munmap(cpu, size) == 0 && shm_unlink(("/" + name).c_str()) == 0);
    }
};

static void test_host_domain(const std::string &scenario) {
    using namespace workspace_fixture;
    char folder[] = "/tmp/simpler-host-domain-XXXXXX";
    assert(mkdtemp(folder));
    auto h = std::make_unique<CommHandle_>();
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = std::string(folder) + "/root";
    h->run_token = 2;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const std::string name = "simpler_host_" + std::to_string(getpid());
    const std::string path = "/" + name;
    const uint32_t ranks[] = {0, 1};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    const bool peer_mte = scenario == "host_peer_register" || scenario == "host_peer_pointer" ||
                          scenario == "host_unregister" || scenario == "host_local_unregister" ||
                          scenario == "host_unregister_abort" || scenario == "host_unregister_destroy";
    const uint32_t mask = scenario == "host_local" || peer_mte ? 0 : 2;
    const size_t rank_count = scenario == "host_local" ? 1 : 2;
    const bool aiv_preflight_failed = scenario == "host_aiv_preflight_failed";
    const bool peer_prepare_failed = scenario == "host_peer_prepare_failed";
    if (aiv_preflight_failed || peer_prepare_failed) {
        auto peer = std::make_unique<CommHandle_>();
        peer->rank = 1;
        peer->nranks = h->nranks;
        peer->rootinfo_path = h->rootinfo_path;
        peer->run_token = h->run_token;
        peer->hccl_comm = h->hccl_comm;
        const auto aiv_count = device_aiv_count;
        const auto failed_name = name + "_failed";
        if (aiv_preflight_failed) device_aiv_count = 0;
        fail_host_register = peer_prepare_failed;
        const int failed_rc =
            comm_alloc_host_domain_windows(h.get(), 1, ranks, 2, 0, 64, mask, failed_name.c_str(), &ctx, &base, &size);
        assert(
            aiv_preflight_failed ? failed_rc == COMM_DOMAIN_URMA_CONFIG_INVALID :
                                   failed_rc == COMM_INITIALIZATION_ABORT_REQUIRED
        );
        assert(h->domain_allocations.size() == static_cast<size_t>(peer_prepare_failed) && registered_hosts.empty());
        const auto failed = domain_barrier_tag(1, "host_failed");
        assert(std::filesystem::is_regular_file(barrier_marker_path(h->rootinfo_path, h->run_token, failed, 0)));

        device_aiv_count = aiv_count;
        fail_host_register = false;
        assert(
            comm_alloc_host_domain_windows(peer.get(), 1, ranks, 2, 1, 64, mask, name.c_str(), &ctx, &base, &size) ==
            COMM_INITIALIZATION_ABORT_REQUIRED
        );
        assert(subcomm_creates == 0 && ctx == 0 && base == 0 && peer->domain_allocations.count(1) == 1);
        assert(peer->domain_allocations.at(1)->host_registered);
        if (peer_prepare_failed) assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
        assert(comm_abort_domain_windows(peer.get(), 1, 2, 1) == 0);
        assert(h->domain_allocations.empty() && peer->domain_allocations.empty());
        assert(mappings.empty() && registered_hosts.empty());
        assert(shm_open(("/" + failed_name).c_str(), O_RDWR, 0) < 0 && errno == ENOENT);
        assert(shm_open(path.c_str(), O_RDWR, 0) < 0 && errno == ENOENT);

        const auto ready = domain_barrier_tag(2, "host_ready");
        assert(file_marker_handshake::publish_marker(barrier_marker_path(h->rootinfo_path, h->run_token, ready, 0)));
        assert(
            comm_alloc_host_domain_windows(peer.get(), 2, ranks, 2, 1, 64, mask, name.c_str(), &ctx, &base, &size) == 0
        );
        assert(subcomm_creates == 1 && ctx != 0 && base != 0);
        const auto release = domain_barrier_tag(2, "release");
        assert(file_marker_handshake::publish_marker(barrier_marker_path(h->rootinfo_path, h->run_token, release, 0)));
        const auto release_vote = domain_barrier_tag(2, "release_vote_0");
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, release_vote, 0), "R"
            )
        );
        assert(comm_release_domain_windows(peer.get(), 2, 2, 1) == 0);
        assert(peer->domain_allocations.empty() && mappings.empty() && registered_hosts.empty());
        std::filesystem::remove_all(folder);
        return;
    }
    uint64_t device_context = 0;
    if (scenario == "host_coexist") {
        assert(domain_write_announce(h->rootinfo_path, 0, 1, h->run_token, getpid(), 1, 42));
        for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
            std::ofstream marker(barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(0, phase), 1));
            marker << "1";
        }
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(0, "release_vote_0"), 1), "R"
            )
        );
        assert(comm_alloc_domain_windows(h.get(), 0, ranks, 2, 0, 4096, 2, &device_context, &base, &size) == 0);
        base = size = 0;
        assert(live[1] == 1);
    }
    fail_host_register = scenario == "host_register";
    fail_host_pointer = scenario == "host_pointer";
    fail_host_register_call = scenario == "host_peer_register" ? 2 : 0;
    fail_host_pointer_call = scenario == "host_peer_pointer" ? 2 : 0;
    const bool abort = scenario == "host_unregister_abort";
    const bool destroy = scenario == "host_unregister_destroy";
    const bool local_unregister = scenario == "host_local_unregister";
    fail_host_unregister = scenario == "host_unregister" || local_unregister || abort || destroy;
    fail_context_upload = scenario == "host_context";
    fail_engine = scenario == "host_workspace" ? 1 : -1;
    if (scenario == "host_collision") {
        const int existing = shm_open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        assert(existing >= 0);
        assert(ftruncate(existing, 8192) == 0);
        close(existing);
    }
    if (scenario == "host_invalid") {
        for (const char *bad :
             {"", "/already_absolute", "with/slash", "with space", "abcdefghijklmnopqrstuvwxyz0123456789"}) {
            assert(comm_alloc_host_domain_windows(h.get(), 1, ranks, 2, 0, 64, 2, bad, &ctx, &base, &size) != 0);
            assert(h->domain_allocations.empty());
        }
        for (uint32_t unsupported : {1U, 3U, 4U}) {
            assert(
                comm_alloc_host_domain_windows(
                    h.get(), 1, ranks, 2, 0, 64, unsupported, name.c_str(), &ctx, &base, &size
                ) == COMM_DOMAIN_WORKSPACE_UNSUPPORTED
            );
            assert(h->domain_allocations.empty());
        }
        std::filesystem::remove_all(folder);
        return;
    }
    const bool configured = scenario == "host_urma_config";
    unsupported_host_udma =
        scenario == "host_urma_unsupported" || scenario == "host_register" || scenario == "host_workspace";
    const bool ready_publish_failed = scenario == "host_ready_publish_failed";
    if (ready_publish_failed) {
        const auto tag = domain_barrier_tag(1, "host_ready");
        const auto marker = barrier_marker_path(h->rootinfo_path, h->run_token, tag, 0);
        assert(std::filesystem::create_directory(marker + ".tmp"));
    }
    if (mask != 0) {
        const auto tag = domain_barrier_tag(1, "host_ready");
        const auto marker = barrier_marker_path(h->rootinfo_path, h->run_token, tag, 1);
        assert(file_marker_handshake::publish_marker(marker));
    }
    const CommWorkspaceConfig config{2, 512, COMM_CCU_MODE_SCHED, 1, 0, {}};
    std::unique_ptr<HostPeerBacking> peer_backing;
    if (peer_mte) peer_backing = std::make_unique<HostPeerBacking>(h.get(), 1, 1);
    const int rc = comm_alloc_host_domain_windows(
        h.get(), 1, ranks, rank_count, 0, 64, mask, name.c_str(), &ctx, &base, &size, configured ? &config : nullptr
    );
    if (configured) {
        assert(sized_jetties == 2 && initialized_jetties == 2 && initialized_sq_depth == 512);
        assert(sized_aivs == device_aiv_count && initialized_aivs == device_aiv_count);
    }
    if (scenario == "host_register" || scenario == "host_pointer" || scenario == "host_peer_register" ||
        scenario == "host_peer_pointer" || scenario == "host_workspace" || scenario == "host_context" ||
        scenario == "host_collision" || ready_publish_failed) {
        if (ready_publish_failed) {
            assert(live[1] == 0);
            assert(subcomm_creates == 0);
            const auto tag = domain_barrier_tag(1, "host_failed");
            assert(std::filesystem::exists(barrier_marker_path(h->rootinfo_path, h->run_token, tag, 0)));
        }
        if (peer_mte) assert(live[1] == 0);
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0);
        assert(h->domain_allocations.count(1) == 1);
        assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
        assert(h->domain_allocations.empty() && mappings.empty() && registered_hosts.empty());
        const int probe = shm_open(path.c_str(), O_RDWR, 0);
        if (scenario == "host_collision") {
            assert(probe >= 0);
            struct stat st{};
            assert(fstat(probe, &st) == 0 && st.st_size == 8192);
            close(probe);
            assert(shm_unlink(path.c_str()) == 0);
        } else {
            assert(probe < 0 && errno == ENOENT);
        }
        assert(live[1] == 0 && physical_handles == 0);
        std::filesystem::remove_all(folder);
        return;
    }
    assert(rc == 0 && ctx != 0 && base != 0 && size >= 64);
    assert(physical_handles == (device_context != 0 ? 1 : 0));
    assert(peer_import_calls == 0);
    const auto &timings = h->domain_allocations.at(1)->host_alloc_timings;
    assert(timings.local_prep_ms >= 0.0 && timings.local_reg_ms >= 0.0 && timings.upload_ms >= 0.0);
    if (rank_count == 1) {
        // Single-rank Host domains skip peer import and barrier; upload_context must not bleed into peer timings.
        assert(timings.peer_wait_ms == 0.0 && timings.peer_reg_ms == 0.0 && timings.peer_import_ms == 0.0);
        assert(timings.barrier_ms == 0.0 && timings.urma_init_ms == 0.0);
        assert(timings.total_ms + 1e-6 >= timings.local_ms() + timings.upload_ms);
    } else if (mask != 0) {
        assert(timings.peer_wait_ms == 0.0 && timings.peer_reg_ms == 0.0 && timings.peer_import_ms == 0.0);
        assert(timings.barrier_ms >= 0.0 && timings.urma_init_ms >= 0.0);
        assert(
            timings.total_ms + 1e-6 >=
            timings.local_ms() + timings.barrier_ms + timings.urma_init_ms + timings.upload_ms
        );
    }
    const auto *context = reinterpret_cast<const CommContext *>(ctx);
    assert(context->windowsIn[0] == base && context->windowsOut[0] == base);
    if (mask != 0) {
        assert_urma_workspace_allocation(*context);
        for (size_t peer = 1; peer < COMM_MAX_RANK_NUM; ++peer)
            assert(context->windowsIn[peer] == 0);
        assert(registered_hosts.size() == 1);
    }
    assert((context->windowsIn[1] != 0) == peer_mte && context->windowsOut[1] == 0);
    if (peer_mte) {
        assert(registered_hosts.count(reinterpret_cast<void *>(context->windowsIn[1])) == 1);
        assert(reinterpret_cast<void *>(context->windowsIn[1]) != peer_backing->cpu);
        assert(reinterpret_cast<const uint32_t *>(context->windowsIn[1])[7] == 0x76543210);
    }
    assert((comm_workspace<CommWorkspaceKind::URMA>(*context).addr != 0) == (mask != 0));
    const int fd = shm_open(path.c_str(), O_RDWR, 0);
    assert(fd >= 0);
    void *parent = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    assert(parent != MAP_FAILED && parent != reinterpret_cast<void *>(base));
    auto *cpu = static_cast<uint32_t *>(parent);
    auto *device = reinterpret_cast<uint32_t *>(base);
    if (local_unregister) fail_host_unregister_target = device;
    cpu[7] = 0x12345678;
    assert(device[7] == 0x12345678);
    device[9] = 0x98765432;
    assert(cpu[9] == 0x98765432);
    for (const auto *phase : {"release", "release_consumed"}) {
        std::ofstream marker(barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, phase), 1));
        marker << "1";
    }
    assert(
        file_marker_handshake::publish_marker(
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "release_vote_0"), 1), "R"
        )
    );
    if (fail_host_unregister) {
        assert(file_marker_handshake::publish_failure(file_marker_handshake::failure_path(h->rootinfo_path, 1)));
        if (destroy) {
            for (const char *tag : {"destroy", "destroy_departed"}) {
                assert(
                    file_marker_handshake::publish_marker(barrier_marker_path(h->rootinfo_path, h->run_token, tag, 1))
                );
            }
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, "destroy_vote_0", 1), "R"
                )
            );
        }
        const int cleanup_rc = destroy ? comm_destroy(h.get()) :
                               abort   ? comm_abort_domain_windows(h.get(), 1, 2, 0) :
                                         comm_release_domain_windows(h.get(), 1, 2, 0);
        assert(cleanup_rc == COMM_RECLAMATION_UNCONFIRMED && !fail_host_unregister);
        assert(std::filesystem::is_regular_file(file_marker_handshake::failure_path(h->rootinfo_path, h->run_token)));

        auto peer = std::make_unique<CommHandle_>();
        peer->rank = 1;
        peer->nranks = h->nranks;
        peer->rootinfo_path = h->rootinfo_path;
        peer->run_token = h->run_token;
        peer->hccl_comm = h->hccl_comm;
        assert(comm_destroy(peer.get()) == COMM_RECLAMATION_UNCONFIRMED);
        assert(peer->hccl_comm != nullptr);

        assert(h->cleanup_failed && h->domain_allocations.at(1)->host_registered);
        assert(registered_hosts.size() == (local_unregister ? 1 : 2) && cpu[7] == 0x12345678);
        const int retained = shm_open(path.c_str(), O_RDWR, 0);
        assert(retained >= 0);
        close(retained);
        assert(comm_release_domain_windows(h.get(), 1, 2, 0) == COMM_RECLAMATION_UNCONFIRMED);
        assert(shm_unlink(path.c_str()) == 0);
    } else {
        assert(comm_release_domain_windows(h.get(), 1, rank_count, 0) == 0);
        assert(registered_hosts.empty());
        if (device_context != 0) {
            assert(h->domain_allocations.size() == 1 && live[1] == 1);
            const auto *device_view = reinterpret_cast<const CommContext *>(device_context);
            assert(device_view->windowsIn[0] != 0 && device_view->windowsIn[1] == 0);
            assert(comm_workspace<CommWorkspaceKind::URMA>(*device_view).addr != 0);
            assert(comm_release_domain_windows(h.get(), 0, 2, 0) == 0);
        }
        assert(h->domain_allocations.empty() && mappings.empty() && physical_handles == 0);
        assert(shm_open(path.c_str(), O_RDWR, 0) < 0 && errno == ENOENT);
        // An exported CPU mapping retains the POSIX backing after native ownership ends.
        assert(cpu[7] == 0x12345678 && cpu[9] == 0x98765432);
    }
    assert(munmap(parent, size) == 0);
    std::filesystem::remove_all(folder);
}

static void test_host_mte_domain(const std::string &scenario) {
    using namespace workspace_fixture;
    char folder[] = "/tmp/simpler-host-mte-XXXXXX";
    assert(mkdtemp(folder));
    auto h = std::make_unique<CommHandle_>();
    h->rank = 2;
    h->nranks = 3;
    h->rootinfo_path = std::string(folder) + "/root";
    h->run_token = 7;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const uint32_t ranks[] = {2, 0};
    const size_t size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const std::string prefix = "mte_" + std::to_string(getpid());
    unsupported_host_udma = true;

    struct PeerBacking {
        std::string name;
        void *cpu;
    };
    std::vector<PeerBacking> peers;
    auto prepare_peer = [&](uint64_t id) {
        const auto name = prefix + "_peer_" + std::to_string(id);
        const int fd = shm_open(("/" + name).c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        assert(fd >= 0 && ftruncate(fd, static_cast<off_t>(size)) == 0);
        void *cpu = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        assert(cpu != MAP_FAILED);
        static_cast<uint32_t *>(cpu)[32] = static_cast<uint32_t>(1000 + id);
        peers.push_back({name, cpu});
        const auto path = barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "host_window"), 1);
        const uint32_t peer_rank = scenario == "host_mte_rank" ? 1 : ranks[1];
        const size_t peer_size = scenario == "host_mte_size" ? size * 2 : size;
        const auto peer_name = scenario == "host_mte_missing" ? name + "_absent" : name;
        const auto payload = std::to_string(peer_rank) + " " + std::to_string(peer_size) + " " + peer_name;
        assert(file_marker_handshake::publish_marker(path, payload.c_str()));
        for (const auto *phase : {"host_mapped", "release", "release_consumed"})
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), 1)
                )
            );
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "release_vote_0"), 1), "R"
            )
        );
    };
    auto allocate = [&](uint64_t id, uint64_t &context) {
        prepare_peer(id);
        const auto name = prefix + "_local_" + std::to_string(id);
        uint64_t base = 0;
        size_t actual_size = 0;
        const int rc = comm_alloc_host_domain_windows(
            h.get(), id, ranks, 2, 0, 256, 0, name.c_str(), &context, &base, &actual_size
        );
        if (rc == 0) {
            assert_domain_allocation_views(h.get(), id, context, base, actual_size);
            assert(base != 0 && actual_size == size);
            const auto &ctx = *reinterpret_cast<const CommContext *>(context);
            assert(ctx.rankId == 0 && ctx.rankNum == 2 && ctx.winSize == size);
            assert(ctx.windowsIn[0] == base && ctx.windowsOut[0] == base);
            assert(ctx.windowsIn[1] != 0 && ctx.windowsOut[1] == 0);
            assert(registered_hosts.count(reinterpret_cast<void *>(ctx.windowsIn[1])) == 1);
            assert(reinterpret_cast<void *>(ctx.windowsIn[1]) != peers.back().cpu);
            for (const auto &workspace : ctx.workspaces)
                assert(workspace.addr == 0 && workspace.size == 0);
            assert(reinterpret_cast<const uint32_t *>(ctx.windowsIn[1])[32] == 1000 + id);
        } else {
            assert(context == 0 && base == 0 && actual_size == 0);
        }
        assert(started[0] == 0 && started[1] == 0 && started[2] == 0 && subcomm_creates == 0);
        return rc;
    };

    const bool fail_register = scenario == "host_mte_register" || scenario == "host_mte_throw";
    fail_host_register_call = fail_register ? 2 : 0;
    throw_host_register = scenario == "host_mte_throw";
    fail_host_pointer_call = scenario == "host_mte_pointer" ? 2 : 0;
    fail_context_upload = scenario == "host_mte_context";
    uint64_t context = 0;
    const int rc = allocate(1, context);
    if (scenario == "host_mte" || scenario == "host_mte_unregister") {
        assert(rc == 0 && registered_hosts.size() == 2);
        const auto &first = *reinterpret_cast<const CommContext *>(context);
        auto *first_peer = reinterpret_cast<const uint32_t *>(first.windowsIn[1]);
        uint64_t second_context = 0;
        assert(allocate(2, second_context) == 0 && registered_hosts.size() == 4);
        const auto &second = *reinterpret_cast<const CommContext *>(second_context);
        assert(first.windowsIn[0] != second.windowsIn[0] && first.windowsIn[1] != second.windowsIn[1]);
        static_cast<uint32_t *>(peers[0].cpu)[32] = 4321;
        assert(first_peer[32] == 4321 && reinterpret_cast<const uint32_t *>(second.windowsIn[1])[32] == 1002);
        assert(comm_release_domain_windows(h.get(), 2, 2, 0) == 0);
        assert(registered_hosts.size() == 2 && first_peer[32] == 4321);
        if (scenario == "host_mte_unregister") {
            fail_host_unregister = true;
            assert(comm_release_domain_windows(h.get(), 1, 2, 0) == COMM_RECLAMATION_UNCONFIRMED);
            assert(h->cleanup_failed && registered_hosts.size() == 2 && first_peer[32] == 4321);
            assert(comm_release_domain_windows(h.get(), 1, 2, 0) == COMM_RECLAMATION_UNCONFIRMED);
            assert(registered_hosts.size() == 2);
            assert(shm_unlink(("/" + prefix + "_local_1").c_str()) == 0);
        } else {
            assert(comm_release_domain_windows(h.get(), 1, 2, 0) == 0);
            assert(registered_hosts.empty() && mappings.empty() && h->domain_allocations.empty());
        }
    } else {
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(h->domain_allocations.count(1) == 1);
        assert(
            std::filesystem::exists(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "host_failed"), 0)
            )
        );
        assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
        assert(registered_hosts.empty() && mappings.empty() && h->domain_allocations.empty());
        assert(shm_open(("/" + prefix + "_local_1").c_str(), O_RDWR, 0) < 0 && errno == ENOENT);
    }
    if (scenario != "host_mte_unregister") {
        for (void *address : host_registration_addresses) {
            unsigned char residency = 0;
            assert(mincore(address, size, &residency) < 0 && errno == ENOMEM);
        }
    }
    for (const auto &peer : peers) {
        const int fd = shm_open(("/" + peer.name).c_str(), O_RDWR, 0);
        assert(fd >= 0);
        close(fd);
        assert(static_cast<const uint32_t *>(peer.cpu)[32] != 0);
        assert(munmap(peer.cpu, size) == 0 && shm_unlink(("/" + peer.name).c_str()) == 0);
    }
    std::filesystem::remove_all(folder);
}

static void test_host_mte_ring_domain(const std::string &scenario) {
    using namespace workspace_fixture;
    const char *tmp_dir = std::getenv("TMPDIR");
    std::string tmpl =
        std::string(tmp_dir != nullptr && tmp_dir[0] != '\0' ? tmp_dir : "/tmp") + "/simpler-host-mte-ring-XXXXXX";
    std::vector<char> folder_buf(tmpl.begin(), tmpl.end());
    folder_buf.push_back('\0');
    assert(mkdtemp(folder_buf.data()) != nullptr);
    const std::string folder(folder_buf.data());

    // 4-rank reordered subset with non-zero domain_rank = 2 (base rank = ranks[2] = 3).
    // Expected ring-staggered peer order: (2+1)%4=3, (2+2)%4=0, (2+3)%4=1 (distinct from 0, 1, 3).
    auto h = std::make_unique<CommHandle_>();
    h->rank = 3;
    h->nranks = 5;
    h->rootinfo_path = folder + "/root";
    h->run_token = 11;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    const uint32_t ranks[4] = {4, 1, 3, 0};
    constexpr uint32_t kDomainRank = 2;
    constexpr size_t kRankCount = 4;
    constexpr uint32_t kPeerTagBase = 0x50454552U;
    const size_t size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const std::string prefix = "mte_ring_" + std::to_string(getpid());
    unsupported_host_udma = true;
    h->host_nohugepage_min_bytes_for_test = size;

    struct AdviseRecord {
        uint32_t tag;
        size_t len;
        int advice;
    };
    std::vector<AdviseRecord> advise_records;
    const bool fail_nohugepage = scenario == "host_mte_ring_nohugepage_fail";
    if (fail_nohugepage) {
        h->host_madvise_for_test = [&](void *addr, size_t len, int advice) {
            advise_records.push_back({static_cast<const uint32_t *>(addr)[0], len, advice});
            errno = EINVAL;
            return -1;
        };
    }

    struct PeerBacking {
        uint32_t domain_rank;
        std::string name;
        void *cpu;
    };
    std::vector<PeerBacking> peers;
    std::unordered_map<uint32_t, void *> peer_cpu;
    for (uint32_t peer = 0; peer < kRankCount; ++peer) {
        if (peer == kDomainRank) continue;
        const auto name = prefix + "_peer_" + std::to_string(peer);
        const int fd = shm_open(("/" + name).c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        assert(fd >= 0 && ftruncate(fd, static_cast<off_t>(size)) == 0);
        void *cpu = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        assert(cpu != MAP_FAILED);
        auto *words = static_cast<uint32_t *>(cpu);
        words[0] = kPeerTagBase + peer;
        words[32] = 0x1000U + peer;
        peers.push_back({peer, name, cpu});
        peer_cpu.emplace(peer, cpu);

        const auto announce =
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "host_window"), peer);
        const auto payload = std::to_string(ranks[peer]) + " " + std::to_string(size) + " " + name;
        assert(file_marker_handshake::publish_marker(announce, payload.c_str()));
        for (const auto *phase : {"host_mapped", "release", "release_consumed"}) {
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, phase), peer)
                )
            );
        }
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "release_vote_0"), peer), "R"
            )
        );
    }

    const bool mid_fail = scenario == "host_mte_ring_midfail";
    // Call 1: local, call 2: peer 3 (step 1), call 3: peer 0 (step 2 -> injected failure), peer 1 skipped.
    fail_host_register_call = mid_fail ? 3 : 0;
    const auto local_name = prefix + "_local";
    uint64_t context = 0;
    uint64_t base = 0;
    size_t actual_size = 0;
    const int rc = comm_alloc_host_domain_windows(
        h.get(), 1, ranks, kRankCount, kDomainRank, 256, 0, local_name.c_str(), &context, &base, &actual_size
    );
    assert(started[0] == 0 && started[1] == 0 && started[2] == 0 && subcomm_creates == 0);

    if (mid_fail) {
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(context == 0 && base == 0 && actual_size == 0);
        const std::vector<uint32_t> expected_partial = {0U, kPeerTagBase + 3, kPeerTagBase + 0};
        assert(host_registered_tags == expected_partial);
        assert(registered_hosts.size() == 2);
        assert(h->domain_allocations.count(1) == 1);
        assert(
            std::filesystem::exists(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "host_failed"), 0)
            )
        );
        assert(comm_abort_domain_windows(h.get(), 1, kRankCount, kDomainRank) == 0);
        assert(registered_hosts.empty() && mappings.empty() && h->domain_allocations.empty());
        assert(shm_open(("/" + local_name).c_str(), O_RDWR, 0) < 0 && errno == ENOENT);
    } else {
        assert(rc == 0 && context != 0 && base != 0 && actual_size == size);
        const std::vector<uint32_t> expected_order = {0U, kPeerTagBase + 3, kPeerTagBase + 0, kPeerTagBase + 1};
        assert(host_registered_tags == expected_order);
        assert(registered_hosts.size() == kRankCount);
#if defined(MADV_NOHUGEPAGE)
        if (fail_nohugepage) {
            assert(advise_records.size() == kRankCount);
            for (size_t i = 0; i < kRankCount; ++i) {
                assert(advise_records[i].tag == expected_order[i]);
                assert(advise_records[i].len == size);
                assert(advise_records[i].advice == MADV_NOHUGEPAGE);
            }
        }
#endif
        assert_domain_allocation_views(h.get(), 1, context, base, actual_size);
        const auto &ctx = *reinterpret_cast<const CommContext *>(context);
        assert(ctx.rankId == kDomainRank && ctx.rankNum == kRankCount && ctx.winSize == size);
        assert(ctx.windowsIn[kDomainRank] == base && ctx.windowsOut[kDomainRank] == base);
        std::unordered_set<uint64_t> unique_windows{ctx.windowsIn[kDomainRank]};
        for (uint32_t peer = 0; peer < kRankCount; ++peer) {
            if (peer == kDomainRank) continue;
            assert(ctx.windowsIn[peer] != 0 && ctx.windowsOut[peer] == 0);
            assert(unique_windows.insert(ctx.windowsIn[peer]).second);
            auto *mapped = reinterpret_cast<const uint32_t *>(ctx.windowsIn[peer]);
            assert(registered_hosts.count(reinterpret_cast<void *>(ctx.windowsIn[peer])) == 1);
            assert(reinterpret_cast<void *>(ctx.windowsIn[peer]) != peer_cpu.at(peer));
            assert(mapped[0] == kPeerTagBase + peer);
            assert(mapped[32] == 0x1000U + peer);
            static_cast<uint32_t *>(peer_cpu.at(peer))[33] = 0x2000U + peer;
            assert(mapped[33] == 0x2000U + peer);
        }
        const auto &timings = h->domain_allocations.at(1)->host_alloc_timings;
        assert(timings.urma_init_ms == 0.0);
        assert(timings.local_prep_ms >= 0.0 && timings.local_reg_ms >= 0.0);
        assert(timings.peer_wait_ms >= 0.0 && timings.peer_reg_ms >= 0.0);
        assert(timings.peer_import_ms + 1e-6 >= timings.peer_wait_ms + timings.peer_reg_ms);
        assert(timings.barrier_ms >= 0.0 && timings.upload_ms >= 0.0);
        assert(
            timings.total_ms + 1e-6 >=
            timings.local_ms() + timings.peer_import_ms + timings.barrier_ms + timings.upload_ms
        );

        assert(comm_release_domain_windows(h.get(), 1, kRankCount, kDomainRank) == 0);
        assert(registered_hosts.empty() && mappings.empty() && h->domain_allocations.empty());
        assert(shm_open(("/" + local_name).c_str(), O_RDWR, 0) < 0 && errno == ENOENT);
    }

    for (void *address : host_registration_addresses) {
        unsigned char residency = 0;
        assert(mincore(address, size, &residency) < 0 && errno == ENOMEM);
    }
    for (const auto &peer : peers) {
        const int fd = shm_open(("/" + peer.name).c_str(), O_RDWR, 0);
        assert(fd >= 0);
        close(fd);
        assert(static_cast<const uint32_t *>(peer.cpu)[0] == kPeerTagBase + peer.domain_rank);
        assert(munmap(peer.cpu, size) == 0 && shm_unlink(("/" + peer.name).c_str()) == 0);
    }
    std::filesystem::remove_all(folder);
}

static void test_basic_window() {
    char folder[] = "/tmp/simpler-basic-window-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = std::string(folder) + "/root";
    h->run_token = 3;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);

    // One in-process rank stands in for the peer: its announce file and its
    // half of the P2P barrier are enough for rank 0 to run the local and the
    // imported mapping in comm_alloc_windows.
    assert(ipc_write_announce(h->rootinfo_path, 1, h->run_token, 1, 1, 42));
    assert(
        file_marker_handshake::publish_marker(barrier_marker_path(h->rootinfo_path, h->run_token, "ipc_p2p_ready", 1))
    );

    uint64_t device_ctx = 0;
    assert(comm_alloc_windows(h, 4096, &device_ctx) == 0);
    assert(device_ctx != 0);
    assert(h->host_ctx.rankId == 0 && h->host_ctx.rankNum == 2);
    assert(h->host_ctx.winSize >= 4096);
    assert(h->host_ctx.windowsIn[0] != 0 && h->host_ctx.windowsIn[1] != 0);
    assert(explicit_access_calls == 0);

    // No peer process exists to join comm_destroy's teardown handshake.
    h->nranks = 1;
    assert(comm_destroy(h) == 0);
    std::filesystem::remove_all(folder);
}

#ifdef SIMPLER_TEST_CCU_BACKEND
#include "comm_ccu_failure.h"
#endif

static void test_barrier_completion(const std::string &scenario) {
    CommHandle_ handle{};
    handle.hccl_comm = reinterpret_cast<HcclComm>(0x404);
    handle.stream = reinterpret_cast<aclrtStream>(0x303);
    barrier_switch_context = scenario != "barrier_same_context";
    barrier_get_context_rc = scenario == "barrier_context_error" ? ACL_ERROR_FAILURE : 0;
    barrier_restore_context_rc = scenario == "barrier_restore_error" ? ACL_ERROR_FAILURE : 0;
    barrier_submit_rc = scenario == "barrier_submit_error" ? HCCL_E_INTERNAL : 0;
    barrier_sync_rc = scenario == "barrier_sync_error" ? ACL_ERROR_FAILURE : 0;
    const int rc = comm_barrier(&handle);
    if (barrier_get_context_rc != 0) {
        assert(rc == barrier_get_context_rc && barrier_submit_calls == 0 && barrier_sync_calls == 0);
        assert(!handle.cleanup_failed);
        return;
    }
    if (barrier_restore_context_rc != 0) {
        assert(rc == barrier_restore_context_rc && barrier_sync_calls == 0 && handle.cleanup_failed);
        assert(comm_destroy(&handle) == COMM_RECLAMATION_UNCONFIRMED);
        assert(comm_barrier(&handle) == COMM_RECLAMATION_UNCONFIRMED && barrier_submit_calls == 1);
        return;
    }
    assert(barrier_context == barrier_caller_context);
    if (barrier_submit_rc != 0) {
        assert(rc == barrier_submit_rc && barrier_sync_calls == 0);
    } else if (barrier_sync_rc != 0) {
        assert(rc == barrier_sync_rc && barrier_pending && barrier_sync_calls == 1);
        assert(handle.cleanup_failed);
        assert(comm_destroy(&handle) == COMM_RECLAMATION_UNCONFIRMED);
        assert(comm_barrier(&handle) == COMM_RECLAMATION_UNCONFIRMED && barrier_submit_calls == 1);
    } else {
        assert(rc == 0 && !barrier_pending && barrier_sync_calls == 1);
        assert(!handle.cleanup_failed);
    }
}

static void reset_vmm_tracking() {
    granularity_attrs.clear();
    physical_mem_attrs.clear();
    physical_sizes.clear();
    reserve_page_types.clear();
    reserve_sizes.clear();
    granularity_calls = 0;
    malloc_physical_calls = 0;
    reserve_mem_calls = 0;
    map_mem_calls = 0;
    pointer_attr_calls = 0;
    export_calls = 0;
    memset_calls = 0;
    last_memset_bytes = 0;
    unmap_calls = 0;
    release_va_calls = 0;
    free_physical_calls = 0;
    override_granularity = false;
    forced_granularity = 0;
    granularity_rc = ACL_SUCCESS;
    fail_local_malloc_physical = false;
    fail_local_reserve = false;
    fail_local_map = false;
    pointer_attr_rc = ACL_SUCCESS;
    override_pointer_page_size = false;
    forced_pointer_page_size = 0;
    peer_access_status_zero = false;
    peer_status_polls = 0;
    on_peer_access_status = nullptr;
}

static void publish_peer_ready(CommHandle h, uint64_t id, uint32_t peer_rank, uint64_t shareable_handle = 0) {
    assert(domain_write_announce(h->rootinfo_path, id, peer_rank, h->run_token, getpid(), 1, shareable_handle));
    for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), peer_rank)
            )
        );
    }
    assert(
        file_marker_handshake::publish_marker(
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "release_vote_0"), peer_rank),
            "R"
        )
    );
}

static void test_urma_hugepage(const std::string &scenario) {
    using namespace workspace_fixture;
    char folder[] = "/tmp/simpler-urma-hugepage-XXXXXX";
    assert(mkdtemp(folder));
    auto h = std::make_unique<CommHandle_>();
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = std::string(folder) + "/root";
    h->run_token = 5;
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);
    const uint32_t ranks[] = {0, 1};
    const uint32_t urma = comm_workspace_bit(CommWorkspaceKind::URMA);
    reset_vmm_tracking();
    uint64_t ctx = 0, base = 0;
    size_t size = 0;

    if (scenario == "urma_hugepage_512k" || scenario == "urma_hugepage_1m" || scenario == "urma_hugepage_2m" ||
        scenario == "urma_hugepage_2m_plus_1") {
        const size_t req_bytes = scenario == "urma_hugepage_512k" ? (512ULL * 1024) :
                                 scenario == "urma_hugepage_1m"   ? (1024ULL * 1024) :
                                 scenario == "urma_hugepage_2m"   ? kHugePageBytes :
                                                                    (kHugePageBytes + 1);
        const size_t expected_aligned = scenario == "urma_hugepage_2m_plus_1" ? (2 * kHugePageBytes) : kHugePageBytes;
        publish_peer_ready(h.get(), 1, 1);
        assert(comm_alloc_domain_windows(h.get(), 1, ranks, 2, 0, req_bytes, urma, &ctx, &base, &size) == 0);
        assert(size == expected_aligned && base != 0 && ctx != 0);
        const auto *context = reinterpret_cast<const CommContext *>(ctx);
        assert(context->winSize == expected_aligned && context->windowsIn[0] == base && context->windowsIn[1] == 0);
        assert(h->domain_allocations.at(1)->mapping_size == expected_aligned);
        assert(last_memset_bytes == expected_aligned && memset_calls == 1);
        assert(granularity_attrs == std::vector<aclrtMemAttr>({ACL_HBM_MEM_HUGE}));
        assert(physical_mem_attrs == std::vector<aclrtMemAttr>({ACL_HBM_MEM_HUGE}));
        assert(physical_sizes == std::vector<size_t>({expected_aligned}));
        assert(reserve_page_types == std::vector<uint64_t>({HUGE_PAGE_TYPE}));
        assert(reserve_sizes == std::vector<size_t>({expected_aligned}));
        assert(pointer_attr_calls == 1 && peer_import_calls == 0 && export_calls == 0);
        const auto fail_marker =
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "device_failed"), 0);
        assert(!std::filesystem::exists(fail_marker));
        assert(comm_release_domain_windows(h.get(), 1, 2, 0) == 0);
        assert(mappings.empty() && physical_handles == 0 && !h->cleanup_failed);
        std::filesystem::remove_all(folder);
        return;
    }

    if (scenario == "urma_non_urma_unchanged") {
        void *sdma_owner = provision_worker_sdma(h.get());
        void *sdma_base = reinterpret_cast<void *>(h->sdma_workspace.addr - kA5SdmaPrefixBytes);
        for (uint32_t mask :
             {0u, comm_workspace_bit(CommWorkspaceKind::SDMA), comm_workspace_bit(CommWorkspaceKind::CCU)}) {
            reset_vmm_tracking();
            const uint64_t id = 1 + mask;
            assert(comm_alloc_domain_windows(h.get(), id, ranks, 1, 0, 4096, mask, &ctx, &base, &size) == 0);
            assert(size == kNormalPageBytes);
            assert(granularity_attrs == std::vector<aclrtMemAttr>({ACL_HBM_MEM_NORMAL}));
            assert(physical_mem_attrs == std::vector<aclrtMemAttr>({ACL_HBM_MEM_NORMAL}));
            assert(reserve_page_types == std::vector<uint64_t>({NORMAL_PAGE_TYPE}));
            assert(pointer_attr_calls == 0 && export_calls == 1);
            assert(comm_release_domain_windows(h.get(), id, 1, 0) == 0);
            assert(mappings.size() == 1 && mappings.count(sdma_base) == 1 && physical_handles == 0);
        }
        reset_vmm_tracking();
        assert(
            comm_alloc_domain_windows(
                h.get(), 20, ranks, 1, 0, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA), &ctx, &base, &size
            ) == 0
        );
        assert(
            granularity_calls == 0 && malloc_physical_calls == 0 && reserve_mem_calls == 0 && map_mem_calls == 0 &&
            pointer_attr_calls == 0
        );
        assert(comm_release_domain_windows(h.get(), 20, 1, 0) == 0);
        assert(mappings.size() == 1 && mappings.count(sdma_base) == 1 && physical_handles == 0);
        reset_vmm_tracking();
        const std::string host_name = "simpler_hp_host_" + std::to_string(getpid());
        assert(
            comm_alloc_host_domain_windows(h.get(), 21, ranks, 1, 0, 64, urma, host_name.c_str(), &ctx, &base, &size) ==
            0
        );
        assert(
            granularity_calls == 0 && malloc_physical_calls == 0 && reserve_mem_calls == 0 && map_mem_calls == 0 &&
            pointer_attr_calls == 0
        );
        assert(comm_release_domain_windows(h.get(), 21, 1, 0) == 0);
        assert(
            mappings.size() == 1 && mappings.count(sdma_base) == 1 && registered_hosts.empty() && physical_handles == 0
        );
        h->nranks = 1;
        assert(comm_destroy(h.release()) == 0);
        assert(mappings.size() == 1 && mappings.count(sdma_base) == 1 && physical_handles == 0);
        assert(dma_workspace_release(sdma_owner) == 0);
        assert(mappings.empty() && physical_handles == 0);
        std::filesystem::remove_all(folder);
        return;
    }

    if (scenario == "device_fast_fail_announce" || scenario == "device_fast_fail_barrier" ||
        scenario == "device_fast_fail_peer_status" || scenario == "device_fast_fail_preflight" ||
        scenario == "device_fast_fail_token_isolation") {
        auto peer = std::make_unique<CommHandle_>();
        peer->rank = 1;
        peer->nranks = 2;
        peer->rootinfo_path = h->rootinfo_path;
        peer->run_token = h->run_token;
        peer->hccl_comm = h->hccl_comm;
        const auto fail_marker =
            barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "device_failed"), 0);
        if (scenario == "device_fast_fail_token_isolation") {
            const auto other_token_marker =
                barrier_marker_path(h->rootinfo_path, h->run_token + 1, domain_barrier_tag(1, "device_failed"), 0);
            assert(file_marker_handshake::publish_failure(other_token_marker));
            publish_peer_ready(h.get(), 1, 1);
            assert(comm_alloc_domain_windows(h.get(), 1, ranks, 2, 0, 512ULL * 1024, urma, &ctx, &base, &size) == 0);
            assert(size == kHugePageBytes && !h->cleanup_failed);
            assert(!std::filesystem::exists(fail_marker));
            assert(comm_release_domain_windows(h.get(), 1, 2, 0) == 0);
            assert(std::filesystem::is_regular_file(other_token_marker));
            assert(mappings.empty() && physical_handles == 0);
            std::filesystem::remove_all(folder);
            return;
        }
        if (scenario == "device_fast_fail_peer_status") {
            assert(domain_write_announce(h->rootinfo_path, 1, 0, h->run_token, getpid(), 0, 42));
            peer_access_status_zero = true;
            on_peer_access_status = [&] {
                ++peer_status_polls;
                assert(file_marker_handshake::publish_failure(fail_marker));
            };
            const int rc = comm_alloc_domain_windows(peer.get(), 1, ranks, 2, 1, 4096, 0, &ctx, &base, &size);
            on_peer_access_status = nullptr;
            assert(peer_status_polls == 1);
            assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0 && size == 0);
            assert(subcomm_creates == 0 && !peer->cleanup_failed);
            assert(comm_abort_domain_windows(peer.get(), 1, 2, 1) == 0);
            assert(mappings.empty() && physical_handles == 0 && !peer->cleanup_failed);
            std::filesystem::remove_all(folder);
            return;
        }
        if (scenario == "device_fast_fail_barrier") {
            assert(domain_write_announce(h->rootinfo_path, 1, 0, h->run_token, getpid(), 0, 0));
            const auto peer_p2p_ready =
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "p2p_ready"), 1);
            int rc = 0;
            {
                auto publisher = std::async(std::launch::async, [&] {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
                    const auto waited = file_marker_handshake::wait_for_path(
                        peer_p2p_ready, file_marker_handshake::Stage::ARRIVAL_WAIT, 1, deadline,
                        std::chrono::milliseconds(5)
                    );
                    assert(waited.ok());
                    assert(file_marker_handshake::publish_failure(fail_marker));
                });
                rc = comm_alloc_domain_windows(peer.get(), 1, ranks, 2, 1, 512ULL * 1024, urma, &ctx, &base, &size);
                publisher.get();
            }
            assert(std::filesystem::is_regular_file(peer_p2p_ready));
            assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0 && size == 0);
            assert(subcomm_creates == 0 && !peer->cleanup_failed);
            assert(comm_abort_domain_windows(peer.get(), 1, 2, 1) == 0);
            assert(mappings.empty() && physical_handles == 0 && !peer->cleanup_failed);
            std::filesystem::remove_all(folder);
            return;
        }
        if (scenario == "device_fast_fail_preflight") {
            const uint32_t saved_aivs = device_aiv_count;
            device_aiv_count = 0;
            const int failed_rc =
                comm_alloc_domain_windows(h.get(), 1, ranks, 2, 0, 512ULL * 1024, urma, &ctx, &base, &size);
            assert(failed_rc == COMM_DOMAIN_URMA_CONFIG_INVALID && !h->cleanup_failed);
            assert(std::filesystem::is_regular_file(fail_marker));
            device_aiv_count = saved_aivs;
        } else {
            pointer_attr_rc = ACL_ERROR_FAILURE;
            const int failed_rc =
                comm_alloc_domain_windows(h.get(), 1, ranks, 2, 0, 512ULL * 1024, urma, &ctx, &base, &size);
            assert(failed_rc == COMM_INITIALIZATION_ABORT_REQUIRED && !h->cleanup_failed);
            assert(std::filesystem::is_regular_file(fail_marker));
            pointer_attr_rc = ACL_SUCCESS;
        }
        const int peer_rc =
            comm_alloc_domain_windows(peer.get(), 1, ranks, 2, 1, 512ULL * 1024, urma, &ctx, &base, &size);
        assert(peer_rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0 && size == 0);
        assert(subcomm_creates == 0 && !peer->cleanup_failed);
        if (scenario != "device_fast_fail_preflight") assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
        assert(comm_abort_domain_windows(peer.get(), 1, 2, 1) == 0);
        assert(mappings.empty() && physical_handles == 0 && !h->cleanup_failed && !peer->cleanup_failed);
        publish_peer_ready(peer.get(), 2, 0);
        assert(comm_alloc_domain_windows(peer.get(), 2, ranks, 2, 1, 512ULL * 1024, urma, &ctx, &base, &size) == 0);
        assert(size == kHugePageBytes && subcomm_creates == 1 && !peer->cleanup_failed);
        assert(comm_release_domain_windows(peer.get(), 2, 2, 1) == 0);
        assert(mappings.empty() && physical_handles == 0);
        std::filesystem::remove_all(folder);
        return;
    }

    size_t req_bytes = 512ULL * 1024;
    uint32_t mask = urma;
    bool expect_no_vmm_alloc = false;
    bool expect_malloc_fail = false;
    bool expect_attr_failure = false;
    bool expect_handle_only = false;
    bool expect_va_unmapped = false;
    if (scenario == "urma_hp_gran_zero") {
        override_granularity = true;
        forced_granularity = 0;
        expect_no_vmm_alloc = true;
    } else if (scenario == "urma_hp_gran_4k") {
        override_granularity = true;
        forced_granularity = kNormalPageBytes;
        expect_no_vmm_alloc = true;
    } else if (scenario == "urma_hp_gran_1m") {
        override_granularity = true;
        forced_granularity = 1024ULL * 1024;
        expect_no_vmm_alloc = true;
    } else if (scenario == "urma_hp_gran_error") {
        granularity_rc = ACL_ERROR_FAILURE;
        expect_no_vmm_alloc = true;
    } else if (scenario == "urma_hp_align_overflow") {
        req_bytes = std::numeric_limits<size_t>::max() - 15;
        expect_no_vmm_alloc = true;
    } else if (scenario == "non_urma_gran_zero") {
        mask = 0;
        req_bytes = 4096;
        override_granularity = true;
        forced_granularity = 0;
        expect_no_vmm_alloc = true;
    } else if (scenario == "urma_hp_malloc_physical_fail") {
        fail_local_malloc_physical = true;
        expect_malloc_fail = true;
    } else if (scenario == "urma_hp_reserve_fail") {
        fail_local_reserve = true;
        expect_handle_only = true;
    } else if (scenario == "urma_hp_map_fail") {
        fail_local_map = true;
        expect_va_unmapped = true;
    } else if (scenario == "urma_hp_attr_error") {
        pointer_attr_rc = ACL_ERROR_FAILURE;
        expect_attr_failure = true;
    } else if (scenario == "urma_hp_attr_4k") {
        override_pointer_page_size = true;
        forced_pointer_page_size = static_cast<uint32_t>(kNormalPageBytes);
        expect_attr_failure = true;
    } else if (scenario == "urma_hp_attr_4m") {
        override_pointer_page_size = true;
        forced_pointer_page_size = static_cast<uint32_t>(2 * kHugePageBytes);
        expect_attr_failure = true;
    } else if (scenario == "urma_hp_attr_zero") {
        override_pointer_page_size = true;
        forced_pointer_page_size = 0;
        expect_attr_failure = true;
    } else {
        assert(false && "unknown hugepage scenario");
    }

    const int rc = comm_alloc_domain_windows(h.get(), 1, ranks, 2, 0, req_bytes, mask, &ctx, &base, &size);
    assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0 && size == 0);
    assert(!h->cleanup_failed);
    const auto fail_marker =
        barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(1, "device_failed"), 0);
    assert(std::filesystem::is_regular_file(fail_marker));
    const aclrtMemAttr expected_attr = mask == urma ? ACL_HBM_MEM_HUGE : ACL_HBM_MEM_NORMAL;
    assert(granularity_calls == 1);
    for (const aclrtMemAttr attr : granularity_attrs)
        assert(attr == expected_attr);
    for (const aclrtMemAttr attr : physical_mem_attrs)
        assert(attr == expected_attr);
    for (const uint64_t pt : reserve_page_types)
        assert(pt == (mask == urma ? HUGE_PAGE_TYPE : NORMAL_PAGE_TYPE));
    const auto &alloc = *h->domain_allocations.at(1);
    if (expect_no_vmm_alloc) {
        assert(
            malloc_physical_calls == 0 && reserve_mem_calls == 0 && map_mem_calls == 0 && pointer_attr_calls == 0 &&
            memset_calls == 0
        );
        assert(alloc.own_handle == nullptr && alloc.local_buf == nullptr && !alloc.local_mapped);
        assert(!std::filesystem::exists(domain_announce_path(h->rootinfo_path, 1, 0, h->run_token)));
    }
    if (expect_malloc_fail) {
        assert(
            malloc_physical_calls == 1 && reserve_mem_calls == 0 && map_mem_calls == 0 && pointer_attr_calls == 0 &&
            memset_calls == 0
        );
        assert(alloc.own_handle == nullptr && alloc.local_buf == nullptr && !alloc.local_mapped);
        assert(!std::filesystem::exists(domain_announce_path(h->rootinfo_path, 1, 0, h->run_token)));
    }
    if (expect_handle_only) {
        assert(
            malloc_physical_calls == 1 && reserve_mem_calls == 1 && map_mem_calls == 0 && pointer_attr_calls == 0 &&
            memset_calls == 0
        );
        assert(alloc.own_handle != nullptr && alloc.local_buf == nullptr && !alloc.local_mapped);
        assert(free_physical_calls == 0);
    }
    if (expect_va_unmapped) {
        assert(
            malloc_physical_calls == 1 && reserve_mem_calls == 1 && map_mem_calls == 1 && pointer_attr_calls == 0 &&
            memset_calls == 0
        );
        assert(alloc.own_handle != nullptr && alloc.local_buf != nullptr && !alloc.local_mapped);
        assert(unmap_calls == 0 && release_va_calls == 0 && free_physical_calls == 0);
    }
    if (expect_attr_failure) {
        assert(alloc.own_handle != nullptr && alloc.local_buf != nullptr && alloc.local_mapped);
        assert(unmap_calls == 0 && release_va_calls == 0 && free_physical_calls == 0);
        assert(memset_calls == 0 && pointer_attr_calls == 1);
        assert(!std::filesystem::exists(domain_announce_path(h->rootinfo_path, 1, 0, h->run_token)));
    }
    assert(comm_abort_domain_windows(h.get(), 1, 2, 0) == 0);
    if (expect_handle_only) assert(free_physical_calls == 1);
    if (expect_va_unmapped) assert(unmap_calls == 0 && release_va_calls == 1 && free_physical_calls == 1);
    if (expect_attr_failure) assert(unmap_calls == 1 && release_va_calls == 1 && free_physical_calls == 1);
    assert(h->domain_allocations.empty() && mappings.empty() && physical_handles == 0 && !h->cleanup_failed);
    std::filesystem::remove_all(folder);
}

extern "C" aclError aclrtGetDeviceInfo(uint32_t, aclrtDevAttr attr, int64_t *out) {
    assert(attr == ACL_DEV_ATTR_SUPER_POD_ID);
    *out = 2;
    return ACL_SUCCESS;
}

extern "C" aclError
aclrtMemExportToShareableHandleV2(aclrtDrvMemHandle, uint64_t, aclrtMemSharedHandleType, void *out) {
    std::memset(out, 4, sizeof(aclrtMemFabricHandle));
    return ACL_SUCCESS;
}

extern "C" aclError
aclrtMemImportFromShareableHandleV2(void *, aclrtMemSharedHandleType, uint64_t, aclrtDrvMemHandle *out) {
    ++fabric_import_calls;
    if (peer_failure == PeerFailure::IMPORT) {
        injected_fabric_failures.emplace_back("fabric_import");
        *out = reinterpret_cast<aclrtDrvMemHandle>(0xdeadbeefULL);
        return ACL_ERROR_FAILURE;
    }
    return aclrtMemImportFromShareableHandle(1, 0, out);
}

static void test_fabric_rollback(const std::string &scenario) {
    constexpr uint64_t id = 7;
    fail_local_malloc_physical = scenario == "fabric_malloc";
    fail_local_reserve = scenario == "fabric_reserve";
    fail_fabric_context = scenario == "fabric_context";
    if (scenario == "fabric_import") peer_failure = PeerFailure::IMPORT;
    CommGlobalDomainDescriptor descriptors[2]{};
    uint64_t base = 0;
    const int rc = comm_global_domain_prepare(id, 0, 2, 4096, COMM_GLOBAL_DOMAIN_PROFILE_A5_FABRIC, descriptors, &base);
    auto &domain = a5_fabric_domains.at(id);
    if (fail_local_malloc_physical || fail_local_reserve) {
        assert(rc != 0);
        assert(domain.local_window.address == nullptr);
        assert((domain.local_window.handle == nullptr) == fail_local_malloc_physical);
    } else {
        assert(rc == 0);
        descriptors[1] = descriptors[0];
        descriptors[1].domain_rank = scenario == "fabric_duplicate" ? 0 : 1;
        if (scenario == "fabric_superpod") {
            A5FabricDescriptor peer{};
            std::memcpy(&peer, descriptors[1].handle, sizeof(peer));
            ++peer.superpod_id;
            std::memcpy(descriptors[1].handle, &peer, sizeof(peer));
        }
        uint64_t ctx = 0;
        const int imported = comm_global_domain_import(id, descriptors, 2, &ctx);
        if (scenario == "fabric_cleanup") {
            assert(imported == 0 && fabric_import_calls == 1 && domain.peer_windows.size() == 1);
            CommAllocationSpan spans[3]{};
            size_t count = 0;
            assert(comm_query_global_domain_allocation(id, spans, 3, &count) == 0 && count == 3);
            assert(spans[0].addr == ctx && spans[0].bytes == sizeof(CommContext));
            assert(spans[1].addr == base && spans[1].bytes == descriptors[0].mapping_size);
            assert(spans[2].addr == reinterpret_cast<uint64_t>(domain.peer_windows.front().address));
            assert(spans[2].addr != base && spans[2].bytes == spans[1].bytes);

            const auto live = mappings;
            fail_free_once = reinterpret_cast<void *>(ctx);
            assert(comm_global_domain_unmap(id) == COMM_RECLAMATION_UNCONFIRMED);
            assert(fail_free_once == nullptr && domain.phase == A5FabricDomain::Phase::CleanupFailed);
            assert(comm_query_global_domain_allocation(id, spans, 3, &count) != 0 && count == 0);
            assert(comm_global_domain_unmap(id) == COMM_RECLAMATION_UNCONFIRMED);
            assert(comm_global_domain_release(id) == COMM_RECLAMATION_UNCONFIRMED);
            assert(mappings == live && physical_handles == 2 && a5_fabric_domains.count(id) == 1);
            assert(unmap_calls == 0 && release_va_calls == 0 && free_physical_calls == 0);
            return;
        }
        assert(imported != 0);
        assert(domain.device_ctx == nullptr);
        if (peer_failure == PeerFailure::IMPORT) {
            assert(domain.peer_windows.empty() || domain.peer_windows.front().handle == nullptr);
        } else if (fail_fabric_context) {
            assert(physical_handles == 2);
        } else {
            assert(fabric_import_calls == 0 && domain.peer_windows.empty());
        }
    }
    if (scenario == "fabric_duplicate" || scenario == "fabric_superpod") {
        assert(injected_fabric_failures.empty());
    } else {
        assert(injected_fabric_failures == std::vector<std::string>{scenario});
    }
    assert(comm_global_domain_unmap(id) == 0);
    assert(physical_handles == (fail_local_malloc_physical ? 0 : 1));
    assert(comm_global_domain_release(id) == 0);
    assert(physical_handles == 0 && mappings.empty());
    assert(a5_fabric_domains.count(id) == 0);
}

int main(int argc, char **argv) {
    setenv("PTO_ROCE_ROOTINFO", "/dev/null", 1);
    assert(dlsym(RTLD_DEFAULT, "GetRoceIpFromXml") == reinterpret_cast<void *>(&GetRoceIpFromXml));
#ifdef SIMPLER_TEST_CCU_BACKEND
    assert(argc == 3);
    if (std::string(argv[2]).find("retry_") == 0) {
        test_ccu_abort_retry(argv[2]);
        return 0;
    }
    if (std::string(argv[2]) == "modes") {
        test_ccu_communicator_modes(argv[1]);
        return 0;
    }
    test_ccu_channel_rollback(argv[1], std::string(argv[2]) == "destroy_failure");
    return 0;
#endif
    if (argc == 2) {
        const std::string scenario(argv[1]);
        if (scenario.find("fabric_") == 0) {
            test_fabric_rollback(scenario);
            return 0;
        }
        if (scenario.find("urma_hugepage_") == 0 || scenario == "urma_non_urma_unchanged" ||
            scenario.find("urma_hp_") == 0 || scenario == "non_urma_gran_zero" ||
            scenario.find("device_fast_fail_") == 0) {
            test_urma_hugepage(scenario);
            return 0;
        }
        if (scenario.find("barrier_") == 0) {
            test_barrier_completion(argv[1]);
            return 0;
        }
        if (std::string(argv[1]).find("host_mte_ring") == 0) {
            test_host_mte_ring_domain(argv[1]);
            return 0;
        }
        if (std::string(argv[1]).find("host_mte") == 0) {
            test_host_mte_domain(argv[1]);
            return 0;
        }
        if (std::string(argv[1]) == "basic_window") {
            test_basic_window();
            return 0;
        }
        if (std::string(argv[1]).find("init_") == 0) {
            if (std::string(argv[1]).find("dbcos_fail") != std::string::npos ||
                std::string(argv[1]).find("alloc_fail") != std::string::npos) {
                test_init_partial_failure(argv[1]);
            } else {
                test_init_rollback_failure(argv[1]);
            }
            return 0;
        }
        if (std::string(argv[1]).find("host_") == 0) {
            test_host_domain(argv[1]);
            return 0;
        }
        test_cleanup_failure(argv[1]);
        return 0;
    }
    assert(argc == 1);
    using namespace workspace_fixture;
    char folder[] = "/tmp/simpler-comm-workspaces-XXXXXX";
    assert(mkdtemp(folder));
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = std::string(folder) + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);
    uint64_t next_id = 1;
    const uint32_t ranks[] = {0, 1};
    auto allocate = [&](uint32_t mask, uint64_t &id, uint64_t &ctx, const CommWorkspaceConfig *config = nullptr) {
        id = next_id++;
        const size_t count = (mask & 2) ? 2 : 1;
        if (count == 2) {
            assert(domain_write_announce(h->rootinfo_path, id, 1, h->run_token, getpid(), 1, 42));
            for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
                std::ofstream marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), 1)
                );
                marker << "1";
                assert(marker.good());
            }
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, "release_vote_0"), 1),
                    "R"
                )
            );
        }
        uint64_t base = 0;
        size_t size = 0;
        const int rc = comm_alloc_domain_windows(h, id, ranks, count, 0, 4096, mask, &ctx, &base, &size, config);
        if (rc == 0) {
            if (mask == 2) assert(size == kHugePageBytes);
            else assert(size == kNormalPageBytes);
            assert_domain_allocation_views(h, id, ctx, base, size);
        } else {
            check_failed_admission(h, id, next_id);
        }
        return rc;
    };
    auto release = [&](uint64_t id) {
        const auto count = h->domain_allocations.at(id)->nranks;
        assert(comm_release_domain_windows(h, id, count, 0) == 0);
        size_t view_count = 99;
        assert(comm_query_domain_allocation(h, id, nullptr, 0, &view_count) != 0 && view_count == 0);
    };
    uint64_t first = 0, first_ctx = 0;
    uint64_t base = 0;
    size_t size = 0;
    const uint32_t out_of_range_ranks[] = {0, 2};
    const uint32_t duplicate_ranks[] = {0, 0};
    const uint32_t wrong_local_rank[] = {1, 0};
    for (const auto *invalid_ranks : {out_of_range_ranks, duplicate_ranks, wrong_local_rank}) {
        assert(
            comm_alloc_domain_windows(h, next_id, invalid_ranks, 2, 0, 4096, 2, &first_ctx, &base, &size) ==
            COMM_DOMAIN_URMA_CONFIG_INVALID
        );
        assert(!h->last_allocation_id && h->domain_allocations.empty());
        assert(first_ctx == 0 && base == 0 && size == 0 && mappings.empty() && started[1] == 0);
    }
    assert(
        comm_alloc_host_domain_windows(
            h, next_id, wrong_local_rank, 2, 1, 4096, 2, "host-reordered", &first_ctx, &base, &size
        ) == COMM_DOMAIN_URMA_CONFIG_INVALID
    );
    assert(!h->last_allocation_id && h->domain_allocations.empty() && mappings.empty());
    for (uint32_t mask : {3u, 6u, 10u}) {
        assert(allocate(mask, first, first_ctx) == COMM_DOMAIN_WORKSPACE_UNSUPPORTED);
        assert(!h->last_allocation_id && h->domain_allocations.empty() && mappings.empty());
    }
    assert(allocate(0, first, first_ctx) == 0);
    assert(started[0] == 0 && started[1] == 0 && started[2] == 0);
    release(first);
    assert(allocate(8, first, first_ctx) == 0);
    assert(h->domain_allocations.at(first)->workspace_config.ccu_mode == COMM_CCU_MODE_SCHED);
    {
        const auto *ctx = reinterpret_cast<const CommContext *>(first_ctx);
        const auto &workspace = comm_workspace<CommWorkspaceKind::CCU>(*ctx);
        assert(workspace.size == sizeof(SimplerCcuWorkspace));
        const auto *ccu = reinterpret_cast<const SimplerCcuWorkspace *>(workspace.addr);
        assert(ccu->struct_size == sizeof(*ccu) && ccu->ccu_count == 0 && ccu->controls_addr == 0);
        assert(ccu->window_count == 1 && ccu->window_size == sizeof(CommCcuWindow));
        const auto *window = reinterpret_cast<const CommCcuWindow *>(ccu->windows_addr);
        assert(window->address == ctx->windowsIn[0] && window->size == 4096 && window->token == 123);
    }
    release(first);
    assert(mappings.empty() && physical_handles == 0);
    simpler::ccu::fail_window_token = true;
    assert(allocate(8, first, first_ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
    assert(comm_abort_domain_windows(h, first, 1, 0) == 0);
    assert(mappings.empty() && physical_handles == 0);
    simpler::ccu::fail_window_token = false;
    // Synchronous mappings do not depend on any asynchronous provider or RoCE bootstrap.
    unsetenv("PTO_ROCE_PHYIDS");
    unsetenv("PTO_ROCE_LOCAL_IP");
    const CommWorkspaceConfig plain_config{1, 0, COMM_CCU_MODE_SCHED};
    for (int unavailable : {0, 1, 2}) {
        fail_engine = throw_engine = unavailable;
        assert(allocate(0, first, first_ctx, &plain_config) == 0);
        assert(started[0] == 0 && started[1] == 0 && started[2] == 0);
        const auto *ctx = reinterpret_cast<CommContext *>(first_ctx);
        for (const auto &workspace : ctx->workspaces)
            assert(workspace.addr == 0 && workspace.size == 0);
        assert(ctx->rankId == 0 && ctx->rankNum == 1 && ctx->winSize >= 4096);
        assert(h->domain_allocations.at(first)->own_handle != nullptr);
        auto *mapped = reinterpret_cast<uint64_t *>(ctx->windowsIn[0]);
        *mapped = 0x12345678;
        assert(*mapped == 0x12345678);
        release(first);
        assert(mappings.empty() && physical_handles == 0);
    }
    fail_engine = throw_engine = -1;
    assert(allocate(UINT32_MAX, first, first_ctx) != 0);
    assert(mappings.empty() && physical_handles == 0);
    setenv("PTO_ROCE_PHYIDS", "0", 1);
    setenv("PTO_ROCE_LOCAL_IP", "127.0.0.1", 1);

    // A single-rank request reaches the provider; its failure is not a domain-policy rejection.
    fail_engine = 1;
    const uint64_t single_rank_id = next_id++;
    assert(
        comm_alloc_domain_windows(h, single_rank_id, ranks, 1, 0, 4096, 2, &first_ctx, &base, &size) ==
        COMM_INITIALIZATION_ABORT_REQUIRED
    );
    assert(started[1] == 1 && live[1] == 1 && h->domain_allocations.count(single_rank_id) == 1);
    assert(!std::filesystem::exists(
        barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(single_rank_id, "device_failed"), 0)
    ));
    assert(comm_abort_domain_windows(h, single_rank_id, 1, 0) == 0);
    assert(live[1] == 0 && h->domain_allocations.empty());
    assert(mappings.empty() && physical_handles == 0);
    fail_engine = -1;

    for (const CommWorkspaceConfig config :
         {CommWorkspaceConfig{0, 0, COMM_CCU_MODE_SCHED, 1, 0, {}},
          {9, 0, COMM_CCU_MODE_SCHED, 1, 0, {}},
          {2, 3, COMM_CCU_MODE_SCHED, 1, 0, {}},
          {2, 1u << 31, COMM_CCU_MODE_SCHED, 1, 0, {}}}) {
        const int starts = started[1];
        assert(allocate(2, first, first_ctx, &config) == COMM_DOMAIN_URMA_CONFIG_INVALID);
        assert(started[1] == starts && h->domain_allocations.empty());
        assert(mappings.empty() && physical_handles == 0);
    }
    const CommWorkspaceConfig multi{2, 512, COMM_CCU_MODE_SCHED, 1, 0, {}};
    assert(allocate(0, first, first_ctx, &multi) == COMM_DOMAIN_URMA_CONFIG_INVALID);
    device_aiv_count = 129;
    assert(allocate(2, first, first_ctx, &multi) == COMM_DOMAIN_URMA_CONFIG_INVALID);
    assert(h->domain_allocations.empty());
    device_aiv_count = 2;
    assert(allocate(2, first, first_ctx, &multi) == 0);
    assert(sized_jetties == 2 && initialized_jetties == 2 && initialized_sq_depth == 512);
    assert(sized_aivs == 2 && initialized_aivs == 2);
    const auto &multi_context = *reinterpret_cast<const CommContext *>(first_ctx);
    assert_urma_workspace_allocation(multi_context);
    auto *multi_info = reinterpret_cast<const pto::comm::urma::UrmaInfo *>(
        comm_workspace<CommWorkspaceKind::URMA>(multi_context).addr
    );
    assert(multi_info->rowsPerPeer == 4 && multi_info->jettyCount == 8);
    release(first);
    assert(mappings.empty() && physical_handles == 0);

    if ((compiled_comm_workspaces() & 2) != 0) {
        uint64_t second = 0, second_ctx = 0;
        assert(allocate(2, first, first_ctx) == 0);
        assert(allocate(2, second, second_ctx) == 0);
        const auto *a = reinterpret_cast<CommContext *>(first_ctx);
        const auto *b = reinterpret_cast<CommContext *>(second_ctx);
        assert(comm_workspace<CommWorkspaceKind::SDMA>(*a).addr == 0);
        assert(comm_workspace<CommWorkspaceKind::URMA>(*a).addr != comm_workspace<CommWorkspaceKind::URMA>(*b).addr);
        release(first);
        assert(live[1] == 1 && live[0] == 0);
        const auto held_mappings = mappings.size();
        const int held_physical = physical_handles;
        zero_size_engine = 1;
        const int starts = started[1];
        uint64_t zero_id = 0, zero_ctx = 0;
        assert(allocate(2, zero_id, zero_ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(started[1] == starts);
        assert(comm_abort_domain_windows(h, zero_id, h->domain_allocations.at(zero_id)->nranks, 0) == 0);
        assert(mappings.size() == held_mappings && physical_handles == held_physical);
        zero_size_engine = -1;
        for (int failure : {0, 1, 2, 3, 4}) {
            invalid_addr_engine = failure == 3 ? 1 : -1;
            invalid_size_engine = failure == 4 ? 1 : -1;
            fail_engine = failure == 0 ? 1 : -1;
            throw_engine = failure == 1 ? 1 : -1;
            fail_context_upload = failure == 2;
            uint64_t rejected = 0, rejected_ctx = 0;
            assert(allocate(2, rejected, rejected_ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
            assert(h->domain_allocations.count(rejected) == 1);
            assert(comm_abort_domain_windows(h, rejected, h->domain_allocations.at(rejected)->nranks, 0) == 0);
            assert(h->domain_allocations.count(rejected) == 0);
            assert(mappings.size() == held_mappings && physical_handles == held_physical);
            assert(live[1] == 1 && live[0] == 0);
        }
        fail_engine = throw_engine = invalid_addr_engine = invalid_size_engine = -1;
        fail_context_upload = false;
        release(second);
    }
    assert(allocate(1, first, first_ctx) == COMM_DOMAIN_WORKSPACE_UNSUPPORTED);
    uint64_t slots[DMA_WORKSPACE_KIND_COUNT]{};
    void *sdma_owner = nullptr;
    const auto mask = dma_workspace_supported_mask();
    assert(mask == (kSdmaWorkspaceBit | kSdmaCmoBit));
    assert(dma_workspace_provision(kSdmaCmoBit, slots, DMA_WORKSPACE_KIND_COUNT, &sdma_owner, 6000) != 0);
    assert(dma_workspace_provision(mask, slots, 0, &sdma_owner, 6000) != 0);
    cmo_error = -1;
    assert(dma_workspace_provision(mask, slots, DMA_WORKSPACE_KIND_COUNT, &sdma_owner, 6000) != 0);
    assert(!sdma_owner && !slots[DMA_WORKSPACE_SDMA]);
    assert(live[0] == 0 && mappings.empty());
    assert(cmo_timeout_ms == 6000);
    cmo_error = 0;
    assert(dma_workspace_provision(mask, slots, DMA_WORKSPACE_KIND_COUNT, &sdma_owner, 75000) == 0);
    assert(cmo_timeout_ms == 75000);
    const uint64_t cmo_address = *reinterpret_cast<uint64_t *>(slots[DMA_WORKSPACE_SDMA] - kA5SdmaPrefixBytes);
    assert(cmo_address == reinterpret_cast<uint64_t>(&cmo_storage));
    comm_bind_sdma_workspace(h, sdma_owner);
    assert(h->sdma_workspace.addr == slots[DMA_WORKSPACE_SDMA]);
    assert(h->sdma_workspace.addr != cmo_address);
    const int sdma_starts = started[0];
    {
        uint64_t second = 0, second_ctx = 0;
        assert(allocate(4, first, first_ctx) == 0);
        assert(allocate(1, second, second_ctx) == 0);
        assert(comm_workspace<CommWorkspaceKind::SDMA>(*reinterpret_cast<CommContext *>(first_ctx)).addr == 0);
        assert(comm_workspace<CommWorkspaceKind::RDMA>(*reinterpret_cast<CommContext *>(second_ctx)).addr == 0);
        assert(h->domain_allocations.at(first)->own_handle == nullptr);
        assert(h->domain_allocations.at(second)->own_handle != nullptr);
        release(second);
        assert(live[2] == 1);
        const auto held_mappings = mappings.size();
        const int held_physical = physical_handles;
        zero_size_engine = 2;
        const int starts = started[2];
        uint64_t zero_id = 0, zero_ctx = 0;
        assert(allocate(4, zero_id, zero_ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(started[2] == starts);
        assert(comm_abort_domain_windows(h, zero_id, h->domain_allocations.at(zero_id)->nranks, 0) == 0);
        assert(mappings.size() == held_mappings && physical_handles == held_physical);
        zero_size_engine = -1;
        for (int failure : {0, 1, 2}) {
            fail_engine = failure == 0 ? 2 : -1;
            throw_engine = failure == 1 ? 2 : -1;
            fail_context_upload = failure == 2;
            uint64_t rejected = 0, rejected_ctx = 0;
            assert(allocate(4, rejected, rejected_ctx) == COMM_INITIALIZATION_ABORT_REQUIRED);
            assert(h->domain_allocations.count(rejected) == 1);
            assert(comm_abort_domain_windows(h, rejected, h->domain_allocations.at(rejected)->nranks, 0) == 0);
            assert(h->domain_allocations.count(rejected) == 0);
            assert(mappings.size() == held_mappings && physical_handles == held_physical);
            assert(live[2] == 1);
        }
        fail_engine = throw_engine = -1;
        fail_context_upload = false;
        release(first);
    }
    assert(allocate(1, first, first_ctx) == 0);
    uint64_t other = 0, other_ctx = 0;
    assert(allocate(1, other, other_ctx) == 0);
    for (const auto ctx : {first_ctx, other_ctx}) {
        const auto &view = comm_workspace<CommWorkspaceKind::SDMA>(*reinterpret_cast<const CommContext *>(ctx));
        assert(view.addr == h->sdma_workspace.addr && view.size == h->sdma_workspace.size);
    }
    release(first);
    assert(live[0] == 1 && started[0] == sdma_starts);
    release(other);
    assert(allocate(0, first, first_ctx) == 0);
    assert(started[0] == sdma_starts);
    auto *sync_ctx = reinterpret_cast<CommContext *>(first_ctx);
    assert(
        !comm_workspace<CommWorkspaceKind::SDMA>(*sync_ctx).addr &&
        !comm_workspace<CommWorkspaceKind::URMA>(*sync_ctx).addr &&
        !comm_workspace<CommWorkspaceKind::RDMA>(*sync_ctx).addr
    );
    release(first);
    assert(allocate(7, first, first_ctx) != 0);
    assert(allocate(16, first, first_ctx) != 0);
    assert(
        mappings.size() == 1 &&
        mappings.count(reinterpret_cast<void *>(h->sdma_workspace.addr - kA5SdmaPrefixBytes)) == 1
    );
    assert(physical_handles == 0);
    test_peer_import_rollback(h, next_id);
    // Finalization must also reclaim domains whose caller skipped explicit release.
    assert(allocate(1, first, first_ctx) == 0);
    if ((compiled_comm_workspaces() & 2) != 0) {
        uint64_t held = 0, held_ctx = 0;
        assert(allocate(2, held, held_ctx) == 0);
    }
    {
        uint64_t held = 0, held_ctx = 0;
        assert(allocate(4, held, held_ctx) == 0);
    }
    for (const char *tag : {"destroy", "destroy_departed"}) {
        assert(
            file_marker_handshake::publish_marker(
                file_marker_handshake::marker_path(h->rootinfo_path, h->run_token, tag, 1)
            )
        );
    }
    assert(
        file_marker_handshake::publish_marker(
            file_marker_handshake::marker_path(h->rootinfo_path, h->run_token, "destroy_vote_0", 1), "R"
        )
    );
    assert(comm_destroy(h) == 0);
    assert(live[0] == 1 && live[1] == 0 && live[2] == 0);
    assert(started[0] == sdma_starts);
    // Replacing the communicator on the same Worker must reuse its allocation.
    h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 1;
    h->rootinfo_path = std::string(folder) + "/second";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    comm_bind_sdma_workspace(h, sdma_owner);
    assert(allocate(1, first, first_ctx) == 0);
    assert(
        comm_workspace<CommWorkspaceKind::SDMA>(*reinterpret_cast<CommContext *>(first_ctx)).addr ==
        reinterpret_cast<uint64_t>(last_workspace[0])
    );
    release(first);
    assert(comm_destroy(h) == 0 && live[0] == 1 && started[0] == sdma_starts);
    assert(dma_workspace_release(sdma_owner) == 0);
    assert(live[0] == 0 && mappings.empty() && physical_handles == 0);
    zero_size_engine = 0;
    uint64_t addresses[DMA_WORKSPACE_KIND_COUNT]{};
    void *failed_owner = nullptr;
    assert(dma_workspace_provision(kSdmaWorkspaceBit, addresses, DMA_WORKSPACE_KIND_COUNT, &failed_owner, 6000) != 0);
    assert(!failed_owner && !addresses[DMA_WORKSPACE_SDMA] && started[0] == sdma_starts);
    zero_size_engine = -1;
    // Every local and imported window relies on MapMem's owner grant; an
    // explicit access grant fails this fixture.
    assert(explicit_access_calls == 0);
    std::filesystem::remove_all(folder);
}
