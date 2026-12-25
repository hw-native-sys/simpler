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
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <new>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "comm_hccl.cpp"
#include "../../../cpp/a5/runtime/urma_queue_fixture.h"

// Fail allocations on the calling thread only. The worker keeps its normal allocator.
static thread_local int allocations_before_failure = -1;
void *operator new(std::size_t size) {
    if (allocations_before_failure == 0) {
        allocations_before_failure = -1;
        throw std::bad_alloc();
    }
    if (allocations_before_failure > 0) --allocations_before_failure;
    if (void *storage = std::malloc(size == 0 ? 1 : size)) return storage;
    throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }

namespace simpler::ccu {
// URMA owns no CCU resources; retained host teardown paths still reference these APIs.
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
    HcclComm, uint64_t, const std::vector<uint32_t> &, uint32_t, std::shared_ptr<HcommDomainChannels> &, CommCcuMode
) {
    assert(false && "URMA-only fixture must not create CCU channels");
}
bool query_window_token(uint64_t, uint64_t, uint64_t &) {
    assert(false && "URMA-only fixture must not query CCU tokens");
    return false;
}
}  // namespace simpler::ccu

namespace {
std::unordered_map<HcclComm, std::vector<CommMem>> registrations;
struct SubComm {
    std::vector<uint32_t> base_ranks;
    uint32_t rank;
};
std::unordered_map<HcclComm, SubComm> child_comms;
int fail_registration = 0;
int registration_calls = 0;
bool fail_destroy = false;
int destroy_calls = 0;
std::vector<HcclComm> destroyed;
int unsafe_frees = 0;
int channel_calls = 0;
bool fail_channels = true;
struct ChannelState {
    ChannelEntity entity{};
    SqContext sq{};
    CqContext cq{};
    RegedBufferEntity buffers[2]{};
    RegedBufferEntity remote_buffers[2]{};
    CommMem remote_mems[2]{};
    uint32_t sq_head = 0, sq_tail = 0, cq_head = 0, cq_tail = 0, sq_db = 0, cq_db = 0;
    char sq_buffer[64]{}, cq_buffer[3 * 64]{};
};
struct ChannelDeleter {
    void operator()(ChannelState *state) const {
        state->~ChannelState();
        assert(munmap(state, 4096) == 0);
    }
};
std::unordered_map<HcclComm, std::unique_ptr<ChannelState, ChannelDeleter>> channels;
std::unordered_map<void *, size_t> mappings;
constexpr size_t kOwnerFixtureBytes = (2 + 1) * sizeof(UrmaRowOwner);  // Two rows and their drain report.
constexpr size_t kOwnerFixtureAllocation = kOwnerFixtureBytes + alignof(UrmaRowOwner) - 1;
bool fail_owner_allocation = false;
bool fail_owner_clear = false;
bool fail_report_clear = false;
int physical_handles = 0;
bool fail_get_device = false;
struct PhysicalAllocation {};
std::unordered_map<aclrtDrvMemHandle, std::shared_ptr<PhysicalAllocation>> physical_resources;
std::unordered_map<uint64_t, std::weak_ptr<PhysicalAllocation>> exported_resources;
uint64_t last_exported = 0;
bool fail_context_upload = false;
constexpr uint64_t aiv_alias = uint64_t{1} << 61;

std::string make_temp_dir(const char *prefix) {
    const char *base = std::getenv("TMPDIR");
    if (base == nullptr || base[0] == '\0') base = "/tmp";
    std::string tmpl = std::string(base) + "/" + prefix + "-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    assert(mkdtemp(buf.data()) != nullptr);
    return std::string(buf.data());
}

enum class PeerFailure { NONE, IMPORT, RESERVE, MAP };
PeerFailure peer_failure = PeerFailure::NONE;
bool peer_reserve_pending = false;
int peer_import_calls = 0;
int peer_enable_calls = 0;
int injected_peer_failures = 0;
int explicit_access_calls = 0;
constexpr size_t kHugePageBytes = 2ULL * 1024 * 1024;
constexpr size_t kNormalPageBytes = 4096;
std::unordered_map<aclrtDrvMemHandle, size_t> physical_page_sizes;
std::unordered_map<void *, size_t> mapped_page_sizes;
aclrtMemAttr last_physical_mem_attr = ACL_HBM_MEM_NORMAL;
std::vector<uint64_t> local_reserve_page_types;
int export_calls = 0;
std::unordered_set<aclrtDrvMemHandle> imported_handles;
std::unordered_set<void *> peer_mappings;

uint64_t remote_window_address(HcclComm comm, uint32_t base_rank) {
    return 0x300000000000ULL + (reinterpret_cast<uintptr_t>(comm) * COMM_MAX_RANK_NUM + base_rank) * 8192;
}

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
    const auto start = reinterpret_cast<uintptr_t>(p);
    for (const auto &entry : registrations)
        for (const auto &mem : entry.second) {
            const auto address = reinterpret_cast<uintptr_t>(mem.addr);
            if (address >= start && address - start < it->second) ++unsafe_frees;
        }
    const int rc = munmap(p, it->second);
    assert(rc == 0);
    mappings.erase(it);
    return ACL_SUCCESS;
}
}  // namespace

// Private completion queues do not use shared-JFC bootstrap streams.
extern "C" aclError aclrtCreateStream(aclrtStream *) { std::abort(); }
extern "C" aclError aclrtDestroyStream(aclrtStream) { std::abort(); }
extern "C" aclError aclrtSynchronizeStream(aclrtStream) { std::abort(); }
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream, int32_t) { std::abort(); }
extern "C" aclError aclrtGetPhyDevIdByLogicDevId(int32_t, int32_t *) { std::abort(); }

extern "C" aclError aclrtHostRegisterV2(void *, uint64_t, uint32_t) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtHostGetDevicePointer(void *, void **, uint32_t) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtHostUnregister(void *) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtGetDevice(int32_t *id) {
    if (fail_get_device) return 1;
    *id = 0;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMalloc(void **out, size_t bytes, aclrtMemMallocPolicy) {
    if (bytes == kOwnerFixtureAllocation && fail_owner_allocation) return ACL_ERROR_FAILURE;
    const auto rc = map_buffer(out, bytes);
    if (rc == ACL_SUCCESS && bytes == kOwnerFixtureAllocation) std::memset(*out, 0xa5, bytes);
    return rc;
}
extern "C" aclError aclrtFree(void *p) { return unmap_buffer(p); }
extern "C" aclError aclrtMemcpy(void *out, size_t, const void *in, size_t bytes, aclrtMemcpyKind) {
    assert(!((reinterpret_cast<uint64_t>(out) | reinterpret_cast<uint64_t>(in)) & aiv_alias));
    if (fail_context_upload && bytes == sizeof(CommContext)) return ACL_ERROR_FAILURE;
    std::memcpy(out, in, bytes);
    return ACL_SUCCESS;
}

static bool queue_contents_idle(const UrmaRunLease &lease) {
    if (!lease.needs_drain()) return true;
    return std::all_of(lease.domains.begin(), lease.domains.end(), [](const UrmaDomainLease &domain) {
        return urma_backend::stopped_queues_empty(UrmaDomainReader{}, domain.binding);
    });
}

extern "C" aclError aclrtMemset(void *out, size_t, int32_t value, size_t bytes) {
    if (bytes == kOwnerFixtureBytes && fail_owner_clear) return ACL_ERROR_FAILURE;
    if (bytes == sizeof(UrmaDrainReport) && fail_report_clear) return ACL_ERROR_FAILURE;
    std::memset(out, value, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMallocPhysical(aclrtDrvMemHandle *out, size_t, const aclrtPhysicalMemProp *prop, uint64_t) {
    assert(out != nullptr && prop != nullptr);
    last_physical_mem_attr = prop->memAttr;
    *out = reinterpret_cast<aclrtDrvMemHandle>(new int(1));
    physical_resources.emplace(*out, std::make_shared<PhysicalAllocation>());
    physical_page_sizes.emplace(*out, prop->memAttr == ACL_HBM_MEM_HUGE ? kHugePageBytes : kNormalPageBytes);
    ++physical_handles;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle handle) {
    imported_handles.erase(handle);
    physical_page_sizes.erase(handle);
    assert(physical_resources.erase(handle) == 1);
    delete reinterpret_cast<int *>(handle);
    --physical_handles;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtReserveMemAddress(void **out, size_t bytes, size_t, void *, uint64_t flags) {
    const bool peer = peer_reserve_pending;
    peer_reserve_pending = false;
    if (!peer) local_reserve_page_types.push_back(flags);
    if (peer && peer_failure == PeerFailure::RESERVE) {
        ++injected_peer_failures;
        return 1;
    }
    return map_buffer(out, bytes);
}
extern "C" aclError aclrtReleaseMemAddress(void *p) {
    mapped_page_sizes.erase(p);
    return unmap_buffer(p);
}
extern "C" aclError aclrtMapMem(void *address, size_t, size_t, aclrtDrvMemHandle handle, uint64_t) {
    if (imported_handles.count(handle) != 0) {
        if (peer_failure == PeerFailure::MAP) {
            ++injected_peer_failures;
            return 1;
        }
        peer_mappings.insert(address);
    }
    const auto it = physical_page_sizes.find(handle);
    if (it != physical_page_sizes.end()) mapped_page_sizes[address] = it->second;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtUnmapMem(void *address) {
    for (const auto &entry : registrations)
        for (const auto &mem : entry.second)
            if (mem.addr == address) ++unsafe_frees;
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
    *n = prop->memAttr == ACL_HBM_MEM_HUGE ? kHugePageBytes : kNormalPageBytes;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtPointerGetAttributes(const void *ptr, aclrtPtrAttributes *attrs) {
    assert(ptr != nullptr && attrs != nullptr);
    const auto it = mapped_page_sizes.find(const_cast<void *>(ptr));
    assert(it != mapped_page_sizes.end());
    attrs->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attrs->location.id = 0;
    attrs->pageSize = static_cast<uint32_t>(it->second);
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMemExportToShareableHandle(aclrtDrvMemHandle handle, aclrtMemHandleType, uint64_t, uint64_t *out) {
    ++export_calls;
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
extern "C" aclError aclrtDeviceEnablePeerAccess(int32_t, uint32_t) {
    ++peer_enable_calls;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDevicePeerAccessStatus(int32_t, int32_t, int32_t *status) {
    *status = 1;
    return ACL_SUCCESS;
}
extern "C" HcclResult HcclCommDestroy(HcclComm comm) {
    ++destroy_calls;
    destroyed.push_back(comm);
    if (fail_destroy) return HCCL_E_INTERNAL;
    channels.erase(comm);
    registrations.erase(comm);
    child_comms.erase(comm);
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclCreateSubCommConfig(
    HcclComm *base, uint32_t count, uint32_t *ranks, uint64_t id, uint32_t rank, HcclCommConfig *, HcclComm *out
) {
    assert(*base == reinterpret_cast<HcclComm>(1) && rank < count);
    *out = reinterpret_cast<HcclComm>(id + 100);
    assert(child_comms.emplace(*out, SubComm{{ranks, ranks + count}, rank}).second);
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclCommMemReg(HcclComm comm, const char *, const CommMem *mem, HcclMemHandle *out) {
    if (++registration_calls == fail_registration) return HCCL_E_INTERNAL;
    registrations[comm].push_back(*mem);
    *out = mem->addr;
    return HCCL_SUCCESS;
}
extern "C" HcclResult
HcclRankGraphGetLinks(HcclComm comm, uint32_t, uint32_t src, uint32_t dst, CommLink **links, uint32_t *count) {
    const auto size = child_comms.at(comm).base_ranks.size();
    assert(src < size && dst < size && src != dst);
    static CommLink link{};
    link.linkAttr.linkProtocol = static_cast<CommProtocol>(4);
    *links = &link;
    *count = 1;
    return HCCL_SUCCESS;
}
extern "C" HcclResult
HcclChannelAcquire(HcclComm comm, CommEngine, const HcclChannelDesc *desc, uint32_t count, ChannelHandle *out) {
    ++channel_calls;
    if (fail_channels) return HCCL_E_INTERNAL;
    assert(count == 1);
    const auto &group = child_comms.at(comm);
    assert(desc->remoteRank != group.rank);
    const auto remote_addr = remote_window_address(comm, group.base_ranks.at(desc->remoteRank));
    static uintptr_t hint = 0x200000000000ULL;
    void *region =
        mmap(reinterpret_cast<void *>(hint), 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(region != MAP_FAILED);
    hint += 65536;
    std::unique_ptr<ChannelState, ChannelDeleter> c(new (region) ChannelState{});
    c->entity.abiHeader.magicWord = 0x0f0f0f0fU;
    c->entity.engine = COMM_ENGINE_AIV;
    c->entity.sqNum = c->entity.cqNum = 1;
    c->entity.localBufferNum = c->entity.remoteBufferNum = 2;
    c->entity.localBufferAddr = c->buffers;
    c->entity.remoteBufferAddr = c->remote_buffers;
    c->entity.sqContextAddr = &c->sq;
    c->entity.cqContextAddr = &c->cq;
    for (size_t i = 0; i < 2; ++i) {
        c->buffers[i].type = REGED_BUFFER_RMA;
        c->buffers[i].bufferInfo.rma.addr = reinterpret_cast<uint64_t>(registrations.at(comm)[i].addr);
        c->buffers[i].bufferInfo.rma.size = registrations.at(comm)[i].size;
        c->remote_buffers[i] = c->buffers[i];
        c->remote_buffers[i].bufferInfo.rma.addr = remote_addr + i * 4096;
        c->remote_mems[i] = registrations.at(comm)[i];
        c->remote_mems[i].addr = reinterpret_cast<void *>(c->remote_buffers[i].bufferInfo.rma.addr);
    }
    auto &sq = c->sq.contextInfo.ubJfs;
    sq.sqVa = reinterpret_cast<uint64_t>(c->sq_buffer);
    sq.headAddr = reinterpret_cast<uint64_t>(&c->sq_head);
    sq.tailAddr = reinterpret_cast<uint64_t>(&c->sq_tail);
    sq.dbVa = reinterpret_cast<uint64_t>(&c->sq_db);
    sq.sqDepth = 256;
    sq.wqeSize = 64;
    auto &cq = c->cq.contextInfo.ubJfc;
    cq.scqVa = reinterpret_cast<uint64_t>(c->cq_buffer) | aiv_alias;
    cq.headAddr = reinterpret_cast<uint64_t>(&c->cq_head);
    cq.tailAddr = reinterpret_cast<uint64_t>(&c->cq_tail);
    cq.dbVa = reinterpret_cast<uint64_t>(&c->cq_db) | aiv_alias;
    cq.cqDepth = 256;
    cq.cqeSize = 64;
    *out = reinterpret_cast<ChannelHandle>(&c->entity);
    assert(*out >= 0x100000000000ULL);
    channels[comm] = std::move(c);
    return HCCL_SUCCESS;
}
extern "C" HcclResult
HcclChannelGetRemoteMems(HcclComm comm, ChannelHandle handle, uint32_t *count, CommMem **mems, char ***tags) {
    static char sym[] = "pto_urma_sym";
    static char notify[] = "pto_urma_notify";
    static char *names[] = {sym, notify};
    auto &channel = *channels.at(comm);
    assert(handle == reinterpret_cast<ChannelHandle>(&channel.entity));
    *count = 2;
    *mems = channel.remote_mems;
    *tags = names;
    return HCCL_SUCCESS;
}
extern "C" aclError aclrtGetDeviceInfo(uint32_t, aclrtDevAttr, int64_t *value) {
    *value = 1;
    return ACL_SUCCESS;
}

static void test_overlapping_domains(CommHandle h, const std::vector<uint32_t> &bc, bool fail_release) {
    h->rank = 1;
    h->nranks = 3;
    fail_channels = false;
    const std::vector<uint32_t> ab{0, 1};
    const uint32_t bc_rank = bc.front() == 1 ? 0 : 1;
    const uint32_t urma = comm_workspace_bit(CommWorkspaceKind::URMA);
    auto allocate = [&](uint64_t id, const std::vector<uint32_t> &ranks, uint32_t rank) {
        const uint32_t peer = 1 - rank;
        assert(domain_write_announce(h->rootinfo_path, id, peer, h->run_token, getpid(), ranks[peer], 0));
        for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
            std::ofstream marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), peer)
            );
            marker << "1";
            assert(marker.good());
        }
        for (const char *vote_phase : {"release_vote_0", "release_vote_1", "release_vote_2"}) {
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, vote_phase), peer), "R"
                )
            );
        }
        uint64_t ctx = 0, base = 0;
        size_t size = 0;
        const int rc =
            comm_alloc_domain_windows(h, id, ranks.data(), ranks.size(), rank, 4096, urma, &ctx, &base, &size);
        if (rc == 0) {
            assert(ctx != 0 && base != 0 && size == kHugePageBytes);
            assert(last_physical_mem_attr == ACL_HBM_MEM_HUGE && !local_reserve_page_types.empty());
            assert(local_reserve_page_types.back() == HUGE_PAGE_TYPE);
        } else {
            assert(ctx == 0 && base == 0 && size == 0);
        }
        return rc;
    };
    auto check_domain = [&](uint64_t id, const std::vector<uint32_t> &ranks, uint32_t rank) {
        const auto &alloc = *h->domain_allocations.at(id);
        const auto &group = child_comms.at(alloc.urma_comm);
        assert(group.base_ranks == ranks && group.rank == rank);
        assert(registrations.at(alloc.urma_comm).front().addr == alloc.local_buf);
        assert(registrations.at(alloc.urma_comm).front().size == kHugePageBytes);
        const auto &ctx = *alloc.device_ctx;
        const uint32_t peer = 1 - rank;
        assert(ctx.rankId == rank && ctx.rankNum == ranks.size());
        assert(ctx.windowsIn[rank] == reinterpret_cast<uint64_t>(alloc.local_buf));
        assert(ctx.windowsIn[peer] == 0 && alloc.peer_windows.empty());
        assert(peer_import_calls == 0 && peer_enable_calls == 0 && export_calls == 0 && last_exported == 0);
        const auto *info =
            reinterpret_cast<const pto::comm::urma::UrmaInfo *>(comm_workspace<CommWorkspaceKind::URMA>(ctx).addr);
        const auto *mr = reinterpret_cast<const pto::comm::urma::UrmaMemInfo *>(info->memPtr);
        assert(mr[rank * info->rowsPerPeer].addr == ctx.windowsIn[rank]);
        assert(mr[peer * info->rowsPerPeer].addr == remote_window_address(alloc.urma_comm, ranks[peer]));
    };
    assert(allocate(1, ab, 1) == 0);
    const auto ab_mappings = mappings.size();
    const int ab_channel_calls = channel_calls;
    fail_channels = true;
    assert(allocate(2, bc, bc_rank) == COMM_INITIALIZATION_ABORT_REQUIRED);
    assert(channel_calls == ab_channel_calls + 1 && child_comms.size() == 2 && registrations.size() == 2);
    assert(comm_abort_domain_windows(h, 2, 2, bc_rank) == 0);
    assert(child_comms.size() == 1 && mappings.size() == ab_mappings && unsafe_frees == 0);
    check_domain(1, ab, 1);
    fail_channels = false;
    assert(allocate(3, bc, bc_rank) == 0);
    check_domain(3, bc, bc_rank);
    if constexpr (hbg_urma) {
        const auto &first = *h->domain_allocations.at(1);
        const auto &second = *h->domain_allocations.at(3);
        const uint64_t both[] = {
            reinterpret_cast<uint64_t>(first.device_ctx), reinterpret_cast<uint64_t>(second.device_ctx),
            reinterpret_cast<uint64_t>(first.device_ctx)
        };
        UrmaRunLease held, next;
        assert(acquire_hbg_urma_run(h, both + 1, 1, &held, true) == 0 && held.domains.size() == 1);
        assert(held.report_address() == second.urma_drain_report);
        auto &first_report = *new (reinterpret_cast<void *>(first.urma_drain_report)) UrmaDrainReport{};
        auto &second_report = *new (reinterpret_cast<void *>(second.urma_drain_report)) UrmaDrainReport{};
        first_report.state = second_report.state = UrmaDrainState::READY;
        first_report.published = second_report.published = 1;
        assert(acquire_hbg_urma_run(h, both, 3, &next, true) == COMM_DOMAIN_ADMISSION_STOPPED && next.domains.empty());
        assert(first_report.published == 1 && second_report.published == 1);
        assert(acquire_hbg_urma_run(h, both, 1, &next, true) == 0 && next.domains.size() == 1);
        assert(!first_report.published && second_report.published == 1);
        first_report.state = UrmaDrainState::READY;
        first_report.published = 1;
        next.retire_queues();
        next = {};
        held.retire_queues();
        held = {};
        fail_report_clear = true;
        assert(acquire_hbg_urma_run(h, both, 3, &next, true) == PTO_RUNTIME_ERR_INTERNAL && next.domains.empty());
        assert(!first.urma_run_active && !second.urma_run_active);
        assert(first.active_urma_leases == 0 && second.active_urma_leases == 0);
        fail_report_clear = false;
        assert(acquire_hbg_urma_run(h, both, 3, &next, true) == 0 && next.domains.size() == 2);
        assert(next.report_address() == first.urma_drain_report);
        assert(!first_report.published && first_report.state == UrmaDrainState::UNPROVEN);
        assert(second_report.published == 1 && second_report.state == UrmaDrainState::READY);
        assert(next.domains[0].binding.workspace == reinterpret_cast<uint64_t>(first.urma_workspace.addr));
        assert(next.domains[1].binding.workspace == reinterpret_cast<uint64_t>(second.urma_workspace.addr));
        assert(next.domains[0].binding.local_rank == 1 && next.domains[1].binding.local_rank == bc_rank);
        assert(next.domains[0].binding.row_owner != next.domains[1].binding.row_owner && queue_contents_idle(next));
        auto &channel = *channels.at(second.urma_comm);
        ++channel.sq_head;
        assert(!queue_contents_idle(next));
        ++channel.sq_tail;
        assert(queue_contents_idle(next));
        next.retire_queues();
        assert(acquire_hbg_urma_run(h, both + 1, 1, &held, true) == 0);
        assert(!second_report.published && second_report.state == UrmaDrainState::UNPROVEN);
        ++channel.sq_head;
        assert(queue_contents_idle(next) && !queue_contents_idle(held));  // The successor owns these submissions.
        assert(comm_release_domain_windows(h, 3, 2, bc_rank) == COMM_DOMAIN_ADMISSION_STOPPED);
        ++channel.sq_tail;
        assert(queue_contents_idle(held));
        held.retire_queues();
        held = {};
        assert(
            acquire_hbg_urma_run(h, both + 1, 1, &held, true) == COMM_DOMAIN_ADMISSION_STOPPED && held.domains.empty()
        );
        assert(comm_release_domain_windows(h, 3, 2, bc_rank) == COMM_DOMAIN_ADMISSION_STOPPED);
    }
    if (fail_release) {
        fail_destroy = true;
        const auto held = mappings.size();
        assert(comm_release_domain_windows(h, 3, 2, bc_rank) == COMM_RECLAMATION_UNCONFIRMED);
        assert(child_comms.size() == 2 && mappings.size() == held && unsafe_frees == 0);
        assert(h->cleanup_failed && h->domain_allocations.at(3)->cleanup_failed);
        assert(!h->domain_allocations.at(1)->cleanup_failed);
        check_domain(1, ab, 1);
        check_domain(3, bc, bc_rank);
        return;
    }
    assert(comm_release_domain_windows(h, 1, 2, 1) == 0);
    assert(child_comms.size() == 1 && unsafe_frees == 0);
    check_domain(3, bc, bc_rank);
    assert(comm_release_domain_windows(h, 3, 2, bc_rank) == 0);
    assert(child_comms.empty() && registrations.empty() && mappings.empty() && unsafe_frees == 0);
    delete h;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string scenario = argv[1];
    if (scenario == "vote_allows_other_drain_and_abort" || scenario == "destroy_vote_releases_urma_context_lock") {
        const bool destroying = scenario == "destroy_vote_releases_urma_context_lock";
        auto root = make_temp_dir("simpler-urma-vote-concurrency");
        CommHandle_ h{};
        h.nranks = 2;
        h.rootinfo_path = root + "/root";
        h.run_token = 11;
        h.teardown_vote_timeout_for_test = std::chrono::seconds(10);
        auto releasing = std::make_shared<DomainAllocation>();
        releasing->initialized = true;
        releasing->nranks = 2;
        h.domain_allocations.emplace(1, releasing);
        auto unrelated = std::make_shared<DomainAllocation>();
        alignas(128) UrmaDrainReport report{};
        unrelated->urma_drain_report = reinterpret_cast<uint64_t>(&report);
        unrelated->published_urma_context = 0x8000;
        unrelated->initialized = true;
        h.domain_allocations.emplace(2, unrelated);
        const auto bound = std::make_shared<UrmaCommContext>();
        bind_hbg_urma_comm(&h, bound);
        auto vote = std::async(std::launch::async, [&] {
            return destroying ? comm_destroy(&h) : comm_release_domain_windows(&h, 1, 2, 0);
        });
        const auto marker_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
        assert(
            file_marker_handshake::wait_for_marker(
                h.rootinfo_path, h.run_token, destroying ? "destroy_vote_0" : "alloc_1_release_vote_0", 0,
                file_marker_handshake::Stage::ARRIVAL_WAIT, marker_deadline, {}
            )
                .ok()
        );
        UrmaRunLease run;
        const uint64_t context = unrelated->published_urma_context;
        auto acquire = std::async(std::launch::async, [&] {
            return bound->acquire([&](void *comm) {
                return acquire_hbg_urma_run(static_cast<CommHandle>(comm), &context, 1, &run, true);
            });
        });
        assert(acquire.wait_for(std::chrono::seconds(4)) == std::future_status::ready);
        const int acquired = acquire.get();
        assert(vote.wait_for(std::chrono::seconds(0)) != std::future_status::ready);
        if (destroying) {
            assert(acquired == COMM_DOMAIN_ADMISSION_STOPPED && run.domains.empty());
        } else {
            assert(acquired == 0 && run.domains.size() == 1);
        }
        run = {};
        comm_notify_cleanup_failed(&h);
        assert(vote.get() == COMM_RECLAMATION_UNCONFIRMED);
        assert(h.cleanup_failed && h.domain_allocations.size() == 2);
        std::filesystem::remove_all(root);
        return 0;
    }
    if (scenario == "deferred_release_retry" || scenario == "deferred_destroy_retry") {
        const bool destroy_mode = scenario == "deferred_destroy_retry";
        fail_registration = 0;
        fail_destroy = false;
        fail_channels = false;
        fail_context_upload = false;
        fail_get_device = false;
        const std::string folder = make_temp_dir("simpler-urma-vote");
        const std::string root = folder + "/root";
        {
            std::ofstream rf(root);
            rf << "1";
            assert(rf.good());
        }
        const uint64_t token = 0x5151ULL;
        const uint64_t id = 1;
        const uint32_t ranks[] = {0, 1};
        const uint32_t urma = comm_workspace_bit(CommWorkspaceKind::URMA);

        int r0_to_r1[2], r1_to_r0[2];
        assert(pipe(r0_to_r1) == 0 && pipe(r1_to_r0) == 0);
        auto sync_step = [](int write_fd, int read_fd) {
            char b = 's';
            assert(write(write_fd, &b, 1) == 1);
            assert(read(read_fd, &b, 1) == 1);
        };

        auto run_rank = [&](int rank, int write_fd, int read_fd) {
            auto *h = new CommHandle_{};
            h->rank = rank;
            h->nranks = 2;
            h->rootinfo_path = root;
            h->run_token = token;
            h->hccl_comm = reinterpret_cast<HcclComm>(1);
            uint64_t ctx = 0, base = 0;
            size_t size = 0;
            assert(comm_alloc_domain_windows(h, id, ranks, 2, rank, 4096, urma, &ctx, &base, &size) == 0);
            assert(size == kHugePageBytes);
            UrmaRunLease lease;
            if (rank == 0) {
                assert(acquire_hbg_urma_run(h, &ctx, 1, &lease, true) == 0);
                assert(h->domain_allocations.at(id)->active_urma_leases.load(std::memory_order_acquire) == 1);
            } else {
                assert(h->domain_allocations.at(id)->active_urma_leases.load(std::memory_order_acquire) == 0);
            }

            sync_step(write_fd, read_fd);
            const int rc0 = destroy_mode ? comm_destroy(h) : comm_release_domain_windows(h, id, 2, rank);
            assert(rc0 == COMM_DOMAIN_ADMISSION_STOPPED);
            assert((destroy_mode ? h->destroy_vote_attempt : h->domain_allocations.at(id)->release_vote_attempt) == 1);
            assert(!h->cleanup_failed);
            assert(!std::ifstream(host_cleanup_failure_path(h)).good());
            assert(h->domain_allocations.count(id) == 1);
            assert(destroy_calls == 0);

            if (rank == 0) {
                lease.retire_queues();
                lease = {};
            }
            sync_step(write_fd, read_fd);
            const int rc1 = destroy_mode ? comm_destroy(h) : comm_release_domain_windows(h, id, 2, rank);
            assert(rc1 == 0);
            if (destroy_mode) {
                assert(destroy_calls == 2);
            } else {
                assert(h->domain_allocations.empty());
                assert(destroy_calls == 1);
                delete h;
            }
        };

        const pid_t child = fork();
        assert(child >= 0);
        if (child == 0) {
            close(r0_to_r1[1]);
            close(r1_to_r0[0]);
            run_rank(1, r1_to_r0[1], r0_to_r1[0]);
            _exit(0);
        }
        close(r0_to_r1[0]);
        close(r1_to_r0[1]);
        run_rank(0, r0_to_r1[1], r1_to_r0[0]);
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        close(r0_to_r1[1]);
        close(r1_to_r0[0]);
        for (const auto &entry : std::filesystem::directory_iterator(folder)) {
            const auto name = entry.path().filename().string();
            assert(name.find("_vote_") == std::string::npos);
        }
        std::filesystem::remove_all(folder);
        return 0;
    }
    fail_registration = scenario == "notify_registration" ? 2 : 0;
    fail_destroy = scenario == "destroy_failure";
    fail_channels = scenario == "notify_registration" || scenario == "channel_acquire" || scenario == "destroy_failure";
    fail_context_upload = scenario == "context_upload" || scenario == "late_import";
    fail_get_device = scenario == "early_get_device";
    fail_owner_allocation = scenario == "hbg_owner_allocation_failure";
    fail_owner_clear = scenario == "hbg_owner_clear_failure";
    if (scenario == "peer_import") peer_failure = PeerFailure::IMPORT;
    if (scenario == "peer_reserve") peer_failure = PeerFailure::RESERVE;
    if (scenario == "peer_map") peer_failure = PeerFailure::MAP;
    const std::string folder = make_temp_dir("simpler-urma-lifecycle");
    auto *h = new CommHandle_{};
    h->rank = 0;
    h->nranks = 2;
    h->rootinfo_path = folder + "/root";
    h->hccl_comm = reinterpret_cast<HcclComm>(1);
    if (scenario == "overlap_subset" || scenario == "overlap_reordered" || scenario == "overlap_release_failure") {
        const auto ranks = scenario == "overlap_subset" ? std::vector<uint32_t>{1, 2} : std::vector<uint32_t>{2, 1};
        test_overlapping_domains(h, ranks, scenario == "overlap_release_failure");
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "base_destroy") {
        h->nranks = 1;
        fail_destroy = true;
        assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
        assert(destroy_calls == 1 && h->hccl_comm == reinterpret_cast<HcclComm>(1));
        assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
        assert(destroy_calls == 1);
        std::filesystem::remove_all(folder);
        return 0;
    }
    const uint64_t id = 1;
    const bool mapped = peer_failure != PeerFailure::NONE || scenario == "late_import" || scenario == "mapped_success";
    assert(domain_write_announce(h->rootinfo_path, id, 1, h->run_token, getpid(), 1, mapped ? 42 : 0));
    for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
        if (scenario == "abort_unpublished" && std::strcmp(phase, "release") == 0) continue;
        std::ofstream marker(barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, phase), 1));
        marker << "1";
    }
    if (scenario != "abort_unpublished") {
        for (const char *vote_phase : {"release_vote_0", "release_vote_1", "release_vote_2"}) {
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(id, vote_phase), 1), "R"
                )
            );
        }
    }
    const uint32_t ranks[] = {0, 1};
    uint64_t ctx = 0, base = 0;
    size_t size = 0;
    const uint32_t urma = comm_workspace_bit(CommWorkspaceKind::URMA);
    if (scenario == "mixed_engines") {
        for (auto other : {CommWorkspaceKind::SDMA, CommWorkspaceKind::RDMA, CommWorkspaceKind::CCU}) {
            const auto mask = urma | comm_workspace_bit(other);
            assert(
                comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, mask, &ctx, &base, &size) ==
                COMM_DOMAIN_WORKSPACE_UNSUPPORTED
            );
        }
        assert(!h->last_allocation_id && h->domain_allocations.empty() && mappings.empty());
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    const int rc = comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, mapped ? 0 : urma, &ctx, &base, &size);
    if (fail_owner_allocation || fail_owner_clear) {
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0 && base == 0 && size == 0);
        const auto &allocation = *h->domain_allocations.at(id);
        assert(!allocation.initialized && allocation.urma_workspace.addr != nullptr && !allocation.urma_row_owner);
        assert(!allocation.urma_drain_report);
        assert((allocation.urma_row_owner_storage != nullptr) == fail_owner_clear);
        assert(child_comms.size() == 1 && !registrations.empty() && destroy_calls == 0 && unsafe_frees == 0);
        assert(comm_abort_domain_windows(h, id, 2, 0) == 0);
        assert(h->domain_allocations.empty() && registrations.empty() && mappings.empty() && child_comms.empty());
        assert(destroy_calls == 1 && unsafe_frees == 0);
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (mapped) {
        assert(peer_import_calls == 1 && peer_enable_calls == 1 && export_calls == 1);
        assert(
            last_physical_mem_attr == ACL_HBM_MEM_NORMAL &&
            local_reserve_page_types == std::vector<uint64_t>({NORMAL_PAGE_TYPE})
        );
        if (scenario == "mapped_success") {
            assert(rc == 0 && ctx != 0 && size == kNormalPageBytes);
            const auto &windows = reinterpret_cast<CommContext *>(ctx)->windowsIn;
            assert(windows[0] == base && peer_mappings.count(reinterpret_cast<void *>(windows[1])) == 1);
            assert(comm_release_domain_windows(h, id, 2, 0) == 0);
        } else {
            assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0);
            aclrtDrvMemHandle late_import = nullptr;
            if (scenario == "late_import") {
                assert(last_exported != 0 && !exported_resources.at(last_exported).expired());
                assert(aclrtMemImportFromShareableHandle(last_exported, 1, &late_import) == ACL_SUCCESS);
                assert(physical_resources.at(late_import) == exported_resources.at(last_exported).lock());
            } else {
                assert(injected_peer_failures == 1);
            }
            assert(comm_abort_domain_windows(h, id, 2, 0) == 0);
            if (late_import != nullptr) {
                assert(physical_handles == 1 && !exported_resources.at(last_exported).expired());
                assert(aclrtFreePhysical(late_import) == ACL_SUCCESS);
                assert(exported_resources.at(last_exported).expired());
            }
        }
        assert(imported_handles.empty() && peer_mappings.empty() && mappings.empty() && physical_handles == 0);
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    assert(peer_import_calls == 0 && peer_enable_calls == 0 && export_calls == 0 && last_exported == 0);
    if (scenario != "early_get_device") {
        assert(
            last_physical_mem_attr == ACL_HBM_MEM_HUGE &&
            local_reserve_page_types == std::vector<uint64_t>({HUGE_PAGE_TYPE})
        );
    }
    if (scenario == "abort_unpublished") {
        assert(rc == 0 && ctx != 0);
        assert(comm_abort_domain_windows(h, id, 2, 0) == 0);
        assert(h->domain_allocations.empty() && registrations.empty() && mappings.empty());
        assert(destroy_calls == 1 && unsafe_frees == 0);
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "deferred_teardown_refuses_scalar_acquire") {
        assert(rc == 0 && ctx);
        UrmaRunLease use, other;
        assert(acquire_hbg_urma_run(h, &ctx, 1, &use, true) == 0 && use.domains.size() == 1);
        use.retire_queues();
        use = {};
        assert(comm_defer_domain_release_vote(h, id, 2, 0) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(acquire_hbg_urma_run(h, &ctx, 1, &other, true) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(other.domains.empty());
        h->domain_allocations.at(id)->release_requested = false;
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, "destroy_vote_0", 1), "R"
            )
        );
        assert(comm_defer_destroy_vote(h) == COMM_DOMAIN_ADMISSION_STOPPED);
        uint64_t rejected_ctx = 0, rejected_base = 0;
        size_t rejected_size = 0;
        assert(
            comm_alloc_domain_windows(
                h, id + 1, ranks, 2, h->rank, 4096, urma, &rejected_ctx, &rejected_base, &rejected_size
            ) == COMM_DOMAIN_ADMISSION_STOPPED
        );
        assert(rejected_ctx == 0 && rejected_base == 0 && rejected_size == 0);
        assert(acquire_hbg_urma_run(h, &ctx, 1, &other, true) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(other.domains.empty());
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "hbg_lease" || scenario == "hbg_capture_rejected" || scenario == "lease_owner_allocation_failure") {
        auto &allocation = *h->domain_allocations.at(id);
        UrmaRunLease lease;
        const uint64_t foreign = ctx + 1;
        assert(acquire_hbg_urma_run(h, &foreign, 1, &lease, true) == 0 && lease.domains.empty());

        if (scenario == "hbg_capture_rejected") {
            assert(acquire_hbg_urma_run(h, &foreign, 1, &lease, false) == 0 && lease.domains.empty());
            assert(acquire_hbg_urma_run(h, &ctx, 1, &lease, false) == PTO_RUNTIME_ERR_UNSUPPORTED);
            assert(lease.domains.empty() && !allocation.urma_run_active && allocation.active_urma_leases == 0);
        }
        if (scenario == "lease_owner_allocation_failure") {
            for (const int fail_at : {0, 1, 2}) {
                allocations_before_failure = fail_at;
                const int rc = acquire_hbg_urma_run(h, &ctx, 1, &lease, true);
                allocations_before_failure = -1;
                assert(rc == COMM_DOMAIN_URMA_CONFIG_INVALID && lease.domains.empty());
                assert(!allocation.urma_run_active && allocation.active_urma_leases == 0);
            }
        }

        assert(acquire_hbg_urma_run(h, &ctx, 1, &lease, true) == 0 && lease.domains.size() == 1);
        const auto &binding = lease.domains.front().binding;
        assert(mappings.at(allocation.urma_row_owner_storage) == kOwnerFixtureAllocation);
        assert(allocation.urma_drain_report == binding.row_owner + 2 * sizeof(UrmaRowOwner));
        assert(allocation.urma_drain_report % alignof(UrmaRowOwner) == 0);
        assert(binding.workspace == reinterpret_cast<uint64_t>(allocation.urma_workspace.addr));
        assert(
            binding.row_owner == allocation.urma_row_owner &&
            binding.local_rank == static_cast<uint32_t>(allocation.rank)
        );
        assert(allocation.urma_run_active && allocation.active_urma_leases == 1);
        assert(queue_contents_idle(lease) && !domain_drained(allocation));

        auto &channel = *channels.at(allocation.urma_comm);
        ++channel.sq_head;
        assert(!queue_contents_idle(lease));
        UrmaRunLease successor;
        if (scenario == "hbg_capture_rejected") {
            assert(acquire_hbg_urma_run(h, &ctx, 1, &successor, false) == PTO_RUNTIME_ERR_UNSUPPORTED);
            assert(successor.domains.empty() && allocation.urma_run_active && allocation.active_urma_leases == 1);
        }
        assert(acquire_hbg_urma_run(h, &ctx, 1, &successor, true) == COMM_DOMAIN_ADMISSION_STOPPED);
        ++channel.sq_tail;
        assert(queue_contents_idle(lease));
        lease.retire_queues();
        assert(!allocation.urma_run_active && allocation.active_urma_leases == 1);
        assert(!domain_drained(allocation));
        lease = {};
        assert(domain_drained(allocation));
        assert(comm_release_domain_windows(h, id, 2, 0) == 0);
        assert(child_comms.empty() && registrations.empty() && mappings.empty() && unsafe_frees == 0);
        h->nranks = 1;  // The peer's child resources are already closed.
        assert(comm_destroy(h) == 0);
        std::filesystem::remove_all(folder);
        return 0;
    }

    if (scenario == "release_destroy_failure") {
        assert(rc == 0 && ctx != 0);
        fail_destroy = true;
        const auto held = mappings.size();
        assert(comm_release_domain_windows(h, id, 2, 0) == COMM_RECLAMATION_UNCONFIRMED);
        assert(destroy_calls == 1 && h->domain_allocations.count(id) == 1);
        assert(mappings.size() == held && registrations.size() == 1 && unsafe_frees == 0);
        assert(comm_release_domain_windows(h, id, 2, 0) == COMM_RECLAMATION_UNCONFIRMED);
        assert(destroy_calls == 1 && mappings.size() == held);
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "finalize_live" || scenario == "finalize_undrained") {
        assert(rc == 0 && ctx != 0);
        if (scenario == "finalize_undrained") {
            channels.begin()->second->sq_head = 1;
            const auto held = mappings.size();
            assert(comm_destroy(h) == COMM_RECLAMATION_UNCONFIRMED);
            assert(destroy_calls == 0 && mappings.size() == held && unsafe_frees == 0);
        } else {
            const auto root = h->rootinfo_path;
            const auto token = h->run_token;
            std::thread peer([&] {
                assert(
                    file_marker_handshake::publish_marker(
                        file_marker_handshake::marker_path(root, token, "destroy_vote_0", 1), "R"
                    )
                );
                assert(file_marker_handshake::destroy_barrier(root, 1, 2, token).ok());
                assert(file_marker_handshake::release_after_cleanup(root, 1, 2, token).ok());
            });
            assert(comm_destroy(h) == 0);
            peer.join();
            assert(destroyed.size() == 2 && destroyed[0] == reinterpret_cast<HcclComm>(101));
            assert(destroyed[1] == reinterpret_cast<HcclComm>(1));
            assert(registrations.empty() && mappings.empty() && unsafe_frees == 0);
        }
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "success" || scenario == "undrained" || scenario == "cqe_pending") {
        assert(rc == 0 && ctx != 0);
        const auto &allocation = *h->domain_allocations.at(id);
        assert(mappings.at(allocation.urma_workspace_addr) == allocation.urma_workspace.bytes);
        assert(!allocation.urma_row_owner_storage && !allocation.urma_row_owner && !allocation.urma_drain_report);
        const auto saved = mappings.size();
        assert(registrations.size() == 1 && child_comms.size() == 1);
        if (scenario == "undrained" || scenario == "cqe_pending") {
            if (scenario == "undrained") channels.begin()->second->sq_head = 1;
            else channels.begin()->second->cq_tail = 1;
            assert(comm_release_domain_windows(h, id, 2, 0) != 0);
            assert(destroy_calls == 0 && mappings.size() == saved && unsafe_frees == 0);
        } else {
            const uint64_t second_id = 2;
            assert(domain_write_announce(h->rootinfo_path, second_id, 1, h->run_token, getpid(), 1, 0));
            for (const char *phase : {"p2p_ready", "release", "release_consumed"}) {
                std::ofstream marker(
                    barrier_marker_path(h->rootinfo_path, h->run_token, domain_barrier_tag(second_id, phase), 1)
                );
                marker << "1";
            }
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(
                        h->rootinfo_path, h->run_token, domain_barrier_tag(second_id, "release_vote_0"), 1
                    ),
                    "R"
                )
            );
            uint64_t second_ctx = 0;
            assert(comm_alloc_domain_windows(h, second_id, ranks, 2, 0, 4096, 2, &second_ctx, &base, &size) == 0);
            assert(size == kHugePageBytes);
            assert(child_comms.size() == 2 && registrations.size() == 2);
            assert(comm_release_domain_windows(h, id, 2, 0) == 0);
            assert(destroy_calls == 1 && mappings.size() == saved && registrations.size() == 1 && unsafe_frees == 0);
            assert(reinterpret_cast<CommContext *>(second_ctx)->rankNum == 2);
            assert(h->hccl_comm == reinterpret_cast<HcclComm>(1));
            const auto prior_registrations = registration_calls;
            uint64_t rejected_ctx = 0;
            assert(comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, 2, &rejected_ctx, &base, &size) != 0);
            assert(registration_calls == prior_registrations && mappings.size() == saved);
            assert(child_comms.size() == 1 && unsafe_frees == 0);
            assert(comm_release_domain_windows(h, second_id, 2, 0) == 0);
            assert(destroy_calls == 2 && mappings.empty() && registrations.empty() && unsafe_frees == 0);
            delete h;
        }
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "early_get_device") {
        assert(rc == COMM_DOMAIN_URMA_CONFIG_INVALID && ctx == 0);
        assert(mappings.empty() && registrations.empty() && physical_handles == 0);
        assert(h->domain_allocations.empty() && destroy_calls == 0 && unsafe_frees == 0);
        delete h;
        std::filesystem::remove_all(folder);
        return 0;
    }
    assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && ctx == 0);
    assert(h->domain_allocations.count(id) == 1);
    assert(destroy_calls == 0 && unsafe_frees == 0);
    assert(!mappings.empty() && !registrations.empty());
    const int abort_rc = comm_abort_domain_windows(h, id, 2, 0);
    assert(abort_rc == (fail_destroy ? COMM_RECLAMATION_UNCONFIRMED : 0));
    assert(registration_calls == 2);
    assert(channel_calls == (fail_registration == 2 ? 0 : 1));
    assert(unsafe_frees == 0);
    assert(destroy_calls == 1);
    if (fail_destroy) {
        assert(h->domain_allocations.count(id) == 1);
        assert(!mappings.empty() && !registrations.empty());
        const int calls = destroy_calls;
        const auto held = mappings.size();
        assert(comm_release_domain_windows(h, id, 2, 0) != 0);
        assert(destroy_calls == calls && mappings.size() == held && unsafe_frees == 0);
    } else {
        assert(h->domain_allocations.empty());
        assert(mappings.empty() && physical_handles == 0 && registrations.empty() && child_comms.empty());
        const int prior_registrations = registration_calls;
        const int prior_destroy_calls = destroy_calls;
        assert(comm_alloc_domain_windows(h, id, ranks, 2, 0, 4096, 2, &ctx, &base, &size) != 0);
        assert(registration_calls == prior_registrations && destroy_calls == prior_destroy_calls);
        assert(mappings.empty() && physical_handles == 0);
        delete h;
    }
    // Every local and imported window relies on MapMem's owner grant; an
    // explicit access grant fails this fixture.
    assert(explicit_access_calls == 0);
    std::filesystem::remove_all(folder);
}
extern "C" errno_t memcpy_s(void *dest, size_t capacity, const void *src, size_t count) {
    assert(count <= capacity);
    std::memcpy(dest, src, count);
    return 0;
}
extern "C" errno_t memset_s(void *dest, size_t capacity, int value, size_t count) {
    assert(count <= capacity);
    std::memset(dest, value, count);
    return 0;
}
extern "C" HcclResult HcclRankGraphGetLayers(HcclComm, uint32_t **, uint32_t *) { return HCCL_E_INTERNAL; }
extern "C" HcclResult
HcclRankGraphGetEndpointInfo(HcclComm, uint32_t, const EndpointDesc *, EndpointAttr, uint32_t, void *) {
    return HCCL_E_INTERNAL;
}
extern "C" HcclResult HcclChannelConfigCreate(HcclChannelConfig *) { return HCCL_E_INTERNAL; }
extern "C" HcclResult HcclChannelConfigDestroy(HcclChannelConfig) { return HCCL_E_INTERNAL; }
extern "C" HcclResult HcclChannelConfigSetInt(HcclChannelConfig, HcclChannelConfigType, uint32_t) {
    return HCCL_E_INTERNAL;
}
extern "C" HcclResult HcclChannelConfigSetStr(HcclChannelConfig, HcclChannelConfigType, const char *) {
    return HCCL_E_INTERNAL;
}
extern "C" HcclResult HcclChannelAcquireWithConfig(
    HcclComm, CommEngine, const HcclChannelDesc *, uint32_t, HcclChannelConfig, ChannelHandle *
) {
    return HCCL_E_INTERNAL;
}
