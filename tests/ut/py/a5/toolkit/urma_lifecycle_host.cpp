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
extern "C" void *__real__Znwm(size_t);
extern "C" void *__wrap__Znwm(size_t size) {
    if (allocations_before_failure == 0) {
        allocations_before_failure = -1;
        throw std::bad_alloc();
    }
    if (allocations_before_failure > 0) --allocations_before_failure;
    return __real__Znwm(size);
}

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
constexpr size_t kOwnerFixtureBytes = 2 * sizeof(UrmaRowOwner);
constexpr size_t kOwnerFixtureAllocation = kOwnerFixtureBytes + alignof(UrmaRowOwner) - 1;
bool fail_owner_allocation = false;
bool fail_owner_clear = false;
int physical_handles = 0;
bool fail_get_device = false;
struct PhysicalAllocation {};
std::unordered_map<aclrtDrvMemHandle, std::shared_ptr<PhysicalAllocation>> physical_resources;
std::unordered_map<uint64_t, std::weak_ptr<PhysicalAllocation>> exported_resources;
uint64_t last_exported = 0;
bool fail_context_upload = false;
const void *fail_queue_read = nullptr;
void *fail_queue_write = nullptr;
constexpr uint64_t aiv_alias = uint64_t{1} << 61;
int blocked_control_waits = 0;
bool reject_next_control_launch = false;
bool revoke_on_control_stream_creation = false;
int last_control_budget = 0;
int control_launches = 0;
int control_images = 0;
int control_syncs = 0;
int allowed_control_completions = -1;
const auto run_context = reinterpret_cast<aclrtContext>(0x501);
thread_local aclrtContext thread_context = nullptr;
thread_local bool inside_poll = false;
std::atomic<bool> refuse_scan_context{false};
std::atomic<unsigned> rejected_scan_contexts{0};
auto fixture_launch_gate = std::make_shared<UrmaLaunchGate>();
std::atomic<int> control_queries{0};

std::string make_temp_dir(const char *prefix) {
    const char *base = std::getenv("TMPDIR");
    if (base == nullptr || base[0] == '\0') base = "/tmp";
    std::string tmpl = std::string(base) + "/" + prefix + "-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    assert(mkdtemp(buf.data()) != nullptr);
    return std::string(buf.data());
}

// Suspend the host copy while the polling thread keeps checking the same Run.
struct ScanProbe {
    std::mutex mutex;
    std::condition_variable changed;
    const void *header{};
    const void *late_cqe{};
    bool hold{};
    bool entered{};
    unsigned copies{};
    unsigned header_reads{};
    unsigned poll_copies{};
    std::thread::id scanner;
    std::atomic<uint32_t> word{0};
    std::atomic<unsigned> pending_reads{0};
    unsigned complete_after_pending_reads{};
    std::unordered_set<const void *> slow_sq_heads;
    bool hold_slow_head{false};
    bool slow_head_entered{false};
    std::atomic<unsigned> slow_head_reads{0};
} scan_probe;

}  // namespace

namespace detail {
struct HbgStoppedQueueScanTestPeer {
    static uint64_t completed(const UrmaRunLease &use) {
        const auto &scan = static_cast<const HbgStoppedQueueScan &>(*use.stopped_scan);
        std::lock_guard lock(scan.thread->mutex);
        return scan.completed_;
    }

    static void await_completion(const UrmaRunLease &use, uint64_t previous) {
        const auto &scan = static_cast<const HbgStoppedQueueScan &>(*use.stopped_scan);
        std::unique_lock lock(scan.thread->mutex);
        assert(scan.thread->changed.wait_for(lock, std::chrono::seconds(4), [&] {
            return scan.completed_ != previous;
        }));
    }
};
}  // namespace detail

namespace {
using detail::HbgStoppedQueueScanTestPeer;

void await_control_sync(int previous, int max_budget, int launches) {
    std::unique_lock lock(scan_probe.mutex);
    assert(scan_probe.changed.wait_for(lock, std::chrono::seconds(4), [&] {
        return control_syncs > previous;
    }));
    assert(last_control_budget > 0 && last_control_budget <= max_budget);
    assert(control_launches == launches);
}

struct ControlStream {
    std::optional<simpler::urma::QueueCommand> pending;
};
std::unordered_set<ControlStream *> control_streams;

struct FixtureAivMemory {
    static bool read64(uint64_t address, uint64_t &word) {
        assert(address & aiv_alias);
        const auto *source = reinterpret_cast<const void *>(address ^ aiv_alias);
        if (source == scan_probe.late_cqe) {
            const uint32_t dw0 = scan_probe.word.load();
            if (dw0 == 0 && ++scan_probe.pending_reads == scan_probe.complete_after_pending_reads)
                scan_probe.word = 1u << 2;
            uint32_t dw1 = 0;
            std::memcpy(&dw1, static_cast<const char *>(source) + sizeof(uint32_t), sizeof(dw1));
            word = static_cast<uint64_t>(dw0) | (static_cast<uint64_t>(dw1) << 32);
            return true;
        }
        if (source == fail_queue_read) return false;
        std::memcpy(&word, source, sizeof(word));
        return true;
    }
    static bool write(uint64_t address, uint32_t word) {
        assert(address & aiv_alias);
        auto *destination = reinterpret_cast<void *>(address ^ aiv_alias);
        if (destination == fail_queue_write) return false;
        std::memcpy(destination, &word, sizeof(word));
        return true;
    }
};
enum class PeerFailure { NONE, IMPORT, RESERVE, MAP };
PeerFailure peer_failure = PeerFailure::NONE;
bool peer_reserve_pending = false;
int peer_import_calls = 0;
int peer_enable_calls = 0;
int injected_peer_failures = 0;
int explicit_access_calls = 0;
std::unordered_set<aclrtDrvMemHandle> imported_handles;
std::unordered_set<void *> peer_mappings;

uint64_t remote_window_address(HcclComm comm, uint32_t base_rank) {
    return 0x300000000000ULL + (reinterpret_cast<uintptr_t>(comm) * COMM_MAX_RANK_NUM + base_rank) * 8192;
}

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

extern "C" aclError aclrtHostRegisterV2(void *, uint64_t, uint32_t) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtHostGetDevicePointer(void *, void **, uint32_t) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtHostUnregister(void *) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclrtGetDevice(int32_t *id) {
    if (fail_get_device) return 1;
    *id = 0;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtGetCurrentContext(aclrtContext *context) {
    *context = thread_context;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtSetCurrentContext(aclrtContext context) {
    if (refuse_scan_context) {
        ++rejected_scan_contexts;
        return ACL_ERROR_FAILURE;
    }
    thread_context = context;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMalloc(void **out, size_t bytes, aclrtMemMallocPolicy) {
    if (bytes == kOwnerFixtureAllocation && fail_owner_allocation) return ACL_ERROR_FAILURE;
    const auto rc = map_buffer(out, bytes);
    if (rc == ACL_SUCCESS && bytes == kOwnerFixtureAllocation) std::memset(*out, 0xa5, bytes);
    return rc;
}
extern "C" aclError aclrtFree(void *p) { return unmap_buffer(p); }
extern "C" aclError aclrtMemcpy(void *out, size_t, const void *in, size_t bytes, aclrtMemcpyKind kind) {
    assert(!((reinterpret_cast<uint64_t>(out) | reinterpret_cast<uint64_t>(in)) & aiv_alias));
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST && scan_probe.slow_sq_heads.count(in)) {
        ++scan_probe.slow_head_reads;
        {
            std::unique_lock lock(scan_probe.mutex);
            if (scan_probe.hold_slow_head) {
                scan_probe.slow_head_entered = true;
                scan_probe.changed.notify_all();
                assert(scan_probe.changed.wait_for(lock, std::chrono::seconds(4), [] {
                    return !scan_probe.hold_slow_head;
                }));
            }
        }
    }
    if (scan_probe.header && kind == ACL_MEMCPY_DEVICE_TO_HOST) {
        std::unique_lock lock(scan_probe.mutex);
        if (inside_poll) {
            ++scan_probe.poll_copies;
            return ACL_ERROR_FAILURE;
        }
        assert(thread_context == run_context);
        if (scan_probe.scanner == std::thread::id{}) scan_probe.scanner = std::this_thread::get_id();
        assert(scan_probe.scanner == std::this_thread::get_id());
        ++scan_probe.copies;
        if (in == scan_probe.header) ++scan_probe.header_reads;
        if (in == scan_probe.header && scan_probe.hold) {
            scan_probe.entered = true;
            scan_probe.changed.notify_all();
            assert(scan_probe.changed.wait_for(lock, std::chrono::seconds(4), [] {
                return !scan_probe.hold;
            }));
        }
    }
    if (fail_context_upload && bytes == sizeof(CommContext)) return 1;
    if (fail_queue_read != nullptr && kind == ACL_MEMCPY_DEVICE_TO_HOST && in == fail_queue_read) return 1;
    if (fail_queue_write != nullptr && kind == ACL_MEMCPY_HOST_TO_DEVICE && out == fail_queue_write) return 1;
    std::memcpy(out, in, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtBinaryLoadFromFile(const char *path, aclrtBinaryLoadOptions *, aclrtBinHandle *binary) {
    assert(std::filesystem::path(path).filename() == "ccu_event_trigger.o");
    ++control_images;
    *binary = reinterpret_cast<aclrtBinHandle>(1);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtBinaryGetFunction(aclrtBinHandle, const char *name, aclrtFuncHandle *function) {
    assert(std::strcmp(name, "simpler_urma_queue_control") == 0);
    *function = reinterpret_cast<aclrtFuncHandle>(1);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtBinaryUnLoad(aclrtBinHandle) {
    assert(control_images > 0);
    --control_images;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtCreateStream(aclrtStream *stream) {
    if (revoke_on_control_stream_creation) fixture_launch_gate->revoke();
    auto *state = new ControlStream;
    control_streams.insert(state);
    *stream = reinterpret_cast<aclrtStream>(state);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDestroyStream(aclrtStream stream) {
    auto *state = reinterpret_cast<ControlStream *>(stream);
    assert(!state->pending && control_streams.erase(state));
    delete state;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtLaunchKernelWithHostArgs(
    aclrtFuncHandle, uint32_t blocks, aclrtStream stream, aclrtLaunchKernelCfg *config, void *args, size_t bytes,
    aclrtPlaceHolderInfo *, size_t
) {
    auto *state = reinterpret_cast<ControlStream *>(stream);
    assert(control_streams.count(state) && !state->pending && blocks == 1);
    assert(config->attrs[0].value.engineType == ACL_RT_ENGINE_TYPE_AIV);
    assert(bytes == sizeof(simpler::urma::QueueCommand));
    if (reject_next_control_launch) {
        reject_next_control_launch = false;
        return ACL_ERROR_FAILURE;
    }
    state->pending = *static_cast<const simpler::urma::QueueCommand *>(args);
    ++control_launches;
    return ACL_SUCCESS;
}
static void finish_control_command(ControlStream &stream) {
    if (!stream.pending) return;
    const auto &command = *stream.pending;
    uint32_t cqe_error = 0;
    const auto result = simpler::urma::execute_queue_command(FixtureAivMemory{}, command, &cqe_error);
    *reinterpret_cast<uint32_t *>(command.result_address) = (cqe_error << 16) | static_cast<uint32_t>(result);
    stream.pending.reset();
}
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t timeout) {
    auto *state = reinterpret_cast<ControlStream *>(stream);
    if (!control_streams.count(state)) return ACL_SUCCESS;
    {
        std::lock_guard lock(scan_probe.mutex);
        ++control_syncs;
        last_control_budget = timeout;
        scan_probe.changed.notify_all();
    }
    if (blocked_control_waits > 0) {
        --blocked_control_waits;
        std::this_thread::sleep_for(std::chrono::milliseconds(timeout));
        return ACL_ERROR_RT_STREAM_SYNC_TIMEOUT;
    }
    finish_control_command(*state);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtStreamQuery(aclrtStream stream, aclrtStreamStatus *status) {
    auto *state = reinterpret_cast<ControlStream *>(stream);
    assert(control_streams.count(state));
    ++control_queries;
    if (state->pending && allowed_control_completions == 0) {
        *status = ACL_STREAM_STATUS_NOT_READY;
        return ACL_SUCCESS;
    }
    if (state->pending && allowed_control_completions > 0) --allowed_control_completions;
    finish_control_command(*state);
    *status = ACL_STREAM_STATUS_COMPLETE;
    return ACL_SUCCESS;
}

static int acquire_test_run(CommHandle handle, const uint64_t *scalars, int32_t count, UrmaRunLease *use) {
    const int rc = acquire_hbg_urma_run(handle, scalars, count, use);
    if (rc == 0 && use->stopped_scan) {
        fixture_launch_gate->track(use->stopped_scan->thread);
        use->launch_permission = fixture_launch_gate;
    }
    return rc;
}

static bool drained(UrmaRunLease &lease, bool device_usable = true) {
    auto saved = lease.launch_permission;
    if (!device_usable) lease.launch_permission.reset();
    const auto status = lease.check_stopped_queues(UrmaWait::for_ms(100));
    lease.launch_permission = saved;
    return status == UrmaScanState::READY;
}

static UrmaScanState poll(UrmaRunLease &lease) {
    inside_poll = true;
    const auto result = lease.check_stopped_queues(UrmaWait::poll());
    inside_poll = false;
    return result;
}

// Fetch one worker scan submitted in Poll mode before the test edits its queue.
static UrmaScanState poll_scan(UrmaRunLease &lease) {
    assert(poll(lease) == UrmaScanState::PENDING);
    return lease.check_stopped_queues_once(UrmaWait::for_ms(4000));
}
extern "C" aclError aclrtMemset(void *out, size_t, int32_t value, size_t bytes) {
    if (bytes == kOwnerFixtureBytes && fail_owner_clear) return ACL_ERROR_FAILURE;
    std::memset(out, value, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMallocPhysical(aclrtDrvMemHandle *out, size_t, const aclrtPhysicalMemProp *, uint64_t) {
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
    for (const auto &entry : registrations)
        for (const auto &mem : entry.second)
            if (mem.addr == address) ++unsafe_frees;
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
extern "C" aclError aclrtMemGetAllocationGranularity(aclrtPhysicalMemProp *, aclrtMemGranularityOptions, size_t *n) {
    *n = 4096;
    return ACL_SUCCESS;
}
extern "C" aclError
aclrtMemExportToShareableHandle(aclrtDrvMemHandle handle, aclrtMemHandleType, uint64_t, uint64_t *out) {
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
            assert(ctx != 0 && base != 0 && size == 4096);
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
        const auto &ctx = *alloc.device_ctx;
        const uint32_t peer = 1 - rank;
        assert(ctx.rankId == rank && ctx.rankNum == ranks.size());
        assert(ctx.windowsIn[rank] == reinterpret_cast<uint64_t>(alloc.local_buf));
        assert(ctx.windowsIn[peer] == 0 && alloc.peer_windows.empty());
        assert(peer_import_calls == 0 && peer_enable_calls == 0 && last_exported == 0);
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
        assert(acquire_test_run(h, both + 1, 1, &held) == 0 && held.domains.size() == 1);
        assert(acquire_test_run(h, both, 3, &next) == COMM_DOMAIN_ADMISSION_STOPPED && next.domains.empty());
        assert(acquire_test_run(h, both, 1, &next) == 0 && next.domains.size() == 1);
        next.retire_queues();
        next = {};
        held.retire_queues();
        held = {};
        assert(acquire_test_run(h, both, 3, &next) == 0 && next.domains.size() == 2);
        assert(next.domains[0].binding.workspace == reinterpret_cast<uint64_t>(first.urma_workspace.addr));
        assert(next.domains[1].binding.workspace == reinterpret_cast<uint64_t>(second.urma_workspace.addr));
        assert(next.domains[0].binding.local_rank == 1 && next.domains[1].binding.local_rank == bc_rank);
        assert(next.domains[0].binding.row_owner != next.domains[1].binding.row_owner && drained(next));
        auto &channel = *channels.at(second.urma_comm);
        ++channel.sq_head;
        assert(!drained(next));
        ++channel.sq_tail;
        assert(drained(next));
        next.retire_queues();
        assert(acquire_test_run(h, both + 1, 1, &held) == 0);
        ++channel.sq_head;
        assert(drained(next) && !drained(held));  // The successor owns these submissions.
        assert(comm_release_domain_windows(h, 3, 2, bc_rank) == COMM_DOMAIN_ADMISSION_STOPPED);
        ++channel.sq_tail;
        assert(drained(held));
        held.retire_queues();
        held = {};
        assert(acquire_test_run(h, both + 1, 1, &held) == COMM_DOMAIN_ADMISSION_STOPPED && held.domains.empty());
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

class ScanWaitWitness {
public:
    UrmaWait budget(int timeout_ms) {
        auto mode = UrmaWait::for_ms(timeout_ms);
        mode.expired_fn = [](void *value) {
            auto &self = *static_cast<ScanWaitWitness *>(value);
            if (!self.signalled_.exchange(true)) self.entered_.set_value();
            return false;
        };
        mode.expired_ctx = this;
        return mode;
    }

    void await_entry() { assert(entered_.get_future().wait_for(std::chrono::seconds(4)) == std::future_status::ready); }

private:
    std::promise<void> entered_;
    std::atomic_bool signalled_{false};
};

static void test_background_poll(const std::string &scenario) {
    const bool abandon = scenario == "abandon_poll";
    const bool foreground_only = scenario == "foreground_d2h";
    const bool revoke_during_scan = scenario == "revoke_poll";
    using State = UrmaScanState;
    using namespace std::chrono_literals;
    simpler::test::UrmaQueueFixture queues;
    queues.info.rankCount = 4;
    queues.info.rowsPerPeer = 2;
    constexpr unsigned last = simpler::test::kRows - 1;
    for (auto &cq : queues.cq) {
        cq.bufAddr |= aiv_alias;
        cq.dbAddr |= aiv_alias;
    }
    queues.sq_head[last] = queues.sq[last].submittedWqeCount = 1;
    CommContext device_ctx{};
    CommHandle_ h{};
    auto allocation = std::make_shared<DomainAllocation>();
    h.domain_allocations.emplace(1, allocation);
    allocation->nranks = queues.info.rankCount;
    allocation->initialized = true;
    allocation->device_ctx = &device_ctx;
    allocation->published_urma_context = reinterpret_cast<uint64_t>(&device_ctx);
    UrmaRowOwner owners[simpler::test::kRows]{};
    allocation->urma_row_owner = reinterpret_cast<uint64_t>(owners);
    allocation->urma_aiv_count = queues.info.rowsPerPeer / queues.info.jettiesPerCore;
    allocation->workspace_config.urma_jetties_per_aiv = queues.info.jettiesPerCore;
    allocation->urma_workspace.addr = &queues.info;
    allocation->urma_workspace.bytes = queues.workspace_size();
    allocation->urma_workspace.impl = reinterpret_cast<decltype(allocation->urma_workspace.impl)>(&queues);
    const uint64_t context = reinterpret_cast<uint64_t>(&device_ctx);
    UrmaRunLease use, other;
    if (!foreground_only) {
        thread_context = nullptr;
        assert(acquire_test_run(&h, &context, 1, &use) == COMM_DOMAIN_URMA_CONFIG_INVALID);
        assert(!allocation->urma_run_active && use.domains.empty());
    }
    thread_context = run_context;
    allocations_before_failure = 0;
    assert(acquire_test_run(&h, &context, 1, &use) == COMM_DOMAIN_URMA_CONFIG_INVALID);
    allocations_before_failure = -1;
    assert(use.domains.empty() && !allocation->urma_run_active);
    assert(acquire_test_run(&h, &context, 1, &use) == 0);
    if (scenario == "short_wait_progress" || scenario == "long_wait_progress") {
        const unsigned first = queues.info.rowsPerPeer;
        for (unsigned row = first; row < last; ++row)
            scan_probe.slow_sq_heads.insert(&queues.sq_head[row]);
        queues.set_cqe(last, 0, true);
        assert(acquire_test_run(&h, &context, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        if (scenario == "short_wait_progress") {
            scan_probe.hold_slow_head = true;
            auto first_wait = std::async(std::launch::async, [&] {
                return use.check_stopped_queues(UrmaWait::for_ms(250));
            });
            {
                std::unique_lock lock(scan_probe.mutex);
                assert(scan_probe.changed.wait_for(lock, 4s, [] {
                    return scan_probe.slow_head_entered;
                }));
            }
            assert(first_wait.get() == State::PENDING);
            assert(acquire_test_run(&h, &context, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
            {
                std::lock_guard lock(scan_probe.mutex);
                scan_probe.hold_slow_head = false;
                scan_probe.changed.notify_all();
            }
        }
        assert(use.check_stopped_queues(UrmaWait::for_ms(1000)) == State::READY);
        assert(scan_probe.slow_head_reads == last - first && control_launches == 2);
        assert(queues.sq_tail[last] == 1 && queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1);
        assert(allocation->urma_run_active);
        use.retire_queues();
        assert(acquire_test_run(&h, &context, 1, &other) == 0 && allocation->urma_run_active);
        // This Run posts both before the previous cursor and on the very same queue.
        queues.sq_head[first] = queues.sq[first].submittedWqeCount = 1;
        queues.set_cqe(first, 0, true);
        queues.sq_head[last] = queues.sq[last].submittedWqeCount = 2;
        queues.set_cqe(last, 1, true);
        assert(!domain_drained(*allocation) && control_launches == 2);
        assert(other.check_stopped_queues(UrmaWait::for_ms(1000)) == State::READY && control_launches == 6);
        assert(queues.sq_tail[first] == 1 && queues.cq_tail[first] == 1 && queues.cq_doorbell[first] == 1);
        assert(queues.sq_tail[last] == 2 && queues.cq_tail[last] == 2 && queues.cq_doorbell[last] == 2);
        other.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "pending_snapshot_and_retire") {
        // Verify control-in-flight vs cqe-not-ready distinction, immediate repeated scans, and wakeable retire().
        const int base_launches = control_launches;
        allowed_control_completions = 0;
        const auto before_in_flight = HbgStoppedQueueScanTestPeer::completed(use);
        assert(poll(use) == State::PENDING);
        HbgStoppedQueueScanTestPeer::await_completion(use, before_in_flight);
        std::optional<UrmaPendingRowSnapshot> snap = use.last_pending_snapshot();
        assert(snap.has_value() && snap->valid);
        assert(snap->reason != nullptr && std::strcmp(snap->reason, "cqe-inspect-in-flight") == 0);
        assert(control_launches == base_launches + 1);
        allowed_control_completions = 1;
        assert(poll(use) == State::PENDING);
        assert(poll_scan(use) == State::PENDING);
        assert(control_launches == base_launches + 1);
        snap = use.last_pending_snapshot();
        assert(snap.has_value() && snap->valid);
        assert(snap->domain_index == 0 && snap->row == last);
        assert(snap->sq_head == 1 && snap->sq_tail == 0);
        assert(snap->submitted_cqe == 1 && snap->cq_tail == 0);
        assert(snap->sq_depth > 0 && snap->cq_depth > 0);
        assert(snap->reason != nullptr && std::strcmp(snap->reason, "cqe-not-ready") == 0);
        allowed_control_completions = -1;
        for (int i = 0; i < 24; ++i) {
            assert(poll_scan(use) == State::PENDING);
        }
        assert(control_launches > base_launches + 1);
        // Verify retire_queues() wakes a blocked waiter immediately without waiting 5s.
        scan_probe.header = &queues.info;
        scan_probe.hold = true;
        auto waiter = std::async(std::launch::async, [&] {
            return use.check_stopped_queues(UrmaWait::for_ms(5000));
        });
        {
            std::unique_lock probe_lock(scan_probe.mutex);
            assert(scan_probe.changed.wait_for(probe_lock, 4s, [] {
                return scan_probe.entered;
            }));
        }
        use.retire_queues();
        assert(waiter.get() == State::READY);
        {
            std::lock_guard probe_lock(scan_probe.mutex);
            scan_probe.hold = false;
        }
        scan_probe.changed.notify_all();
        use.stopped_scan->thread->stop_and_join();
        assert(allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "revoke_before_submit") {
        scan_probe.header = &queues.info;
        revoke_on_control_stream_creation = true;
        std::atomic<bool> expired{false};
        const UrmaWait budget{
            {},
            +[](void *ctx) {
                return static_cast<std::atomic<bool> *>(ctx)->load(std::memory_order_acquire);
            },
            &expired
        };
        assert(use.check_stopped_queues(budget) == State::PENDING);
        assert(
            !fixture_launch_gate->open() && !expired.load(std::memory_order_acquire) && scan_probe.header_reads == 1
        );
        assert(!control_launches && !allocation->urma_queue_control.has_command());
        assert(allocation->urma_run_active && !queues.cq_tail[last] && !queues.sq_tail[last]);
        queues.cq_tail[last] = queues.sq_tail[last] = queues.cq_doorbell[last] = 1;
        assert(use.check_stopped_queues(UrmaWait::for_ms(4000)) == State::READY);
        use.retire_queues();
        assert(!allocation->urma_run_active && !control_launches && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "scan_context_bind_failure") {
        const std::string folder = make_temp_dir("simpler-urma-bind-fail");
        h.rootinfo_path = folder + "/root";
        scan_probe.header = &queues.info;
        refuse_scan_context = true;
        assert(use.check_stopped_queues(UrmaWait::for_ms(200)) == State::FAILED);
        assert(rejected_scan_contexts == 1 && !scan_probe.copies && allocation->urma_run_active);
        assert(use.last_scan_error() == ACL_ERROR_FAILURE);
        for (int peer = 1; peer < static_cast<int>(queues.info.rankCount); ++peer) {
            assert(
                file_marker_handshake::publish_marker(
                    file_marker_handshake::marker_path(h.rootinfo_path, h.run_token, "alloc_1_release_vote_0", peer),
                    "R"
                )
            );
        }
        assert(comm_release_domain_windows(&h, 1, queues.info.rankCount, 0) == COMM_DOMAIN_ADMISSION_STOPPED);
        refuse_scan_context = false;
        use = {};
        assert(
            !allocation->urma_run_active && allocation->urma_scan_abandoned && allocation->urma_queue_control.close()
        );
        std::filesystem::remove_all(folder);
        return;
    }
    if (scenario == "stopped_owner_snapshot") {
        auto &owner = owners[last];
        owner.value = UrmaRowOwner::publishing;
        owner.verified_targets = (uint64_t{1} << 32) | uint64_t{1};
        const unsigned early_row = queues.info.rowsPerPeer;
        assert(early_row < last);
        scan_probe.slow_sq_heads.insert(&queues.sq_head[early_row]);
        std::atomic<bool> expired_at_target{false};
        scan_probe.header = &queues.sq_head[last];
        {
            std::lock_guard probe_lock(scan_probe.mutex);
            scan_probe.hold = true;
            scan_probe.entered = false;
            scan_probe.hold_slow_head = false;
        }
        auto expired_fn = +[](void *ctx) -> bool {
            return static_cast<std::atomic<bool> *>(ctx)->load(std::memory_order_acquire);
        };
        UrmaWait target_budget{{}, expired_fn, &expired_at_target};
        auto timed_scan = std::async(std::launch::async, [&] {
            return use.check_stopped_queues_once(target_budget);
        });
        {
            std::unique_lock probe_lock(scan_probe.mutex);
            assert(scan_probe.changed.wait_for(probe_lock, 4s, [] {
                return scan_probe.entered;
            }));
            expired_at_target.store(true, std::memory_order_release);
            scan_probe.hold = false;
        }
        scan_probe.changed.notify_all();
        assert(timed_scan.get() == State::PENDING);
        auto snap = use.last_pending_snapshot();
        assert(snap.has_value() && snap->valid && snap->row == last);
        assert(snap->reason != nullptr && std::strcmp(snap->reason, "stopped-owner-budget-exhausted") == 0);
        scan_probe.slow_sq_heads.clear();
        scan_probe.header = nullptr;

        // Resuming the partial receipt left by the budget-exhausted scan reports receipt-publish-in-flight.
        allowed_control_completions = 0;
        assert(poll_scan(use) == State::PENDING);
        snap = use.last_pending_snapshot();
        assert(snap.has_value() && snap->valid && snap->row == last);
        assert(snap->reason != nullptr && std::strcmp(snap->reason, "receipt-publish-in-flight") == 0);

        allowed_control_completions = 1;
        assert(use.check_stopped_queues_once(UrmaWait::for_ms(4000)) == State::READY);
        assert(owner.value == 0);
        assert(queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 1);
        snap = use.last_pending_snapshot();
        assert(!snap.has_value() || !snap->valid);
        use.retire_queues();

        // A fresh lease with no partial receipt enters resume_stopped_owner directly and reports
        // stopped-owner-in-flight.
        assert(acquire_test_run(&h, &context, 1, &other) == 0);
        queues.sq_head[last] = queues.sq[last].submittedWqeCount = 2;
        owner.value = UrmaRowOwner::publishing;
        owner.verified_targets = (uint64_t{2} << 32) | uint64_t{2};
        allowed_control_completions = 0;
        assert(poll_scan(other) == State::PENDING);
        snap = other.last_pending_snapshot();
        assert(snap.has_value() && snap->valid && snap->row == last);
        assert(snap->reason != nullptr && std::strcmp(snap->reason, "stopped-owner-in-flight") == 0);

        allowed_control_completions = 1;
        assert(other.check_stopped_queues_once(UrmaWait::for_ms(4000)) == State::READY);
        assert(owner.value == 0);
        assert(queues.cq_doorbell[last] == 2 && queues.sq_tail[last] == 2);
        snap = other.last_pending_snapshot();
        assert(!snap.has_value() || !snap->valid);
        other.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "revoke_active_doorbell") {
        queues.set_cqe(last, 0, true);
        allowed_control_completions = 1;  // Poll finishes CheckPrefix and leaves the doorbell in flight.
        assert(poll_scan(use) == State::PENDING);
        assert(control_launches == 2 && allocation->urma_queue_control.has_command());
        assert(queues.cq_tail[last] == 1 && !queues.cq_doorbell[last] && !queues.sq_tail[last]);
        fixture_launch_gate->revoke();
        assert(use.check_stopped_queues(UrmaWait::for_ms(4000)) == State::READY);
        assert(control_launches == 2 && control_syncs == 1 && !allocation->urma_queue_control.has_command());
        assert(queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 1 && allocation->urma_run_active);
        use.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "single_wait_late_cqe") {
        scan_probe.late_cqe = queues.entries[last][0].words.data();
        scan_probe.complete_after_pending_reads = 512;
        // Only the simulated device makes the CQE ready. No Poll caller wakes this Wait.
        assert(use.check_stopped_queues(UrmaWait::for_ms(300)) == State::READY);
        assert(scan_probe.pending_reads == scan_probe.complete_after_pending_reads);
        assert(control_queries == 0 && control_launches == 514 && control_syncs == control_launches);
        assert(queues.sq_tail[last] == 1 && queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1);
        use.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "launch_rejected") {
        auto &control = allocation->urma_queue_control;
        auto run = [&](uint32_t target) {
            return control.run(
                {simpler::urma::QueueAction::CheckPrefix, queues.cq[last].bufAddr, queues.cq[last].depth, 0, target, 0,
                 queues.sq[last].depth, 0, target},
                UrmaWait::for_ms(250), use.launch_permission
            );
        };
        queues.set_cqe(last, 0, true);
        queues.set_cqe(last, 1, true);
        for (uint32_t retry_target : {1u, 2u}) {
            const auto syncs = control_syncs;
            reject_next_control_launch = true;
            assert(run(1) == State::FAILED);
            assert(!control.has_command() && control_syncs == syncs);
            if (retry_target == 1) assert(control.close());
            assert(run(retry_target) == State::READY && control_syncs == syncs + 1);
        }
        assert(control.close() && control_streams.empty() && mappings.empty());
        return;
    }
    if (scenario == "wait_after_finished_poll" || scenario == "wait_during_poll") {
        scan_probe.header = &queues.info;
        scan_probe.hold = true;
        allowed_control_completions = 0;
        assert(poll(use) == State::PENDING);
        std::unique_lock probe_lock(scan_probe.mutex);
        assert(scan_probe.changed.wait_for(probe_lock, 4s, [] {
            return scan_probe.entered;
        }));
        auto wait = [&](UrmaWait budget) {
            return use.check_stopped_queues(budget);
        };
        auto release = [&] {
            queues.set_cqe(last, 0, true);
            scan_probe.hold = false;
            scan_probe.changed.notify_all();
            probe_lock.unlock();
        };
        if (scenario == "wait_after_finished_poll") {
            const auto before = HbgStoppedQueueScanTestPeer::completed(use);
            release();
            HbgStoppedQueueScanTestPeer::await_completion(use, before);
            assert(wait(UrmaWait::for_ms(1000)) == State::READY);
        } else {
            ScanWaitWitness witness;
            auto waiter = std::async(std::launch::async, [&] {
                return wait(witness.budget(1000));
            });
            witness.await_entry();
            release();
            assert(waiter.get() == State::READY);
        }
        assert(scan_probe.poll_copies == 0 && control_launches == 2 && control_syncs == 2);
        assert(queues.sq_tail[last] == 1 && queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1);
        use.retire_queues();
        assert(allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "finished_scan_survives_stop") {
        queues.sq_head[last] = queues.sq[last].submittedWqeCount = 0;
        scan_probe.header = &queues.info;
        scan_probe.hold = true;
        assert(poll(use) == State::PENDING);
        {
            std::unique_lock lock(scan_probe.mutex);
            assert(scan_probe.changed.wait_for(lock, 4s, [] {
                return scan_probe.entered;
            }));
        }
        auto thread = use.stopped_scan->thread;
        thread->stop();
        {
            std::lock_guard lock(scan_probe.mutex);
            scan_probe.hold = false;
            scan_probe.changed.notify_all();
        }
        thread->stop_and_join();
        assert(use.check_stopped_queues_once(UrmaWait::poll()) == State::READY);
        use.retire_queues();
        return;
    }
    if (scenario == "sdk_timeout") {
        queues.set_cqe(last, 0, true);
        blocked_control_waits = 1;
        const auto before = HbgStoppedQueueScanTestPeer::completed(use);
        assert(use.check_stopped_queues(UrmaWait::for_ms(250)) == State::PENDING);
        await_control_sync(0, 250, 1);
        HbgStoppedQueueScanTestPeer::await_completion(use, before);
        assert(allocation->urma_queue_control.has_command());
        assert(use.check_stopped_queues(UrmaWait::for_ms(500)) == State::READY);
        assert(control_launches == 2 && control_syncs == 3);
        assert(queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 1);
        use.retire_queues();
        assert(!allocation->urma_run_active);
        assert(allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "reset_active_poll" || scenario == "reset_idle_poll" || scenario == "reset_unstarted_poll") {
        const bool active = scenario == "reset_active_poll";
        auto scan = use.stopped_scan->thread;
        scan_probe.header = &queues.info;
        if (active) {
            scan_probe.hold = true;
            assert(poll(use) == State::PENDING);
            std::unique_lock lock(scan_probe.mutex);
            assert(scan_probe.changed.wait_for(lock, 4s, [] {
                return scan_probe.entered;
            }));
        } else if (scenario == "reset_idle_poll") {
            queues.sq_head[last] = queues.sq[last].submittedWqeCount = 0;
            assert(use.check_stopped_queues(UrmaWait::for_ms(4000)) == State::READY);
            assert(scan->worker.joinable());
        } else {
            assert(!scan->worker.joinable());
        }
        fixture_launch_gate->revoke();
        std::atomic_bool reset_done{false};
        auto resetting = std::async(std::launch::async, [&] {
            fixture_launch_gate->stop_scans();
            reset_done = true;
        });
        if (active) {
            {
                std::unique_lock lock(scan->mutex);
                assert(scan->changed.wait_for(lock, 4s, [&] {
                    return scan->stopping;
                }));
            }
            assert(!reset_done.load());
            std::lock_guard lock(scan_probe.mutex);
            scan_probe.hold = false;
            scan_probe.changed.notify_all();
        }
        resetting.get();
        assert(!scan->worker.joinable() && !control_launches);
        const auto copies_before = scan_probe.copies;
        fixture_launch_gate = std::make_shared<UrmaLaunchGate>();
        assert(use.launch_permission.expired());
        for (int retry = 0; retry < 3; ++retry)
            assert(poll(use) == State::PENDING);
        assert(scan_probe.copies == copies_before && !control_queries && !control_launches);
        return;
    }
    if (foreground_only) {
        queues.sq_head[last] = queues.sq[last].submittedWqeCount = 0;
        scan_probe.header = &queues.info;
        const auto first = poll(use);
        std::fprintf(stderr, "foreground D2H copies in the first poll: %u\n", scan_probe.poll_copies);
        assert(scan_probe.poll_copies == 0);
        assert(first == State::PENDING);
        assert(use.check_stopped_queues(UrmaWait::for_ms(4000)) == State::READY);
        assert(scan_probe.copies == 2 + 5 * 6);
        return;
    }
    thread_context = reinterpret_cast<aclrtContext>(0x502);
    scan_probe.header = &queues.info;
    auto poll_until = [&](State expected) {
        const auto deadline = std::chrono::steady_clock::now() + 4s;
        State observed;
        do {
            assert(std::chrono::steady_clock::now() < deadline);
            observed = poll(use);
            if (observed == State::PENDING) std::this_thread::yield();
        } while (observed == State::PENDING);
        assert(observed == expected);
    };
    if (scenario == "cqe_entry_idx_validation") {
        // Premature SQ return: 1 CQE with entryIdx=0 when 2 BBs were submitted must fail.
        queues.sq_head[last] = 2;
        queues.sq[last].submittedWqeCount = 1;
        queues.set_cqe(last, 0, true, 0, 0, 0);
        assert(poll_scan(use) == State::FAILED);
        assert(queues.sq_tail[last] == 0 && queues.cq_tail[last] == 0 && queues.cq_doorbell[last] == 0);

        // Matching entryIdx=1 covers both BBs and drains cleanly.
        queues.set_cqe(last, 0, true, 0, 0, 1);
        assert(poll_scan(use) == State::READY);
        assert(queues.sq_tail[last] == 2 && queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1);

        // Real hardware writes entryIdx >= sq_depth across SQ ring laps.
        queues.sq_tail[last] = 6;
        queues.sq_head[last] = 10;
        queues.sq[last].submittedWqeCount = 2;
        queues.set_cqe(last, 1, true, 0, 0, 9);
        assert(poll_scan(use) == State::READY);
        assert(queues.sq_tail[last] == 10 && queues.cq_tail[last] == 2 && queues.cq_doorbell[last] == 2);
        use.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "inspecting_owner_and_crash_recovery") {
        const unsigned first = queues.info.rowsPerPeer;
        queues.sq_head[last] = 0;
        queues.sq[last].submittedWqeCount = 0;
        owners[first].value = UrmaRowOwner::inspecting;
        fail_queue_write = &owners[first];
        assert(poll_scan(use) == State::FAILED);
        assert(owners[first].value == UrmaRowOwner::inspecting);
        fail_queue_write = nullptr;
        assert(poll_scan(use) == State::READY);
        assert(owners[first].value == 0);

        queues.sq_head[last] = 2;
        queues.sq[last].submittedWqeCount = 1;
        queues.set_cqe(last, 0, true, 0, 0, 1);
        owners[last].value = UrmaRowOwner::inspecting;

        fail_queue_write = &queues.cq_doorbell[last];
        assert(poll_scan(use) == State::FAILED);
        assert(queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 0 && queues.sq_tail[last] == 0);
        assert(owners[last].value == UrmaRowOwner::inspecting);

        fail_queue_write = &queues.sq_tail[last];
        assert(poll_scan(use) == State::FAILED);
        assert(queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 0);
        assert(owners[last].value == UrmaRowOwner::inspecting);

        fail_queue_write = &owners[last];
        assert(poll_scan(use) == State::FAILED);
        assert(queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 2);
        assert(owners[last].value == UrmaRowOwner::inspecting);

        fail_queue_write = nullptr;
        assert(poll_scan(use) == State::READY);
        assert(owners[last].value == 0);
        use.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    if (scenario == "unaligned_drain_row_and_owner_delta") {
        queues.set_cqe(last, 0, true, 0, 0, 0);
        for (uint64_t *field : {&queues.cq[last].dbAddr, &queues.cq[last].tailAddr, &queues.sq[last].tailAddr}) {
            const uint64_t saved = *field;
            *field = saved + 2;
            assert(poll_scan(use) == State::FAILED);
            assert(
                control_launches == 0 && queues.cq_tail[last] == 0 && queues.cq_doorbell[last] == 0 &&
                queues.sq_tail[last] == 0
            );
            *field = saved;
        }
        queues.sq_head[last] = 2;
        queues.sq[last].submittedWqeCount = 2;
        owners[last].value = UrmaRowOwner::publishing;
        owners[last].verified_targets = (uint64_t{2} << 32) | uint64_t{1};
        assert(poll_scan(use) == State::FAILED);
        assert(
            control_launches == 0 && queues.cq_tail[last] == 0 && queues.cq_doorbell[last] == 0 &&
            queues.sq_tail[last] == 0
        );
        owners[last].value = 0;
        queues.set_cqe(last, 1, true, 0, 0, 1);
        assert(poll_scan(use) == State::READY);
        assert(queues.cq_tail[last] == 2 && queues.cq_doorbell[last] == 2 && queues.sq_tail[last] == 2);
        use.retire_queues();
        assert(!allocation->urma_run_active && allocation->urma_queue_control.close());
        return;
    }
    // check_once() lazily allocates the background scan thread's shared state.
    scan_probe.late_cqe = queues.entries[last][0].words.data();
    allocations_before_failure = 0;
    assert(poll(use) == State::PENDING);
    allocations_before_failure = -1;
    assert(!scan_probe.copies && !control_launches && allocation->urma_run_active);
    refuse_scan_context = true;
    assert(poll_scan(use) == State::FAILED);
    assert(rejected_scan_contexts == 1 && !scan_probe.copies && allocation->urma_run_active);
    assert(use.last_scan_error() == ACL_ERROR_FAILURE);
    refuse_scan_context = false;
    auto hold_scan = [&] {
        {
            std::lock_guard lock(scan_probe.mutex);
            scan_probe.hold = true;
            scan_probe.entered = false;
        }
        assert(poll(use) == State::PENDING);
        std::unique_lock lock(scan_probe.mutex);
        assert(scan_probe.changed.wait_for(lock, 4s, [] {
            return scan_probe.entered;
        }));
    };
    auto release_scan = [] {
        std::lock_guard lock(scan_probe.mutex);
        scan_probe.hold = false;
        scan_probe.changed.notify_all();
    };
    if (abandon) allowed_control_completions = 0;
    hold_scan();
    for (int retry = 0; retry < 32; ++retry)
        assert(poll(use) == State::PENDING);
    ScanWaitWitness witness;
    std::future<State> waiter;
    if (abandon) {
        waiter = std::async(std::launch::async, [&] {
            return use.check_stopped_queues(witness.budget(500));
        });
        witness.await_entry();
    }
    assert(acquire_test_run(&h, &context, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
    assert(!scan_probe.poll_copies && scan_probe.scanner != std::this_thread::get_id());
    if (revoke_during_scan) fixture_launch_gate->revoke();
    if (abandon) assert(waiter.get() == State::PENDING);
    release_scan();
    if (revoke_during_scan) {
        std::atomic<bool> expired{false};
        const UrmaWait budget{
            {},
            +[](void *ctx) {
                return static_cast<std::atomic<bool> *>(ctx)->load(std::memory_order_acquire);
            },
            &expired
        };
        assert(use.check_stopped_queues(budget) == State::PENDING);
        // One scan from the earlier Poll and one fresh scan from this Wait.
        assert(
            !fixture_launch_gate->open() && !expired.load(std::memory_order_acquire) && scan_probe.header_reads == 2 &&
            allocation->urma_run_active
        );
        assert(!control_launches && !queues.cq_tail[last] && !queues.sq_tail[last]);
        // An already drained row needs no new helper, even after quarantine.
        queues.cq_tail[last] = queues.sq_tail[last] = queues.cq_doorbell[last] = 1;
        poll_until(State::READY);
        assert(!control_launches);
        use.retire_queues();
        return;
    }
    if (abandon) {
        // The result belongs to the poll that launched the helper. Its AIV is still active.
        assert(use.check_stopped_queues_once(UrmaWait::for_ms(4000)) == State::PENDING);
        assert(allocation->urma_queue_control.has_command() && control_launches == 1 && control_syncs == 0);
        const int prior_queries = control_queries;
        fixture_launch_gate->revoke();
        assert(poll_scan(use) == State::PENDING);
        assert(control_queries == prior_queries + 1 && control_launches == 1);
        hold_scan();
        auto scan = use.stopped_scan->thread;
        std::atomic_bool destroy_done{false};
        auto destroying = std::async(std::launch::async, [&] {
            use = {};
            destroy_done = true;
        });
        {
            std::unique_lock lock(scan->mutex);
            assert(scan->changed.wait_for(lock, 4s, [&] {
                return scan->stopping;
            }));
        }
        assert(!destroy_done.load());
        assert(acquire_test_run(&h, &context, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        release_scan();
        destroying.get();
        assert(acquire_test_run(&h, &context, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(!domain_drained(*allocation) && !allocation->urma_queue_control.close());
        assert(control_images == 1 && control_streams.size() == 1 && !queues.sq_tail[last]);
        return;
    }

    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!scan_probe.pending_reads) {
        assert(std::chrono::steady_clock::now() < deadline && poll(use) == State::PENDING);
        std::this_thread::yield();
    }
    scan_probe.word = (1u << 2) | (1u << 16);
    poll_until(State::FAILED);
    assert(use.last_scan_error() == 1);
    assert(use.last_pending_snapshot() && use.last_pending_snapshot()->row == last);
    assert(!queues.cq_tail[last] && !queues.cq_doorbell[last] && !queues.sq_tail[last]);
    scan_probe.word = 1u << 2;
    poll_until(State::READY);
    assert(queues.cq_tail[last] == 1 && queues.cq_doorbell[last] == 1 && queues.sq_tail[last] == 1);
    assert(scan_probe.copies >= 2 + 5 * 6 && scan_probe.poll_copies == 0 && control_syncs == 0);
    assert(thread_context == reinterpret_cast<aclrtContext>(0x502));
    assert(allocation->urma_run_active);
    use.retire_queues();
    assert(!allocation->urma_run_active);
    use = {};
    assert(allocation->urma_queue_control.close() && mappings.empty() && control_streams.empty());
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string scenario = argv[1];
    thread_context = run_context;
    if (scenario == "finished_scan_survives_stop" || scenario == "sdk_timeout" || scenario == "launch_rejected" ||
        scenario == "single_wait_late_cqe" || scenario == "wait_after_finished_poll" ||
        scenario == "wait_during_poll" || scenario == "wide_poll" || scenario == "abandon_poll" ||
        scenario == "foreground_d2h" || scenario == "revoke_poll" || scenario == "revoke_before_submit" ||
        scenario == "revoke_active_doorbell" || scenario == "reset_active_poll" || scenario == "reset_idle_poll" ||
        scenario == "reset_unstarted_poll" || scenario == "short_wait_progress" || scenario == "long_wait_progress" ||
        scenario == "pending_snapshot_and_retire" || scenario == "stopped_owner_snapshot" ||
        scenario == "scan_context_bind_failure" || scenario == "cqe_entry_idx_validation" ||
        scenario == "inspecting_owner_and_crash_recovery" || scenario == "unaligned_drain_row_and_owner_delta") {
        test_background_poll(scenario);
        return 0;
    }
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
            thread_context = run_context;
            return bound->acquire([&](void *comm) {
                return acquire_test_run(static_cast<CommHandle>(comm), &context, 1, &run);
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
        comm_publish_cleanup_failure(&h);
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
            UrmaRunLease lease;
            if (rank == 0) {
                assert(acquire_test_run(h, &ctx, 1, &lease) == 0);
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
        assert(peer_import_calls == 1 && peer_enable_calls == 1);
        if (scenario == "mapped_success") {
            assert(rc == 0 && ctx != 0);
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
    assert(peer_import_calls == 0 && peer_enable_calls == 0 && last_exported == 0);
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
        assert(acquire_test_run(h, &ctx, 1, &use) == 0 && use.domains.size() == 1);
        use.retire_queues();
        use = {};
        assert(comm_defer_domain_release_vote(h, id, 2, 0) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(acquire_test_run(h, &ctx, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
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
        assert(acquire_test_run(h, &ctx, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(other.domains.empty());
        std::filesystem::remove_all(folder);
        return 0;
    }
    if (scenario == "hbg_lease") {
        assert(rc == 0 && ctx);
        const auto run_context = std::make_shared<UrmaCommContext>();
        bind_hbg_urma_comm(h, run_context);
        UrmaRunLease use, other;
        const uint64_t foreign = ctx + 1;
        assert(acquire_test_run(h, &foreign, 1, &other) == 0 && other.domains.empty());
        assert(acquire_test_run(h, &ctx, 1, &use) == 0 && use.domains.size() == 1 && drained(use));
        const auto &binding = use.domains.front().binding;
        assert(binding.workspace && binding.row_owner && binding.rows_per_peer == 1 && !binding.local_rank);
        assert(binding.rank_count == 2 && binding.jetties_per_core == 1);
        const auto rows = binding.rows_per_peer * binding.rank_count;
        const auto *owners = reinterpret_cast<const UrmaRowOwner *>(binding.row_owner);
        const auto &allocation = *h->domain_allocations.at(id);
        auto *owner_storage = allocation.urma_row_owner_storage;
        const auto owner_offset = binding.row_owner - reinterpret_cast<uint64_t>(owner_storage);
        assert(binding.row_owner % alignof(UrmaRowOwner) == 0);
        assert(owner_offset < alignof(UrmaRowOwner));
        assert(owner_storage != reinterpret_cast<void *>(binding.workspace));
        assert(mappings.at(reinterpret_cast<void *>(binding.workspace)) == binding.workspace_bytes);
        assert(mappings.at(owner_storage) == rows * sizeof(UrmaRowOwner) + alignof(UrmaRowOwner) - 1);
        assert(owner_offset + rows * sizeof(UrmaRowOwner) <= mappings.at(owner_storage));
        for (uint32_t r = 0; r < rows; ++r)
            assert(owners[r].value == 0 && owners[r].verified_targets == 0);
        assert(acquire_test_run(h, &ctx, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(comm_release_domain_windows(h, id, 2, 0) == COMM_DOMAIN_ADMISSION_STOPPED);
        auto &channel = *channels.begin()->second;
        channel.sq_head = 3;
        assert(
            file_marker_handshake::publish_marker(
                barrier_marker_path(h->rootinfo_path, h->run_token, "destroy_vote_0", 1), "R"
            )
        );
        assert(!drained(use) && comm_destroy(h) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(!h->cleanup_failed && !unsafe_frees && !destroy_calls);
        assert(run_context->handle == h);
        using namespace pto::comm::urma;
        const auto *info = reinterpret_cast<const UrmaInfo *>(binding.workspace);
        auto &sq = reinterpret_cast<UrmaWQCtx *>(info->sqPtr)[binding.rows_per_peer];
        sq.submittedWqeCount = 2;
        auto write_cqe_head = [](void *slot, uint32_t dw0, uint32_t entry_idx) {
            const uint64_t head = uint64_t{dw0} | (uint64_t{entry_idx & 0xffffu} << 32);
            std::memcpy(slot, &head, sizeof(head));
        };
        const uint32_t ready = 1u << 2, bad_status = ready | (1u << 16);
        write_cqe_head(channel.cq_buffer, ready, 0);
        auto *second_cqe = channel.cq_buffer + 64;
        assert(poll_scan(use) == UrmaScanState::PENDING);  // Only one CQE arrived.
        write_cqe_head(second_cqe, bad_status, 2);
        assert(poll_scan(use) == UrmaScanState::FAILED);
        write_cqe_head(second_cqe, ready, 2);
        assert(!domain_drained(*h->domain_allocations.at(id)));  // Domain close only observes the tails.
        const int launches = control_launches;
        assert(!drained(use, false) && control_launches == launches);
        blocked_control_waits = 2;
        for (int retry = 0; retry < 2; ++retry) {
            const auto before = HbgStoppedQueueScanTestPeer::completed(use);
            const int syncs = control_syncs;
            assert(use.check_stopped_queues(UrmaWait::for_ms(250)) == UrmaScanState::PENDING);
            await_control_sync(syncs, 250, launches + 1);
            HbgStoppedQueueScanTestPeer::await_completion(use, before);
        }
        assert(comm_release_domain_windows(h, id, 2, 0) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(acquire_test_run(h, &ctx, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        assert(control_images == 1 && control_streams.size() == 1);
        const auto &pending = (*control_streams.begin())->pending;
        assert(pending && mappings.count(reinterpret_cast<void *>(pending->result_address)) == 1);
        assert(channel.cq_tail == 0 && channel.cq_db == 0 && channel.sq_tail == 0);
        fail_queue_read = second_cqe;
        assert(!drained(use));
        assert(channel.cq_tail == 0 && channel.cq_db == 0 && channel.sq_tail == 0);
        fail_queue_read = nullptr;
        fail_queue_write = &channel.cq_db;
        assert(!drained(use));
        assert(channel.cq_tail == 2 && channel.cq_db == 0 && channel.sq_tail == 0);
        // The retained, validated position survives a partial publication.
        fail_queue_read = second_cqe;
        fail_queue_write = &channel.sq_tail;
        assert(!drained(use));
        assert(channel.cq_tail == 2 && channel.cq_db == 2 && channel.sq_tail == 0);
        fail_queue_write = nullptr;
        assert(drained(use));
        assert(channel.cq_tail == 2 && channel.cq_db == 2 && channel.sq_tail == 3);
        // A poller alone delivers the next receipt. Hold the AIV first during its scan, then during the doorbell.
        channel.sq_head = 4;
        sq.submittedWqeCount = 3;
        write_cqe_head(channel.cq_buffer + 128, ready, 3);
        const int start_syncs = control_syncs, start_launches = control_launches;
        auto poll_once = [&] {
            return poll_scan(use);
        };
        allowed_control_completions = 0;
        assert(poll_once() == UrmaScanState::PENDING && poll_once() == UrmaScanState::PENDING);
        assert(control_launches == start_launches + 1 && channel.cq_tail == 2 && channel.sq_tail == 3);
        allowed_control_completions = 1;
        assert(poll_once() == UrmaScanState::PENDING);
        assert(poll_once() == UrmaScanState::PENDING && control_launches == start_launches + 2);
        assert(channel.cq_tail == 3 && channel.cq_db == 2 && channel.sq_tail == 3);
        // Quarantine still permits collecting this already submitted doorbell and publishing SQ tail.
        fixture_launch_gate->revoke();
        allowed_control_completions = 1;
        assert(poll_once() == UrmaScanState::READY && poll_once() == UrmaScanState::READY);
        assert(control_launches == start_launches + 2 && control_syncs == start_syncs);
        assert(channel.cq_tail == 3 && channel.cq_db == 3 && channel.sq_tail == 4);

        assert(acquire_test_run(h, &ctx, 1, &other) == COMM_DOMAIN_ADMISSION_STOPPED);
        fail_queue_read = nullptr;
        use = {};
        assert(comm_release_domain_windows(h, id, 2, 0) == 0);
        assert(control_images == 0 && control_streams.empty());
        assert(child_comms.empty() && registrations.empty() && mappings.empty() && unsafe_frees == 0);
        h->nranks = 1;  // The peer's child resources are already closed.
        assert(comm_destroy(h) == 0);
        assert(!run_context->handle);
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
        assert(allocation.urma_row_owner_storage == nullptr && allocation.urma_row_owner == 0);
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
