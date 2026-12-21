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
#include "host_runner.h"

#include <sys/stat.h>
#include <stdlib.h>

#if defined(__linux__)
#include <pthread.h>
#endif

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <future>
#include <system_error>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include "callable.h"
#include "callable_protocol.h"
#include "call_config.h"
#include "chip_callable_layout.h"
#include "common/host_api.h"
#include "cpu_sim_context.h"
#include "host/raii_scope_guard.h"
#include "task_args.h"

// The HBG runtime transfers this thread's completed graph to the Host exporter.
extern "C" int dep_gen_host_graph_take(simpler::dfx::host_graph::HostGraphExport *out);

namespace simpler::common::sim_host {

namespace {

bool write_all_bytes(int fd, const uint8_t *data, size_t size) {
    size_t total_written = 0;
    while (total_written < size) {
        ssize_t written = write(fd, data + total_written, size - total_written);
        if (written <= 0) return false;
        total_written += static_cast<size_t>(written);
    }
    return true;
}

}  // namespace

// WSE does not link the common device_runner_base.cpp translation unit that also defines this helper.
bool create_temp_so_file(const std::string &path_template, const uint8_t *data, size_t size, std::string *out_path) {
    std::vector<char> path_buf(path_template.begin(), path_template.end());
    path_buf.push_back('\0');

    int fd = mkstemp(path_buf.data());
    if (fd < 0) {
        return false;
    }

    // dlopen requires the file to be executable; mkstemp creates 0600 (no exec bit)
    if (fchmod(fd, 0755) != 0) {
        close(fd);
        unlink(path_buf.data());
        return false;
    }

    bool ok = write_all_bytes(fd, data, size);
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        unlink(path_buf.data());
        return false;
    }

    *out_path = path_buf.data();
    return true;
}

}  // namespace simpler::common::sim_host

// =============================================================================
// WseHostRunner Implementation
// =============================================================================

// Binary tracers bind Tile probes only in PE kernels accepted by this runtime.
extern "C" __attribute__((visibility("default"), noinline)) void wse_memory_register_kernel(const void *entry) {
    asm volatile("" : : "r"(entry) : "memory");
}

bool WseHostRunner::try_acquire_native_run(
    const void *owner, const NativeRunIdentity &identity, WseLaunchPermit *permit
) {
    if (owner == nullptr || permit == nullptr) return false;
    const void *expected = nullptr;
    if (!active_native_run_.compare_exchange_strong(
            expected, owner, std::memory_order_acq_rel, std::memory_order_acquire
        )) {
        return false;
    }
    *permit = WseLaunchPermit(identity);
    return true;
}

bool WseHostRunner::reissue_launch_permit(
    const void *owner, const NativeRunIdentity &identity, WseLaunchPermit *permit
) {
    if (owner == nullptr || permit == nullptr) return false;
    if (active_native_run_.load(std::memory_order_acquire) != owner) return false;
    *permit = WseLaunchPermit(identity);
    return true;
}

void WseHostRunner::release_native_run(const void *owner) {
    if (active_native_run_.load(std::memory_order_acquire) != owner) return;
    const void *expected = owner;
    (void)active_native_run_.compare_exchange_strong(
        expected, nullptr, std::memory_order_release, std::memory_order_relaxed
    );
}

bool WseHostRunner::native_run_active() const { return active_native_run_.load(std::memory_order_acquire) != nullptr; }

bool WseHostRunner::native_run_owned_by(const void *owner) const {
    return owner != nullptr && active_native_run_.load(std::memory_order_acquire) == owner;
}

/**
 * Build every per-set resource for `granted`, publish none.
 *
 * Phase one of the grant, for the same reason the onboard runner splits it:
 * resizing members one at a time leaves the earlier tables at the new count and
 * the later ones at the old, and leaves the pointer-held bank table holding
 * nulls that every reader and the whole cleanup path dereference.
 */
WseHostRunner::RunResourceStaging WseHostRunner::build_run_resources(size_t granted) {
    RunResourceStaging staged;
    staged.retained_temp_addrs = RunResourceSlots<void *>::build(granted);
    staged.retained_temp_sizes = RunResourceSlots<size_t>::build(granted);
    staged.graph_staging = RunResourceSlots<RetainedGraphStaging>::build(granted);
    staged.scheduler_state_storage = RunResourceSlots<RetainedSchedulerStorage>::build(granted);
    staged.orchestration_scratch = RunResourceSlots<std::shared_ptr<void>>::build(granted);
    staged.sm_mirrors = RunResourceSlots<RetainedSmMirror>::build(granted);
    staged.run_image_stagings = RunResourceSlots<RetainedSmMirror>::build(granted);
    staged.host_phase_runs = RunResourceSlots<HostPhaseRunState>::build(granted);
    // The bank carries constructor arguments. Built here rather than filled in
    // after a resize, so the table is never visible holding a null entry.
    staged.arena_banks = RunResourceSlots<std::unique_ptr<ArenaBank>>::build(granted);
    for (std::unique_ptr<ArenaBank> &bank : staged.arena_banks) {
        bank = std::make_unique<ArenaBank>(this);
    }
    return staged;
}

/** Adopt a built grant by swapping every container. Never throws. */
void WseHostRunner::commit_run_resources(size_t granted, RunResourceStaging &&staged) noexcept {
    retained_temp_addrs_.commit(std::move(staged.retained_temp_addrs));
    retained_temp_sizes_.commit(std::move(staged.retained_temp_sizes));
    graph_staging_.commit(std::move(staged.graph_staging));
    scheduler_state_storage_.commit(std::move(staged.scheduler_state_storage));
    orchestration_scratch_.commit(std::move(staged.orchestration_scratch));
    sm_mirrors_.commit(std::move(staged.sm_mirrors));
    run_image_stagings_.commit(std::move(staged.run_image_stagings));
    arena_banks_.commit(std::move(staged.arena_banks));
    host_phase_runs_.commit(std::move(staged.host_phase_runs));
    // Last: until this is published, no run may name a set in the new tables.
    granted_run_resource_sets_ = granted;
}

bool WseHostRunner::set_run_resource_grant(size_t granted) {
    if (granted == 0) return false;
    if (granted == granted_run_resource_sets_) return true;
    // Anything already committed belongs to a set at its current index, and a
    // run's lease names its set by that index.
    if (active_native_run_.load(std::memory_order_acquire) != nullptr) return false;
    for (const std::unique_ptr<ArenaBank> &bank : arena_banks_) {
        if (bank != nullptr &&
            (bank->gm_heap.is_committed() || bank->gm_sm.is_committed() || bank->runtime_pool.is_committed())) {
            return false;
        }
    }
    // Build first, publish second: a failure here leaves the previous grant
    // whole and usable rather than a corrupted runner that cleanup then walks.
    try {
        RunResourceStaging staged = build_run_resources(granted);
        commit_run_resources(granted, std::move(staged));
    } catch (...) {
        LOG_ERROR(
            "set_run_resource_grant: could not build %zu run-resource sets; keeping the previous grant of %zu", granted,
            granted_run_resource_sets_
        );
        return false;
    }
    return true;
}

uint64_t WseHostRunner::arena_bank_gm_heap_base(uint32_t bank_id) const {
    if (bank_id >= arena_banks_.size()) return 0;
    const ArenaBank &bank = *arena_banks_[bank_id];
    return bank.gm_heap.is_committed() ? reinterpret_cast<uint64_t>(bank.gm_heap.base()) : 0;
}

uint64_t WseHostRunner::retained_temp_addr(uint32_t slot_id) const {
    if (slot_id >= retained_temp_addrs_.size()) return 0;
    return reinterpret_cast<uint64_t>(retained_temp_addrs_[slot_id]);
}

int WseHostRunner::setup_static_arena(
    RegionBanks banks, size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size
) {
    if (banks.heap >= arena_banks_.size() || banks.sm >= arena_banks_.size() || banks.image >= arena_banks_.size())
        return PTO_RUNTIME_ERR_INTERNAL;
    ArenaBank &heap_bank = this->arena_bank(banks.heap);
    ArenaBank &sm_bank = this->arena_bank(banks.sm);
    ArenaBank &image_bank = this->arena_bank(banks.image);
    // Each region grows independently in its selected bank.
    auto commit_region = [](DeviceArena &arena, size_t &cached_size, size_t requested_size) -> int {
        if (requested_size == 0) {
            if (arena.is_committed() && cached_size != 0) {
                arena.release();
                cached_size = 0;
            }
            return 0;
        }
        if (arena.is_committed() && requested_size <= cached_size) {
            return 0;
        }
        arena.release();
        cached_size = 0;
        arena.reserve(requested_size, DeviceArena::kDefaultBaseAlign);
        if (arena.commit(DeviceArena::kDefaultBaseAlign) == nullptr) {
            arena.release();
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        cached_size = requested_size;
        return 0;
    };
    // Failure of any region releases all peers — mirrors the onboard "rollback
    // all on any failure" semantic (PR #922). Pooled pointers from a prior
    // successful call stay valid; a failed resize attempt does not leave a
    // partial layout behind.
    bool ok = commit_region(heap_bank.gm_heap, heap_bank.cached_gm_heap_size, gm_heap_size) == 0;
    ok = ok && commit_region(sm_bank.gm_sm, sm_bank.cached_gm_sm_size, gm_sm_size) == 0;
    ok = ok && commit_region(image_bank.runtime_pool, image_bank.cached_runtime_arena_size, runtime_arena_size) == 0;
    if (!ok) {
        heap_bank.gm_heap.release();
        sm_bank.gm_sm.release();
        image_bank.runtime_pool.release();
        heap_bank.cached_gm_heap_size = 0;
        sm_bank.cached_gm_sm_size = 0;
        image_bank.cached_runtime_arena_size = 0;
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

void *WseHostRunner::acquire_pooled_gm_heap(uint32_t arena_bank) {
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).gm_heap;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

void *WseHostRunner::acquire_pooled_gm_sm(uint32_t arena_bank) {
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).gm_sm;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

void *WseHostRunner::acquire_pooled_runtime_arena(uint32_t arena_bank) {
    if (arena_bank >= arena_banks_.size()) return nullptr;
    DeviceArena &arena = this->arena_bank(arena_bank).runtime_pool;
    if (!arena.is_committed()) return nullptr;
    return arena.base();
}

std::thread WseHostRunner::create_thread(std::function<void()> fn, std::string name) {
    const int dev_id = device_id_;
    if (dev_id < 0) throw std::system_error(EINVAL, std::generic_category(), "sim device is unbound");
    // Linux thread names allow at most 15 characters plus NUL.
    name.resize(std::min(name.size(), size_t{15}));
    std::promise<int> binding;
    auto ready = binding.get_future();
    std::thread child([dev_id, fn = std::move(fn), name, binding = std::move(binding)]() mutable {
#if defined(__APPLE__)
        if (!name.empty()) pthread_setname_np(name.c_str());
#elif defined(__linux__)
        if (!name.empty()) pthread_setname_np(pthread_self(), name.c_str());
#endif
        int error;
        try {
            error = pto_cpu_sim_bind_device_checked(dev_id);
        } catch (...) {
            error = EIO;
        }
        binding.set_value(error);
        if (error != 0) return;
        fn();
        // A fresh thread's scalar binding expires at thread exit.
    });
    int error;
    try {
        // attach_current_thread() initializes the process key before publishing
        // device_id_: child binding takes no key-initialization mutex.
        // This wait has no deadline: a timed-out child still needs joining before
        // its runner or module can be released; detaching is not safe cleanup.
        error = ready.get();
    } catch (...) {
        child.join();
        throw;
    }
    if (error != 0) {
        child.join();
        LOG_ERROR("sim device binding failed: device=%d thread=%s pthread_error=%d", dev_id, name.c_str(), error);
        throw std::system_error(error, std::generic_category(), "sim device binding failed");
    }
    return child;
}

int WseHostRunner::attach_current_thread(int device_id) {
    if (device_id < 0) {
        LOG_ERROR("Invalid device_id: %d", device_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (device_id_ != -1 && device_id_ != device_id) {
        LOG_ERROR(
            "DeviceRunner already initialized on device %d; finalize before switching to device %d", device_id_,
            device_id
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Per-thread bind so sim hooks (TPUSH/TPOP, identity helpers) route through
    // the correct context. acquire is process-wide and idempotent (no-op after
    // first call for a given device_id), so it is safe to fold in here.
    if (const int error = pto_cpu_sim_bind_device_checked(device_id); error != 0) {
        LOG_ERROR("Failed to bind simulated device %d: %d", device_id, error);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    pto_cpu_sim_acquire_device(device_id);
    device_id_ = device_id;
    return 0;
}

int WseHostRunner::ensure_device_initialized() {
    // device_id_ was set in attach_current_thread() during simpler_init.
    int rc = attach_current_thread(device_id_);
    if (rc != 0) return rc;
    return ensure_binaries_loaded();
}

int WseHostRunner::ensure_dma_workspace_provisioned() {
    if (dma_workspace_handle_ != nullptr) {
        return 0;
    }
    const uint32_t supported = dma_workspace_supported_mask();
    constexpr uint32_t kSdmaBit = uint32_t{1} << DMA_WORKSPACE_SDMA;
    if (sdma_requested_ && (supported & kSdmaBit) == 0) {
        LOG_ERROR("dma workspace: SDMA requested where unsupported (supported=0x%x)", supported);
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }

    const uint32_t required_mask = sdma_requested_ ? supported : (supported & ~kSdmaBit);
    if (required_mask == 0) {
        return 0;
    }
    if ((required_mask & (required_mask - 1)) != 0) {
        LOG_ERROR(
            "dma workspace: mask=0x%x names %d engines; one handle owns one provider", required_mask,
            __builtin_popcount(required_mask)
        );
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }

    for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind) {
        dma_workspace_addr_[kind] = 0;
    }

    int rc =
        dma_workspace_provision(required_mask, dma_workspace_addr_, DMA_WORKSPACE_KIND_COUNT, &dma_workspace_handle_);
    if (rc != 0) {
        LOG_ERROR("dma workspace: mask=0x%x failed: %d", required_mask, rc);
        for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind) {
            dma_workspace_addr_[kind] = 0;
        }
        dma_workspace_handle_ = nullptr;
        return rc;
    }
    return 0;
}

void *WseHostRunner::allocate_tensor(size_t bytes) { return mem_alloc_.alloc(bytes); }

bool WseHostRunner::borrow_caller_buffers(uint64_t identity, const CallerDeviceBuffers::Span *spans, size_t count) {
    return caller_device_buffers_.borrow(identity, spans, count);
}

void WseHostRunner::release_caller_buffers(uint64_t identity, bool keep) {
    caller_device_buffers_.release(identity, keep);
}

void WseHostRunner::free_tensor(void *dev_ptr) {
    if (dev_ptr != nullptr) {
        mem_alloc_.free(dev_ptr);
    }
}

void *WseHostRunner::acquire_child_memory_host_view(void *dev_ptr, size_t bytes) {
    if (dev_ptr == nullptr || bytes == 0) return nullptr;
    void *alloc_base = nullptr;
    size_t alloc_size = 0;
    if (!mem_alloc_.owning_allocation(dev_ptr, &alloc_base, &alloc_size)) {
        LOG_ERROR("acquire_child_memory_host_view: %p is not inside a tracked device allocation", dev_ptr);
        return nullptr;
    }
    const auto *end = static_cast<const unsigned char *>(dev_ptr) + bytes;
    if (end > static_cast<const unsigned char *>(alloc_base) + alloc_size) {
        LOG_ERROR(
            "acquire_child_memory_host_view: [%p, +%zu) overruns its allocation [%p, +%zu)", dev_ptr, bytes, alloc_base,
            alloc_size
        );
        return nullptr;
    }
    return dev_ptr;
}

int WseHostRunner::copy_to_device(void *dev_ptr, const void *host_ptr, size_t bytes) {
    std::memcpy(dev_ptr, host_ptr, bytes);
    return 0;
}

int WseHostRunner::copy_from_device(void *host_ptr, const void *dev_ptr, size_t bytes) {
    std::memcpy(host_ptr, dev_ptr, bytes);
    return 0;
}

int WseHostRunner::device_memset(void *dev_ptr, int value, size_t bytes) {
    std::memset(dev_ptr, value, bytes);
    return 0;
}

WseHostRunner::LaunchOutcome
WseHostRunner::launch_execution(std::unique_ptr<PreparedExecution> prepared, WseLaunchPermit permit) noexcept {
    LaunchOutcome outcome;
    outcome.prepared = std::move(prepared);
    if (outcome.prepared == nullptr) return outcome;

    std::unique_ptr<ActiveExecution> active;
    try {
        active = std::make_unique<ActiveExecution>(context_lease_);
    } catch (...) {
        outcome.rc = PTO_RUNTIME_ERR_INTERNAL;
        return outcome;
    }

    WseLaunchTransactionResult transaction;
    try {
        transaction = launch_execution_impl(*outcome.prepared, std::move(permit));
    } catch (...) {
        // Backend exceptions carry no proof that the device saw no submission.
        transaction.rc = PTO_RUNTIME_ERR_INTERNAL;
        transaction.progress = LaunchProgress::Partial;
    }
    outcome.rc = transaction.rc;
    outcome.progress = transaction.progress;
    outcome.receipt = std::move(transaction.receipt);
    if (transaction.progress != LaunchProgress::NotStarted) {
        active->prepared = std::move(outcome.prepared);
        active->progress = transaction.progress;
        outcome.active = std::move(active);
    }
    if (outcome.poisoned()) poison_launch();
    return outcome;
}

bool WseHostRunner::native_runs_outstanding() const { return native_run_active() || context_lease_.use_count() > 1; }

void WseHostRunner::get_retained_temp_buffer(uint32_t pipeline_slot, void **addr, size_t *size) {
    if (pipeline_slot >= retained_temp_addrs_.size()) {
        if (addr != nullptr) *addr = nullptr;
        if (size != nullptr) *size = 0;
        return;
    }
    if (addr != nullptr) *addr = retained_temp_addrs_[pipeline_slot];
    if (size != nullptr) *size = retained_temp_sizes_[pipeline_slot];
}

void WseHostRunner::set_retained_temp_buffer(uint32_t pipeline_slot, void *addr, size_t size) {
    if (pipeline_slot >= retained_temp_addrs_.size()) return;
    retained_temp_addrs_[pipeline_slot] = addr;
    retained_temp_sizes_[pipeline_slot] = size;
}

int WseHostRunner::acquire_graph_staging(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **staging_out) {
    if (staging_out == nullptr) return -1;
    *staging_out = nullptr;
    if (pipeline_slot >= graph_staging_.size() || bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return -1;
    }
    // A byte vector's storage is aligned for every type with fundamental
    // alignment, which is what a Graph section asks for.
    if (alignment > alignof(std::max_align_t)) return -1;
    std::vector<std::byte> &staging = graph_staging_[pipeline_slot].bytes;
    // Grow-only and content-preserving: the recorders' objects are already in
    // this block's prefix at the offsets they claimed.
    if (staging.size() < bytes) staging.resize(bytes);
    *staging_out = staging.data();
    return 0;
}

int WseHostRunner::publish_graph_section(
    uint32_t pipeline_slot, const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out
) {
    if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::None);
    if (base_out != nullptr) *base_out = 0;
    if (bytes == nullptr || length == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (pipeline_slot >= graph_staging_.size()) return PTO_RUNTIME_ERR_INTERNAL;
    if (length > UINT32_MAX) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    std::vector<std::byte> &snapshot = graph_staging_[pipeline_slot].snapshot;
    if (snapshot.size() < length) snapshot.resize(length);
    std::memcpy(snapshot.data(), bytes, length);
    if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::HostSnapshot);
    if (base_out != nullptr) *base_out = reinterpret_cast<uint64_t>(snapshot.data());
    return 0;
}

void WseHostRunner::get_graph_staging(uint32_t pipeline_slot, void **addr, size_t *size) {
    if (addr != nullptr) *addr = nullptr;
    if (size != nullptr) *size = 0;
    if (pipeline_slot >= graph_staging_.size()) return;
    std::vector<std::byte> &staging = graph_staging_[pipeline_slot].bytes;
    if (staging.empty()) return;
    if (addr != nullptr) *addr = staging.data();
    if (size != nullptr) *size = staging.size();
}

int WseHostRunner::acquire_scheduler_state_storage(
    uint32_t pipeline_slot, size_t bytes, size_t alignment, void **device_out, void **host_out
) {
    if (device_out != nullptr) *device_out = nullptr;
    if (host_out != nullptr) *host_out = nullptr;
    if (pipeline_slot >= scheduler_state_storage_.size()) return -1;
    if (!can_accept_run()) {
        LOG_ERROR("scheduler-state storage: refusing slot %u on a runner that cannot accept a run", pipeline_slot);
        return -1;
    }
    const RetainedSchedulerStorage::Status status = scheduler_state_storage_[pipeline_slot].acquire(
        bytes, alignment,
        [this](size_t raw_bytes) {
            return allocate_graph_storage(raw_bytes);
        },
        [this](void *ptr) {
            free_graph_storage(ptr);
            return 0;
        },
        device_out, host_out
    );
    if (status == RetainedSchedulerStorage::Status::Ok) return 0;
    LOG_ERROR(
        "scheduler-state storage: slot %u cannot serve %zu bytes (alignment %zu): status %u", pipeline_slot, bytes,
        alignment, static_cast<uint32_t>(status)
    );
    return -1;
}

int WseHostRunner::release_scheduler_state_storage() {
    int first_error = 0;
    for (RetainedSchedulerStorage &entry : scheduler_state_storage_) {
        const int rc = entry.release([this](void *ptr) {
            free_graph_storage(ptr);
            return 0;
        });
        if (rc != 0 && first_error == 0) first_error = rc;
    }
    return first_error;
}

int WseHostRunner::acquire_sm_mirror(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out) {
    if (addr_out == nullptr) return -1;
    *addr_out = nullptr;
    if (pipeline_slot >= sm_mirrors_.size()) return -1;
    return sm_mirrors_[pipeline_slot].acquire(bytes, alignment, addr_out) == 0 ? 0 : -1;
}

int WseHostRunner::acquire_run_image_staging(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out) {
    if (addr_out == nullptr) return -1;
    *addr_out = nullptr;
    if (pipeline_slot >= run_image_stagings_.size()) return -1;
    return run_image_stagings_[pipeline_slot].acquire(bytes, alignment, addr_out) == 0 ? 0 : -1;
}

void WseHostRunner::release_run_image_stagings() {
    for (RetainedSmMirror &staging : run_image_stagings_) {
        staging.storage.reset();
        staging.capacity = 0;
    }
}

void WseHostRunner::release_sm_mirrors() {
    for (auto &scratch : orchestration_scratch_)
        scratch.reset();
    for (RetainedSmMirror &mirror : sm_mirrors_) {
        mirror.storage.reset();
        mirror.capacity = 0;
    }
}

void WseHostRunner::release_graph_staging() {
    for (RetainedGraphStaging &staging : graph_staging_) {
        staging.bytes.clear();
        staging.bytes.shrink_to_fit();
        staging.snapshot.clear();
        staging.snapshot.shrink_to_fit();
    }
}

void WseHostRunner::clear_temporary_buffer() {
    for (size_t slot = 0; slot < retained_temp_addrs_.size(); ++slot) {
        if (retained_temp_addrs_[slot] == nullptr) continue;
        free_tensor(retained_temp_addrs_[slot]);
        retained_temp_addrs_[slot] = nullptr;
        retained_temp_sizes_[slot] = 0;
    }
}

int WseHostRunner::validate_active_callable(const Runtime &runtime) const {
    const int32_t cid = runtime.get_active_callable_id();
    if (cid < 0) {
        LOG_ERROR("validate_active_callable: no active callable_id; registered-callable flow required");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (callables_.find(cid) == callables_.end()) {
        LOG_ERROR("validate_active_callable: callable_id=%d not registered", cid);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

int WseHostRunner::record_host_orch_callable(
    int32_t callable_id, uint64_t chip_buffer_hash, void *host_dlopen_handle, void *host_orch_func_ptr,
    std::vector<ArgDirection> signature
) {
    if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) {
        LOG_ERROR(
            "record_host_orch_callable: callable_id=%d out of range [0, %d)", callable_id, MAX_REGISTERED_CALLABLE_IDS
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (host_dlopen_handle == nullptr || host_orch_func_ptr == nullptr) {
        LOG_ERROR("record_host_orch_callable: null handle/fn for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (chip_buffer_hash == 0) {
        LOG_ERROR("record_host_orch_callable: missing chip buffer for callable_id=%d", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (callables_.count(callable_id) != 0) {
        LOG_ERROR("record_host_orch_callable: callable_id=%d already registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    CallableState state;
    state.chip_buffer_hash = chip_buffer_hash;
    state.host_dlopen_handle = host_dlopen_handle;
    state.host_orch_func_ptr = host_orch_func_ptr;
    state.signature = std::move(signature);
    const bool inserted = callables_.emplace(callable_id, std::move(state)).second;
    if (!inserted) {
        LOG_ERROR("record_host_orch_callable: callable_id=%d was claimed concurrently", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    ++host_dlopen_total_;
    LOG_INFO("record_host_orch_callable: cid=%d (host dlopen #%zu)", callable_id, host_dlopen_total_);
    return 0;
}

int WseHostRunner::unregister_callable(int32_t callable_id) {
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        return 0;
    }
    CallableState state = std::move(it->second);
    callables_.erase(it);
    release_chip_callable_buffer(state.chip_buffer_hash);

    if (state.host_dlopen_handle != nullptr) {
        // hbg: dlclose the host handle; no device-side orch SO handle.
        dlclose(state.host_dlopen_handle);
        return 0;
    }
    return 0;
}

bool WseHostRunner::has_callable(int32_t callable_id) const { return callables_.count(callable_id) != 0; }

// Runtime binding consumes the registration-owned entry pointer and signature.
extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const ArgDirection *signature, int sig_count, const uint64_t *ring_task_window, const uint64_t *ring_heap,
    const uint64_t *ring_dep_pool, const std::vector<wse::GlobalMemoryWindow> &global_windows, uint32_t device_id
);

int WseHostRunner::bind_callable_to_runtime(
    Runtime &runtime, int32_t callable_id, const HostApi *api, const void *orch_args, const uint64_t *ring_task_window,
    const uint64_t *ring_heap, const uint64_t *ring_dep_pool
) {
    // Clear before anything else, including before the registry lookup: an id
    // that is gone is exactly the case where the reference still standing names
    // a scratch `unregister_callable` already freed. So no bind — refused,
    // failed, or successful — may leave a predecessor's.
    runtime.clear_callable_tables();
    auto it = callables_.find(callable_id);
    if (it == callables_.end()) {
        LOG_ERROR("bind_callable_to_runtime: callable_id=%d not registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto &state = it->second;

    auto block = chip_callable_buffers_.find(state.chip_buffer_hash);
    if (block == chip_callable_buffers_.end()) {
        LOG_ERROR("bind_callable_to_runtime: callable_id=%d has no retained registration block", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // Sim holds the tables in host memory the registration built, so the
    // reference is the same on both sides and nothing is copied per run.
    const ChipCallableBuffer &tables = block->second;
    runtime.set_callable_tables(
        tables.object_table.empty() ? nullptr : tables.object_table.data(), tables.object_table_dev,
        tables.entry_table_dev, tables.table_len
    );
    runtime.set_active_callable_id(callable_id);

    // Per-run binding. host_orch_func_ptr + signature come from CallableState and
    // stay inside the runner — no longer returned to the c_api.
    return bind_callable_to_runtime_impl(
        &runtime, api, reinterpret_cast<const ChipStorageTaskArgs *>(orch_args), state.host_orch_func_ptr,
        state.signature.empty() ? nullptr : state.signature.data(), static_cast<int>(state.signature.size()),
        ring_task_window, ring_heap, ring_dep_pool, global_memory_windows(), device_id_
    );
}

// WSE HBG sizes its arenas during bind; eager prewarm has no work.
extern "C" __attribute__((weak)) int prewarm_config_impl(
    const HostApi * /*api*/, const uint64_t * /*ring_task_window*/, const uint64_t * /*ring_heap*/,
    const uint64_t * /*ring_dep_pool*/
) {
    return 0;
}

void WseHostRunner::apply_call_config(const CallConfig &config) {
    set_pmu_enabled(config.enable_pmu > 0);
    set_output_prefix(config.output_prefix);
}

void WseHostRunner::begin_host_phase_run(uint32_t pipeline_slot, const DfxRunConfig &dfx) {
    if (pipeline_slot >= host_phase_runs_.size()) return;
    host_phase_runs_[pipeline_slot].begin(dfx);
}

HostPhaseRecordPool *WseHostRunner::host_phase_pool_arm(uint32_t pipeline_slot, bool producer_wants_records) noexcept {
    if (pipeline_slot >= host_phase_runs_.size()) return nullptr;
    HostPhaseRunState &run = host_phase_runs_[pipeline_slot];
    run.host_orchestrated = run.chip_swimlane_level == ChipSwimlaneLevel::ORCH_PHASES;
    // arm() allocates the pool's buffers, so it can throw; this path is noexcept,
    // where an escaping exception is std::terminate. A pass that cannot get its
    // storage collects no records and says so by handing back nullptr.
    HostPhaseRecordPool *pool = nullptr;
    try {
        pool = run.records.arm(run.wants_records(producer_wants_records));
    } catch (...) {
        LOG_WARN("Host phase pool could not be armed; this pass collects no per-event records");
    }
    return pool;
}

int WseHostRunner::flush_diagnostics(int timeout_ms, std::string *error) {
    return host_graph_exporter_.flush_retained_runs(timeout_ms, error) ? 0 : PTO_RUNTIME_ERR_INTERNAL;
}

void WseHostRunner::finish_retained_runs() { host_graph_exporter_.finish_retained_runs(); }

bool WseHostRunner::seal_host_dep_gen_graph(const DfxRunConfig &dfx) noexcept {
    if (!dfx.dep_gen_enabled || !host_graph_exporter_.retains_runs()) return true;
    // The hand-off is passed in rather than called: this base names no runtime
    // symbol, and the weak `take` a device-capturing runtime links reports that
    // there is nothing here to publish.
    return host_graph_exporter_.seal(dfx.output_prefix, &dep_gen_host_graph_take);
}

// The runtime declares whether dispatch consumes resolved kernel-entry addresses.
extern "C" bool runtime_uses_callable_entry_table_impl();

uint64_t WseHostRunner::upload_chip_callable_buffer(const ChipCallable *callable) {
    if (callable == nullptr) {
        return 0;
    }

    const ChipCallableLayout layout = compute_chip_callable_layout(callable);

    auto it = chip_callable_buffers_.find(layout.content_hash);
    if (it != chip_callable_buffers_.end()) {
        it->second.refcount++;
        LOG_DEBUG(
            "Chip callable dedup hit (sim): chip_dev=0x%lx, size=%zu, hash=0x%lx, refcount=%d", it->second.chip_dev,
            it->second.total_size, layout.content_hash, it->second.refcount
        );
        return it->second.chip_dev;
    }

    // Sized before anything is allocated, so an unaddressable func_id refuses
    // the registration rather than leaving a scratch behind.
    uint32_t table_len = 0;
    int32_t bad_func_id = 0;
    if (!chip_callable_table_length(callable, CHIP_MAX_FUNC_ID, &table_len, &bad_func_id)) {
        LOG_ERROR("Chip callable declares func_id=%d outside [0, %d)", bad_func_id, CHIP_MAX_FUNC_ID);
        return 0;
    }
    const bool want_entry_table = table_len != 0 && runtime_uses_callable_entry_table_impl();

    // Every allocation this upload makes is taken before the scratch, so the
    // only raw resource it owns is created with nothing fallible left between
    // it and the guard that owns it. Filling these below allocates nothing.
    std::vector<uint64_t> object_table(table_len, 0);
    std::vector<uint64_t> entry_table;
    if (want_entry_table) entry_table.assign(table_len, 0);
    std::vector<void *> dlopen_handles;
    dlopen_handles.reserve(callable->child_count());
    bool published = false;

    // Allocate host scratch (host == device in sim). Plain new[] keeps
    // ChipCallableBuffer::host_scratch ownership symmetric with finalize().
    auto *scratch = new uint8_t[layout.total_size];

    // Until map insertion succeeds, this guard owns the scratch and every loaded DSO.
    // The published flag remains valid after noexcept moves transfer the handle vector.
    auto cleanup = RAIIScopeGuard([&]() {
        if (published) return;
        for (void *h : dlopen_handles)
            dlclose(h);
        delete[] scratch;
    });
    copy_chip_callable_image(callable, layout.total_size, scratch);

    // Resolve each child's native PE entry before publishing the callable.
    for (int32_t i = 0; i < callable->child_count(); ++i) {
        const uint32_t off = callable->child_offset(i);
        auto *child_in_scratch = reinterpret_cast<CoreCallable *>(scratch + layout.header_size + off);
        const void *kernel_binary = child_in_scratch->binary_data();
        size_t kernel_size = static_cast<size_t>(child_in_scratch->binary_size());

        std::string tmpfile;
        if (!simpler::common::sim_host::create_temp_so_file(
                "/tmp/kernel_" + std::to_string(callable->child_func_id(i)) + "_XXXXXX",
                reinterpret_cast<const uint8_t *>(kernel_binary), kernel_size, &tmpfile
            )) {
            LOG_ERROR("Failed to create temp file for child kernel #%d", i);
            return 0;
        }

        auto unlink_image = RAIIScopeGuard([&]() {
            std::remove(tmpfile.c_str());
        });
        void *handle = dlopen(tmpfile.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            LOG_ERROR("dlopen failed for child kernel #%d: %s", i, dlerror());
            return 0;
        }
        dlopen_handles.push_back(handle);

        // dlsym(handle, ...) also searches dependencies. Admit only symbols defined by this child image.
        auto image_symbol = [&](const char *name) -> void * {
            void *symbol = dlsym(handle, name);
            Dl_info origin{};
            std::error_code ec;
            return symbol && dladdr(symbol, &origin) && origin.dli_fname &&
                           std::filesystem::equivalent(tmpfile, origin.dli_fname, ec) ?
                       symbol :
                       nullptr;
        };
        const char *expected_family = cpu_sim_target_family();
        auto query_target = reinterpret_cast<const char *(*)()>(image_symbol("simpler_cpu_sim_target"));
        if (query_target == nullptr) {
            LOG_ERROR("Child kernel #%d has no CPU simulator target metadata; rebuild it for this platform", i);
            return 0;
        }
        const char *actual_family = query_target();
        if (expected_family == nullptr || actual_family == nullptr ||
            std::strcmp(actual_family, expected_family) != 0) {
            LOG_ERROR(
                "Child kernel #%d CPU simulator target mismatch: expected '%s', got '%s'; rebuild for this platform", i,
                expected_family != nullptr ? expected_family : "unspecified",
                actual_family != nullptr ? actual_family : "unspecified"
            );
            return 0;
        }

        using Kernel = void (*)(int64_t *);
        auto body = reinterpret_cast<Kernel>(image_symbol("kernel_entry"));
        auto bind = reinterpret_cast<Kernel (*)(Kernel)>(image_symbol("wse_linx_bind_kernel"));
        auto func = body && bind ? bind(body) : nullptr;
        if (!func) {
            LOG_ERROR("Child kernel #%d lacks its LINX PE entry or kernel body; rebuild it for wsesim", i);
            return 0;
        }

        wse_memory_register_kernel(reinterpret_cast<const void *>(func));
        child_in_scratch->set_resolved_addr(reinterpret_cast<uint64_t>(func));
    }

    const uint64_t chip_dev = reinterpret_cast<uint64_t>(scratch);

    // Both tables describe the patched scratch: one contains CoreCallable objects,
    // the other the resolved Host entry addresses.
    chip_callable_fill_tables(
        callable, layout, scratch, chip_dev, table_len, object_table.data(),
        want_entry_table ? entry_table.data() : nullptr
    );

    // Map insertion is the last fallible publication step. Subsequent vector moves
    // are noexcept, so the retained entry cannot be published partially.
    ChipCallableBuffer retained{chip_dev, scratch, layout.total_size, 1, {}};
    retained.table_len = table_len;
    if (table_len != 0) {
        retained.object_table_dev = reinterpret_cast<uint64_t>(object_table.data());
        if (want_entry_table) retained.entry_table_dev = reinterpret_cast<uint64_t>(entry_table.data());
    }
    auto inserted = chip_callable_buffers_.emplace(layout.content_hash, std::move(retained));
    ChipCallableBuffer &owner = inserted.first->second;
    owner.object_table = std::move(object_table);
    owner.entry_table = std::move(entry_table);
    owner.dlopen_handles = std::move(dlopen_handles);
    published = true;
    LOG_DEBUG(
        "Uploaded chip callable (sim): chip_dev=0x%lx, size=%zu, child_count=%d, hash=0x%lx", chip_dev,
        layout.total_size, callable->child_count(), layout.content_hash
    );
    return chip_dev;
}

int WseHostRunner::release_chip_callable_buffer(uint64_t hash) {
    if (hash == 0) {
        return 0;
    }
    auto it = chip_callable_buffers_.find(hash);
    if (it == chip_callable_buffers_.end()) {
        LOG_WARN("release_chip_callable_buffer: hash=0x%lx not found", hash);
        return 0;
    }
    if (--it->second.refcount <= 0) {
        for (void *h : it->second.dlopen_handles) {
            if (h != nullptr) dlclose(h);
        }
        delete[] it->second.host_scratch;
        LOG_DEBUG(
            "Freed chip callable buffer (sim): chip_dev=0x%lx, size=%zu, hash=0x%lx", it->second.chip_dev,
            it->second.total_size, hash
        );
        chip_callable_buffers_.erase(it);
    }
    return 0;
}

void WseHostRunner::release_callable_state() {
    // Release any chip callable buffers callers forgot to unregister.
    for (auto &kv : chip_callable_buffers_) {
        for (void *h : kv.second.dlopen_handles) {
            if (h != nullptr) dlclose(h);
        }
        delete[] kv.second.host_scratch;
        LOG_DEBUG(
            "Freed chip callable buffer (sim): chip_dev=0x%lx, size=%zu, hash=0x%lx", kv.second.chip_dev,
            kv.second.total_size, kv.first
        );
    }
    chip_callable_buffers_.clear();

    // Worker.close does not unregister each callable; finalize closes remaining Host DSOs.
    for (auto &kv : callables_) {
        if (kv.second.host_dlopen_handle != nullptr) {
            dlclose(kv.second.host_dlopen_handle);
        }
    }
    callables_.clear();
}
