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
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "host/raii_scope_guard.h"

// Include the executor implementation to test keep-wired arena state and cache
// maintenance transitions directly against AicpuExecutor.
// NOLINTNEXTLINE(bugprone-suspicious-include)
#include "aicpu/aicpu_executor.cpp"

namespace {

enum class CacheOpKind { Invalidate, Flush };

struct CacheOpRecord {
    CacheOpKind kind;
    const void *address;
    size_t bytes;
    uint32_t ready_snapshot;
};

std::vector<CacheOpRecord> g_cache_ops;
const void *g_tracked_bootstrap = nullptr;
const uint32_t *g_tracked_ready = nullptr;
RuntimeContext *g_bound_rt = nullptr;
bool g_orch_should_fail = false;

void reset_mock_state() {
    g_cache_ops.clear();
    g_tracked_bootstrap = nullptr;
    g_tracked_ready = nullptr;
    g_bound_rt = nullptr;
    g_orch_should_fail = false;
}

uint32_t snapshot_tracked_ready(const void *addr, size_t bytes) {
    if (g_tracked_ready == nullptr || addr == nullptr || bytes == 0) return 0;
    const uintptr_t start = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t end = start + bytes;
    const uintptr_t ready_addr = reinterpret_cast<uintptr_t>(g_tracked_ready);
    if (addr == g_tracked_bootstrap || (ready_addr >= start && ready_addr < end)) {
        return *g_tracked_ready;
    }
    return 0;
}

void noop_orch(RuntimeContext *ctx, const ChipTaskArgs &) {
    if (g_orch_should_fail && ctx != nullptr && ctx->orchestrator.sm_header != nullptr) {
        ctx->orchestrator.sm_header->orch_error_code.store(
            SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, std::memory_order_release
        );
    }
}

void mock_orch_entry(const ChipTaskArgs &args) { noop_orch(g_bound_rt, args); }

void mock_orch_bind(RuntimeContext *runtime) { g_bound_rt = runtime; }

int noop_close_so(void *) { return 0; }

ArenaSizingKey test_sizing_key() {
    ArenaSizingKey key{};
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        key.task_window_sizes[r] = 16ULL;
        key.heap_sizes[r] = 4096ULL;
        key.dep_pool_capacities[r] = 32;
    }
    return key;
}

class PrebuiltArenaReuseFixture : public ::testing::Test {
protected:
    static constexpr int kWorkers = 3;

    ArenaSizingKey key_ = test_sizing_key();
    RuntimeArenaLayout layout_{};
    DeviceArena host_arena_;
    DeviceArena dev_arena_;
    DeviceArena sm_arena_;
    std::vector<char> heap_;
    std::vector<char> heap2_;
    std::vector<uint8_t> image_bytes_;
    std::vector<uint8_t> image2_bytes_;
    std::unique_ptr<Runtime> runtime_;
    std::unique_ptr<AicpuExecutor> executor_;

    void SetUp() override {
        reset_mock_state();
        layout_ =
            runtime_reserve_layout(host_arena_, key_.task_window_sizes, key_.heap_sizes, key_.dep_pool_capacities);
        ASSERT_TRUE(build_prepared_run_layout(layout_.sizing, layout_.prepared));
        ASSERT_NE(host_arena_.commit(DeviceArena::kDefaultBaseAlign), nullptr);
        const size_t dev_off = dev_arena_.reserve(layout_.offsets.arena_size, DeviceArena::kDefaultBaseAlign);
        ASSERT_EQ(dev_off, 0U);
        ASSERT_NE(dev_arena_.commit(DeviceArena::kDefaultBaseAlign), nullptr);
        const size_t sm_off = sm_arena_.reserve(layout_.prepared.sm_bytes, DeviceArena::kDefaultBaseAlign);
        ASSERT_EQ(sm_off, 0U);
        ASSERT_NE(sm_arena_.commit(DeviceArena::kDefaultBaseAlign), nullptr);
        std::memset(sm_arena_.base(), 0, layout_.prepared.sm_bytes);

        heap_.assign(layout_.prepared.heap_bytes, 0);
        heap2_.assign(layout_.prepared.heap_bytes, 0);

        build_host_image(heap_.data(), image_bytes_);
        build_host_image(heap2_.data(), image2_bytes_);
        upload_host_image();

        runtime_ = std::make_unique<Runtime>();
        runtime_->set_worker_count(kWorkers);
        runtime_->set_aicpu_thread_num(1);
        runtime_->set_gm_sm_ptr(sm_arena_.base());
        runtime_->set_active_callable_id(0);
        for (int i = 0; i < kWorkers; ++i) {
            auto &w = runtime_->get_workers()[i];
            w.aicore_done = static_cast<uint32_t>(i + 1);
            w.core_type = (i == 0) ? CoreType::AIC : CoreType::AIV;
            w.physical_core_id = static_cast<uint32_t>(i);
        }

        executor_ = std::make_unique<AicpuExecutor>();
        install_mock_callable();

        g_tracked_bootstrap = dev_bootstrap();
        g_tracked_ready = &dev_bootstrap()->ready;
    }

    void TearDown() override {
        set_platform_entry_args(0, {});
        platform_aicpu_affinity_bind_thread(nullptr);
        rt = nullptr;
        if (executor_) {
            executor_->runtime_init_ready_.store(false, std::memory_order_release);
            executor_->init_done_.store(false, std::memory_order_release);
            (void)executor_->release_callables(&noop_close_so);
            executor_->orch_so_table_[0] = OrchSoEntry{};
        }
        reset_mock_state();
    }

    void install_mock_callable() {
        OrchSoEntry &entry = executor_->orch_so_table_[0];
        entry.handle = reinterpret_cast<void *>(0x1);
        entry.func = &mock_orch_entry;
        entry.bind = &mock_orch_bind;
        entry.in_use = true;
    }

    void build_host_image(void *heap_ptr, std::vector<uint8_t> &out) {
        RuntimeContext *host_rt = runtime_init_data_from_layout(
            host_arena_, layout_, MODE_EXECUTE, sm_arena_.base(), layout_.prepared.sm_bytes, heap_ptr, key_.heap_sizes
        );
        ASSERT_NE(host_rt, nullptr);
        runtime_wire_arena_pointers(host_arena_, layout_, host_rt);
        host_rt->prebuilt_layout = layout_;
        auto *host_bootstrap = runtime_arena_bootstrap(host_arena_.base(), layout_.offsets.off_runtime);
        ::new (host_bootstrap) RuntimeArenaBootstrap{layout_, reinterpret_cast<uint64_t>(heap_ptr), 1};
        out.resize(layout_.offsets.arena_size);
        std::memcpy(out.data(), host_arena_.base(), layout_.offsets.arena_size);
    }

    void upload_host_image() { std::memcpy(dev_arena_.base(), image_bytes_.data(), image_bytes_.size()); }

    void upload_second_host_image() { std::memcpy(dev_arena_.base(), image2_bytes_.data(), image2_bytes_.size()); }

    RuntimeArenaBootstrap *dev_bootstrap() const {
        return runtime_arena_bootstrap(dev_arena_.base(), layout_.offsets.off_runtime);
    }

    RuntimeContext *dev_rt() const {
        return reinterpret_cast<RuntimeContext *>(static_cast<char *>(dev_arena_.base()) + layout_.offsets.off_runtime);
    }

    const void *expected_sm_handle() const {
        return static_cast<const char *>(dev_arena_.base()) + layout_.offsets.off_sm_handle;
    }

    const void *expected_mailbox() const {
        return static_cast<const char *>(dev_arena_.base()) + layout_.offsets.off_mailbox;
    }

    int32_t run_once(uint64_t upload_gen) {
        runtime_->set_prebuilt_arena(dev_arena_.base(), layout_.offsets.off_runtime, upload_gen);
        for (int i = 0; i < kWorkers; ++i) {
            auto &w = runtime_->get_workers()[i];
            w.aicore_done = static_cast<uint32_t>(i + 1);
            w.core_type = (i == 0) ? CoreType::AIC : CoreType::AIV;
            w.physical_core_id = static_cast<uint32_t>(i);
        }
        int32_t affinity_index = 0;
        if (platform_aicpu_affinity_bind_thread(&affinity_index) != 0) return -1;
        PlatformEntryArgs view{};
        view.source = static_cast<uint32_t>(EntryArgsSource::Descriptor);
        set_platform_entry_args(0, view);

        g_cache_ops.clear();
        if (executor_->init(runtime_.get()) != 0) return -1;
        const int32_t run_rc = executor_->run(runtime_.get());
        executor_->deinit(runtime_.get());
        return run_rc;
    }

    int find_cache_op(CacheOpKind kind, const void *addr, size_t bytes, size_t start = 0) const {
        for (size_t i = start; i < g_cache_ops.size(); ++i) {
            if (g_cache_ops[i].kind == kind && g_cache_ops[i].address == addr && g_cache_ops[i].bytes == bytes) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool has_invalidation(const void *addr, size_t bytes) const {
        return find_cache_op(CacheOpKind::Invalidate, addr, bytes) >= 0;
    }
};

}  // namespace

uint64_t get_sys_cnt_aicpu() { return 1; }
uint64_t platform_aicore_exit_deadline() { return UINT64_MAX; }
extern "C" void framework_bind_runtime(RuntimeContext *) {}

namespace {
alignas(64) uint8_t g_reg_blocks[PLATFORM_MAX_CORES][64]{};
uint64_t g_reg_addrs[PLATFORM_MAX_CORES]{};
}  // namespace

extern "C" uint64_t get_platform_regs() {
    for (int i = 0; i < PLATFORM_MAX_CORES; ++i) {
        g_reg_addrs[i] = reinterpret_cast<uint64_t>(g_reg_blocks[i]);
    }
    return reinterpret_cast<uint64_t>(g_reg_addrs);
}
uint32_t platform_get_physical_cores_count() { return PLATFORM_MAX_CORES; }
void platform_init_aicore_regs(uint64_t) {}
uint32_t reg_load_acquire(const volatile uint32_t *p) { return *p; }
void reg_store_release(volatile uint32_t *p, uint32_t v) { *p = v; }
uint64_t read_reg(uint64_t, RegId) { return 0; }

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t, bool *released, AicoreExitReadiness
) {
    for (size_t i = 0; i < count; ++i) {
        targets[i].teardown->release_epoch = targets[i].expected_epoch;
        released[i] = true;
    }
    return 0;
}

namespace aicpu_cache_maintenance {
void invalidate_range_impl(const void *address, size_t bytes) {
    g_cache_ops.push_back({CacheOpKind::Invalidate, address, bytes, snapshot_tracked_ready(address, bytes)});
}
void invalidate_ranges_impl(const void *const *ranges, size_t count, size_t bytes) {
    for (size_t i = 0; i < count; ++i) {
        g_cache_ops.push_back({CacheOpKind::Invalidate, ranges[i], bytes, snapshot_tracked_ready(ranges[i], bytes)});
    }
}
void flush_range_impl(const void *address, size_t bytes) {
    g_cache_ops.push_back({CacheOpKind::Flush, address, bytes, snapshot_tracked_ready(address, bytes)});
}
void flush_ranges_impl(const void *const *ranges, size_t count, size_t bytes) {
    for (size_t i = 0; i < count; ++i) {
        g_cache_ops.push_back({CacheOpKind::Flush, ranges[i], bytes, snapshot_tracked_ready(ranges[i], bytes)});
    }
}
}  // namespace aicpu_cache_maintenance

TEST_F(PrebuiltArenaReuseFixture, LaunchDescriptorKeepsFixedWireLayoutAndZeroDefaultGen) {
    EXPECT_EQ(offsetof(DeviceRuntimeLaunchDesc, prebuilt_arena_upload_gen_), 168U);
    EXPECT_EQ(RUNTIME_LAUNCH_DESCRIPTOR_BYTES, 192U);
    EXPECT_EQ(runtime_->get_prebuilt_arena_upload_gen(), 0U);
    runtime_->set_prebuilt_arena(dev_arena_.base(), layout_.offsets.off_runtime, 77);
    EXPECT_EQ(runtime_->get_prebuilt_arena_upload_gen(), 77U);
}

TEST_F(PrebuiltArenaReuseFixture, ColdRunThenWarmHitKeepsArenaWiredAndSkipsEntryInvalidate) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    // Verify host-mirror pointers before cold run are replaced by device pointers.
    ASSERT_NE(device_rt->sm_handle, nullptr);
    ASSERT_NE(static_cast<const void *>(device_rt->sm_handle), expected_sm_handle());

    // Run 1 (cold entry with upload_gen = 1): bootstrap invalidation precedes
    // ready=0 flush, pointers are wired, and clean exit publishes ready=1.
    ASSERT_EQ(run_once(1), 0);
    const int inv_bootstrap = find_cache_op(CacheOpKind::Invalidate, bootstrap, sizeof(*bootstrap));
    const int flush_ready = find_cache_op(CacheOpKind::Flush, &bootstrap->ready, sizeof(bootstrap->ready));
    const int exit_inv_ready = find_cache_op(
        CacheOpKind::Invalidate, &bootstrap->ready, sizeof(bootstrap->ready), static_cast<size_t>(flush_ready + 1)
    );
    ASSERT_GE(inv_bootstrap, 0);
    ASSERT_GT(flush_ready, inv_bootstrap);
    ASSERT_GT(exit_inv_ready, flush_ready);
    EXPECT_EQ(g_cache_ops[inv_bootstrap].ready_snapshot, 1U);
    EXPECT_EQ(g_cache_ops[flush_ready].ready_snapshot, 0U);
    EXPECT_EQ(g_cache_ops[exit_inv_ready].ready_snapshot, 1U);
    EXPECT_EQ(bootstrap->ready, 1U);
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(device_rt->aicore_mailbox, expected_mailbox());
    EXPECT_TRUE(executor_->last_arena_clean_);
    EXPECT_EQ(rt, nullptr);

    // Clear an unused wired pointer before the warm hit to prove pointer wiring
    // is skipped on warm reuse and restored on a subsequent cold generation.
    ASSERT_NE(device_rt->orchestrator.wait_reach[0], nullptr);
    device_rt->orchestrator.wait_reach[0] = nullptr;

    // Run 2 (warm hit with same upload_gen = 1): skips bootstrap invalidation
    // and pointer wiring while preserving entry flush (ready=0) and exit
    // clean-invalidation (ready=1).
    ASSERT_EQ(run_once(1), 0);
    EXPECT_FALSE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    const int warm_flush = find_cache_op(CacheOpKind::Flush, &bootstrap->ready, sizeof(bootstrap->ready));
    const int warm_exit_inv = find_cache_op(
        CacheOpKind::Invalidate, &bootstrap->ready, sizeof(bootstrap->ready), static_cast<size_t>(warm_flush + 1)
    );
    ASSERT_GE(warm_flush, 0);
    ASSERT_GT(warm_exit_inv, warm_flush);
    EXPECT_EQ(g_cache_ops[warm_flush].ready_snapshot, 0U);
    EXPECT_EQ(g_cache_ops[warm_exit_inv].ready_snapshot, 1U);
    EXPECT_EQ(bootstrap->ready, 1U);
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(device_rt->aicore_mailbox, expected_mailbox());
    EXPECT_EQ(device_rt->orchestrator.wait_reach[0], nullptr);

    // A bumped generation runs cold pointer wiring and restores wait_reach[0].
    ASSERT_EQ(run_once(2), 0);
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    EXPECT_NE(device_rt->orchestrator.wait_reach[0], nullptr);
}

TEST_F(PrebuiltArenaReuseFixture, RecycledSameAddressReuploadForcesColdWiringOnGenChange) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_EQ(device_rt->sm_handle, expected_sm_handle());
    ASSERT_EQ(device_rt->gm_heap, heap_.data());

    // Host evicts/re-uploads a fresh image targeting a distinct heap allocation
    // at the exact same device arena address and bumps upload_gen to 2.
    upload_second_host_image();
    ASSERT_NE(static_cast<const void *>(device_rt->sm_handle), expected_sm_handle());
    ASSERT_EQ(device_rt->gm_heap, heap2_.data());

    ASSERT_EQ(run_once(2), 0);
    const int inv_bootstrap = find_cache_op(CacheOpKind::Invalidate, bootstrap, sizeof(*bootstrap));
    const int flush_ready = find_cache_op(CacheOpKind::Flush, &bootstrap->ready, sizeof(bootstrap->ready));
    ASSERT_GE(inv_bootstrap, 0);
    ASSERT_GT(flush_ready, inv_bootstrap);
    EXPECT_EQ(g_cache_ops[flush_ready].ready_snapshot, 0U);
    EXPECT_EQ(device_rt->gm_heap, heap2_.data());
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(device_rt->aicore_mailbox, expected_mailbox());

    // Following run at upload_gen = 2 takes the warm keep-wired path again.
    ASSERT_EQ(run_once(2), 0);
    EXPECT_FALSE(has_invalidation(bootstrap, sizeof(*bootstrap)));
}

TEST_F(PrebuiltArenaReuseFixture, ZeroUploadGenAlwaysTakesColdPathAndDestroysOnTeardown) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_EQ(device_rt->sm_handle, expected_sm_handle());

    // An unversioned run (sim, DFX, or caller-prepared capture) forces full
    // cold invalidation, tears down runtime pointers, and clears keep-wired state.
    ASSERT_EQ(run_once(0), 0);
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    EXPECT_FALSE(executor_->last_arena_clean_);
    EXPECT_EQ(executor_->last_wired_arena_upload_gen_, 0U);
    EXPECT_EQ(device_rt->sm_handle, nullptr);
    EXPECT_EQ(device_rt->aicore_mailbox, nullptr);
    EXPECT_EQ(bootstrap->ready, 1U);

    // Subsequent versioned run sees cleared keep-wired state and re-wires.
    ASSERT_EQ(run_once(1), 0);
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
}

TEST_F(PrebuiltArenaReuseFixture, FailedRunTearsDownAndRebuildsOnNextEntry) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_EQ(bootstrap->ready, 1U);

    // Trigger an orchestration error on run 2: finalizer tears down rt,
    // keeps bootstrap->ready == 0, clean-invalidates &bootstrap->ready to PoC,
    // and clears keep-wired state.
    g_orch_should_fail = true;
    EXPECT_EQ(run_once(1), 0);
    EXPECT_FALSE(executor_->terminal_publisher_.snapshot_is_ok());
    EXPECT_FALSE(executor_->last_arena_clean_);
    EXPECT_EQ(executor_->last_wired_arena_upload_gen_, 0U);
    EXPECT_EQ(device_rt->sm_handle, nullptr);
    EXPECT_EQ(bootstrap->ready, 0U);
    const int fail_inv = find_cache_op(CacheOpKind::Invalidate, &bootstrap->ready, sizeof(bootstrap->ready));
    ASSERT_GE(fail_inv, 0);
    EXPECT_EQ(g_cache_ops[fail_inv].ready_snapshot, 0U);

    // Run 3 recovers via runtime_rebuild_prebuilt_arena even with same upload_gen = 1.
    g_orch_should_fail = false;
    ASSERT_EQ(run_once(1), 0);
    EXPECT_TRUE(executor_->terminal_publisher_.snapshot_is_ok());
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(bootstrap->ready, 1U);
}

TEST_F(PrebuiltArenaReuseFixture, MidRunCrashLeavesReadyZeroAndFreshExecutorRecovers) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_EQ(bootstrap->ready, 1U);

    // Simulate an interrupted run that cleared bootstrap->ready at PoC and left
    // corrupted layout, heap, and queue state before teardown ran, followed by a
    // fresh executor/worker process restart.
    bootstrap->ready = 0;
    device_rt->sm_handle = nullptr;
    device_rt->prebuilt_layout = {};
    device_rt->gm_heap = nullptr;
    device_rt->orchestrator.fanin_seen_current_epoch = 123;
    device_rt->scheduler.ring_sched_states[0].last_task_alive = 13;

    (void)executor_->release_callables(&noop_close_so);
    executor_->orch_so_table_[0] = OrchSoEntry{};
    executor_ = std::make_unique<AicpuExecutor>();
    install_mock_callable();

    ASSERT_EQ(run_once(1), 0);
    const int inv_bootstrap = find_cache_op(CacheOpKind::Invalidate, bootstrap, sizeof(*bootstrap));
    const int flush_ready = find_cache_op(CacheOpKind::Flush, &bootstrap->ready, sizeof(bootstrap->ready));
    ASSERT_GE(inv_bootstrap, 0);
    ASSERT_GT(flush_ready, inv_bootstrap);
    EXPECT_EQ(g_cache_ops[inv_bootstrap].ready_snapshot, 0U);
    EXPECT_EQ(g_cache_ops[flush_ready].ready_snapshot, 0U);
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(device_rt->gm_heap, heap_.data());
    EXPECT_EQ(device_rt->prebuilt_layout.prepared.sm_bytes, layout_.prepared.sm_bytes);
    EXPECT_EQ(device_rt->scheduler.ring_sched_states[0].last_task_alive, 0);
    // Rebuild resets epoch to OrchestratorState default (1), then reset advances to 2.
    EXPECT_EQ(device_rt->orchestrator.fanin_seen_current_epoch, 2U);
    EXPECT_EQ(bootstrap->ready, 1U);
}

TEST_F(PrebuiltArenaReuseFixture, EarlySmInitFailureDisarmsKeepWiredAndLeavesReadyZero) {
    auto *bootstrap = dev_bootstrap();
    auto *device_rt = dev_rt();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_EQ(bootstrap->ready, 1U);
    ASSERT_TRUE(executor_->last_arena_clean_);

    // Corrupt SM pointer before run 2: init_prepared fails after ArenaWire
    // clears bootstrap->ready and disarms last_arena_clean_.
    runtime_->set_gm_sm_ptr(nullptr);
    EXPECT_NE(run_once(1), 0);
    const int flush_ready = find_cache_op(CacheOpKind::Flush, &bootstrap->ready, sizeof(bootstrap->ready));
    ASSERT_GE(flush_ready, 0);
    EXPECT_EQ(g_cache_ops[flush_ready].ready_snapshot, 0U);
    EXPECT_EQ(bootstrap->ready, 0U);
    EXPECT_FALSE(executor_->last_arena_clean_);

    // Next valid run takes full cold recovery and restores readiness.
    runtime_->set_gm_sm_ptr(sm_arena_.base());
    ASSERT_EQ(run_once(1), 0);
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
    EXPECT_EQ(device_rt->sm_handle, expected_sm_handle());
    EXPECT_EQ(bootstrap->ready, 1U);
}

TEST_F(PrebuiltArenaReuseFixture, ReleaseCallablesClearsKeepWiredState) {
    auto *bootstrap = dev_bootstrap();

    ASSERT_EQ(run_once(1), 0);
    ASSERT_TRUE(executor_->last_arena_clean_);
    ASSERT_EQ(executor_->last_wired_arena_base_, dev_arena_.base());
    ASSERT_EQ(executor_->last_wired_arena_upload_gen_, 1U);

    ASSERT_EQ(executor_->release_callables(&noop_close_so), 0);
    EXPECT_FALSE(executor_->last_arena_clean_);
    EXPECT_EQ(executor_->last_wired_arena_base_, nullptr);
    EXPECT_EQ(executor_->last_wired_off_runtime_, 0U);
    EXPECT_EQ(executor_->last_wired_arena_upload_gen_, 0U);
    EXPECT_EQ(executor_->runtime_arena_.base(), nullptr);

    executor_->orch_so_table_[0] = OrchSoEntry{};
    install_mock_callable();

    ASSERT_EQ(run_once(1), 0);
    EXPECT_TRUE(has_invalidation(bootstrap, sizeof(*bootstrap)));
}
