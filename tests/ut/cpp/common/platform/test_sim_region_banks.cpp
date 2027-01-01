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
#include "device_runner_base.h"
#include "native_run_context.h"
#include "worker/pipeline_contract.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
PipelineContract contract{};
constexpr int32_t kCallableId = 23;
constexpr int kSimDeviceId = 0;
}  // namespace

extern "C" const PipelineContract *get_pipeline_contract() { return &contract; }
extern "C" int bind_callable_to_runtime_impl(
    Runtime *, const HostApi *api, const ChipStorageTaskArgs *, void *, const WorkerLayout *
) {
    return api->setup_static_arena(
        find_pipeline_resource(contract, PTO_PIPELINE_GM_HEAP) ? 64 : 0,
        find_pipeline_resource(contract, PTO_PIPELINE_GM_SM) ? 64 : 0, 64
    );
}
extern "C" int publish_run_image_impl(Runtime *, const HostApi *) { return 0; }
extern "C" int copy_in_run_inputs_impl(const Runtime *, const HostApi *) { return 0; }
extern "C" int copy_back_run_outputs_impl(const Runtime *, const HostApi *, int, int) { return 0; }
extern "C" int release_run_bindings_impl(Runtime *, const HostApi *) { return 0; }

namespace {
class PreparableRunner : public SimDeviceRunnerBase {
public:
    PreparableRunner() {
        // The two registration facts a real preparation checks: the callable is
        // registered, and the retained block its hash names exists.
        callables_[kCallableId] = CallableState{};
        chip_callable_buffers_[CallableState{}.chip_buffer_hash] = ChipCallableBuffer{};
    }

    bool stand_up() {
        if (attach_current_thread(kSimDeviceId) != 0) return false;
        return set_run_resource_grant(2);
    }

    void install_bank_allocator(uint32_t bank_id, DeviceArena::AllocFn alloc, DeviceArena::FreeFn free_fn, void *ctx) {
        arena_banks_[bank_id] = std::make_unique<ArenaBank>(alloc, free_fn, ctx);
    }

    size_t bank_runtime_pool_total_size(uint32_t bank_id) const {
        return arena_banks_[bank_id]->runtime_pool.total_size();
    }
    bool bank_instance_created(uint32_t bank_id) const { return arena_banks_[bank_id]->instance_created; }
    void set_bank_instance_created(uint32_t bank_id, bool created) {
        arena_banks_[bank_id]->instance_created = created;
    }

    int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *prepared
    ) override {
        *prepared = std::make_unique<PreparedExecution>(identity, runtime, config, pipeline_slot);
        return 0;
    }

    LaunchTransactionResult launch_execution_impl(PreparedExecution & /*prepared*/, LaunchPermit /*permit*/) override {
        LaunchTransactionResult result;
        result.rc = PTO_RUNTIME_ERR_INTERNAL;
        return result;
    }

    void abandon_prepared_execution(PreparedExecution & /*prepared*/) noexcept override {}
    int poll_execution(const ActiveExecution & /*active*/) override { return SIMPLER_NATIVE_RUN_POLL_COMPLETE; }
    DrainOutcome drain_execution(ActiveExecution & /*active*/) override { return DrainOutcome::device_complete(0); }
    int finalize() override { return 0; }
    int ensure_binaries_loaded() override { return 0; }
    int invoke_device_register(const RegisterCallableArgs & /*reg_args*/) override { return 0; }
};

/** Runtime storage with the alignment and zeroing `simpler_prepare_run` requires. */
struct RuntimeStorage {
    std::vector<unsigned char> bytes;

    RuntimeStorage() :
        bytes(get_runtime_size() + get_runtime_alignment(), 0) {}

    void *handle() {
        auto address = reinterpret_cast<uintptr_t>(bytes.data());
        const size_t align = get_runtime_alignment();
        const uintptr_t aligned = (address + align - 1) & ~static_cast<uintptr_t>(align - 1);
        return reinterpret_cast<void *>(aligned);
    }
};

TEST(SimRegionBanks, PrepareRoutesEachRegionFromTheContract) {
    // Includes absent heap and SM declarations, whose banks remain zero.
    const std::vector<std::vector<PipelineResource>> shapes = {
        {{PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0}},
        {{PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_SCRATCH, 0},
         {PTO_PIPELINE_GM_SM, PTO_PIPELINE_DELIVERED, 0},
         {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0}},
        {{PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_DELIVERED, 0},
         {PTO_PIPELINE_GM_SM, PTO_PIPELINE_SCRATCH, 0},
         {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_SCRATCH, 0}},
    };
    for (size_t shape = 0; shape < shapes.size(); ++shape) {
        SCOPED_TRACE(shape);
        contract = {static_cast<uint32_t>(shapes[shape].size()), 2, {}};
        std::copy(shapes[shape].begin(), shapes[shape].end(), contract.resources);
        ASSERT_TRUE(is_valid_pipeline_contract(&contract));
        ASSERT_TRUE(has_serviceable_arena_topology(contract));
        PreparableRunner runner;
        ASSERT_TRUE(runner.stand_up());
        RuntimeStorage storage;
        CallConfig config{};
        NativeRunDescriptor descriptor{};
        descriptor.pipeline_slot = 1;
        descriptor.arena_bank = pipeline_resource_banks_for_slot(contract, 1).heap;
        ASSERT_EQ(simpler_prepare_run(&runner, storage.handle(), kCallableId, nullptr, &config, &descriptor), 0);
        const auto *state = static_cast<const NativeRunContext<SimDeviceRunnerBase> *>(storage.handle());
        const RegionBanks expected[] = {{0, 0, 1}, {0, 1, 1}, {1, 0, 0}};
        const auto banks = expected[shape];
        EXPECT_EQ(state->host_api.acquire_pooled_gm_heap() != nullptr, shape != 0);
        EXPECT_EQ(state->host_api.acquire_pooled_gm_sm() != nullptr, shape != 0);
        EXPECT_NE(state->host_api.acquire_pooled_runtime_arena(), nullptr);
        EXPECT_EQ(state->host_api.acquire_pooled_gm_heap(), runner.acquire_pooled_gm_heap(banks.heap));
        EXPECT_EQ(state->host_api.acquire_pooled_gm_sm(), runner.acquire_pooled_gm_sm(banks.sm));
        EXPECT_EQ(state->host_api.acquire_pooled_runtime_arena(), runner.acquire_pooled_runtime_arena(banks.image));
        EXPECT_EQ(runner.acquire_pooled_gm_heap(1 - banks.heap), nullptr);
        EXPECT_EQ(runner.acquire_pooled_gm_sm(1 - banks.sm), nullptr);
        EXPECT_EQ(runner.acquire_pooled_runtime_arena(1 - banks.image), nullptr);
        EXPECT_EQ(simpler_finalize_run(&runner, storage.handle()), 0);
    }
}

TEST(SimRegionBanksTest, InvalidCalendarPgoModeRejectedAndContextRemainsReusable) {
    contract = {0, 1, {}};
    ASSERT_TRUE(is_valid_pipeline_contract(&contract));
    PreparableRunner runner;
    ASSERT_TRUE(runner.stand_up());
    RuntimeStorage storage;
    NativeRunDescriptor descriptor{};
    descriptor.pipeline_slot = 0;
    descriptor.arena_bank = 0;
    for (int32_t invalid : {-1, 3, 99}) {
        CallConfig bad{};
        bad.calendar_pgo_mode = invalid;
        EXPECT_EQ(
            simpler_prepare_run(&runner, storage.handle(), kCallableId, nullptr, &bad, &descriptor),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
        EXPECT_EQ(
            simpler_run(&runner, storage.handle(), kCallableId, nullptr, &bad, &descriptor),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    CallConfig valid{};
    valid.calendar_pgo_mode = static_cast<int32_t>(CalendarPgoMode::GraphOnly);
    ASSERT_EQ(simpler_prepare_run(&runner, storage.handle(), kCallableId, nullptr, &valid, &descriptor), 0);
    const auto *state = static_cast<const NativeRunContext<SimDeviceRunnerBase> *>(storage.handle());
    EXPECT_EQ(state->host_api.calendar_pgo_mode(), CalendarPgoMode::GraphOnly);
    EXPECT_EQ(simpler_finalize_run(&runner, storage.handle()), 0);
}

TEST(SimRegionBanksTest, PooledHeapGrowsReusesAndPreservesBackingOnFailure) {
    contract = {2, 2, {}};
    contract.resources[0] = {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_POOLED_SCRATCH, 0};
    contract.resources[1] = {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0};
    ASSERT_TRUE(is_valid_pipeline_contract(&contract));

    PreparableRunner runner;
    ASSERT_TRUE(runner.stand_up());

    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 4096, 0, 1024, /*pooled_heap=*/true, 4096), 0);
    const uint64_t initial_base = runner.arena_bank_gm_heap_base(0);
    ASSERT_NE(initial_base, 0u);
    std::memset(reinterpret_cast<void *>(initial_base), 0x5a, 4096);

    // Smaller request reuses the current pooled heap without reallocating.
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 2048, 0, 1024, /*pooled_heap=*/true, 2048), 0);
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);

    // Zero heap size is rejected without disturbing the committed heap.
    EXPECT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, 0, 0, 1024, /*pooled_heap=*/true, 0),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);

    // Quantized growth reserves the larger target; follow-up requests within
    // the quantized span reuse it with zero reallocation.
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 8192, 0, 1024, /*pooled_heap=*/true, 16384), 0);
    const uint64_t grown_base = runner.arena_bank_gm_heap_base(0);
    ASSERT_NE(grown_base, 0u);
    std::memset(reinterpret_cast<void *>(grown_base), 0x3c, 16384);
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 12288, 0, 1024, /*pooled_heap=*/true, 16384), 0);
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), grown_base);

    // Impossible quantized target falls back to exact required bytes.
    ASSERT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, 20480, 0, 1024, /*pooled_heap=*/true, static_cast<size_t>(-1)),
        0
    );
    const uint64_t fallback_base = runner.arena_bank_gm_heap_base(0);
    ASSERT_NE(fallback_base, 0u);
    std::memset(reinterpret_cast<void *>(fallback_base), 0x6b, 20480);

    // Overflowing required heap sizes are rejected up front without disturbing
    // the committed heap or peer regions.
    void *const runtime_arena_before = runner.acquire_pooled_runtime_arena(0);
    ASSERT_NE(runtime_arena_before, nullptr);
    EXPECT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, SIZE_MAX - 10, 0, 1024, /*pooled_heap=*/true, SIZE_MAX - 10),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, SIZE_MAX, 0, 1024, /*pooled_heap=*/true, SIZE_MAX),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), fallback_base);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), runtime_arena_before);

    const std::vector<unsigned char> expected(20480, 0x6b);

    // When a peer region fails after pooled heap replacement is staged, the
    // staged heap is aborted without leaking and a subsequent growth succeeds.
    const size_t committed_before = runner.committed_device_memory();
    EXPECT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, 32768, 0, static_cast<size_t>(-1), /*pooled_heap=*/true, 32768),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), fallback_base);
    EXPECT_EQ(std::memcmp(reinterpret_cast<void *>(fallback_base), expected.data(), expected.size()), 0);
    EXPECT_LE(runner.committed_device_memory(), committed_before);

    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 32768, 0, 1024, /*pooled_heap=*/true, 32768), 0);
    const uint64_t next_base = runner.arena_bank_gm_heap_base(0);
    ASSERT_NE(next_base, 0u);
    EXPECT_NE(next_base, fallback_base);
}

TEST(SimRegionBanksTest, PooledHeapPreservesBackingOnAllocationFailureAndAbortsStagedOnPeerThrow) {
    struct FaultAlloc {
        size_t alloc_calls{0};
        size_t live_blocks{0};
        size_t fail_above{0};
        size_t throw_at_call{0};
        static void *alloc(void *ctx, size_t bytes) {
            auto *self = static_cast<FaultAlloc *>(ctx);
            ++self->alloc_calls;
            if (self->throw_at_call != 0 && self->alloc_calls == self->throw_at_call) {
                throw std::runtime_error("injected peer allocation throw");
            }
            if (self->fail_above != 0 && bytes > self->fail_above) return nullptr;
            void *ptr = std::malloc(bytes);
            if (ptr != nullptr) ++self->live_blocks;
            return ptr;
        }
        static void free_fn(void *ctx, void *ptr) {
            if (ptr == nullptr) return;
            auto *self = static_cast<FaultAlloc *>(ctx);
            if (self->live_blocks != 0) --self->live_blocks;
            std::free(ptr);
        }
    };

    contract = {2, 2, {}};
    contract.resources[0] = {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_POOLED_SCRATCH, 0};
    contract.resources[1] = {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0};
    ASSERT_TRUE(is_valid_pipeline_contract(&contract));

    FaultAlloc fault;
    PreparableRunner runner;
    ASSERT_TRUE(runner.stand_up());
    runner.install_bank_allocator(0, &FaultAlloc::alloc, &FaultAlloc::free_fn, &fault);

    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 4096, 512, 1024, /*pooled_heap=*/true, 4096), 0);
    const uint64_t initial_base = runner.arena_bank_gm_heap_base(0);
    void *const initial_sm = runner.acquire_pooled_gm_sm(0);
    void *const initial_rt = runner.acquire_pooled_runtime_arena(0);
    ASSERT_NE(initial_base, 0u);
    ASSERT_NE(initial_sm, nullptr);
    ASSERT_NE(initial_rt, nullptr);
    std::memset(reinterpret_cast<void *>(initial_base), 0x5a, 4096);
    runner.set_bank_instance_created(0, true);
    const size_t blocks_after_init = fault.live_blocks;

    // Non-overflowing allocator OOM on heap growth must preserve the committed
    // heap, untouched gm_sm/runtime_pool peers, and `instance_created`.
    fault.fail_above = 8192;
    EXPECT_EQ(
        runner.setup_static_arena(RegionBanks{0, 0, 0}, 16384, 512, 1024, /*pooled_heap=*/true, 16384),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);
    EXPECT_EQ(runner.acquire_pooled_gm_sm(0), initial_sm);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), initial_rt);
    EXPECT_TRUE(runner.bank_instance_created(0));
    const std::vector<unsigned char> expected(4096, 0x5a);
    EXPECT_EQ(std::memcmp(reinterpret_cast<void *>(initial_base), expected.data(), expected.size()), 0);
    EXPECT_EQ(fault.live_blocks, blocks_after_init);

    // Follow-up matching call reuses all three preserved regions with zero allocation.
    fault.fail_above = 0;
    const size_t allocs_before_reuse = fault.alloc_calls;
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 4096, 512, 1024, /*pooled_heap=*/true, 4096), 0);
    EXPECT_EQ(fault.alloc_calls, allocs_before_reuse);
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);
    EXPECT_EQ(runner.acquire_pooled_gm_sm(0), initial_sm);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), initial_rt);
    EXPECT_TRUE(runner.bank_instance_created(0));
    const size_t blocks_before_throw = fault.live_blocks;

    // Next call allocates staged heap (call N+1), then peer runtime_pool throws (call N+2).
    // Staged heap and peers roll back atomically, preserving all committed regions.
    fault.throw_at_call = fault.alloc_calls + 2;
    EXPECT_THROW(
        (void)runner.setup_static_arena(RegionBanks{0, 0, 0}, 8192, 512, 2048, /*pooled_heap=*/true, 8192),
        std::runtime_error
    );
    fault.throw_at_call = 0;
    EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);
    EXPECT_EQ(runner.acquire_pooled_gm_sm(0), initial_sm);
    EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), initial_rt);
    EXPECT_TRUE(runner.bank_instance_created(0));
    EXPECT_EQ(std::memcmp(reinterpret_cast<void *>(initial_base), expected.data(), expected.size()), 0);
    EXPECT_EQ(fault.live_blocks, blocks_before_throw);

    // Subsequent matching call still needs zero allocations, and growth succeeds cleanly.
    const size_t allocs_after_throw = fault.alloc_calls;
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 4096, 512, 1024, /*pooled_heap=*/true, 4096), 0);
    EXPECT_EQ(fault.alloc_calls, allocs_after_throw);
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 8192, 512, 2048, /*pooled_heap=*/true, 8192), 0);
    const uint64_t grown_base = runner.arena_bank_gm_heap_base(0);
    ASSERT_NE(grown_base, 0u);
    EXPECT_NE(grown_base, initial_base);
}

TEST(SimRegionBanksTest, PooledHeapRetriesExactSizeWhenOptionalHeadroomStarvesPeerRegion) {
    struct BudgetAlloc {
        size_t budget_bytes{0};
        size_t live_bytes{0};
        size_t throw_above{0};
        std::unordered_map<void *, size_t> sizes;
        static void *alloc(void *ctx, size_t bytes) {
            auto *self = static_cast<BudgetAlloc *>(ctx);
            if (self->throw_above != 0 && bytes > self->throw_above) {
                throw std::bad_alloc();
            }
            if (self->budget_bytes != 0 &&
                (bytes > self->budget_bytes || self->live_bytes > self->budget_bytes - bytes)) {
                return nullptr;
            }
            void *ptr = std::malloc(bytes);
            if (ptr != nullptr) {
                self->sizes.emplace(ptr, bytes);
                self->live_bytes += bytes;
            }
            return ptr;
        }
        static void free_fn(void *ctx, void *ptr) {
            if (ptr == nullptr) return;
            auto *self = static_cast<BudgetAlloc *>(ctx);
            if (auto it = self->sizes.find(ptr); it != self->sizes.end()) {
                self->live_bytes -= it->second;
                self->sizes.erase(it);
            }
            std::free(ptr);
        }
    };

    constexpr size_t kKiB = 1024;
    contract = {2, 2, {}};
    contract.resources[0] = {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_POOLED_SCRATCH, 0};
    contract.resources[1] = {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0};
    ASSERT_TRUE(is_valid_pipeline_contract(&contract));

    // Subcase A: cold start where quantized target (192 KiB) fits alone under a
    // 220 KiB budget but starves runtime_pool (48 KiB); exact retry (129 KiB +
    // 48 KiB) fits and succeeds.
    {
        BudgetAlloc alloc;
        alloc.budget_bytes = 220 * kKiB;
        PreparableRunner runner;
        ASSERT_TRUE(runner.stand_up());
        runner.install_bank_allocator(0, &BudgetAlloc::alloc, &BudgetAlloc::free_fn, &alloc);

        ASSERT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 129 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 192 * kKiB),
            0
        );
        EXPECT_NE(runner.arena_bank_gm_heap_base(0), 0u);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        EXPECT_LE(alloc.live_bytes, alloc.budget_bytes);
    }

    // Subcase B: previously committed 64 KiB heap + target 192 KiB + peer 48 KiB
    // exceeds 260 KiB, while 64 KiB + exact 129 KiB + peer 48 KiB fits; also
    // verify throwing target staging falls back to exact size and impossible
    // growth preserves previously committed heap contents.
    {
        BudgetAlloc alloc;
        PreparableRunner runner;
        ASSERT_TRUE(runner.stand_up());
        runner.install_bank_allocator(0, &BudgetAlloc::alloc, &BudgetAlloc::free_fn, &alloc);

        ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 64 * kKiB, 0, 0, /*pooled_heap=*/true, 64 * kKiB), 0);
        const uint64_t initial_base = runner.arena_bank_gm_heap_base(0);
        ASSERT_NE(initial_base, 0u);
        std::memset(reinterpret_cast<void *>(initial_base), 0x3c, 64 * kKiB);
        const std::vector<unsigned char> expected_initial(64 * kKiB, 0x3c);

        // Even exact (64 + 129 + 48 > 200) fails cleanly and preserves the 64 KiB heap.
        alloc.budget_bytes = 200 * kKiB;
        EXPECT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 129 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 192 * kKiB),
            PTO_RUNTIME_ERR_INTERNAL
        );
        EXPECT_EQ(runner.arena_bank_gm_heap_base(0), initial_base);
        EXPECT_EQ(
            std::memcmp(reinterpret_cast<void *>(initial_base), expected_initial.data(), expected_initial.size()), 0
        );

        // With 260 KiB budget, quantized 192 KiB starves runtime_pool (48 KiB),
        // so setup aborts the 192 KiB staging and succeeds at exact 129 KiB.
        alloc.budget_bytes = 260 * kKiB;
        ASSERT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 129 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 192 * kKiB),
            0
        );
        const uint64_t grown_base = runner.arena_bank_gm_heap_base(0);
        ASSERT_NE(grown_base, 0u);
        EXPECT_NE(grown_base, initial_base);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);

        // Throwing target staging (256 KiB) falls back cleanly to exact 160 KiB.
        alloc.budget_bytes = 0;
        alloc.throw_above = 200 * kKiB;
        ASSERT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 160 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 256 * kKiB),
            0
        );
        EXPECT_NE(runner.arena_bank_gm_heap_base(0), grown_base);
        alloc.throw_above = 0;
    }

    // Subcase C: throwing-on-OOM peer allocator while optional heap headroom is
    // staged aborts the oversized heap staging and retries cleanly at exact size.
    {
        struct ThrowingBudgetAlloc {
            size_t budget_bytes{0};
            size_t live_bytes{0};
            std::vector<size_t> succeeded_sizes;
            std::vector<size_t> thrown_sizes;
            std::unordered_map<void *, size_t> sizes;
            static void *alloc(void *ctx, size_t bytes) {
                auto *self = static_cast<ThrowingBudgetAlloc *>(ctx);
                if (self->budget_bytes != 0 &&
                    (bytes > self->budget_bytes || self->live_bytes > self->budget_bytes - bytes)) {
                    self->thrown_sizes.push_back(bytes);
                    throw std::bad_alloc();
                }
                void *ptr = std::malloc(bytes);
                if (ptr != nullptr) {
                    self->sizes.emplace(ptr, bytes);
                    self->live_bytes += bytes;
                    self->succeeded_sizes.push_back(bytes);
                }
                return ptr;
            }
            static void free_fn(void *ctx, void *ptr) {
                if (ptr == nullptr) return;
                auto *self = static_cast<ThrowingBudgetAlloc *>(ctx);
                if (auto it = self->sizes.find(ptr); it != self->sizes.end()) {
                    self->live_bytes -= it->second;
                    self->sizes.erase(it);
                }
                std::free(ptr);
            }
        };

        ThrowingBudgetAlloc alloc;
        alloc.budget_bytes = 220 * kKiB;
        PreparableRunner runner;
        ASSERT_TRUE(runner.stand_up());
        runner.install_bank_allocator(0, &ThrowingBudgetAlloc::alloc, &ThrowingBudgetAlloc::free_fn, &alloc);

        ASSERT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 129 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 192 * kKiB),
            0
        );
        EXPECT_NE(runner.arena_bank_gm_heap_base(0), 0u);
        EXPECT_NE(runner.acquire_pooled_runtime_arena(0), nullptr);
        EXPECT_LE(alloc.live_bytes, alloc.budget_bytes);

        // Subcase D: unserviceable throwing retry where Attempt 1 stages 192 KiB
        // heap (alongside existing 129 KiB heap + 48 KiB runtime_pool), stages
        // 24 KiB gm_sm, and throws on 120 KiB runtime_pool; exact retry aborts
        // 192 KiB, stages 140 KiB, stages 24 KiB gm_sm, and throws again on
        // 120 KiB runtime_pool. Unwind must abort all staged regions while
        // preserving committed gm_heap, committed runtime_pool, and instance_created.
        const uint64_t committed_heap = runner.arena_bank_gm_heap_base(0);
        void *const committed_rt = runner.acquire_pooled_runtime_arena(0);
        const size_t committed_rt_size = runner.bank_runtime_pool_total_size(0);
        const size_t heap_live_before = alloc.live_bytes;
        ASSERT_NE(committed_heap, 0u);
        ASSERT_NE(committed_rt, nullptr);
        ASSERT_EQ(committed_rt_size, 48 * kKiB);
        std::memset(reinterpret_cast<void *>(committed_heap), 0x7e, 129 * kKiB);
        const std::vector<unsigned char> expected_heap(129 * kKiB, 0x7e);
        runner.set_bank_instance_created(0, true);

        // Attempt 1: 129 + 48 + 192 + 24 + 4 pads (~397 KiB) <= 410 KiB;
        // staging 120 KiB runtime_pool beside 48 KiB -> ~517 > 410 throws.
        // Exact retry: aborts 192 KiB + 24 KiB, stages 140 KiB + 24 KiB
        // (~345 KiB <= 410 KiB), staging 120 KiB runtime_pool -> ~465 > 410 throws.
        alloc.succeeded_sizes.clear();
        alloc.thrown_sizes.clear();
        alloc.budget_bytes = 410 * kKiB;
        EXPECT_THROW(
            (void)runner.setup_static_arena(
                RegionBanks{0, 0, 0}, 140 * kKiB, 24 * kKiB, 120 * kKiB, /*pooled_heap=*/true, 192 * kKiB
            ),
            std::bad_alloc
        );
        constexpr size_t kPad = DeviceArena::kDefaultBaseAlign - 1;
        EXPECT_NE(
            std::find(alloc.succeeded_sizes.begin(), alloc.succeeded_sizes.end(), 192 * kKiB + kPad),
            alloc.succeeded_sizes.end()
        );
        EXPECT_NE(
            std::find(alloc.succeeded_sizes.begin(), alloc.succeeded_sizes.end(), 140 * kKiB + kPad),
            alloc.succeeded_sizes.end()
        );
        EXPECT_EQ(std::count(alloc.thrown_sizes.begin(), alloc.thrown_sizes.end(), 120 * kKiB + kPad), 2);
        EXPECT_EQ(runner.arena_bank_gm_heap_base(0), committed_heap);
        EXPECT_EQ(std::memcmp(reinterpret_cast<void *>(committed_heap), expected_heap.data(), expected_heap.size()), 0);
        EXPECT_EQ(runner.acquire_pooled_gm_sm(0), nullptr);
        EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), committed_rt);
        EXPECT_EQ(runner.bank_runtime_pool_total_size(0), committed_rt_size);
        EXPECT_TRUE(runner.bank_instance_created(0));
        EXPECT_EQ(alloc.live_bytes, heap_live_before);

        // Matching request reuses preserved gm_heap and runtime_pool with zero allocation.
        alloc.succeeded_sizes.clear();
        alloc.budget_bytes = 0;
        ASSERT_EQ(
            runner.setup_static_arena(RegionBanks{0, 0, 0}, 129 * kKiB, 0, 48 * kKiB, /*pooled_heap=*/true, 129 * kKiB),
            0
        );
        EXPECT_TRUE(alloc.succeeded_sizes.empty());
        EXPECT_EQ(runner.arena_bank_gm_heap_base(0), committed_heap);
        EXPECT_EQ(runner.acquire_pooled_runtime_arena(0), committed_rt);
    }
}

TEST(SimRegionBanksTest, PooledHeapGrowthInvalidatesInstanceCreatedAcrossBanksAndNonPooledStaysBankScoped) {
    constexpr size_t kKiB = 1024;
    PreparableRunner runner;
    ASSERT_TRUE(runner.stand_up());

    // Warm bank 0 (shared heap bank 0) and bank 1 (image bank 1 sharing heap bank 0).
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 64 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/true), 0);
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 1}, 64 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/true), 0);
    runner.set_bank_instance_created(0, true);
    runner.set_bank_instance_created(1, true);

    // Steady-state pooled heap reuse preserves `instance_created` on both banks.
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 32 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/true), 0);
    EXPECT_TRUE(runner.bank_instance_created(0));
    EXPECT_TRUE(runner.bank_instance_created(1));

    // Pooled heap growth on bank 0 invalidates `instance_created` across all banks.
    ASSERT_EQ(runner.setup_static_arena(RegionBanks{0, 0, 0}, 128 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/true), 0);
    EXPECT_FALSE(runner.bank_instance_created(0));
    EXPECT_FALSE(runner.bank_instance_created(1));

    // Non-pooled (`pooled_heap == false`) growth stays scoped to its own image bank.
    PreparableRunner tmr_runner;
    ASSERT_TRUE(tmr_runner.stand_up());
    ASSERT_EQ(tmr_runner.setup_static_arena(RegionBanks{0, 0, 0}, 64 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/false), 0);
    ASSERT_EQ(tmr_runner.setup_static_arena(RegionBanks{1, 1, 1}, 64 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/false), 0);
    tmr_runner.set_bank_instance_created(0, true);
    tmr_runner.set_bank_instance_created(1, true);

    ASSERT_EQ(tmr_runner.setup_static_arena(RegionBanks{0, 0, 0}, 128 * kKiB, 0, 16 * kKiB, /*pooled_heap=*/false), 0);
    EXPECT_FALSE(tmr_runner.bank_instance_created(0));
    EXPECT_TRUE(tmr_runner.bank_instance_created(1));
}
}  // namespace
