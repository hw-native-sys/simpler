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
// Host-side fake HostApi tests for TRB tensor leases: what the bind records,
// what each half of the run's tensor IO then does with it.
//
// The retained temporary buffer's grow/pack/slice logic lives entirely in
// runtime_maker.cpp (file-local RetainedTempBump). The platform side is just a
// {addr, size} slot exposed via get/set_retained_temp_buffer, and the buffer
// is grown through the ordinary device_malloc/device_free callbacks. So these
// end-to-end tests exercise the real grow/reuse logic while the fake only
// remembers the slot and records malloc/copy counts.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "arg_direction.h"
#include "call_config.h"
#include "common/host_api.h"
#include "host/kernel_pipeline_contract.h"
#include "runtime_status.h"
#include "runtime_types.h"
#include "shared_memory.h"
#include "runtime.h"
#include "runtime_core.h"
#include "task_args.h"
#include "worker/runtime_c_api.h"
#include "worker/pipeline_contract.h"

extern "C" int runtime_initialize_worker(const HostApi *api, const RuntimeEnv *runtime_env);
extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const ArgDirection *signature, int sig_count, const uint64_t *ring_task_window, const uint64_t *ring_heap,
    const uint64_t *ring_dep_pool
);
extern "C" int copy_in_run_inputs_impl(const Runtime *runtime, const HostApi *api);
extern "C" int copy_back_run_outputs_impl(const Runtime *runtime, const HostApi *api, int execution_rc, int launched);
extern "C" int release_run_bindings_impl(Runtime *runtime, const HostApi *api);
extern "C" int concurrent_native_prepare_supported_impl(void);
extern "C" int prepared_run_config_compatible_impl(
    const HostApi *api, const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
);

namespace {

// 1024-byte aligned device pointers are required by TRB kernels; RetainedTempBump
// packs and slices at this alignment, so the test's expected sizes use it too.
constexpr size_t kAlign = 1024;

size_t align_up(size_t value, size_t alignment) { return (value + alignment - 1) & ~(alignment - 1); }

struct FakeHostApi {
    int staging_status = 0;
    int arena_status = 0;
    int device_malloc_count = 0;
    int device_free_count = 0;
    int copy_to_count = 0;
    int copy_from_count = 0;
    int device_memset_count = 0;
    int setup_static_arena_count = 0;
    int fail_copy_to_on_call = 0;
    int create_status = 0;
    int instances_created = 0;
    uint32_t instance_bank = 0;
    DeviceArena::AllocFn arena_alloc = DeviceArena::default_alloc;
    int fail_device_malloc_on_call = 0;
    // The retained temporary-buffer slot the platform remembers across runs.
    void *retained_addr = nullptr;
    size_t retained_size = 0;
    std::unordered_set<void *> live_mallocs;
    std::vector<uint8_t> gm_heap;
    std::shared_ptr<DeviceArena> gm_sm;
    std::shared_ptr<DeviceArena> runtime_arena;
    RuntimeContext *instance = nullptr;

    ~FakeHostApi() { release_all(); }

    void release_all() {
        for (void *ptr : live_mallocs) {
            std::free(ptr);
        }
        live_mallocs.clear();
        retained_addr = nullptr;
        retained_size = 0;
    }

    void reset() {
        release_all();
        *this = FakeHostApi();
    }
};

FakeHostApi *g_fake = nullptr;

void *fake_device_malloc(void * /*runner_ctx*/, size_t size) {
    if (g_fake->fail_device_malloc_on_call != 0 &&
        g_fake->device_malloc_count + 1 == g_fake->fail_device_malloc_on_call) {
        ++g_fake->device_malloc_count;
        return nullptr;
    }
    // Deliberately NOT over-aligned: the sim backend's device_malloc is
    // std::malloc, and RetainedTempBump is what aligns the base it hands out.
    void *ptr = std::malloc(std::max<size_t>(size, 1));
    if (ptr == nullptr) {
        return nullptr;
    }
    ++g_fake->device_malloc_count;
    g_fake->live_mallocs.insert(ptr);
    return ptr;
}

void fake_device_free(void * /*runner_ctx*/, void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    ++g_fake->device_free_count;
    EXPECT_EQ(g_fake->live_mallocs.count(ptr), 1u);
    g_fake->live_mallocs.erase(ptr);
    std::free(ptr);
}

int fake_copy_to_device(void * /*runner_ctx*/, void *dev_ptr, const void *host_ptr, size_t size) {
    ++g_fake->copy_to_count;
    if (g_fake->fail_copy_to_on_call != 0 && g_fake->copy_to_count == g_fake->fail_copy_to_on_call) {
        return -7;
    }
    std::memcpy(dev_ptr, host_ptr, size);
    return 0;
}

int fake_copy_from_device(void * /*runner_ctx*/, void *host_ptr, const void *dev_ptr, size_t size) {
    ++g_fake->copy_from_count;
    std::memcpy(host_ptr, dev_ptr, size);
    return 0;
}

void *fake_register_device_memory_to_host(void * /*runner_ctx*/, void *dev_ptr, size_t /* bytes */) { return dev_ptr; }

void fake_unregister_device_memory_from_host(void * /*runner_ctx*/, void * /* dev_ptr */) {}

int fake_device_memset(void * /*runner_ctx*/, void *dev_ptr, int value, size_t size) {
    ++g_fake->device_memset_count;
    std::memset(dev_ptr, value, size);
    return 0;
}

void fake_get_retained_temp_buffer(void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, void **addr, size_t *size) {
    if (addr != nullptr) *addr = g_fake->retained_addr;
    if (size != nullptr) *size = g_fake->retained_size;
}

void fake_set_retained_temp_buffer(void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, void *addr, size_t size) {
    g_fake->retained_addr = addr;
    g_fake->retained_size = size;
}

int fake_setup_static_arena(
    void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, RegionBanks /*banks*/, size_t gm_heap_size, size_t gm_sm_size,
    size_t runtime_arena_size
) {
    ++g_fake->setup_static_arena_count;
    if (g_fake->arena_status != 0) return g_fake->arena_status;
    if (g_fake->runtime_arena) {
        if (g_fake->gm_heap.size() != gm_heap_size || g_fake->gm_sm->total_size() != gm_sm_size ||
            g_fake->runtime_arena->total_size() != runtime_arena_size)
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        return 0;
    }
    g_fake->gm_heap.assign(gm_heap_size, 0);
    g_fake->gm_sm = std::make_shared<DeviceArena>();
    g_fake->gm_sm->reserve(gm_sm_size, alignof(SharedMemoryHeader));
    if (!g_fake->gm_sm->commit()) return PTO_RUNTIME_ERR_INTERNAL;
    std::memset(g_fake->gm_sm->base(), 0, gm_sm_size);
    auto arena = std::make_shared<DeviceArena>(g_fake->arena_alloc, DeviceArena::default_free, nullptr);
    arena->reserve(runtime_arena_size, DeviceArena::kDefaultBaseAlign);
    if (!arena->commit()) return PTO_RUNTIME_ERR_INTERNAL;
    std::memset(arena->base(), 0xa5, runtime_arena_size);
    g_fake->runtime_arena = std::move(arena);
    return 0;
}

void *fake_acquire_pooled_gm_heap(void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, uint32_t /*arena_bank*/) {
    return g_fake->gm_heap.empty() ? nullptr : g_fake->gm_heap.data();
}
void *fake_acquire_pooled_gm_sm(void * /*runner_ctx*/, uint32_t /*arena_bank*/) {
    return g_fake->gm_sm ? g_fake->gm_sm->base() : nullptr;
}
void *fake_acquire_pooled_runtime_arena(void * /*runner_ctx*/, uint32_t /*arena_bank*/) {
    return g_fake->runtime_arena ? g_fake->runtime_arena->base() : nullptr;
}

int fake_initialize_runtime_arena(void *, uint32_t bank, const void *source, size_t bytes) {
    if (!source || !g_fake->runtime_arena || bytes != sizeof(RuntimeInstanceArgs)) return PTO_RUNTIME_ERR_INTERNAL;
    const auto &args = *static_cast<const RuntimeInstanceArgs *>(source);
    const auto &arena = *g_fake->runtime_arena;
    const auto &offsets = args.layout.offsets;
    if (offsets.arena_size != arena.total_size() || offsets.arena_size < sizeof(RuntimeContext) ||
        offsets.off_runtime > offsets.arena_size - sizeof(RuntimeContext) ||
        args.arena != reinterpret_cast<uint64_t>(arena.base()) ||
        args.sm != reinterpret_cast<uint64_t>(g_fake->gm_sm->base()) ||
        args.heap != reinterpret_cast<uint64_t>(g_fake->gm_heap.data()))
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto *instance = static_cast<RuntimeContext *>(arena.region_ptr(offsets.off_runtime));
    if (g_fake->instance) return g_fake->instance == instance ? 0 : PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (g_fake->create_status != 0) return g_fake->create_status;
    const int rc = runtime_create_instance(args);
    if (rc != 0) return rc;
    g_fake->instance = instance;
    g_fake->instance_bank = bank;
    ++g_fake->instances_created;
    return 0;
}

uint64_t fake_upload_chip_callable_buffer(void * /*runner_ctx*/, const void * /* callable */) { return 0; }

// The grow the platform now owns, as the sequence the bump used to run itself.
int fake_acquire_retained_temp(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
) {
    if (g_fake->staging_status != 0) return g_fake->staging_status;
    fake_get_retained_temp_buffer(runner_ctx, pipeline_slot, addr_out, size_out);
    if (bytes == 0 || bytes <= *size_out) return 0;
    if (*addr_out != nullptr) fake_device_free(runner_ctx, *addr_out);
    void *grown = fake_device_malloc(runner_ctx, bytes);
    fake_set_retained_temp_buffer(runner_ctx, pipeline_slot, grown, grown == nullptr ? 0 : bytes);
    if (grown == nullptr) {
        *addr_out = nullptr;
        *size_out = 0;
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    *addr_out = grown;
    *size_out = bytes;
    return 0;
}

HostApi make_host_api(uint32_t arena_bank = 0) {
    static const HostApiOps ops = {
        .device_malloc = fake_device_malloc,
        .device_free = fake_device_free,
        .copy_to_device = fake_copy_to_device,
        .copy_from_device = fake_copy_from_device,
        .register_device_memory_to_host = fake_register_device_memory_to_host,
        .unregister_device_memory_from_host = fake_unregister_device_memory_from_host,
        .device_memset = fake_device_memset,
        .get_retained_temp_buffer = fake_get_retained_temp_buffer,
        .set_retained_temp_buffer = fake_set_retained_temp_buffer,
        .acquire_retained_temp = fake_acquire_retained_temp,
        .setup_static_arena = fake_setup_static_arena,
        .acquire_pooled_gm_heap = fake_acquire_pooled_gm_heap,
        .acquire_pooled_gm_sm = fake_acquire_pooled_gm_sm,
        .acquire_pooled_runtime_arena = fake_acquire_pooled_runtime_arena,
        .initialize_runtime_arena = fake_initialize_runtime_arena,
        .upload_chip_callable_buffer = fake_upload_chip_callable_buffer,
    };
    return HostApi(nullptr, 0, arena_bank, &ops);
}

ChipTensor make_tensor(std::vector<uint8_t> &storage, bool child_memory = false) {
    ChipTensor tensor;
    uint32_t shape[1] = {static_cast<uint32_t>(storage.size())};
    tensor.init_external(
        storage.data(), storage.size(), shape, 1, DataType::UINT8,
        child_memory ? AddressSpace::DEVICE : AddressSpace::HOST
    );
    return tensor;
}

ChipStorageTaskArgs make_args(std::vector<uint8_t> &input, std::vector<uint8_t> &output) {
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(input));
    args.add_tensor(make_tensor(output));
    return args;
}

// A HOST tensor with a size and no address. `init_external` accepts it and the
// bind gives it a real device slice, so it is reachable through the native API.
ChipTensor null_source_tensor(size_t bytes) {
    ChipTensor tensor;
    uint32_t shape[1] = {static_cast<uint32_t>(bytes)};
    tensor.init_external(nullptr, bytes, shape, 1, DataType::UINT8, AddressSpace::HOST);
    return tensor;
}

RuntimeEnv small_kernel_env() {
    RuntimeEnv env;
    for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
        env.ring_task_window[i] = 4;
        env.ring_heap[i] = 1024;
        env.ring_dep_pool[i] = 4;
    }
    return env;
}

int bind_runtime(
    Runtime &runtime, const HostApi &api, const ChipStorageTaskArgs &args, const ArgDirection *signature, int sig_count
) {
    const auto env = small_kernel_env();
    return bind_callable_to_runtime_impl(
        &runtime, &api, &args, nullptr, signature, sig_count, env.ring_task_window, env.ring_heap, env.ring_dep_pool
    );
}

class TrbRuntimeTempBufferTest : public ::testing::Test {
protected:
    void SetUp() override { g_fake = &fake_; }
    void TearDown() override {
        fake_.release_all();
        g_fake = nullptr;
    }

    Runtime make_runtime() { return Runtime{}; }

    int stage_inputs(Runtime &runtime) { return copy_in_run_inputs_impl(&runtime, &api_); }

    // The two halves the c_api calls back to back for a run it is finalizing:
    // read the results, then end the bindings they came back through.
    int finish_run(Runtime &runtime, int execution_rc, int launched = 1) {
        const int rc = copy_back_run_outputs_impl(&runtime, &api_, execution_rc, launched);
        const int release_rc = release_run_bindings_impl(&runtime, &api_);
        return rc != 0 ? rc : release_rc;
    }

    void publish_error(int32_t code) {
        SharedMemoryHeader header{};
        header.orch_error_code.store(code, std::memory_order_relaxed);
        const auto *bytes = reinterpret_cast<const uint8_t *>(&header) + SHARED_MEMORY_ERROR_TAIL_OFFSET;
        static_assert(SHARED_MEMORY_ERROR_TAIL_BYTES <= sizeof(result_.payload));
        std::memcpy(result_.payload, bytes, SHARED_MEMORY_ERROR_TAIL_BYTES);
        result_.payload_bytes = SHARED_MEMORY_ERROR_TAIL_BYTES;
        result_.completion_code = code;
        result_.code_source = static_cast<uint32_t>(DeviceRunCodeSource::Header);
        result_.verdict = static_cast<uint32_t>(DeviceRunVerdict::Error);
        api_.bind_run_result(result_);
    }

    DeviceRunResultRegion result_{};
    FakeHostApi fake_;
    HostApi api_ = make_host_api();
};

}  // namespace

TEST_F(TrbRuntimeTempBufferTest, WorkerInitConstructsTheInstanceBeforeFirstBind) {
    const auto env = small_kernel_env();
    ASSERT_EQ(runtime_initialize_worker(&api_, &env), 0);
    ASSERT_NE(fake_.instance, nullptr);
    auto *const instance = fake_.instance;
    EXPECT_EQ(instance->gm_heap, fake_.gm_heap.data());
    EXPECT_EQ(instance->orchestrator.sm_header, fake_.gm_sm->base());
    EXPECT_EQ(instance->orchestrator.scheduler, &instance->scheduler);
    Runtime runtime;
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), 0);
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(runtime.get_prebuilt_arena_base(), fake_.runtime_arena->base());
    EXPECT_EQ(instance, fake_.runtime_arena->region_ptr(runtime.get_prebuilt_runtime_offset()));
    EXPECT_EQ(runtime.get_gm_sm_ptr(), fake_.gm_sm->base());
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(TrbRuntimeTempBufferTest, WorkerInitCanRetryAfterArenaAllocationFailure) {
    const auto env = small_kernel_env();
    fake_.arena_alloc = [](void *, size_t) -> void * {
        return nullptr;
    };
    EXPECT_EQ(runtime_initialize_worker(&api_, &env), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(fake_.runtime_arena);
    EXPECT_EQ(fake_.instance, nullptr);
    fake_.arena_alloc = DeviceArena::default_alloc;
    ASSERT_EQ(runtime_initialize_worker(&api_, &env), 0);
    ASSERT_NE(fake_.instance, nullptr);
    EXPECT_TRUE(runtime_reset_for_reuse(fake_.instance, fake_.gm_sm->base()));
}

TEST_F(TrbRuntimeTempBufferTest, CancelledPreparationLeavesTheInstanceUsable) {
    ChipStorageTaskArgs args;
    Runtime cancelled, successor;
    ASSERT_EQ(bind_runtime(cancelled, api_, args, nullptr, 0), 0);
    auto *const instance = fake_.instance;
    ASSERT_NE(instance, nullptr);
    ASSERT_EQ(release_run_bindings_impl(&cancelled, &api_), 0);
    ASSERT_EQ(bind_runtime(successor, api_, args, nullptr, 0), 0);
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    ASSERT_EQ(instance, fake_.runtime_arena->region_ptr(successor.get_prebuilt_runtime_offset()));
    EXPECT_TRUE(runtime_reset_for_reuse(instance, successor.get_gm_sm_ptr()));
    EXPECT_EQ(release_run_bindings_impl(&successor, &api_), 0);
}

TEST_F(TrbRuntimeTempBufferTest, RetainedInstanceIsCreatedInTheSelectedBank) {
    const auto api = make_host_api(1);
    Runtime runtime;
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind_runtime(runtime, api, args, nullptr, 0), 0);
    ASSERT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.instance_bank, 1u);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api), 0);
}

TEST_F(TrbRuntimeTempBufferTest, FailedCreationRefusesBindAndRetriesBeforePublishingTheDescriptor) {
    fake_.create_status = -73;
    Runtime runtime;
    ChipStorageTaskArgs args;
    EXPECT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), -73);
    EXPECT_EQ(fake_.instances_created, 0);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(runtime.get_prebuilt_arena_base(), nullptr);
    EXPECT_FALSE(runtime.scope_stats_capacity().values);
    fake_.create_status = 0;
    ASSERT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), 0);
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(runtime.get_prebuilt_arena_base(), fake_.runtime_arena->base());
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(TrbRuntimeTempBufferTest, SeparateWorkersKeepIndependentInstancesAndCapacity) {
    FakeHostApi second_owner;
    Runtime first, second;
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind_runtime(first, api_, args, nullptr, 0), 0);
    ASSERT_NE(fake_.instance, nullptr);

    g_fake = &second_owner;
    const auto second_api = make_host_api(1);
    uint64_t windows[CHIP_MAX_RING_DEPTH] = {8, 16, 32, 64};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {2048, 4096, 8192, 16384};
    uint64_t pools[CHIP_MAX_RING_DEPTH] = {8, 16, 32, 64};
    ASSERT_EQ(
        bind_callable_to_runtime_impl(&second, &second_api, &args, nullptr, nullptr, 0, windows, heaps, pools), 0
    );
    ASSERT_EQ(second_owner.instances_created, 1);
    EXPECT_NE(first.get_prebuilt_arena_base(), second.get_prebuilt_arena_base());
    EXPECT_NE(first.get_gm_sm_ptr(), second.get_gm_sm_ptr());
    ASSERT_NE(second_owner.instance, nullptr);
    EXPECT_NE(fake_.instance->gm_heap, second_owner.instance->gm_heap);
    const auto &sizing = second_owner.instance->prebuilt_layout.sizing;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        EXPECT_EQ(sizing.task_window_sizes[r], windows[r]);
        EXPECT_EQ(sizing.heap_sizes[r], heaps[r]);
        EXPECT_EQ(sizing.dep_pool_capacities[r], pools[r]);
        EXPECT_EQ(fake_.instance->prebuilt_layout.sizing.task_window_sizes[r], 4u);
    }
    EXPECT_EQ(release_run_bindings_impl(&second, &second_api), 0);
    g_fake = &fake_;
    EXPECT_EQ(release_run_bindings_impl(&first, &api_), 0);
}

TEST_F(TrbRuntimeTempBufferTest, SuccessfulValidateCopiesOnlyOutputTensor) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    std::memset(runtime.tensor_leases_[0].dev_ptr, 0x2a, output.size());

    // A private diagnostic record cannot turn SDK success into a failure.
    publish_error(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL);
    testing::internal::CaptureStderr();
    const int rc = finish_run(runtime, 0);
    const std::string diagnostic = testing::internal::GetCapturedStderr();
    ASSERT_EQ(rc, 0);
    EXPECT_EQ(diagnostic.find("orch_error_code="), std::string::npos);
    EXPECT_EQ(fake_.copy_from_count, 1);
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](uint8_t value) {
        return value == 0x2a;
    }));
}

#ifdef SIMPLER_ERROR_TMR_INSTANCE_RESET_FAILED
TEST_F(TrbRuntimeTempBufferTest, ResetFailureReportsThreadStatusWithoutHeaderOrOutput) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0x7b);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};
    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    api_.set_observed_run_status(-SIMPLER_ERROR_TMR_INSTANCE_RESET_FAILED);
    testing::internal::CaptureStderr();
    const int rc = finish_run(runtime, 507018);
    const std::string diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, 0);
    EXPECT_NE(diagnostic.find("runtime_status=-300205 TMR_INSTANCE_RESET_FAILED"), std::string::npos);
    EXPECT_EQ(diagnostic.find("orch_error_code="), std::string::npos);
    EXPECT_EQ(fake_.copy_from_count, 0);
}
#endif

TEST_F(TrbRuntimeTempBufferTest, FailedExecutionReadsThisRunsPublishedSnapshot) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0x7b);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    // A previous pipeline slot can already belong to a successor. Only
    // this execution's bound region supplies the terminal snapshot.
    publish_error(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL);
    // A different code in the shared header, so reading the wrong channel is a
    // wrong *value* here rather than an indistinguishable pass.
    auto *header = static_cast<SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
    ASSERT_NE(header, nullptr);
    header->orch_error_code.store(SIMPLER_ERROR_SCOPE_DEADLOCK, std::memory_order_relaxed);

    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    std::memset(runtime.tensor_leases_[0].dev_ptr, 0x2a, output.size());
    testing::internal::CaptureStderr();
    const int rc = finish_run(runtime, -1);
    const std::string diagnostic = testing::internal::GetCapturedStderr();
    // This helper reports copy/release status; CAPI preserves the SDK error.
    EXPECT_EQ(rc, 0);
    EXPECT_NE(
        diagnostic.find(
            "orch_error_code=" + std::to_string(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL) +
            " sched_error_code=0 runtime_status=" + std::to_string(-SIMPLER_ERROR_EXPLICIT_ORCH_FATAL)
        ),
        std::string::npos
    );
    EXPECT_EQ(
        diagnostic.find("orch_error_code=" + std::to_string(SIMPLER_ERROR_SCOPE_DEADLOCK) + " "), std::string::npos
    );
    EXPECT_EQ(fake_.copy_from_count, 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](uint8_t value) {
        return value == 0x7b;
    }));
}

TEST_F(TrbRuntimeTempBufferTest, FailedExecutionWithoutASnapshotKeepsItsExecutionError) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    std::memset(runtime.tensor_leases_[0].dev_ptr, 0x2a, output.size());
    // Published by whichever run occupies the arena next, which is exactly what
    // this run must not report as its own.
    auto *header = static_cast<SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
    ASSERT_NE(header, nullptr);
    header->orch_error_code.store(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, std::memory_order_relaxed);

    // The header's code is not read at all: the header is one instance across
    // runs, so a launched successor resets and refills it as soon as this run's
    // boundary releases it, and that boundary is the same fence that lets this
    // call proceed. The run keeps the execution error its caller already holds.
    // Both runtimes declare joined launch, so both answer this way; the planted
    // code above is what a header read would wrongly report as this run's.
    testing::internal::CaptureStderr();
    const int rc = finish_run(runtime, -1);
    const std::string diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, 0);
    EXPECT_NE(diagnostic.find("this run published no terminal record"), std::string::npos);
    EXPECT_EQ(diagnostic.find("simpler runtime failed:"), std::string::npos);
    EXPECT_EQ(fake_.copy_from_count, 0);
    // The failure skips the tensor copy-back either way, so the caller's buffer
    // keeps its own content rather than whatever the device slice held.
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](uint8_t value) {
        return value == 0;
    }));
}

TEST_F(TrbRuntimeTempBufferTest, FailedExecutionTreatsAShortTerminalRecordAsNone) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    // A record whose length is not this runtime's error tail describes nothing
    // this runtime can read, so it reads as absent rather than being decoded at
    // whatever offsets happen to fit. Absent and unreadable are deliberately the
    // same outcome: neither yields a status of its own.
    publish_error(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL);
    --result_.payload_bytes;
    auto *header = static_cast<SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
    ASSERT_NE(header, nullptr);
    header->orch_error_code.store(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, std::memory_order_relaxed);

    // Unreadable reads as absent on both runtimes, and absent leaves the
    // execution error standing without the header's planted code reaching it.
    EXPECT_EQ(finish_run(runtime, -1), 0);
    EXPECT_EQ(fake_.copy_from_count, 0);
}

// The retained buffer is malloc'd once for the run and sliced, not per tensor.
TEST_F(TrbRuntimeTempBufferTest, TemporaryBufferSlicesWithoutChangingCopies) {
    std::vector<uint8_t> input(64, 7);
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args = make_args(input, output);
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    // A single device_malloc backs the whole run (two
    // 64-byte tensors pack to 2 * 1024-aligned = 2048 bytes), sliced in place.
    fake_.reset();
    Runtime buffer_runtime = make_runtime();
    ASSERT_EQ(bind_runtime(buffer_runtime, api_, args, signature, 2), 0);
    EXPECT_EQ(fake_.device_malloc_count, 1);
    // Over-sized by the headroom RetainedTempBump may spend aligning its base.
    EXPECT_EQ(fake_.retained_size, align_up(64, kAlign) * 2 + kAlign - 1);
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(fake_.device_memset_count, 0);
    ASSERT_EQ(stage_inputs(buffer_runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, 1);
    ASSERT_EQ(finish_run(buffer_runtime, 0), 0);
    // Retained buffer is NOT freed at end of run — it lives on the slot.
    EXPECT_EQ(fake_.device_free_count, 0);
    EXPECT_EQ(fake_.copy_from_count, 1);
    EXPECT_NE(fake_.retained_addr, nullptr);
}

TEST_F(TrbRuntimeTempBufferTest, MixedHostAndDeviceArgsOnlyLeaseHostSlices) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> host_input(64, 7);
    std::vector<uint8_t> device_input(64, 9);
    std::vector<uint8_t> host_output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(host_input));
    args.add_tensor(make_tensor(device_input, true));
    args.add_tensor(make_tensor(host_output));
    ArgDirection signature[3] = {ArgDirection::IN, ArgDirection::IN, ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 3), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 2u);
    EXPECT_EQ(runtime.tensor_leases_[0].host_ptr, host_input.data());
    EXPECT_EQ(runtime.tensor_leases_[0].release_kind, TensorReleaseKind::BufferNoop);
    EXPECT_EQ(runtime.tensor_leases_[1].host_ptr, host_output.data());
    EXPECT_EQ(runtime.tensor_leases_[1].release_kind, TensorReleaseKind::BufferNoop);
    EXPECT_EQ(fake_.device_malloc_count, 1);
    EXPECT_EQ(fake_.retained_size, align_up(64, kAlign) * 2 + kAlign - 1);

    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, 1);
    ASSERT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(fake_.copy_from_count, 1);
    EXPECT_EQ(fake_.device_free_count, 0);
}

TEST_F(TrbRuntimeTempBufferTest, SecondSameShapeRunReusesRetainedBuffer) {
    std::vector<uint8_t> input(64, 7);
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args = make_args(input, output);
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    fake_.reset();
    Runtime run1 = make_runtime();
    ASSERT_EQ(bind_runtime(run1, api_, args, signature, 2), 0);
    ASSERT_EQ(finish_run(run1, 0), 0);
    EXPECT_EQ(fake_.device_malloc_count, 1);
    void *first_addr = fake_.retained_addr;

    Runtime run2 = make_runtime();
    ASSERT_EQ(bind_runtime(run2, api_, args, signature, 2), 0);
    ASSERT_EQ(finish_run(run2, 0), 0);
    // Same shape → no new allocation, same retained buffer.
    EXPECT_EQ(fake_.device_malloc_count, 1);
    EXPECT_EQ(fake_.device_free_count, 0);
    EXPECT_EQ(fake_.retained_addr, first_addr);
}

TEST_F(TrbRuntimeTempBufferTest, LargerRunGrowsSmallerRunKeepsBuffer) {
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    fake_.reset();
    std::vector<uint8_t> small_in(64, 1);
    std::vector<uint8_t> small_out(64, 0);
    ChipStorageTaskArgs small = make_args(small_in, small_out);
    Runtime run1 = make_runtime();
    ASSERT_EQ(bind_runtime(run1, api_, small, signature, 2), 0);
    ASSERT_EQ(finish_run(run1, 0), 0);
    EXPECT_EQ(fake_.device_malloc_count, 1);
    // Over-sized by the headroom RetainedTempBump may spend aligning its base.
    EXPECT_EQ(fake_.retained_size, align_up(64, kAlign) * 2 + kAlign - 1);

    // Larger run: free old + malloc new.
    std::vector<uint8_t> big_in(4096, 1);
    std::vector<uint8_t> big_out(4096, 0);
    ChipStorageTaskArgs big = make_args(big_in, big_out);
    Runtime run2 = make_runtime();
    ASSERT_EQ(bind_runtime(run2, api_, big, signature, 2), 0);
    ASSERT_EQ(finish_run(run2, 0), 0);
    EXPECT_EQ(fake_.device_malloc_count, 2);
    EXPECT_EQ(fake_.device_free_count, 1);
    EXPECT_EQ(fake_.retained_size, align_up(4096, kAlign) * 2 + kAlign - 1);
    size_t after_grow_mallocs = fake_.device_malloc_count;

    // Smaller run again: retained buffer is big enough, no free/malloc.
    Runtime run3 = make_runtime();
    ASSERT_EQ(bind_runtime(run3, api_, small, signature, 2), 0);
    ASSERT_EQ(finish_run(run3, 0), 0);
    EXPECT_EQ(fake_.device_malloc_count, static_cast<int>(after_grow_mallocs));
    EXPECT_EQ(fake_.device_free_count, 1);
    EXPECT_EQ(fake_.retained_size, align_up(4096, kAlign) * 2 + kAlign - 1);
}

TEST_F(TrbRuntimeTempBufferTest, ChildMemoryIsPassThroughAndPureOutSkipsStaging) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> child(64, 3);
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(child, true));
    args.add_tensor(make_tensor(output));
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 2), 0);
    // The pure-OUT tensor still gets a retained slice (one 1024-aligned slot,
    // no per-tensor malloc), but its buffer is handed to the kernel with no
    // staging; the child is passed through.
    EXPECT_EQ(fake_.device_malloc_count, 1);
    EXPECT_EQ(fake_.retained_size, align_up(64, kAlign) + kAlign - 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(fake_.device_memset_count, 0);
    // Staging has nothing to do either: an OUT tensor has no host content worth
    // moving and a child-memory tensor was never given a slice.
    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, 0);
    ASSERT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(fake_.device_free_count, 0);
}

TEST_F(TrbRuntimeTempBufferTest, BindNamesTheBufferAndStagingMovesTheBytes) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> input(64, 7);
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args = make_args(input, output);
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 2), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 2u);
    EXPECT_TRUE(runtime.tensor_leases_[0].needs_copy_in);
    EXPECT_FALSE(runtime.tensor_leases_[0].needs_copy_back);
    EXPECT_FALSE(runtime.tensor_leases_[1].needs_copy_in);
    EXPECT_TRUE(runtime.tensor_leases_[1].needs_copy_back);
    EXPECT_EQ(fake_.copy_to_count, 0);

    // A sentinel the staging has to overwrite, so the assertion below cannot
    // pass on bytes that were already there.
    std::memset(runtime.tensor_leases_[0].dev_ptr, 0xab, input.size());
    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, 1);
    EXPECT_EQ(std::memcmp(runtime.tensor_leases_[0].dev_ptr, input.data(), input.size()), 0);
}

// Staging reads the caller's buffer at the point the run owns it, so a caller
// that rewrites its inputs between two runs of one bind gets the new values.
TEST_F(TrbRuntimeTempBufferTest, StagingMovesWhateverTheCallerHoldsNow) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> input(64, 1);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(input));
    ArgDirection signature[1] = {ArgDirection::IN};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    void *slice = runtime.tensor_leases_[0].dev_ptr;
    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(static_cast<const uint8_t *>(slice)[0], 1);

    std::fill(input.begin(), input.end(), 2);
    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(static_cast<const uint8_t *>(slice)[0], 2);
    EXPECT_EQ(slice, runtime.tensor_leases_[0].dev_ptr) << "staging must not re-place the buffer";
}

// An input the kernel will read, whose device buffer no host bytes can reach,
// must fail staging rather than be passed over. Skipping it would leave the
// slice holding whatever it held before and report success, so the run would
// consume those bytes as its input.
TEST_F(TrbRuntimeTempBufferTest, StagingRejectsAnInputWithNoHostSource) {
    fake_.reset();
    Runtime runtime = make_runtime();
    ChipStorageTaskArgs args;
    args.add_tensor(null_source_tensor(64));
    ArgDirection signature[1] = {ArgDirection::IN};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    ASSERT_NE(runtime.tensor_leases_[0].dev_ptr, nullptr) << "the bind gave this input a real slice";
    ASSERT_EQ(runtime.tensor_leases_[0].host_ptr, nullptr);
    EXPECT_TRUE(runtime.tensor_leases_[0].needs_copy_in);
    // A sentinel the staging would otherwise leave for the kernel to read.
    std::memset(runtime.tensor_leases_[0].dev_ptr, 0xab, 64);
    const int copies_before = fake_.copy_to_count;

    EXPECT_NE(stage_inputs(runtime), 0) << "a null-source input was staged as a success";
    EXPECT_EQ(fake_.copy_to_count, copies_before) << "no H2D can have been attempted from a null source";
    // The bindings stay the caller's to release, as after any staging failure.
    EXPECT_EQ(runtime.tensor_leases_.size(), 1u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());
}

// A pure OUTPUT tensor carries no input, so the same missing address is not an
// error there: the kernel defines every byte it writes.
TEST_F(TrbRuntimeTempBufferTest, StagingIgnoresAnOutputWithNoHostSource) {
    fake_.reset();
    Runtime runtime = make_runtime();
    ChipStorageTaskArgs args;
    args.add_tensor(null_source_tensor(64));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    EXPECT_FALSE(runtime.tensor_leases_[0].needs_copy_in);
    const int copies_before = fake_.copy_to_count;

    EXPECT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, copies_before);
    ASSERT_EQ(finish_run(runtime, 0), 0);
}

// Reading a run's results and retiring the memory behind them are separate
// steps. A free during the copy-back would mean the two are still welded, and a
// partially submitted run would have no way to keep its bindings.
TEST_F(TrbRuntimeTempBufferTest, CopyBackLeavesTheBindingsForTheReleaseToEnd) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    // An owned allocation alongside the retained slice, so the release has
    // something to actually free.
    std::vector<uint8_t> owned_host(32, 0);
    void *owned = fake_device_malloc(nullptr, owned_host.size());
    ASSERT_NE(owned, nullptr);
    runtime.tensor_leases_.push_back(
        {owned_host.data(), owned, owned_host.size(), false, false, TensorReleaseKind::Free}
    );
    const size_t lease_count = runtime.tensor_leases_.size();

    ASSERT_EQ(copy_back_run_outputs_impl(&runtime, &api_, 0, 1), 0);
    EXPECT_EQ(fake_.device_free_count, 0);
    EXPECT_EQ(runtime.tensor_leases_.size(), lease_count);

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.device_free_count, 1) << "the owned allocation is the only lease the release frees";
    EXPECT_TRUE(runtime.tensor_leases_.empty());
    // The retained buffer is the slot's, not the run's.
    EXPECT_NE(fake_.retained_addr, nullptr);
}

// A run that never reached a stream has no device-side status, and the shared
// memory it would be read from belongs to whoever ran there last. `launched`
// carries that fact, so nothing has to null a pointer in the image to say it.
TEST_F(TrbRuntimeTempBufferTest, AnUnlaunchedRunReadsNoDeviceStatus) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(output));
    ArgDirection signature[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    auto *header = static_cast<SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
    ASSERT_NE(header, nullptr);
    header->orch_error_code.store(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, std::memory_order_relaxed);
    void *const gm_sm_before = runtime.get_gm_sm_ptr();

    EXPECT_EQ(copy_back_run_outputs_impl(&runtime, &api_, PTO_RUNTIME_ERR_INTERNAL, /*launched=*/0), 0);
    EXPECT_EQ(fake_.copy_from_count, 0) << "an unlaunched run read device state";
    EXPECT_EQ(runtime.get_gm_sm_ptr(), gm_sm_before) << "binding survives a run that never launched";
    EXPECT_EQ(runtime.tensor_leases_.size(), 1u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

// A staging failure leaves the run releasable: the bindings are the bind's, and
// a partially staged input set is exactly when the caller must be able to end
// them without having launched.
TEST_F(TrbRuntimeTempBufferTest, FailedInputStagingKeepsTheRunsBindings) {
    fake_.reset();
    Runtime runtime = make_runtime();
    std::vector<uint8_t> input(64, 9);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(input));
    ArgDirection signature[1] = {ArgDirection::IN};

    ASSERT_EQ(bind_runtime(runtime, api_, args, signature, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    // The next H2D is this run's only input.
    fake_.fail_copy_to_on_call = fake_.copy_to_count + 1;
    EXPECT_EQ(stage_inputs(runtime), -7);

    // The retained buffer lives on the slot and the lease is still the run's to
    // release; the slice release is a no-op, so nothing is freed.
    EXPECT_NE(fake_.retained_addr, nullptr);
    EXPECT_EQ(runtime.tensor_leases_.size(), 1u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.device_free_count, 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());
}

TEST_F(TrbRuntimeTempBufferTest, GrowAllocationFailureFailsBindWithoutLeak) {
    fake_.reset();
    fake_.fail_device_malloc_on_call = 1;  // fail the retained-buffer grow
    Runtime runtime = make_runtime();
    std::vector<uint8_t> input(64, 1);
    std::vector<uint8_t> output(64, 0);
    ChipStorageTaskArgs args = make_args(input, output);
    ArgDirection signature[2] = {ArgDirection::IN, ArgDirection::OUT};

    EXPECT_EQ(bind_runtime(runtime, api_, args, signature, 2), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(fake_.device_malloc_count, 1);
    EXPECT_EQ(fake_.retained_addr, nullptr);
    EXPECT_EQ(fake_.retained_size, 0u);
    EXPECT_TRUE(fake_.live_mallocs.empty());
    EXPECT_TRUE(runtime.tensor_leases_.empty());
}

TEST_F(TrbRuntimeTempBufferTest, FailedCreationDoesNotFreeRetainedBuffer) {
    fake_.reset();
    fake_.create_status = -7;
    Runtime runtime = make_runtime();
    std::vector<uint8_t> input(64, 9);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(input));
    ArgDirection signature[1] = {ArgDirection::IN};

    EXPECT_EQ(bind_runtime(runtime, api_, args, signature, 1), -7);
    // Retained buffer was allocated once for the grow and is NOT freed on the
    // error path (it lives on the slot for the next run); the slice lease is a
    // no-op, so no device_free happens here.
    EXPECT_EQ(fake_.device_malloc_count, 1);
    EXPECT_EQ(fake_.device_free_count, 0);
    EXPECT_NE(fake_.retained_addr, nullptr);
    // The lease the walk recorded before the failure is the caller's to release.
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());
}

TEST_F(TrbRuntimeTempBufferTest, ConcurrentPreparationUsesFixedWorkerCapacities) {
    EXPECT_EQ(concurrent_native_prepare_supported_impl(), PTO_NATIVE_PREPARE_CONCURRENT);
    EXPECT_EQ(prepared_run_config_compatible_impl(&api_, nullptr, nullptr, nullptr), 1);
    EXPECT_EQ(prepared_run_config_compatible_impl(nullptr, nullptr, nullptr, nullptr), 0);
    EXPECT_EQ(fake_.setup_static_arena_count, 0);
    EXPECT_EQ(fake_.instances_created, 0);
}

TEST_F(TrbRuntimeTempBufferTest, CompatibleRetainedBindsLeaveTheActiveInstanceUntouched) {
    const ArgDirection signature[] = {ArgDirection::IN};
    std::vector<uint8_t> input(64, 3);
    ChipStorageTaskArgs args;
    args.add_tensor(make_tensor(input, true));
    args.add_scalar(uint64_t{0x1234});
    Runtime first;
    ASSERT_EQ(bind_runtime(first, api_, args, signature, 1), 0);
    ASSERT_EQ(fake_.instances_created, 1);
    auto *const base = static_cast<uint8_t *>(fake_.runtime_arena->base());
    auto *const sm = first.get_gm_sm_ptr();
    auto *instance = fake_.instance;
    ASSERT_NE(instance, nullptr);
    ASSERT_TRUE(runtime_reset_for_reuse(instance, sm));
    instance->total_cycles = 99;
    const auto bytes = fake_.runtime_arena->total_size();
    const std::vector<uint8_t> active(base, base + bytes);

    std::vector<Runtime> successors(8);
    for (size_t i = 0; i < successors.size(); ++i) {
        auto &next = successors[i];
        ChipStorageTaskArgs next_args;
        next_args.add_tensor(make_tensor(input, true));
        next_args.add_scalar(i);
        ASSERT_EQ(bind_runtime(next, api_, next_args, signature, 1), 0);
        EXPECT_EQ(next.get_prebuilt_arena_base(), base);
        EXPECT_EQ(next.get_prebuilt_runtime_offset(), first.get_prebuilt_runtime_offset());
        EXPECT_EQ(next.get_gm_sm_ptr(), sm);
        EXPECT_EQ(next.get_orch_args().scalar(0), i);
        EXPECT_EQ(first.get_orch_args().scalar(0), uint64_t{0x1234});
    }
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(fake_.device_memset_count, 0);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_EQ(instance->total_cycles, 99u);
    EXPECT_EQ(std::memcmp(base, active.data(), bytes), 0);

    Runtime staged;
    ChipStorageTaskArgs host_args;
    host_args.add_tensor(make_tensor(input));
    ASSERT_EQ(bind_runtime(staged, api_, host_args, signature, 1), 0);
    ASSERT_EQ(stage_inputs(staged), 0);
    EXPECT_EQ(fake_.copy_to_count, 1);
    EXPECT_EQ(std::memcmp(base, active.data(), bytes), 0);
    ASSERT_EQ(release_run_bindings_impl(&staged, &api_), 0);
    for (auto &next : successors)
        ASSERT_EQ(release_run_bindings_impl(&next, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&first, &api_), 0);
}

namespace {

uint64_t required_bytes(const PipelineContract &contract, PipelineResourceKind kind) {
    for (uint32_t i = 0; i < contract.resource_count; ++i) {
        if (contract.resources[i].kind == kind) return contract.resources[i].bytes_per_copy;
    }
    ADD_FAILURE() << "Missing resource " << kind;
    return 0;
}

void expect_same_contract(const PipelineContract &a, const PipelineContract &b) {
    EXPECT_EQ(a.abi_version, b.abi_version);
    EXPECT_EQ(a.pipeline_depth, b.pipeline_depth);
    ASSERT_EQ(a.resource_count, b.resource_count);
    for (uint32_t i = 0; i < a.resource_count; ++i) {
        EXPECT_EQ(a.resources[i].kind, b.resources[i].kind);
        EXPECT_EQ(a.resources[i].resource_class, b.resources[i].resource_class);
        EXPECT_EQ(a.resources[i].bytes_per_copy, b.resources[i].bytes_per_copy);
    }
}

}  // namespace

TEST(KernelPipelineBuilder, SizingPreservesInputAndProgramContract) {
    const PipelineContract program_before = *get_pipeline_contract();
    RuntimeEnv defaults;
    PipelineContract contract{};
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&defaults, &contract), 0);
    EXPECT_TRUE(is_valid_tmr_kernel_pipeline_contract(&contract));
    EXPECT_EQ(contract.pipeline_depth, program_before.pipeline_depth);
    // Per-run args are a pipelined host buffer: one copy per slot, of the size a
    // launch actually hands over.
    EXPECT_EQ(required_bytes(contract, PTO_PIPELINE_TASK_ARGS), sizeof(ChipStorageTaskArgs));

    auto env = small_kernel_env();
    const auto before = env;
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &contract), 0);
    EXPECT_EQ(std::memcmp(&env, &before, sizeof(env)), 0);
    EXPECT_EQ(required_bytes(contract, PTO_PIPELINE_GM_HEAP), RUNTIME_ENV_RING_COUNT * 1024u);
    expect_same_contract(*get_pipeline_contract(), program_before);
    EXPECT_TRUE(is_valid_pipeline_contract(get_pipeline_contract()));
    // Both modes share scratch in stream order. The slot grant bounds
    // per-run arguments, whose storage is independent of that scratch.
    EXPECT_EQ(get_pipeline_contract()->pipeline_depth, UINT32_MAX);
}

TEST(KernelPipelineBuilder, InvalidSizesLeaveOutputUntouched) {
    PipelineContract output;
    std::memset(&output, 0x5a, sizeof(output));
    std::array<unsigned char, sizeof(output)> original{};
    std::memcpy(original.data(), &output, sizeof(output));
    auto reject = [&](const RuntimeEnv *env) {
        EXPECT_EQ(build_kernel_pipeline_contract_impl(env, &output), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(std::memcmp(&output, original.data(), sizeof(output)), 0);
    };
    reject(nullptr);
    auto env = small_kernel_env();
    EXPECT_EQ(build_kernel_pipeline_contract_impl(&env, nullptr), PTO_RUNTIME_ERR_INTERNAL);
    for (uint64_t bad : {uint64_t{1}, uint64_t{3}, uint64_t{6}, uint64_t{1} << 31}) {
        env = small_kernel_env();
        env.ring_task_window[0] = bad;
        reject(&env);
    }
    env = small_kernel_env();
    env.ring_task_window[0] = uint64_t{1} << 30;
    env.ring_task_window[1] = uint64_t{1} << 30;
    reject(&env);
    env = small_kernel_env();
    env.ring_heap[0] = 1023;
    reject(&env);
    env.ring_heap[0] = std::numeric_limits<uint64_t>::max();
    reject(&env);
    for (uint64_t bad : {uint64_t{3}, uint64_t{INT32_MAX} + 1}) {
        env = small_kernel_env();
        env.ring_dep_pool[0] = bad;
        reject(&env);
    }
    // Sum fits uint64_t but adding DeviceArena base-alignment slack would overflow.
    env = small_kernel_env();
    env.ring_heap[0] = std::numeric_limits<uint64_t>::max() - 3 * 1024;
    reject(&env);
    // Last usable byte before that alignment limit is legal; reserve must not allocate it.
    env.ring_heap[0] -= 1023;
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &output), 0);
    EXPECT_EQ(required_bytes(output, PTO_PIPELINE_GM_HEAP), std::numeric_limits<uint64_t>::max() - 1023);
}

TEST_F(TrbRuntimeTempBufferTest, KernelRequirementsMatchRealBindWithoutQuerySideEffects) {
    auto env = small_kernel_env();
    PipelineContract contract{};
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &contract), 0);
    EXPECT_EQ(fake_.setup_static_arena_count, 0);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_EQ(fake_.copy_to_count, 0);
    Runtime runtime = make_runtime();
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), 0);
    EXPECT_EQ(required_bytes(contract, PTO_PIPELINE_GM_HEAP), fake_.gm_heap.size());
    EXPECT_EQ(required_bytes(contract, PTO_PIPELINE_GM_SM), fake_.gm_sm->total_size());
    EXPECT_EQ(required_bytes(contract, PTO_PIPELINE_RUNTIME_IMAGE), fake_.runtime_arena->total_size());
    ASSERT_EQ(finish_run(runtime, 0), 0);
}

TEST_F(TrbRuntimeTempBufferTest, LargestRingCountsOnlyReserveLayout) {
    auto env = small_kernel_env();
    PipelineContract small{};
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &small), 0);
    env.ring_task_window[0] = uint64_t{1} << 30;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        env.ring_dep_pool[r] = INT32_MAX;
    }
    PipelineContract large{};
    ASSERT_EQ(build_kernel_pipeline_contract_impl(&env, &large), 0);
    EXPECT_TRUE(is_valid_tmr_kernel_pipeline_contract(&large));
    EXPECT_EQ(required_bytes(large, PTO_PIPELINE_GM_HEAP), required_bytes(small, PTO_PIPELINE_GM_HEAP));
    EXPECT_GT(required_bytes(large, PTO_PIPELINE_GM_SM), required_bytes(small, PTO_PIPELINE_GM_SM));
    EXPECT_GT(required_bytes(large, PTO_PIPELINE_RUNTIME_IMAGE), required_bytes(small, PTO_PIPELINE_RUNTIME_IMAGE));
    EXPECT_EQ(fake_.setup_static_arena_count, 0);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_EQ(fake_.copy_to_count, 0);
}

// Sizing reads only its own env and writes only its own output: no static or
// thread-local state backs it, so concurrent calls cannot interfere.
TEST(KernelPipelineBuilder, SizingKeepsNoSharedState) {
    constexpr size_t count = 4;
    std::array<RuntimeEnv, count> envs;
    std::array<PipelineContract, count> expected{};
    std::array<std::thread, count> threads;
    for (size_t i = 0; i < count; ++i) {
        envs[i] = small_kernel_env();
        envs[i].ring_task_window[0] = uint64_t{4} << i;
        envs[i].ring_heap[0] = 1024 * (i + 1);
        envs[i].ring_dep_pool[0] = 4 + i;
        ASSERT_EQ(build_kernel_pipeline_contract_impl(&envs[i], &expected[i]), 0);
    }
    for (size_t i = 0; i < count; ++i) {
        threads[i] = std::thread([&, i] {
            const RuntimeEnv env = envs[i];
            for (int iteration = 0; iteration < 32; ++iteration) {
                PipelineContract actual{};
                EXPECT_EQ(build_kernel_pipeline_contract_impl(&env, &actual), 0);
                expect_same_contract(actual, expected[i]);
            }
        });
    }
    for (auto &thread : threads)
        thread.join();
}

TEST_F(TrbRuntimeTempBufferTest, RejectsUnsupportedTransferBeforeReadingEarlierArguments) {
    Runtime runtime = make_runtime();
    const uint32_t shape[] = {16};
    // Any copy of the first input is a fault, not a weak copy-count assertion.
    const ChipTensor first = make_tensor_external(reinterpret_cast<void *>(1), shape, 1, DataType::UINT8);
    for (auto transfer :
         {TensorTransfer::NONE, TensorTransfer::H2D, TensorTransfer::D2H, TensorTransfer::MAP,
          static_cast<TensorTransfer>(255)}) {
        SCOPED_TRACE(static_cast<int>(transfer));
        ChipTensor invalid = first;
        invalid.transfer = transfer;
        if (transfer == TensorTransfer::H2D) invalid.address_space = AddressSpace::DEVICE;
        ChipStorageTaskArgs args;
        args.add_tensor(first);
        args.add_tensor(invalid);
        const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::IN};
        EXPECT_EQ(
            bind_runtime(runtime, api_, args, sig, 2),
            transfer == TensorTransfer::NONE || transfer == TensorTransfer::MAP ? PTO_RUNTIME_ERR_UNSUPPORTED :
                                                                                  PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
        EXPECT_EQ(fake_.copy_to_count, 0);
        EXPECT_EQ(fake_.device_malloc_count, 0);
    }
}

TEST_F(TrbRuntimeTempBufferTest, HostBindingStagesOnlyTheDenseSingletonViewAndPreservesStrides) {
    Runtime runtime = make_runtime();
    std::vector<uint8_t> storage(127, 0x37);
    const uint32_t shape[] = {64, 1};
    const ArgDirection sig[] = {ArgDirection::IN};
    const uint32_t gapped_strides[] = {2, 64};
    ChipStorageTaskArgs gapped;
    gapped.add_tensor(make_tensor_strided(storage.data(), shape, gapped_strides, 2, DataType::UINT8));
    EXPECT_EQ(bind_runtime(runtime, api_, gapped, sig, 1), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());

    const uint32_t dense_strides[] = {1, 64};
    ChipStorageTaskArgs dense;
    dense.add_tensor(make_tensor_strided(storage.data(), shape, dense_strides, 2, DataType::UINT8));
    ASSERT_EQ(bind_runtime(runtime, api_, dense, sig, 1), 0);
    ASSERT_EQ(runtime.tensor_leases_.size(), 1u);
    EXPECT_EQ(runtime.tensor_leases_[0].size, 64u);
    ASSERT_EQ(stage_inputs(runtime), 0);
    ASSERT_NE(runtime.tensor_leases_[0].dev_ptr, nullptr);
    EXPECT_EQ(std::memcmp(runtime.tensor_leases_[0].dev_ptr, storage.data(), 64), 0);
    ASSERT_EQ(runtime.get_orch_args().tensor_count(), 1);
    const auto &bound = runtime.get_orch_args().tensor(0);
    EXPECT_TRUE(bound.is_contiguous);
    EXPECT_EQ(bound.strides[0], 1u);
    EXPECT_EQ(bound.strides[1], 64u);
    EXPECT_EQ(finish_run(runtime, 0), 0);
}

TEST_F(TrbRuntimeTempBufferTest, RejectsUnsupportedHostLayoutBeforeReadingEarlierArguments) {
    Runtime runtime = make_runtime();
    const uint32_t shape[] = {2, 2};
    const uint32_t strides[] = {3, 1};
    // A preflight that reaches the earlier input's bytes faults immediately.
    const ChipTensor first = make_tensor_external(reinterpret_cast<void *>(1), shape, 2, DataType::UINT8);
    for (bool offset_view : {false, true}) {
        SCOPED_TRACE(offset_view ? "offset" : "strided");
        ChipTensor unsupported = make_tensor_strided(reinterpret_cast<void *>(1), shape, strides, 2, DataType::UINT8);
        if (offset_view) {
            unsupported = first;
            unsupported.start_offset = 1;
            unsupported.buffer.size = 5;
        }
        for (auto direction : {ArgDirection::IN, ArgDirection::OUT, ArgDirection::INOUT}) {
            SCOPED_TRACE(static_cast<int>(direction));
            ChipStorageTaskArgs args;
            args.add_tensor(first);
            args.add_tensor(unsupported);
            const ArgDirection sig[] = {ArgDirection::IN, direction};
            EXPECT_EQ(bind_runtime(runtime, api_, args, sig, 2), PTO_RUNTIME_ERR_UNSUPPORTED);
            EXPECT_EQ(fake_.copy_to_count, 0);
            EXPECT_EQ(fake_.device_malloc_count, 0);
            EXPECT_EQ(fake_.setup_static_arena_count, 0);
        }
    }
}

TEST_F(TrbRuntimeTempBufferTest, AcceptsStridedDeviceViewWithOffsetWithoutTensorCopies) {
    Runtime runtime = make_runtime();
    std::vector<uint8_t> storage(6, 0x37);
    const uint32_t shape[] = {2, 2};
    const uint32_t strides[] = {3, 1};
    ChipTensor tensor = make_tensor_strided(
        storage.data(), shape, strides, 2, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE
    );
    tensor.start_offset = 1;
    tensor.buffer.size = storage.size();
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    const ArgDirection sig[] = {ArgDirection::INOUT};

    ASSERT_EQ(bind_runtime(runtime, api_, args, sig, 1), 0);
    EXPECT_TRUE(runtime.tensor_leases_.empty());
    EXPECT_EQ(fake_.device_malloc_count, 0);
    ASSERT_EQ(stage_inputs(runtime), 0);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(fake_.copy_from_count, 0);
    EXPECT_EQ(storage, std::vector<uint8_t>(6, 0x37));
}

TEST_F(TrbRuntimeTempBufferTest, RejectsOverlappingWritableH2dCopiesBeforeAllocation) {
    Runtime runtime = make_runtime();

    std::vector<uint8_t> storage(64, 0x31);
    auto first = make_tensor(storage);
    auto overlap = first;
    overlap.buffer.addr += 8;
    overlap.buffer.size -= 8;
    overlap.shapes[0] = 16;
    ChipStorageTaskArgs args;
    args.add_tensor(first);
    args.add_tensor(overlap);
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::INOUT};
    EXPECT_EQ(bind_runtime(runtime, api_, args, sig, 2), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(fake_.device_malloc_count, 0);
}

TEST_F(TrbRuntimeTempBufferTest, AcceptsOverlappingReadOnlyH2dCopies) {
    Runtime runtime = make_runtime();

    std::vector<uint8_t> storage(64, 0x31);
    auto tensor = make_tensor(storage);
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    args.add_tensor(tensor);
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::IN};
    EXPECT_EQ(bind_runtime(runtime, api_, args, sig, 2), 0);
}

TEST_F(TrbRuntimeTempBufferTest, ManagedResourceStatusesSurviveBothAdapterBridges) {
    for (int status : {SIMPLER_RUNTIME_ERR_RESOURCE_WAIT, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE}) {
        Runtime runtime = make_runtime();
        ChipStorageTaskArgs empty_args;
        fake_.arena_status = status;
        EXPECT_EQ(bind_runtime(runtime, api_, empty_args, nullptr, 0), status);
        EXPECT_EQ(fake_.copy_to_count, 0);
        fake_.arena_status = 0;
        fake_.staging_status = status;
        ChipStorageTaskArgs host_args;
        host_args.add_tensor(null_source_tensor(16));
        const ArgDirection signature[] = {ArgDirection::IN};
        EXPECT_EQ(bind_runtime(runtime, api_, host_args, signature, 1), status);
        EXPECT_EQ(fake_.copy_to_count, 0);
    }
}

TEST_F(TrbRuntimeTempBufferTest, DeviceBuildBindsPoolsInsideItsOwnArena) {
    Runtime runtime;
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), 0);
    auto *instance = fake_.instance;
    ASSERT_NE(instance, nullptr);
    auto &arena = *fake_.runtime_arena;
    const auto &offsets = instance->prebuilt_layout.offsets;
    EXPECT_EQ(instance, arena.region_ptr(offsets.off_runtime));
    EXPECT_EQ(instance->sm_handle, arena.region_ptr(offsets.off_sm_handle));
    EXPECT_EQ(instance->aicore_mailbox, arena.region_ptr(offsets.off_mailbox));
    EXPECT_EQ(instance->orchestrator.scheduler, &instance->scheduler);
    EXPECT_EQ(instance->scheduler.ready_queues[0].slots, arena.region_ptr(offsets.sched.off_ready_queue_slots[0]));
    EXPECT_EQ(instance->orchestrator.tensor_map.buckets, arena.region_ptr(offsets.orch.tensor_map.off_buckets));
    for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
        EXPECT_EQ(
            instance->orchestrator.rings[ring].fanin_pool.base, arena.region_ptr(offsets.orch.off_fanin_pool[ring])
        );
        EXPECT_EQ(
            instance->scheduler.ring_sched_states[ring].dep_pool.base,
            arena.region_ptr(offsets.sched.off_dep_pool_entries[ring])
        );
    }
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(TrbRuntimeTempBufferTest, BoundScopeCapacitiesMatchAllocatorValuesOnColdAndWarmEmptyRuns) {
    uint64_t windows[CHIP_MAX_RING_DEPTH] = {4, 8, 16, 32};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {1025, 2049, 4097, 8193};
    uint64_t pools[CHIP_MAX_RING_DEPTH] = {5, 7, 9, 11};
    ChipStorageTaskArgs args;
    Runtime cold;
    ASSERT_EQ(bind_callable_to_runtime_impl(&cold, &api_, &args, nullptr, nullptr, 0, windows, heaps, pools), 0);
    ASSERT_TRUE(cold.scope_stats_capacity().required);
    ASSERT_TRUE(cold.scope_stats_capacity().values);
    const auto expected = *cold.scope_stats_capacity().values;
    auto *instance = fake_.instance;
    ASSERT_NE(instance, nullptr);
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_EQ(expected.task_window[r], windows[r]);
        EXPECT_EQ(expected.task_window[r], instance->orchestrator.rings[r].task_allocator.window_size());
        EXPECT_EQ(expected.heap[r], heaps[r]);
        EXPECT_EQ(expected.heap[r], instance->orchestrator.rings[r].task_allocator.heap_capacity());
        EXPECT_EQ(expected.dep_pool[r], pools[r]);
        EXPECT_EQ(expected.dep_pool[r], instance->prebuilt_layout.sizing.dep_pool_capacities[r]);
    }
    EXPECT_GT(expected.tensormap, 0);
    EXPECT_EQ(expected.tensormap, instance->orchestrator.tensor_map.pool_capacity());

    // The host derives diagnostics from the worker's layout independently
    // of the instance under device execution.
    instance->prebuilt_layout.sizing.heap_sizes[0] = 0;
    Runtime warm;
    ASSERT_EQ(bind_callable_to_runtime_impl(&warm, &api_, &args, nullptr, nullptr, 0, windows, heaps, pools), 0);
    ASSERT_TRUE(warm.scope_stats_capacity().values);
    const auto &actual = *warm.scope_stats_capacity().values;
    EXPECT_EQ(actual.task_window, expected.task_window);
    EXPECT_EQ(actual.heap, expected.heap);
    EXPECT_EQ(actual.dep_pool, expected.dep_pool);
    EXPECT_EQ(actual.tensormap, expected.tensormap);
    EXPECT_EQ(fake_.instances_created, 1);
    EXPECT_EQ(fake_.copy_to_count, 0);
    EXPECT_EQ(instance->prebuilt_layout.sizing.heap_sizes[0], 0u);
    EXPECT_EQ(finish_run(cold, 0, 0), 0);
    EXPECT_EQ(finish_run(warm, 0, 0), 0);
}

TEST_F(TrbRuntimeTempBufferTest, FailedRebindClearsPriorScopeCapacity) {
    ChipStorageTaskArgs args;
    Runtime runtime;
    ASSERT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), 0);
    ASSERT_TRUE(runtime.scope_stats_capacity().values);
    ASSERT_EQ(finish_run(runtime, 0, 0), 0);
    fake_.arena_status = PTO_RUNTIME_ERR_INTERNAL;
    EXPECT_EQ(bind_runtime(runtime, api_, args, nullptr, 0), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(runtime.scope_stats_capacity().required);
    EXPECT_FALSE(runtime.scope_stats_capacity().values);
}
