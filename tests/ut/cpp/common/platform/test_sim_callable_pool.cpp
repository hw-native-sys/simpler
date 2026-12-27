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
 * Registration owns a callable's function tables, and a run only references
 * them — through the real `SimDeviceRunnerBase` pool.
 *
 * The sim runner is the one variant whose registration needs no SDK: its
 * "upload" is a host scratch plus a real `dlopen` of each child kernel, so
 * these cases drive `upload_chip_callable_buffer`,
 * `record_host_orch_callable`, `bind_callable_to_runtime`,
 * `unregister_callable` and `release_chip_callable_buffer` as production code,
 * with a genuine loadable child binary. Two collaborators are supplied rather
 * than mirrored: `bind_callable_to_runtime_impl`, whose per-run orchestration
 * is a separate contract, and
 * `runtime_uses_callable_entry_table_impl`, which is the runtime property one
 * binary has to be able to answer both ways.
 *
 * What is under test is the ownership and reference contract: a registration
 * that fails publishes nothing, a published entry's tables are already
 * complete, callable_ids that dedup onto one entry share exactly one table,
 * and rebinding A -> B -> A installs each callable's own reference with no
 * table rebuilt at bind time.
 */

#include <gtest/gtest.h>

#include <dlfcn.h>
#include <pthread.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <system_error>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <thread>

#include "callable.h"
#include "chip_callable_layout.h"
#include "device_runner_base.h"
#include "cpu_sim_context.h"
#include "host/device_phase_trace.h"
#include "host/raii_scope_guard.h"
#include "host/sim_thread_start_gate.h"
#include "host_log.h"
#include "runtime.h"
#include "profiler_test_allocator.h"

#if defined(__linux__)
static std::atomic<bool> reject_device_bind{false};
static std::atomic<bool> reject_device_key{false};
static std::atomic<int> reject_identity_key_after{-1};
static std::atomic<bool> reject_thread_create{false};
extern "C" int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*entry)(void *), void *arg) {
    if (reject_thread_create.exchange(false)) return EAGAIN;
    using Create = int (*)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
    static auto real = reinterpret_cast<Create>(dlsym(RTLD_NEXT, "pthread_create"));
    return real(thread, attr, entry, arg);
}
extern "C" int __real_pthread_setspecific(pthread_key_t, const void *);
extern "C" int __real_pthread_key_create(pthread_key_t *, void (*)(void *));
extern "C" int __wrap_pthread_setspecific(pthread_key_t key, const void *value) {
    if (reject_device_bind.exchange(false)) return ENOMEM;
    return __real_pthread_setspecific(key, value);
}
extern "C" int __wrap_pthread_key_create(pthread_key_t *key, void (*destroy)(void *)) {
    if (reject_device_key.exchange(false) || reject_identity_key_after.fetch_sub(1) == 0) return EAGAIN;
    return __real_pthread_key_create(key, destroy);
}

#endif

namespace {

// The runtime property the registration consults. Production defines this in
// each runtime_maker.cpp — true only for a5 host_build_graph; a single test
// binary has to reach both shapes, so it is settable here.
bool g_uses_entry_table = false;

// Per-run orchestration is a separate contract with its own coverage; what
// matters here is that `bind_callable_to_runtime` installs the table reference
// before it delegates, and that a delegate failure is reported.
int g_bind_impl_rc = 0;
int g_bind_impl_calls = 0;
uint64_t g_bind_impl_seen_object_addr = 0;
uint32_t g_bind_impl_seen_len = 0;

}  // namespace

extern "C" bool runtime_uses_callable_entry_table_impl() { return g_uses_entry_table; }

extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi * /*api*/, const ChipStorageTaskArgs * /*orch_args*/, void * /*host_orch_func_ptr*/,
    const WorkerLayout *
) {
    ++g_bind_impl_calls;
    // Read the reference through the descriptor the delegate is handed, which
    // is how the real a5 hbg maker reaches it.
    g_bind_impl_seen_object_addr = runtime->dev.callable_table_addr_;
    g_bind_impl_seen_len = runtime->dev.callable_table_len_;
    return g_bind_impl_rc;
}

namespace {

// The collector owns host storage for its terminal banks; this is the allocator pair the runner
// would otherwise be handed by the platform.
void *sim_bank_alloc(size_t size) { return profiler_test_calloc(size); }

int sim_bank_free(void *ptr) {
    std::free(ptr);
    return 0;
}

// A concrete runner for registration and execution-owner contracts. The
// accessors read the production pool published by registration.
class PoolRunner : public SimDeviceRunnerBase {
public:
    using SimDeviceRunnerBase::DeviceTiming;
    using SimDeviceRunnerBase::read_device_timing;

    const char *cpu_sim_target_family() const override { return "a2a3sim"; }
    int prepare_execution(
        Runtime & /*runtime*/, const CallConfig & /*config*/, uint32_t /*pipeline_slot*/,
        const NativeRunIdentity & /*identity*/, std::unique_ptr<PreparedExecution> * /*prepared*/
    ) override {
        return -1;
    }
    bool throw_on_launch{false};
    bool partial_on_launch{false};
    int launch_calls{0};
    LaunchTransactionResult launch_execution_impl(PreparedExecution & /*prepared*/, LaunchPermit /*permit*/) override {
        ++launch_calls;
        if (throw_on_launch) throw std::bad_alloc();
        if (partial_on_launch) return LaunchTransactionResult{-4321, LaunchProgress::Partial, LaunchReceipt{}};
        return LaunchTransactionResult{};
    }
    void abandon_prepared_execution(PreparedExecution & /*prepared*/) noexcept override {}
    int poll_execution(const ActiveExecution & /*active*/) override { return 0; }
    DrainOutcome drain_execution(ActiveExecution & /*active*/) override { return DrainOutcome::device_complete(0); }
    int finalize() override { return 0; }
    int ensure_binaries_loaded() override { return 0; }
    int invoke_device_register(const RegisterCallableArgs & /*reg_args*/) override { return 0; }

    // The bulk-free finalize() performs, so each case leaves no scratch or
    // handle behind.
    void release_all() { release_callable_state(); }
    void release_retained_orchestration() { release_sm_mirrors(); }

    ChipSwimlaneCollector &swimlane() { return chip_swimlane_collector_; }

    size_t pool_size() const { return chip_callable_buffers_.size(); }

    bool pool_has(uint64_t hash) const { return chip_callable_buffers_.count(hash) != 0; }

    // Everything a published entry must already carry, read straight off it.
    struct PoolView {
        uint64_t chip_dev{0};
        uint64_t object_table_dev{0};
        uint64_t entry_table_dev{0};
        uint32_t table_len{0};
        int refcount{0};
        size_t object_table_size{0};
        size_t entry_table_size{0};
        size_t dlopen_handles{0};
        const uint64_t *object_table{nullptr};
        const uint64_t *entry_table{nullptr};
    };

    PoolView view(uint64_t hash) const {
        PoolView out;
        auto it = chip_callable_buffers_.find(hash);
        if (it == chip_callable_buffers_.end()) return out;
        out.chip_dev = it->second.chip_dev;
        out.object_table_dev = it->second.object_table_dev;
        out.entry_table_dev = it->second.entry_table_dev;
        out.table_len = it->second.table_len;
        out.refcount = it->second.refcount;
        out.object_table_size = it->second.object_table.size();
        out.entry_table_size = it->second.entry_table.size();
        out.dlopen_handles = it->second.dlopen_handles.size();
        out.object_table = it->second.object_table.data();
        out.entry_table = it->second.entry_table.data();
        return out;
    }
};

// The child kernel's bytes. A real loadable module built beside this test, so
// the registration's own dlopen / dlsym("kernel_entry") path runs for real
// instead of being skipped.
std::vector<uint8_t> loadable_kernel_bytes() {
    std::FILE *f = std::fopen(FAKE_KERNEL_SO_PATH, "rb");
    if (f == nullptr) return {};
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes(size > 0 ? static_cast<size_t>(size) : 0);
    if (!bytes.empty() && std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) bytes.clear();
    std::fclose(f);
    return bytes;
}

std::vector<uint8_t> make_child(const std::vector<uint8_t> &binary) {
    return make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, binary.data(), static_cast<uint32_t>(binary.size()));
}

// A ChipCallable whose children claim `func_ids`, each carrying `binary`.
// `orch_tag` makes two otherwise-identical callables differ in content, which
// is what decides whether they dedup onto one pool entry.
std::vector<uint8_t> make_chip(
    const std::vector<int32_t> &func_ids, const std::vector<uint8_t> &binary, uint8_t orch_tag,
    const std::vector<ArgDirection> &signature = {}
) {
    std::vector<std::vector<uint8_t>> children;
    children.reserve(func_ids.size());
    for (size_t i = 0; i < func_ids.size(); ++i)
        children.push_back(make_child(binary));
    const uint8_t orch[64] = {orch_tag};
    return make_chip_callable(
        signature.data(), static_cast<int32_t>(signature.size()), "orch_entry", orch, sizeof(orch), func_ids.data(),
        children.data(), static_cast<int32_t>(func_ids.size()), "orch_config"
    );
}

const ChipCallable *as_chip(const std::vector<uint8_t> &buffer) {
    return reinterpret_cast<const ChipCallable *>(buffer.data());
}

uint64_t hash_of(const std::vector<uint8_t> &buffer) {
    return compute_chip_callable_layout(as_chip(buffer)).content_hash;
}

class SimCallablePoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        g_uses_entry_table = false;
        g_bind_impl_rc = 0;
        g_bind_impl_calls = 0;
        g_bind_impl_seen_object_addr = 0;
        g_bind_impl_seen_len = 0;
        kernel_ = loadable_kernel_bytes();
        ASSERT_FALSE(kernel_.empty()) << "the fake child kernel module did not load from " << FAKE_KERNEL_SO_PATH;
    }

    void TearDown() override { runner_.release_all(); }

    // Registration as `record_callable_on_runner` performs it on the hbg path:
    // upload, then record the id against the retained block. The orchestration
    // handle is a real dlopen handle because the runner owns it from here on
    // and dlcloses it when the id goes away.
    int register_host_orch(int32_t callable_id, const std::vector<uint8_t> &chip, uint64_t *chip_dev_out) {
        const uint64_t chip_dev = runner_.upload_chip_callable_buffer(as_chip(chip));
        if (chip_dev_out != nullptr) *chip_dev_out = chip_dev;
        if (chip_dev == 0) return -1;
        void *orch_handle = dlopen(FAKE_KERNEL_SO_PATH, RTLD_NOW | RTLD_LOCAL);
        if (orch_handle == nullptr) return -1;
        void *orch_entry = dlsym(orch_handle, "kernel_entry");
        if (orch_entry == nullptr) {
            dlclose(orch_handle);
            return -1;
        }
        const auto *entry = as_chip(chip);
        const auto *first = entry->signature();
        return runner_.record_host_orch_callable(
            callable_id, hash_of(chip), orch_handle, orch_entry, {first, first + entry->sig_count()}, false
        );
    }

    PoolRunner runner_;
    std::vector<uint8_t> kernel_;
};

TEST(SimDeviceTiming, RuntimeSlotsMapToTraceNamesTracksAndParents) {
    std::map<std::string_view, simpler::device_trace::DevicePhaseDescriptor> phases;
    auto next = static_cast<unsigned>(runtime_phase<0>());
    for (const auto &phase : simpler::device_trace::kRuntimeDevicePhases) {
        EXPECT_EQ(static_cast<unsigned>(phase.slot), next++) << phase.id;
        EXPECT_TRUE(phases.emplace(phase.id, phase).second) << phase.id;
    }
    const auto &sched = phases.at("sched");
    EXPECT_EQ(sched.slot, device_phase::Sched);
    EXPECT_STREQ(sched.track, "AICPU_Scheduler");
    EXPECT_STREQ(sched.label, "AICPU_Sched");
    EXPECT_EQ(sched.parent, AicpuPhase::Executor);
    if (std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph") {
        const auto &calendar = phases.at("calendar");
        EXPECT_STREQ(calendar.track, "AICPU_Stream");
        EXPECT_STREQ(calendar.label, "Calendar_Window");
        EXPECT_EQ(calendar.parent, AicpuPhase::Executor);
    } else {
        const auto &build = phases.at("graph_build");
        EXPECT_EQ(build.parent, AicpuPhase::Executor);
        EXPECT_EQ(phases.at("config_validate").parent, build.slot);
        EXPECT_EQ(phases.at("sm_reset").parent, build.slot);
    }
}

TEST(SimDeviceTiming, MixedCapturePreservesTheSimClockAndDisabledRunsClearPreviousResults) {
    using simpler::log::LogLevel;
    constexpr auto key = "SIMPLER_DEVICE_STRACE_ENABLE";
    std::optional<std::string> saved;
    if (const char *env = std::getenv(key)) saved = env;
    auto &logger = HostLogger::get_instance();
    const auto previous = static_cast<LogLevel>(logger.level());
    auto restore = RAIIScopeGuard([&] {
        if (saved) setenv(key, saved->c_str(), 1);
        else unsetenv(key);
        logger.set_level(previous, true);
    });
    logger.set_level(LogLevel::TIMING, true);

    PoolRunner runner;
    PoolRunner::DeviceTiming timing;
    ASSERT_EQ(setenv(key, "0", 1), 0);
    EXPECT_EQ(timing.arm(false), 0u);
    auto *buffer = reinterpret_cast<void *>(timing.arm(true));
    ASSERT_NE(buffer, nullptr);
    timing.wall_ns[0] = 7000;
    timing.wall_ns[1] = 3000;
    auto *phases = device_phase_records(buffer);
    phases[static_cast<int>(AicpuPhase::RunWall)] = {1, 500};
    phases[static_cast<int>(AicpuPhase::Executor)] = {2, 400};
    constexpr auto runtime_slot = runtime_phase<0>();
    phases[static_cast<int>(runtime_slot)] = {100, 200};
    device_phase_buffer_header(buffer)->task_timing_tail_used = 1;
    task_timing_tail_records(buffer, PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH)[0] = {120, 130};
    runner.read_device_timing(timing);

    constexpr uint64_t ns_per_tick = 1'000'000'000 / PLATFORM_PROF_SYS_CNT_FREQ;
    EXPECT_EQ(runner.last_device_wall_ns(), 7000u);
    EXPECT_EQ(runner.last_device_phase_ns(AicpuPhase::RunWall), 7000u);
    EXPECT_EQ(runner.last_device_phase_ns(AicpuPhase::Executor), 0u);
    EXPECT_EQ(runner.last_device_phase_ns(runtime_slot), 100 * ns_per_tick);
    EXPECT_EQ(runner.last_task_slot_dispatch_ns(0), 20 * ns_per_tick);

    ASSERT_EQ(setenv(key, "1", 1), 0);
    EXPECT_NE(timing.arm(false), 0u);
    logger.set_level(LogLevel::WARN, true);
    EXPECT_EQ(timing.arm(true), 0u);
    runner.read_device_timing(timing);
    EXPECT_EQ(runner.last_device_wall_ns(), 0u);
    EXPECT_EQ(runner.last_device_phase_ns(runtime_slot), 0u);
    EXPECT_EQ(runner.last_task_slot_dispatch_ns(0), 0u);
}

// A registration whose child kernel cannot be loaded must publish nothing: no
// pool entry, and therefore no chip_dev any caller could reach. The successful
// registration that follows proves the refused one left the pool usable rather
// than merely empty.
TEST_F(SimCallablePoolTest, AThrowingLaunchStillOwnsItsPreparedState) {
    PoolRunner runner;
    Runtime runtime;
    auto prepared =
        std::make_unique<PoolRunner::PreparedExecution>(NativeRunIdentity{10, 10, 0}, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.throw_on_launch = true;
    auto outcome = runner.launch_execution(std::move(prepared), LaunchPermit{});
    EXPECT_EQ(outcome.rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(outcome.progress, LaunchProgress::Partial);
    ASSERT_NE(outcome.active, nullptr);
    EXPECT_EQ(outcome.active->prepared.get(), original);
    EXPECT_EQ(outcome.active->progress, LaunchProgress::Partial);
    EXPECT_FALSE(outcome.receipt.valid());
    EXPECT_EQ(outcome.prepared, nullptr);
    EXPECT_EQ(runner.launch_calls, 1);
    EXPECT_FALSE(runner.can_accept_run());
}

TEST_F(SimCallablePoolTest, APartialLaunchStopsFurtherAdmission) {
    PoolRunner runner;
    Runtime runtime;
    auto prepared =
        std::make_unique<PoolRunner::PreparedExecution>(NativeRunIdentity{10, 10, 0}, runtime, CallConfig{}, 0);
    auto *original = prepared.get();
    runner.partial_on_launch = true;
    auto outcome = runner.launch_execution(std::move(prepared), LaunchPermit{});
    EXPECT_EQ(outcome.rc, -4321);
    EXPECT_EQ(outcome.progress, LaunchProgress::Partial);
    ASSERT_NE(outcome.active, nullptr);
    EXPECT_EQ(outcome.active->prepared.get(), original);
    EXPECT_FALSE(runner.can_accept_run());
}

TEST_F(SimCallablePoolTest, AnEmptyLaunchNeverEntersTheBackend) {
    PoolRunner runner;
    auto outcome = runner.launch_execution(nullptr, LaunchPermit{});
    EXPECT_NE(outcome.rc, 0);
    EXPECT_EQ(outcome.progress, LaunchProgress::NotStarted);
    EXPECT_EQ(outcome.prepared, nullptr);
    EXPECT_EQ(outcome.active, nullptr);
    EXPECT_EQ(runner.launch_calls, 0);
}

TEST_F(SimCallablePoolTest, AFailedRegistrationPublishesNothing) {
    const std::vector<uint8_t> unloadable = make_chip({0}, std::vector<uint8_t>(256, 0x7f), 0x11);

    EXPECT_EQ(runner_.upload_chip_callable_buffer(as_chip(unloadable)), 0u);
    EXPECT_EQ(runner_.pool_size(), 0u);
    EXPECT_FALSE(runner_.pool_has(hash_of(unloadable)));

    const std::vector<uint8_t> good = make_chip({0}, kernel_, 0x22);
    EXPECT_NE(runner_.upload_chip_callable_buffer(as_chip(good)), 0u);
    EXPECT_EQ(runner_.pool_size(), 1u);
}

// A func_id the runtime's tables cannot address is refused before anything is
// allocated, so it too publishes nothing.
TEST_F(SimCallablePoolTest, AnUnaddressableFuncIdPublishesNothing) {
    const std::vector<uint8_t> chip = make_chip({CHIP_MAX_FUNC_ID}, kernel_, 0x33);
    EXPECT_EQ(runner_.upload_chip_callable_buffer(as_chip(chip)), 0u);
    EXPECT_EQ(runner_.pool_size(), 0u);
}

// A published entry is already complete: the tables are sized, their addresses
// are set, and every handle the dlopen loop opened belongs to it. Nothing here
// is deferred to a first bind.
TEST_F(SimCallablePoolTest, APublishedEntryCarriesCompleteTables) {
    g_uses_entry_table = true;
    const std::vector<uint8_t> chip = make_chip({0, 3}, kernel_, 0x44);

    const uint64_t chip_dev = runner_.upload_chip_callable_buffer(as_chip(chip));
    ASSERT_NE(chip_dev, 0u);

    const auto v = runner_.view(hash_of(chip));
    EXPECT_EQ(v.chip_dev, chip_dev);
    EXPECT_EQ(v.refcount, 1);
    EXPECT_EQ(v.table_len, 4u) << "one past the largest func_id";
    EXPECT_EQ(v.object_table_size, 4u);
    EXPECT_EQ(v.entry_table_size, 4u);
    EXPECT_EQ(v.dlopen_handles, 2u) << "the entry owns every handle the registration opened";
    EXPECT_EQ(v.object_table_dev, reinterpret_cast<uint64_t>(v.object_table));
    EXPECT_EQ(v.entry_table_dev, reinterpret_cast<uint64_t>(v.entry_table));

    // The object view addresses the CoreCallable inside the retained scratch;
    // the entry view carries the host function pointer its dlopen resolved.
    const ChipCallableLayout layout = compute_chip_callable_layout(as_chip(chip));
    for (int32_t i = 0; i < as_chip(chip)->child_count(); ++i) {
        const uint32_t func_id = static_cast<uint32_t>(as_chip(chip)->child_func_id(i));
        const uint64_t object = chip_dev + layout.header_size + as_chip(chip)->child_offset(i);
        EXPECT_EQ(v.object_table[func_id], object) << "func_id=" << func_id;
        EXPECT_EQ(v.entry_table[func_id], reinterpret_cast<const CoreCallable *>(object)->resolved_addr())
            << "func_id=" << func_id;
        EXPECT_NE(v.entry_table[func_id], 0u);
    }
    EXPECT_EQ(v.object_table[1], 0u) << "a func_id no child claims stays unmapped";
    EXPECT_EQ(v.entry_table[1], 0u);
}

// A runtime whose device consumers resolve the entry from the object asks for
// no entry view, and must then retain none.
TEST_F(SimCallablePoolTest, TheEntryViewIsBuiltOnlyWhereARuntimeReadsIt) {
    g_uses_entry_table = false;
    const std::vector<uint8_t> chip = make_chip({2}, kernel_, 0x55);
    ASSERT_NE(runner_.upload_chip_callable_buffer(as_chip(chip)), 0u);

    const auto v = runner_.view(hash_of(chip));
    EXPECT_EQ(v.table_len, 3u);
    EXPECT_EQ(v.object_table_size, 3u);
    EXPECT_EQ(v.entry_table_size, 0u);
    EXPECT_EQ(v.entry_table_dev, 0u);
    EXPECT_NE(v.object_table_dev, 0u);
}

TEST_F(SimCallablePoolTest, BindingRejectsConflictsBeforeOrchestration) {
    ASSERT_EQ(register_host_orch(7, make_chip({1}, kernel_, 0x66, {ArgDirection::OUT}), nullptr), 0);
    ASSERT_EQ(register_host_orch(8, make_chip({1}, kernel_, 0x66), nullptr), 0);
    Runtime runtime;
    ChipStorageTaskArgs args{};
    args.add_tensor(ChipTensor{});
    EXPECT_EQ(runner_.bind_callable_to_runtime(runtime, 7, nullptr, &args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(g_bind_impl_calls, 0);
    args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 7, nullptr, &args), 0);
    EXPECT_EQ(g_bind_impl_calls, 1);
    // The second callable has no declared direction and accepts either submission.
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 8, nullptr, &args), 0);
    args.tensor(0).tag = TensorArgType::INPUT;
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 8, nullptr, &args), 0);
    EXPECT_EQ(g_bind_impl_calls, 3);
}

// Two callable_ids registered from identical bytes share one pool entry, so
// they share one table. That is what makes the entry a consistent owner: the
// content hash covers the child func_ids and offsets the tables are derived
// from, so there is no second derivation to disagree with.
TEST_F(SimCallablePoolTest, DedupedCallableIdsShareOneTable) {
    g_uses_entry_table = true;
    const std::vector<uint8_t> chip = make_chip({1}, kernel_, 0x66);

    uint64_t first_dev = 0;
    uint64_t second_dev = 0;
    ASSERT_EQ(register_host_orch(7, chip, &first_dev), 0);
    ASSERT_EQ(register_host_orch(9, chip, &second_dev), 0);
    EXPECT_EQ(first_dev, second_dev);
    EXPECT_EQ(runner_.pool_size(), 1u);

    const auto v = runner_.view(hash_of(chip));
    EXPECT_EQ(v.refcount, 2);
    EXPECT_EQ(v.dlopen_handles, 1u) << "the second registration dedups rather than loading again";

    Runtime runtime;
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 7, nullptr, nullptr), 0);
    const uint64_t from_first = runtime.dev.callable_table_addr_;
    const uint64_t entry_from_first = runtime.callable_entry_table_addr();
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 9, nullptr, nullptr), 0);
    EXPECT_EQ(runtime.dev.callable_table_addr_, from_first);
    EXPECT_EQ(runtime.callable_entry_table_addr(), entry_from_first);
    EXPECT_EQ(v.object_table_dev, from_first);

    // One id going away leaves the other's table standing.
    ASSERT_EQ(runner_.unregister_callable(7), 0);
    EXPECT_EQ(runner_.pool_size(), 1u);
    EXPECT_EQ(runner_.view(hash_of(chip)).refcount, 1);
    ASSERT_EQ(runner_.unregister_callable(9), 0);
    EXPECT_EQ(runner_.pool_size(), 0u);
}

// A -> B -> A. Each bind installs that callable's own reference, so the third
// bind resolves A's func_ids again and never B's — and no table is built,
// compared or copied at bind time, because the reference is all a bind writes.
TEST_F(SimCallablePoolTest, RebindingInstallsEachCallablesOwnReference) {
    g_uses_entry_table = true;
    const std::vector<uint8_t> a = make_chip({0, 1}, kernel_, 0xa1);
    const std::vector<uint8_t> b = make_chip({0}, kernel_, 0xb2);
    ASSERT_NE(hash_of(a), hash_of(b));
    ASSERT_EQ(register_host_orch(1, a, nullptr), 0);
    ASSERT_EQ(register_host_orch(2, b, nullptr), 0);
    ASSERT_EQ(runner_.pool_size(), 2u);

    const auto va = runner_.view(hash_of(a));
    const auto vb = runner_.view(hash_of(b));
    ASSERT_EQ(va.table_len, 2u);
    ASSERT_EQ(vb.table_len, 1u);

    Runtime runtime;
    for (int round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);

        ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 1, nullptr, nullptr), 0);
        EXPECT_EQ(runtime.dev.callable_table_addr_, va.object_table_dev);
        EXPECT_EQ(runtime.dev.callable_table_len_, 2u);
        EXPECT_EQ(runtime.callable_entry_table_addr(), va.entry_table_dev);
        EXPECT_EQ(runtime.get_function_bin_addr(0), va.object_table[0]);
        EXPECT_EQ(runtime.get_function_bin_addr(1), va.object_table[1]);
        EXPECT_EQ(runtime.get_active_callable_id(), 1);

        ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 2, nullptr, nullptr), 0);
        EXPECT_EQ(runtime.dev.callable_table_addr_, vb.object_table_dev);
        EXPECT_EQ(runtime.dev.callable_table_len_, 1u);
        EXPECT_EQ(runtime.callable_entry_table_addr(), vb.entry_table_dev);
        EXPECT_EQ(runtime.get_function_bin_addr(0), vb.object_table[0]);
        EXPECT_EQ(runtime.get_function_bin_addr(1), 0u) << "func_id 1 still resolves into the block A registered";
        EXPECT_EQ(runtime.get_active_callable_id(), 2);
    }

    // The reference the delegate is handed is the one the descriptor carries,
    // so the a5 hbg maker's read of it sees the bound callable's table.
    EXPECT_EQ(g_bind_impl_seen_object_addr, vb.object_table_dev);
    EXPECT_EQ(g_bind_impl_seen_len, 1u);
    EXPECT_EQ(g_bind_impl_calls, 4);
}

// An unregistered id has no block, so a bind against it installs nothing and
// leaves no reference to whatever the Runtime last carried.
TEST_F(SimCallablePoolTest, ABindAgainstAnUnregisteredIdLeavesNoReference) {
    const std::vector<uint8_t> chip = make_chip({0}, kernel_, 0xc3);
    ASSERT_EQ(register_host_orch(4, chip, nullptr), 0);

    Runtime runtime;
    ASSERT_EQ(runner_.bind_callable_to_runtime(runtime, 4, nullptr, nullptr), 0);
    ASSERT_NE(runtime.dev.callable_table_addr_, 0u);

    ASSERT_EQ(runner_.unregister_callable(4), 0);
    EXPECT_EQ(runner_.pool_size(), 0u);
    EXPECT_NE(runner_.bind_callable_to_runtime(runtime, 4, nullptr, nullptr), 0);
    EXPECT_EQ(runtime.dev.callable_table_addr_, 0u)
        << "the reference into the freed block outlived the bind that failed";
    EXPECT_EQ(runtime.dev.callable_table_len_, 0u);
    EXPECT_EQ(runtime.callable_entry_table_addr(), 0u);
    EXPECT_EQ(runtime.get_function_bin_addr(0), 0u);
}

// A delegate failure is reported, and the reference it was handed is the bound
// callable's — a bind that fails inside the runtime's own half has already
// replaced any predecessor's reference rather than leaving one standing.
TEST_F(SimCallablePoolTest, ADelegateFailureIsReportedAfterTheReferenceIsInstalled) {
    const std::vector<uint8_t> chip = make_chip({5}, kernel_, 0xd4);
    ASSERT_EQ(register_host_orch(6, chip, nullptr), 0);
    const auto v = runner_.view(hash_of(chip));

    Runtime runtime;
    g_bind_impl_rc = -7;
    EXPECT_EQ(runner_.bind_callable_to_runtime(runtime, 6, nullptr, nullptr), -7);
    EXPECT_EQ(g_bind_impl_seen_object_addr, v.object_table_dev);
    EXPECT_EQ(runtime.dev.callable_table_addr_, v.object_table_dev);
}

// Re-registering the same bytes after the last id went away rebuilds the block
// and its tables from scratch, so a second life gets its own addresses rather
// than the freed ones.
TEST_F(SimCallablePoolTest, ReRegisteringRebuildsTheTables) {
    g_uses_entry_table = true;
    const std::vector<uint8_t> chip = make_chip({0}, kernel_, 0xe5);

    ASSERT_EQ(register_host_orch(3, chip, nullptr), 0);
    const auto first = runner_.view(hash_of(chip));
    ASSERT_NE(first.object_table_dev, 0u);
    ASSERT_EQ(runner_.unregister_callable(3), 0);
    ASSERT_EQ(runner_.pool_size(), 0u);

    ASSERT_EQ(register_host_orch(3, chip, nullptr), 0);
    const auto second = runner_.view(hash_of(chip));
    EXPECT_EQ(second.refcount, 1);
    EXPECT_EQ(second.table_len, 1u);
    EXPECT_EQ(second.object_table_size, 1u);
    EXPECT_EQ(second.entry_table_size, 1u);
    EXPECT_EQ(second.object_table_dev, reinterpret_cast<uint64_t>(second.object_table));
    EXPECT_NE(second.object_table[0], 0u);
    EXPECT_NE(second.entry_table[0], 0u);
}

TEST_F(SimCallablePoolTest, TheSimRunnerReservesDiagnosticBanksByRecordingKeyAndRefusesBeyondCapacity) {
    ASSERT_EQ(runner_.attach_current_thread(0), 0);
    auto cleanup = RAIIScopeGuard([&] {
        runner_.finish_dfx_execution_service();
        runner_.swimlane().finalize(nullptr, sim_bank_free);
        pto_cpu_sim_bind_device(-1);
        pto_cpu_sim_release_device(0);
    });
    Runtime runtime;
    CallConfig config{};
    config.enable_chip_swimlane = static_cast<int32_t>(ChipSwimlaneLevel::SCHEDULE_TIMING);
    KernelArgs args{};
    auto arm = [&](PoolRunner::PreparedExecution &prepared) {
        return runner_.arm_dfx_execution(prepared, args, /*device_dep_gen=*/false);
    };

    // A failed arm must return its credit even before the collector has shared storage.
    PoolRunner::PreparedExecution uninitialized(NativeRunIdentity{}, runtime, config, 0);
    EXPECT_EQ(arm(uninitialized), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(simpler::dfx::ExecutionService::is_recording_key(uninitialized.dfx_recording_key));
    EXPECT_EQ(runner_.swimlane().run_terminal_bank_of(uninitialized.dfx_recording_key), -1);
    EXPECT_EQ(args.chip_swimlane_run_terminal_bank, 0u);

    ASSERT_EQ(
        runner_.swimlane().initialize(
            /*num_aicore=*/1, /*aicpu_thread_num=*/1, /*device_id=*/0, ChipSwimlaneLevel::SCHEDULE_TIMING,
            sim_bank_alloc, nullptr, sim_bank_free
        ),
        0
    );

    std::deque<PoolRunner::PreparedExecution> recordings;
    std::vector<uint64_t> armed;
    for (int index = 0; index < PLATFORM_RUN_TERMINAL_BANKS; index++) {
        auto &prepared = recordings.emplace_back(NativeRunIdentity{}, runtime, config, 0);
        ASSERT_EQ(arm(prepared), 0);
        EXPECT_TRUE(simpler::dfx::ExecutionService::is_recording_key(prepared.dfx_recording_key));
        EXPECT_EQ(args.dfx_recording_key, prepared.dfx_recording_key);
        EXPECT_NE(args.dfx_execution_control, 0u);
        EXPECT_NE(args.chip_swimlane_run_terminal_bank, 0u);
        armed.push_back(args.chip_swimlane_run_terminal_bank);
    }
    EXPECT_EQ(std::set<uint64_t>(armed.begin(), armed.end()).size(), armed.size())
        << "two live runs were armed into one bank";

    PoolRunner::PreparedExecution waiting(NativeRunIdentity{}, runtime, config, 0);
    EXPECT_EQ(arm(waiting), SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL);
    EXPECT_EQ(args.chip_swimlane_run_terminal_bank, 0u);
    const uint64_t waiting_key = waiting.dfx_recording_key;
    ASSERT_EQ(arm(recordings[0]), 0);
    EXPECT_EQ(args.chip_swimlane_run_terminal_bank, armed[0]);

    runner_.swimlane().release_run_terminal_bank(recordings[1].dfx_recording_key);
    ASSERT_EQ(arm(waiting), 0);
    EXPECT_EQ(args.dfx_recording_key, waiting_key);
    EXPECT_EQ(args.chip_swimlane_run_terminal_bank, armed[1]);
}

// Exercise the real runner storage and teardown helper; no device execution
// is needed to observe host ownership. Finalization must drop every slot once.
TEST(SimOrchestrationScratchTest, TeardownReleasesAllSlotsAndIsIdempotent) {
    PoolRunner runner;
    PoolRunner other;
    constexpr uint32_t granted = 7;
    ASSERT_TRUE(runner.set_run_resource_grant(granted));
    ASSERT_TRUE(other.set_run_resource_grant(granted));
    auto outside_grant = std::make_shared<int>(0);
    std::weak_ptr<int> unretained = outside_grant;
    runner.set_orchestration_scratch(granted, outside_grant);
    outside_grant.reset();
    EXPECT_TRUE(unretained.expired());
    EXPECT_EQ(runner.get_orchestration_scratch(granted), nullptr);
    int destroyed = 0;
    std::vector<std::weak_ptr<void>> weak(granted);
    for (uint32_t slot = 0; slot < granted; ++slot) {
        std::shared_ptr<void> value(new int(slot), [&destroyed](void *p) {
            ++destroyed;
            delete static_cast<int *>(p);
        });
        weak[slot] = value;
        runner.set_orchestration_scratch(slot, value);
        EXPECT_EQ(other.get_orchestration_scratch(slot), nullptr);
    }
    EXPECT_EQ(destroyed, 0);
    // A bind's local reference remains valid until that borrower leaves.
    auto borrower = runner.get_orchestration_scratch(0);
    runner.release_retained_orchestration();
    EXPECT_EQ(destroyed, granted - 1);
    EXPECT_FALSE(weak[0].expired());
    for (uint32_t slot = 0; slot < granted; ++slot) {
        EXPECT_EQ(runner.get_orchestration_scratch(slot), nullptr);
        if (slot != 0) EXPECT_TRUE(weak[slot].expired());
    }
    borrower.reset();
    EXPECT_TRUE(weak[0].expired());
    EXPECT_EQ(destroyed, granted);
    runner.release_retained_orchestration();
    EXPECT_EQ(destroyed, granted);
}

TEST(SimOrchestrationScratchTest, RunnerDestructionReleasesRetainedStorage) {
    std::weak_ptr<void> weak;
    {
        PoolRunner runner;
        auto value = std::make_shared<int>(7);
        weak = value;
        runner.set_orchestration_scratch(0, value);
        value.reset();
        EXPECT_FALSE(weak.expired());
    }
    EXPECT_TRUE(weak.expired());
}

}  // namespace

#if defined(__linux__)
TEST(SimDeviceBinding, AttachReturnsBindingFailure) {
    PoolRunner runner;
    reject_device_bind = true;
    EXPECT_NE(runner.attach_current_thread(0), 0);
    reject_device_bind = false;
    pto_cpu_sim_release_device(0);
}
TEST(SimDeviceBinding, FailedChildBindingDoesNotInvokeBodyAndIsJoinedBeforeThrow) {
    PoolRunner runner;
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    std::atomic<bool> body_ran{false};
    reject_device_bind = true;
    std::weak_ptr<int> child_capture;
    bool threw = false;
    try {
        auto value = std::make_shared<int>(1);
        child_capture = value;
        auto child = runner.create_thread([&, value = std::move(value)] {
            (void)value;
            body_ran = true;
        });
        child.join();
    } catch (const std::system_error &error) {
        threw = true;
        EXPECT_EQ(error.code().value(), ENOMEM);
    }
    reject_device_bind = false;
    EXPECT_TRUE(threw);
    EXPECT_FALSE(body_ran.load());
    EXPECT_TRUE(child_capture.expired());
    pto_cpu_sim_release_device(0);
}

TEST(SimDeviceBindingDeathTest, FailedKeyCreationIsReportedAndCanRetryWithoutChangingOtherKeys) {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            pthread_key_t sentinel_key;
            if (pthread_key_create(&sentinel_key, nullptr) != 0) _exit(1);
            int sentinel = 41;
            if (pthread_setspecific(sentinel_key, &sentinel) != 0) _exit(2);
            PoolRunner runner;
            reject_device_key = true;
            if (runner.attach_current_thread(0) == 0 || pto_cpu_sim_get_bound_device() != -1) _exit(3);
            reject_device_key = true;
            if (pto_cpu_sim_bind_device_checked(0) != EAGAIN) _exit(7);
            if (pthread_getspecific(sentinel_key) != &sentinel) _exit(4);
            if (pto_cpu_sim_bind_device_checked(0) != 0 || pto_cpu_sim_get_bound_device() != 0) _exit(5);
            if (pto_cpu_sim_bind_device_checked(-1) != 0 || pto_cpu_sim_get_bound_device() != -1) _exit(6);
            pthread_key_delete(sentinel_key);
            _exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}
TEST(SimDeviceBinding, FailedRebindPreservesPreviousDeviceAndSuccessfulChildIsIsolated) {
    PoolRunner runner;
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    ASSERT_EQ(pto_cpu_sim_bind_device_checked(7), 0);
    reject_device_bind = true;
    EXPECT_EQ(pto_cpu_sim_bind_device_checked(8), ENOMEM);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), 7);
    int child_device = -1;
    auto child = runner.create_thread([&] {
        child_device = pto_cpu_sim_get_bound_device();
    });
    child.join();
    EXPECT_EQ(child_device, 0);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), 7);
    EXPECT_EQ(pto_cpu_sim_bind_device_checked(-1), 0);
    pto_cpu_sim_release_device(0);
}
TEST(SimDeviceBinding, FailedThreadCreationReportsErrorWithoutInvokingBody) {
    PoolRunner runner;
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    std::atomic<bool> body_ran{false};
    reject_thread_create = true;
    bool threw = false;
    try {
        auto child = runner.create_thread([&] {
            body_ran = true;
        });
        child.join();
    } catch (const std::system_error &error) {
        EXPECT_EQ(error.code().value(), EAGAIN);
        threw = true;
    }
    reject_thread_create = false;
    EXPECT_TRUE(threw);
    EXPECT_FALSE(body_ran.load());
    pto_cpu_sim_release_device(0);
}

TEST(SimDeviceBindingDeathTest, LegacyBindingFailureDoesNotReturnWithStaleDevice) {
    ASSERT_EXIT(
        {
            if (pto_cpu_sim_bind_device_checked(7) != 0) _exit(1);
            reject_device_bind = true;
            pto_cpu_sim_bind_device(8);
            _exit(0);
        },
        ::testing::KilledBySignal(SIGABRT), ""
    );
}

#endif

TEST(SimDeviceBinding, UninitializedRunnerCannotStartAnUnboundTask) {
    PoolRunner runner;
    std::atomic<bool> ran{false};
    EXPECT_THROW(
        {
            auto child = runner.create_thread([&] {
                ran = true;
            });
            child.join();
        },
        std::system_error
    );
    EXPECT_FALSE(ran.load());
}

TEST(SimDeviceBinding, CohortStartsOnlyAfterReleaseAndCanRetryAfterCancellation) {
    PoolRunner runner;
    ASSERT_EQ(runner.attach_current_thread(0), 0);
    SimThreadStartGate startup;
    for (bool release : {false, true}) {
        startup.reset();
        std::atomic<int> executed{0};
        std::vector<std::thread> children;
        for (int i = 0; i < 8; ++i) {
            children.push_back(runner.create_thread([&] {
                if (startup.wait()) {
                    EXPECT_EQ(pto_cpu_sim_get_bound_device(), 0);
                    ++executed;
                }
            }));
        }
        EXPECT_EQ(executed.load(), 0);
        if (release) startup.release();
        else startup.cancel();
        for (auto &child : children)
            child.join();
        EXPECT_EQ(executed.load(), release ? 8 : 0);
    }
    pto_cpu_sim_bind_device(-1);
    pto_cpu_sim_release_device(0);
}

TEST(SimDeviceBinding, SuccessfulLegacyBindingAndCheckedValidation) {
    pto_cpu_sim_bind_device(7);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), 7);
    EXPECT_EQ(pto_cpu_sim_bind_device_checked(-2), EINVAL);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), 7);
    EXPECT_EQ(pto_cpu_sim_bind_device_checked(INT_MAX), 0);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), INT_MAX);
    pto_cpu_sim_bind_device(-1);
    EXPECT_EQ(pto_cpu_sim_get_bound_device(), -1);
}

#if defined(__linux__)
TEST(SimIdentityDeathTest, PartialKeyFailureRollsBackAndRetriesWithoutTouchingOtherKeys) {
    for (int position : {0, 1, 2}) {
        ASSERT_EXIT(
            {
                auto budget = [] {
                    std::vector<pthread_key_t> keys;
                    pthread_key_t key;
                    while (pthread_key_create(&key, nullptr) == 0)
                        keys.push_back(key);
                    for (auto k : keys)
                        pthread_key_delete(k);
                    return keys.size();
                };
                pthread_key_t sentinel;
                int value = 11;
                if (pthread_key_create(&sentinel, nullptr) != 0 || pthread_setspecific(sentinel, &value) != 0) _exit(1);
                const auto before = budget();
                reject_identity_key_after = position;
                if (sim_context_set_subblock_id(1) != EAGAIN) _exit(2);
                reject_identity_key_after = -1;
                if (budget() != before || pthread_getspecific(sentinel) != &value) _exit(3);
                if (sim_context_set_subblock_id(1) != 0 || sim_context_set_cluster_id(7) != 0) _exit(4);
                if (pto_sim_get_subblock_id() != 1) _exit(5);
                if (budget() != before - 3 || pthread_getspecific(sentinel) != &value) _exit(6);
                pthread_key_delete(sentinel);
                _exit(0);
            },
            ::testing::ExitedWithCode(0), ""
        );
    }
}
TEST(SimIdentity, FailedUpdatesPreserveIdentityAndAllowRetry) {
    ASSERT_EQ(sim_context_set_subblock_id(1), 0);
    pto_cpu_sim_acquire_device(971);
    ASSERT_EQ(pto_cpu_sim_bind_device_checked(971), 0);
    ASSERT_EQ(sim_context_set_cluster_id(7), 0);
    void *original = pto_sim_get_pipe_shared_state(1, 8);
    ASSERT_NE(original, nullptr);
    reject_device_bind = true;
    EXPECT_EQ(sim_context_set_subblock_id(0), ENOMEM);
    EXPECT_EQ(pto_sim_get_subblock_id(), 1u);
    reject_device_bind = true;
    EXPECT_EQ(sim_context_set_cluster_id(9), ENOMEM);
    EXPECT_EQ(pto_sim_get_pipe_shared_state(1, 8), original);
    ASSERT_EQ(sim_context_set_subblock_id(0), 0);
    ASSERT_EQ(sim_context_set_cluster_id(9), 0);
    EXPECT_EQ(pto_sim_get_subblock_id(), 0u);
    EXPECT_NE(pto_sim_get_pipe_shared_state(1, 8), original);
    pto_cpu_sim_bind_device(-1);
    pto_cpu_sim_release_device(971);
}
#endif

TEST(SimInvocationContext, BindingIsThreadLocalAndFailedUpdatePreservesContext) {
    int first = 1;
    int second = 2;
    ASSERT_EQ(sim_context_bind_invocation_context(&first), 0);
    EXPECT_EQ(sim_context_get_invocation_context(), &first);
    bool other_ok = false;
    std::thread other([&]() {
        other_ok = sim_context_get_invocation_context() == nullptr &&
                   sim_context_bind_invocation_context(&second) == 0 &&
                   sim_context_get_invocation_context() == &second &&
                   sim_context_bind_invocation_context(nullptr) == 0 && sim_context_get_invocation_context() == nullptr;
    });
    other.join();
    EXPECT_TRUE(other_ok);
    EXPECT_EQ(sim_context_get_invocation_context(), &first);
#if defined(__linux__)
    reject_device_bind = true;
    EXPECT_EQ(sim_context_bind_invocation_context(&second), ENOMEM);
    EXPECT_EQ(sim_context_get_invocation_context(), &first);
#endif
    ASSERT_EQ(sim_context_bind_invocation_context(nullptr), 0);
    EXPECT_EQ(sim_context_get_invocation_context(), nullptr);
}

TEST(SimCancellation, BindingIsThreadLocalAndClearedBeforeReuse) {
    constexpr uint32_t stop = 0x7ffffff0;
    uint32_t running = 0;
    uint32_t cancelled = stop;
    ASSERT_EQ(pto_cpu_sim_bind_cancel_register(&running), 0);
    EXPECT_FALSE(pto_cpu_sim_cancel_requested(stop));
    bool other_ok = false;
    std::thread other([&]() {
        other_ok = !pto_cpu_sim_cancel_requested(stop) && pto_cpu_sim_bind_cancel_register(&cancelled) == 0 &&
                   pto_cpu_sim_cancel_requested(stop) && pto_cpu_sim_bind_cancel_register(nullptr) == 0 &&
                   !pto_cpu_sim_cancel_requested(stop);
    });
    other.join();
    EXPECT_TRUE(other_ok);
    EXPECT_FALSE(pto_cpu_sim_cancel_requested(stop));
    ASSERT_EQ(pto_cpu_sim_bind_cancel_register(&cancelled), 0);
    EXPECT_TRUE(pto_cpu_sim_cancel_requested(stop));
    ASSERT_EQ(pto_cpu_sim_bind_cancel_register(nullptr), 0);
    EXPECT_FALSE(pto_cpu_sim_cancel_requested(stop));
}
