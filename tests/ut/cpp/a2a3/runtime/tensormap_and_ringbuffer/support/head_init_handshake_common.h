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
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/platform_regs.h"
#include "common/kernel_args.h"
#include "common/native_invocation_evidence.h"
#include "host/raii_scope_guard.h"
#include "spin_hint.h"

namespace head_init_test_hooks {

constexpr int32_t kWorkers = 6;
constexpr auto kWaitLimit = std::chrono::seconds(5);

struct PauseGate {
    std::promise<void> entered_promise;
    std::shared_future<void> entered{entered_promise.get_future().share()};
    std::promise<void> release_promise;
    std::shared_future<void> release{release_promise.get_future().share()};
    std::atomic<bool> entered_set{false};
    std::atomic<bool> released{false};
    bool pause{false};

    bool wait() const { return entered.wait_for(kWaitLimit) == std::future_status::ready; }
    void mark_entered() {
        if (!entered_set.exchange(true, std::memory_order_acq_rel)) {
            entered_promise.set_value();
        }
    }
    void signal() {
        if (!released.exchange(true, std::memory_order_acq_rel)) {
            release_promise.set_value();
        }
    }
    ~PauseGate() { signal(); }
};

struct ArmedHooks {
    const char *log_pattern{nullptr};
    int32_t log_tid{-1};
    PauseGate *log_gate{nullptr};
    int32_t spin_tid{-1};
    std::optional<std::thread::id> spin_thread{};
    PauseGate *spin_gate{nullptr};
    int32_t affinity_set_tid{-1};
    PauseGate *affinity_set_gate{nullptr};
    int32_t handshake_tid{-1};
    PauseGate *handshake_gate{nullptr};
    volatile uint32_t *reg_target{nullptr};
    uint32_t reg_expected{};
    PauseGate *reg_gate{nullptr};
    uint64_t retire_watch_addr{0};
    PauseGate *retire_gate{nullptr};
    int32_t sys_cnt_tid{-1};
    int32_t sys_cnt_skip{0};
    PauseGate *sys_cnt_gate{nullptr};
    PauseGate *config_gate{nullptr};
    bool abort_on_bind{false};
    std::function<void()> on_func_body;
};

struct HookState : ArmedHooks {
    std::mutex mu;
    std::atomic<int32_t> config_calls{0};
    std::atomic<int32_t> bind_calls{0};
    std::atomic<int32_t> unbind_calls{0};
    std::atomic<int32_t> func_calls{0};
    std::atomic<bool> observed_hs_setup_done{false};
    std::atomic<uint32_t> entered_run_mask{0};
    std::atomic<int32_t> expected_arg_count{0};
    std::unordered_map<uint64_t, int32_t> retire_counts;
    uint64_t platform_regs{0};
    uint64_t pmu_reg_addrs{0};
};

inline HookState g_hooks;

template <typename Fn>
inline void with_armed_hooks(Fn &&fn) {
    std::lock_guard<std::mutex> lock(g_hooks.mu);
    fn(static_cast<ArmedHooks &>(g_hooks));
}

inline void disarm_test_hooks() {
    with_armed_hooks([](ArmedHooks &a) {
        a = {};
    });
}

template <typename Pred>
inline bool wait_until(Pred &&pred) {
    const auto deadline = std::chrono::steady_clock::now() + kWaitLimit;
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    return pred();
}

inline void arm_log_pause(const char *pattern, int32_t tid, PauseGate *gate, bool pause = true) {
    gate->pause = pause;
    with_armed_hooks([&](ArmedHooks &a) {
        a.log_pattern = pattern, a.log_tid = tid, a.log_gate = gate;
    });
}

inline void arm_spin_wait(int32_t tid, PauseGate *gate, bool pause = false) {
    gate->pause = pause;
    with_armed_hooks([&](ArmedHooks &a) {
        a.spin_tid = tid, a.spin_thread.reset(), a.spin_gate = gate;
    });
}

inline void arm_spin_wait_thread(std::thread::id thread_id, PauseGate *gate) {
    with_armed_hooks([&](ArmedHooks &a) {
        a.spin_tid = -1, a.spin_thread = thread_id, a.spin_gate = gate;
    });
}

inline void arm_affinity_set(int32_t tid, PauseGate *gate) {
    with_armed_hooks([&](ArmedHooks &a) {
        a.affinity_set_tid = tid, a.affinity_set_gate = gate;
    });
}

inline void arm_handshake_enter(int32_t tid, PauseGate *gate) {
    with_armed_hooks([&](ArmedHooks &a) {
        a.handshake_tid = tid, a.handshake_gate = gate;
    });
}

inline void arm_reg_write_pause(volatile uint32_t *target, uint32_t expected, PauseGate *gate, bool pause = true) {
    gate->pause = pause;
    with_armed_hooks([&](ArmedHooks &a) {
        a.reg_target = target, a.reg_expected = expected, a.reg_gate = gate;
    });
}

inline void arm_retire_watch(uint64_t watch_reg_addr, PauseGate *gate) {
    with_armed_hooks([&](ArmedHooks &a) {
        a.retire_watch_addr = watch_reg_addr, a.retire_gate = gate;
    });
}

inline void arm_config_pause(PauseGate *gate, bool pause = true) {
    gate->pause = pause;
    with_armed_hooks([&](ArmedHooks &a) {
        a.config_gate = gate;
    });
}

inline void arm_sys_cnt(int32_t tid, int32_t skip_calls, PauseGate *gate, bool pause = false) {
    gate->pause = pause;
    with_armed_hooks([&](ArmedHooks &a) {
        a.sys_cnt_tid = tid, a.sys_cnt_skip = skip_calls, a.sys_cnt_gate = gate;
    });
}

inline int32_t retire_count_for(uint64_t reg_addr) {
    std::lock_guard<std::mutex> lock(g_hooks.mu);
    const auto it = g_hooks.retire_counts.find(reg_addr);
    return it == g_hooks.retire_counts.end() ? 0 : it->second;
}

inline thread_local int32_t *affinity_cell = nullptr;

inline int32_t read_raw_affinity_thread_idx() { return affinity_cell ? *affinity_cell : -1; }

inline void trigger_pause_gate(PauseGate *gate) {
    if (gate == nullptr) return;
    gate->mark_entered();
    if (gate->pause) gate->release.wait();
}

inline void check_log_pause_hook(const char *fmt, va_list ap) {
    if (fmt == nullptr) return;
    char formatted[512];
    va_list copy;
    va_copy(copy, ap);
    std::vsnprintf(formatted, sizeof(formatted), fmt, copy);
    va_end(copy);

    const int32_t tid = read_raw_affinity_thread_idx();
    PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        if (g_hooks.log_gate != nullptr && g_hooks.log_pattern != nullptr &&
            std::strstr(formatted, g_hooks.log_pattern) != nullptr && (g_hooks.log_tid < 0 || tid == g_hooks.log_tid)) {
            gate = g_hooks.log_gate;
            g_hooks.log_gate = nullptr;
        }
    }
    trigger_pause_gate(gate);
}

inline void log_vprint(FILE *stream, const char *tag, bool check_hook, const char *func, const char *fmt, va_list ap) {
    if (check_hook) {
        check_log_pause_hook(fmt, ap);
    }
    if (stream != nullptr) {
        std::fprintf(stream, "[%s] %s: ", tag, func != nullptr ? func : "");
        std::vfprintf(stream, fmt != nullptr ? fmt : "", ap);
        std::fprintf(stream, "\n");
    }
}

inline void spin_wait_hook() {
    const int32_t tid = read_raw_affinity_thread_idx();
    const std::thread::id self = std::this_thread::get_id();
    PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        const bool tid_ok = (g_hooks.spin_tid < 0) || (tid == g_hooks.spin_tid);
        const bool thr_ok = !g_hooks.spin_thread.has_value() || (self == *g_hooks.spin_thread);
        if (g_hooks.spin_gate != nullptr && tid_ok && thr_ok) {
            gate = g_hooks.spin_gate;
            g_hooks.spin_gate = nullptr;
        }
    }
    trigger_pause_gate(gate);
}

}  // namespace head_init_test_hooks

// Route SPIN_WAIT_HINT() inside the directly-included executor TU without linker wrap flags.
#undef SPIN_WAIT_HINT
#define SPIN_WAIT_HINT()                        \
    do {                                        \
        head_init_test_hooks::spin_wait_hook(); \
        sched_yield();                          \
    } while (0)

extern "C" {

int unified_log_host_span_enabled() { return 0; }
void unified_log_host_span(const struct SimplerHostSpan *) {}
struct SimplerHostTraceState *unified_log_host_trace_state() { return nullptr; }
uint64_t unified_log_host_trace_allocate_inv() { return 0; }

int platform_aicpu_affinity_bind_thread(int32_t *cell) {
    head_init_test_hooks::affinity_cell = cell;
    return 0;
}

#define HEAD_INIT_DEFINE_LOG_STUB(fn, stream, tag, check)                      \
    void fn(const char *func, const char *fmt, ...) {                          \
        va_list args;                                                          \
        va_start(args, fmt);                                                   \
        head_init_test_hooks::log_vprint(stream, tag, check, func, fmt, args); \
        va_end(args);                                                          \
    }
HEAD_INIT_DEFINE_LOG_STUB(unified_log_error, stderr, "ERROR", true)
HEAD_INIT_DEFINE_LOG_STUB(unified_log_warn, stderr, "WARN", true)
HEAD_INIT_DEFINE_LOG_STUB(unified_log_timing, stderr, "TIMING", false)
HEAD_INIT_DEFINE_LOG_STUB(unified_log_info, stdout, "INFO", true)
HEAD_INIT_DEFINE_LOG_STUB(unified_log_debug, nullptr, "DEBUG", true)
#undef HEAD_INIT_DEFINE_LOG_STUB

}  // extern "C"

int32_t platform_aicpu_affinity_thread_idx() { return head_init_test_hooks::read_raw_affinity_thread_idx(); }

void platform_aicpu_affinity_set_thread_idx(int32_t idx) {
    ASSERT_NE(head_init_test_hooks::affinity_cell, nullptr);
    *head_init_test_hooks::affinity_cell = idx;
    if (idx >= 0 && idx < 32) {
        head_init_test_hooks::g_hooks.entered_run_mask.fetch_or(
            1U << static_cast<uint32_t>(idx), std::memory_order_release
        );
    }
    head_init_test_hooks::PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
        if (head_init_test_hooks::g_hooks.affinity_set_gate != nullptr &&
            idx == head_init_test_hooks::g_hooks.affinity_set_tid) {
            gate = head_init_test_hooks::g_hooks.affinity_set_gate;
            head_init_test_hooks::g_hooks.affinity_set_gate = nullptr;
        }
    }
    if (gate != nullptr) gate->mark_entered();
}

#include "aicpu/aicpu_executor.cpp"  // NOLINT(bugprone-suspicious-include)

class SchedulerContextTestPeer {
public:
#if SIMPLER_DFX
    static uint32_t physical_core_id(const SchedulerContext &ctx, int32_t core) { return ctx.physical_core_ids_[core]; }
#endif
    static bool is_core_retirement_ready(const SchedulerContext &ctx, int32_t core) {
        return (__atomic_load_n(&ctx.core_exec_states_[core].retirement_state, __ATOMIC_ACQUIRE) &
                SchedulerContext::RETIREMENT_READY) != 0;
    }
    static StallClassification classify_stall_reason(
        const SchedulerContext &ctx, int32_t thread_idx, int32_t idle_iterations, int32_t last_progress_count
    ) {
        return ctx.classify_stall_reason(thread_idx, idle_iterations, last_progress_count);
    }
    static void
    log_stall_diagnostics(SchedulerContext &ctx, int32_t thread_idx, int32_t idle_iterations, StallDumpReport report) {
        ctx.log_stall_diagnostics(thread_idx, idle_iterations, report);
    }
    static void set_handshake_failed(SchedulerContext &ctx, bool failed) {
        ctx.handshake_failed_.store(failed, std::memory_order_release);
    }
    static void emergency_shutdown(SchedulerContext &ctx, Runtime *runtime, int32_t thread_idx) {
        ctx.emergency_shutdown(runtime, thread_idx);
    }
};

namespace head_init_test_hooks {

struct AlignedBuffer {
    uint8_t *ptr{nullptr};
    AlignedBuffer() = default;
    ~AlignedBuffer() { reset(); }
    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;
    void allocate(size_t bytes) {
        reset();
        const size_t rounded = (bytes == 0) ? 64 : ((bytes + 63) / 64 * 64);
        ptr = static_cast<uint8_t *>(std::aligned_alloc(64, rounded));
        if (ptr == nullptr) std::abort();
        std::memset(ptr, 0, rounded);
    }
    void reset() {
        std::free(ptr);
        ptr = nullptr;
    }
    uint8_t *data() { return ptr; }
};

inline OrchestrationConfig mock_config_func(const ChipTaskArgs & /*orch_args*/) {
    g_hooks.observed_hs_setup_done.store(
        g_aicpu_executor.hs_setup_done_.load(std::memory_order_acquire), std::memory_order_release
    );
    g_hooks.config_calls.fetch_add(1, std::memory_order_acq_rel);
    PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        gate = g_hooks.config_gate;
        g_hooks.config_gate = nullptr;
    }
    trigger_pause_gate(gate);
    OrchestrationConfig cfg{};
    cfg.expected_arg_count = g_hooks.expected_arg_count.load(std::memory_order_acquire);
    return cfg;
}

inline void mock_bind_func(RuntimeContext *ctx) {
    if (ctx == nullptr) {
        g_hooks.unbind_calls.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    g_hooks.bind_calls.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lock(g_hooks.mu);
    if (g_hooks.abort_on_bind) g_aicpu_executor.init_failed_.store(true, std::memory_order_release);
}

inline void mock_orch_func(const ChipTaskArgs & /*orch_args*/) {
    g_hooks.func_calls.fetch_add(1, std::memory_order_acq_rel);
    std::function<void()> body;
    {
        std::lock_guard<std::mutex> lock(g_hooks.mu);
        body = g_hooks.on_func_body;
    }
    if (body) body();
}

struct AffinityThreadGuard {
    int32_t idx;
    explicit AffinityThreadGuard(int32_t index) :
        idx(index) {
        platform_aicpu_affinity_bind_thread(&idx);
    }
    ~AffinityThreadGuard() { platform_aicpu_affinity_bind_thread(nullptr); }
    AffinityThreadGuard(const AffinityThreadGuard &) = delete;
    AffinityThreadGuard &operator=(const AffinityThreadGuard &) = delete;
};

struct RegFixture {
    // Cover the full per-core MMIO offset span (DATA_MAIN_BASE=0xA0, COND=0x4C8, PMU_CNT7_IDX=0x129C).
    static constexpr size_t kStrideU32 = 0x1400 / sizeof(uint32_t);
    std::vector<uint64_t> reg_addrs;
    std::vector<uint32_t> backing;

    explicit RegFixture(int32_t count = PLATFORM_MAX_CORES) :
        reg_addrs(static_cast<size_t>(count), 0),
        backing(static_cast<size_t>(count) * kStrideU32, 0) {
        for (int32_t i = 0; i < count; ++i) {
            reg_addrs[static_cast<size_t>(i)] =
                reinterpret_cast<uint64_t>(&backing[static_cast<size_t>(i) * kStrideU32]);
        }
    }
};

struct PrebuiltArenaFixture {
    DeviceArena arena;
    DeviceArena sm_arena;
    RuntimeArenaLayout layout{};
    AlignedBuffer heap;
    void *sm{nullptr};

    void init() {
        ArenaSizingKey key{};
        uint64_t total_heap = 0;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            key.task_window_sizes[r] = 64ULL << r;
            key.heap_sizes[r] = 4096ULL * (r + 1);
            key.dep_pool_capacities[r] = 128 << r;
            total_heap += key.heap_sizes[r];
        }
        layout = runtime_reserve_layout(arena, key.task_window_sizes, key.heap_sizes, key.dep_pool_capacities);
        ASSERT_TRUE(build_prepared_run_layout(layout.sizing, layout.prepared));
        ASSERT_NE(arena.commit(DeviceArena::kDefaultBaseAlign), nullptr);
        const size_t sm_off = sm_arena.reserve(layout.prepared.sm_bytes, CHIP_ALIGN_SIZE);
        ASSERT_NE(sm_arena.commit(), nullptr);
        sm = sm_arena.region_ptr(sm_off);
        std::memset(sm, 0, layout.prepared.sm_bytes);
        heap.allocate(total_heap);
        ASSERT_EQ(
            runtime_create_instance(
                RuntimeInstanceArgs{
                    reinterpret_cast<uint64_t>(arena.base()), reinterpret_cast<uint64_t>(sm),
                    reinterpret_cast<uint64_t>(heap.data()), layout
                }
            ),
            0
        );
    }
};

#if SIMPLER_DFX
struct SwimlaneTestFixture {
    static constexpr uint64_t kRecordingKey = 0x123456789abcdef0ULL;
    std::unique_ptr<DfxExecutionEndQueue> end_queue;
    AlignedBuffer cs_buf;
    std::vector<ChipSwimlaneRunTerminal> term_bank;
    std::vector<uint64_t> rotation_table;
    std::vector<ChipSwimlaneAicpuTaskBuffer> aicpu_bufs;
    std::vector<ChipSwimlaneAicoreTaskBuffer> aicore_bufs;
    std::vector<ChipSwimlaneAicpuSchedPhaseBuffer> sched_phase_bufs;
    std::vector<ChipSwimlaneAicpuOrchPhaseBuffer> orch_phase_bufs;

    template <typename PoolT, typename BufT>
    static void init_single_slot(PoolT *pool, BufT &buf) {
        pool->free_queue.head = 0;
        pool->free_queue.tail = 1;
        pool->free_queue.buffer_ptrs[0] = reinterpret_cast<uint64_t>(&buf);
    }

    void init(int32_t workers) {
        end_queue = std::make_unique<DfxExecutionEndQueue>();
        std::memset(end_queue.get(), 0, sizeof(DfxExecutionEndQueue));
        ASSERT_EQ(
            configure_dfx_execution_aicpu(
                reinterpret_cast<uint64_t>(end_queue.get()), kRecordingKey,
                dfx_feature_bit(DfxExecutionFeature::ChipSwimlane)
            ),
            0
        );
        cs_buf.allocate(calc_perf_data_size_with_phases());
        term_bank.assign(PLATFORM_RUN_TERMINAL_PRODUCERS, ChipSwimlaneRunTerminal{});
        rotation_table.assign(static_cast<size_t>(workers), 0);
        aicpu_bufs.assign(static_cast<size_t>(workers), ChipSwimlaneAicpuTaskBuffer{});
        aicore_bufs.assign(static_cast<size_t>(workers), ChipSwimlaneAicoreTaskBuffer{});
        sched_phase_bufs.assign(PLATFORM_MAX_AICPU_THREADS, ChipSwimlaneAicpuSchedPhaseBuffer{});
        orch_phase_bufs.assign(PLATFORM_MAX_AICPU_THREADS, ChipSwimlaneAicpuOrchPhaseBuffer{});

        for (int32_t c = 0; c < workers; ++c) {
            init_single_slot(get_perf_buffer_state(cs_buf.data(), c), aicpu_bufs[static_cast<size_t>(c)]);
            init_single_slot(get_aicore_buffer_state(cs_buf.data(), c), aicore_bufs[static_cast<size_t>(c)]);
        }
        for (int t = 0; t < PLATFORM_MAX_AICPU_THREADS; ++t) {
            init_single_slot(get_sched_phase_buffer_state(cs_buf.data(), t), sched_phase_bufs[static_cast<size_t>(t)]);
            init_single_slot(get_orch_phase_buffer_state(cs_buf.data(), t), orch_phase_bufs[static_cast<size_t>(t)]);
        }
        set_chip_swimlane_enabled(true);
        set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(cs_buf.data()));
        set_platform_chip_swimlane_run_terminal_bank(reinterpret_cast<uint64_t>(term_bank.data()));
        set_platform_chip_swimlane_aicore_rotation_table(reinterpret_cast<uint64_t>(rotation_table.data()));
    }
    ~SwimlaneTestFixture() { aicpu_finish_dfx_execution(0); }
};
#endif  // SIMPLER_DFX

inline void reset_observations() {
    disarm_test_hooks();
    g_hooks.retire_counts.clear();
    g_hooks.config_calls.store(0, std::memory_order_release);
    g_hooks.bind_calls.store(0, std::memory_order_release);
    g_hooks.unbind_calls.store(0, std::memory_order_release);
    g_hooks.func_calls.store(0, std::memory_order_release);
    g_hooks.observed_hs_setup_done.store(false, std::memory_order_release);
    g_hooks.entered_run_mask.store(0, std::memory_order_release);
    g_hooks.expected_arg_count.store(0, std::memory_order_release);
}

inline void reset_dfx_globals() {
    reset_observations();
    set_platform_regs(0);
    set_platform_phase_base(0);
    set_platform_pmu_reg_addrs(0);
    set_platform_chip_swimlane_base(0);
    set_platform_chip_swimlane_run_terminal_bank(0);
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_chip_swimlane_enabled(false);
    set_dump_args_enabled(false);
    set_platform_dump_base(0);
#if SIMPLER_DFX
    set_pmu_enabled(false);
    set_platform_pmu_base(0);
    set_scope_stats_enabled(false);
    set_dep_gen_enabled(false);
    aicpu_finish_dfx_execution(0);
#endif
}

inline int noop_close_so(void * /*handle*/) { return 0; }

struct SetupOpts {
    int32_t pending_core{-1};
    int32_t nthreads{3};
    int32_t workers{kWorkers};
    bool serial_orch_sched{false};
    bool use_prebuilt{true};
    bool register_orch{true};
    bool with_bind{false};
    uint32_t chip_swimlane_level{0};
};

struct ExecutorRunFixture {
    std::unique_ptr<RuntimeSharedState> shared;
    RegFixture regs;
    DeviceArena sm_arena;
    PrebuiltArenaFixture prebuilt;
    Runtime runtime;
    std::vector<uint8_t> callable_bytes;
    uint64_t callable_addrs[1]{};
    bool has_orch{false};
    int32_t pending_core{-1};

    explicit ExecutorRunFixture(int32_t reg_count = PLATFORM_MAX_CORES) :
        shared(std::make_unique<RuntimeSharedState>()),
        regs(reg_count) {
        reset_dfx_globals();
    }

    void setup(const SetupOpts &opts = {}) {
        std::memset(shared.get(), 0, sizeof(*shared));
        pending_core = opts.pending_core;
        const int32_t total_aic = opts.workers / 3;
        for (int32_t i = 0; i < opts.workers; ++i) {
            shared->workers[i].physical_core_id = static_cast<uint32_t>(i);
            shared->workers[i].core_type = (i < total_aic) ? CoreType::AIC : CoreType::AIV;
            const uint32_t ready = (i == pending_core) ? 0U : 1U;
            __atomic_store_n(&shared->workers[i].aicore_done, ready, __ATOMIC_RELEASE);
        }
        set_platform_regs(reinterpret_cast<uint64_t>(regs.reg_addrs.data()));
        void *sm_ptr = nullptr;
        if (opts.use_prebuilt) {
            if (prebuilt.sm == nullptr) prebuilt.init();
            sm_ptr = prebuilt.sm;
        } else {
            const size_t off = sm_arena.reserve(sizeof(SharedMemoryHeader), CHIP_ALIGN_SIZE);
            ASSERT_NE(sm_arena.commit(), nullptr);
            sm_ptr = sm_arena.region_ptr(off);
            std::memset(sm_ptr, 0, sizeof(SharedMemoryHeader));
        }
        runtime.dev.aicpu_thread_num = opts.nthreads;
        runtime.dev.worker_count = opts.workers;
        runtime.dev.serial_orch_sched = opts.serial_orch_sched;
        runtime.dev.shared_state_addr = reinterpret_cast<uint64_t>(shared.get());
        runtime.dev.chip_swimlane_level = opts.chip_swimlane_level;
        runtime.set_gm_sm_ptr(sm_ptr);
        runtime.set_active_callable_id(0);
        if (opts.use_prebuilt) {
            runtime.set_prebuilt_arena(prebuilt.arena.base(), prebuilt.layout.offsets.off_runtime);
        }
        if (opts.register_orch) {
            has_orch = true;
            callable_bytes = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0, 16);
            auto *callable = reinterpret_cast<CoreCallable *>(callable_bytes.data());
            callable->set_resolved_addr(0x1000);
            callable_addrs[0] = reinterpret_cast<uint64_t>(callable);
            runtime.dev.callable_table_addr_ = reinterpret_cast<uint64_t>(callable_addrs);
            runtime.dev.callable_table_len_ = 1;
            auto &entry = g_aicpu_executor.orch_so_table_[0];
            entry = {};
            entry.handle = reinterpret_cast<void *>(0x1);
            entry.in_use = true;
            entry.func = mock_orch_func;
            entry.config_func = mock_config_func;
            if (opts.with_bind) {
                entry.bind = mock_bind_func;
            }
        }
    }

    void setup_with_bind(int32_t pending = -1) {
        SetupOpts opts;
        opts.pending_core = pending;
        opts.with_bind = true;
        setup(opts);
    }

    int32_t init_peer(int32_t tid) {
        AffinityThreadGuard bind(tid);
        return g_aicpu_executor.init(&runtime);
    }

    int32_t execute_peer(int32_t tid) {
        AffinityThreadGuard bind(tid);
        return aicpu_execute(&runtime);
    }

    void report_ready(int32_t core) { __atomic_store_n(&shared->workers[core].aicore_done, 1U, __ATOMIC_RELEASE); }

    void expect_retired(std::initializer_list<int32_t> cores) const {
        for (int32_t core : cores)
            EXPECT_EQ(retire_count_for(regs.reg_addrs[core]), 1) << "core " << core;
    }

    void cleanup_callables() {
        EXPECT_EQ(rt, nullptr);
        EXPECT_EQ(g_aicpu_executor.release_callables(noop_close_so), 0);
        has_orch = false;
    }

    ~ExecutorRunFixture() {
        if (has_orch) g_aicpu_executor.orch_so_table_[0] = OrchSoEntry{};
        g_aicpu_executor.deinit(&runtime);
        reset_dfx_globals();
    }
};

// Declare after the gates and callback captures. On an early assertion, release
// blocked peers before the futures join and before any captured state expires.
class PeerRun {
public:
    explicit PeerRun(ExecutorRunFixture &fixture, std::initializer_list<PauseGate *> pauses = {}) :
        fix_(fixture),
        pauses_(pauses),
        pending_core_(fixture.pending_core),
        starts_(fixture.runtime.dev.aicpu_thread_num) {}

    ~PeerRun() { release_and_join(); }

    template <typename Fn>
    void launch(Fn run, std::initializer_list<int32_t> delayed = {}) {
        const int32_t count = static_cast<int32_t>(starts_.size());
        results_.reserve(count);
        for (int32_t tid = 0; tid < count; ++tid) {
            if (std::find(delayed.begin(), delayed.end(), tid) == delayed.end()) start(tid);
            results_.push_back(std::async(std::launch::async, [run, tid, start = starts_[tid].release] {
                start.wait();
                return run(tid);
            }));
        }
    }

    void init_schedulers() {
        starts_.pop_back();  // Only the two scheduler peers run init().
        launch([this](int32_t tid) {
            return fix_.init_peer(tid);
        });
    }

    void execute(std::initializer_list<int32_t> delayed = {}) {
        launch(
            [this](int32_t tid) {
                return fix_.execute_peer(tid);
            },
            delayed
        );
    }

    void start(int32_t tid) { starts_.at(tid).signal(); }
    size_t size() const { return results_.size(); }
    std::future<int32_t> &operator[](size_t tid) { return results_.at(tid); }

    void expect(std::initializer_list<int32_t> expected) {
        ASSERT_EQ(results_.size(), expected.size());
        size_t tid = 0;
        for (int32_t rc : expected) {
            auto &result = results_[tid];
            if (result.wait_for(kWaitLimit) != std::future_status::ready) {
                release_and_join();
                FAIL() << "Timed out waiting for peer " << tid;
            }
            EXPECT_EQ(result.get(), rc) << "peer " << tid;
            ++tid;
        }
    }

private:
    void release_and_join() {
        disarm_test_hooks();
        for (auto *gate : pauses_)
            gate->signal();
        for (auto &gate : starts_)
            gate.signal();
        if (pending_core_ >= 0) fix_.report_ready(pending_core_);
        for (auto &peer : results_) {
            if (peer.valid()) peer.wait();
        }
    }

    ExecutorRunFixture &fix_;
    std::vector<PauseGate *> pauses_;
    int32_t pending_core_;
    std::vector<PauseGate> starts_;
    std::vector<std::future<int32_t>> results_;
};

}  // namespace head_init_test_hooks

volatile uint32_t *get_reg_ptr(uint64_t reg_base_addr, RegId reg) {
    return reinterpret_cast<volatile uint32_t *>(reg_base_addr + reg_offset(reg));
}

uint32_t reg_load_acquire(const volatile uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

void reg_store_release(volatile uint32_t *p, uint32_t v) {
    head_init_test_hooks::PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
        auto &h = head_init_test_hooks::g_hooks;
        if (h.reg_gate != nullptr && p == h.reg_target && v == h.reg_expected) {
            gate = h.reg_gate;
            h.reg_gate = nullptr;
        }
    }
    head_init_test_hooks::trigger_pause_gate(gate);
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

uint64_t inner_get_deinit_timeout_ticks() { return 10ULL * PLATFORM_PROF_SYS_CNT_FREQ; }

uint64_t get_sys_cnt_aicpu() {
    head_init_test_hooks::PauseGate *gate = nullptr;
    {
        const int32_t tid = head_init_test_hooks::read_raw_affinity_thread_idx();
        std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
        auto &h = head_init_test_hooks::g_hooks;
        if (h.sys_cnt_gate != nullptr && tid == h.sys_cnt_tid) {
            if (h.sys_cnt_skip > 0) {
                --h.sys_cnt_skip;
            } else {
                gate = h.sys_cnt_gate;
                h.sys_cnt_gate = nullptr;
            }
        }
    }
    head_init_test_hooks::trigger_pause_gate(gate);
    const auto now = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    constexpr uint64_t kNsPerSec = std::nano::den;
    const uint64_t seconds = elapsed_ns / kNsPerSec;
    const uint64_t remaining_ns = elapsed_ns % kNsPerSec;
    return seconds * PLATFORM_PROF_SYS_CNT_FREQ + (remaining_ns * PLATFORM_PROF_SYS_CNT_FREQ) / kNsPerSec;
}

void set_platform_regs(uint64_t regs) { head_init_test_hooks::g_hooks.platform_regs = regs; }
uint64_t get_platform_regs() { return head_init_test_hooks::g_hooks.platform_regs; }
void set_platform_pmu_reg_addrs(uint64_t pmu_regs) { head_init_test_hooks::g_hooks.pmu_reg_addrs = pmu_regs; }
uint64_t get_platform_pmu_reg_addrs() { return head_init_test_hooks::g_hooks.pmu_reg_addrs; }

uint64_t read_reg(uint64_t /*reg_base_addr*/, RegId reg) { return (reg == RegId::COND) ? AICORE_IDLE_VALUE : 0ULL; }

void platform_init_aicore_regs(uint64_t /*reg_addr*/) {}
uint64_t platform_aicore_exit_deadline() { return UINT64_MAX; }

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t /*deadline*/, bool *released, AicoreExitReadiness readiness
) {
    if (released != nullptr) {
        const size_t reportable = count < PLATFORM_MAX_CORES ? count : PLATFORM_MAX_CORES;
        for (size_t i = 0; i < reportable; ++i)
            released[i] = false;
    }
    if (count == 0 || targets == nullptr) return 0;
    if (count > PLATFORM_MAX_CORES) return -1;

    bool done[PLATFORM_MAX_CORES]{};
    size_t remaining = count;
    const auto poll_limit = std::chrono::steady_clock::now() + head_init_test_hooks::kWaitLimit;
    while (remaining > 0) {
        for (size_t i = 0; i < count; ++i) {
            if (done[i]) continue;
            if (readiness.ready != nullptr && !readiness.ready(readiness.context, i)) {
                head_init_test_hooks::PauseGate *gate = nullptr;
                {
                    std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
                    auto &h = head_init_test_hooks::g_hooks;
                    if (targets[i].reg_addr == h.retire_watch_addr) {
                        if (h.retire_gate != nullptr) {
                            gate = h.retire_gate;
                            h.retire_gate = nullptr;
                        }
                    }
                }
                if (gate != nullptr) gate->mark_entered();
                continue;
            }
            write_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE, AICORE_EXIT_SIGNAL);
            done[i] = true;
            --remaining;
            if (released != nullptr) released[i] = true;
            std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
            ++head_init_test_hooks::g_hooks.retire_counts[targets[i].reg_addr];
        }
        if (remaining == 0 || std::chrono::steady_clock::now() >= poll_limit) break;
        std::this_thread::yield();
    }
    return remaining == 0 ? 0 : -1;
}

uint32_t platform_get_physical_cores_count() {
    head_init_test_hooks::PauseGate *gate = nullptr;
    {
        std::lock_guard<std::mutex> lock(head_init_test_hooks::g_hooks.mu);
        if (head_init_test_hooks::g_hooks.handshake_gate != nullptr &&
            head_init_test_hooks::read_raw_affinity_thread_idx() == head_init_test_hooks::g_hooks.handshake_tid) {
            gate = head_init_test_hooks::g_hooks.handshake_gate;
            head_init_test_hooks::g_hooks.handshake_gate = nullptr;
        }
    }
    if (gate != nullptr) gate->mark_entered();
    return PLATFORM_MAX_CORES;
}

int bind_orchestration_host_log_state(void * /*handle*/, const char ** /*error*/) { return 0; }
