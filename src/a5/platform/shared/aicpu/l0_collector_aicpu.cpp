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
 * @file l0_collector_aicpu.cpp
 * @brief AICPU-side Core Swimlane hardware capture on A5
 *
 * Configures sampler registers and snapshots the final cursors after every
 * AICore has acknowledged retirement. Retained sessions keep sampling between runs.
 */

#include <array>
#include <atomic>
#include <cstdint>

#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/platform_regs.h"
#include "common/l0_profiling.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/unified_log.h"

struct L0LiveCapture {
    const uint64_t *regs{nullptr};
    const uint64_t *buffers{nullptr};
    L0CoreRegSnapshot *initial{nullptr};
    L0CoreEndSnapshot *end_snapshots{nullptr};
    L0DataHeader *dfx{nullptr};
    uint64_t execution_sequence{0};
    uint32_t core_count{0};
    uint32_t ring_len{0};
    uint32_t ring_capacity{0};
};
static L0LiveCapture g_l0_live;
// Configuration publishes the capture; cancellation or the terminal snapshot consumes it.
static std::atomic<bool> g_l0_live_enabled{false};
// The previous slot may already belong to the host writer when the successor
// starts. Keep only its stop proof and unavailable-core map in resident storage.
static std::atomic<bool> g_l0_reuse_ready{false};
static std::array<bool, PLATFORM_MAX_CORES> g_l0_unavailable{};

// Run metadata belongs to an output slot and may be reused by the host.
// Only this compact layout survives slot publication and L0-disabled runs.
struct ContinuousL0Session {
    const uint64_t *regs{nullptr};
    uint32_t count{0};
    uint32_t len{0};
    uint32_t capacity{0};
    uint64_t sequence{0};
    bool verified{false};
    std::array<uint64_t, PLATFORM_MAX_CORES> bases{};  // zero for unavailable or unverified
};
static ContinuousL0Session g_continuous;
static std::atomic<bool> g_continuous_retired{false};

static bool sample_l0_cursor(uint64_t reg, uint32_t *wptr, uint32_t *samp_wrt) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        const uint32_t before = static_cast<uint32_t>(read_reg(reg, RegId::L0_SAMP_WRT));
        const uint32_t pointer = static_cast<uint32_t>(read_reg(reg, RegId::L0_WPTR));
        const uint32_t after = static_cast<uint32_t>(read_reg(reg, RegId::L0_SAMP_WRT));
        if (before == after) {
            *wptr = pointer;
            *samp_wrt = after;
            return true;
        }
    }
    return false;
}

extern "C" bool is_l0_swimlane_enabled() { return g_l0_live_enabled.load(std::memory_order_acquire); }

void l0_live_capture_note_core_type(uint32_t physical_core_id, bool is_aic) {
    if (!g_l0_live_enabled.load(std::memory_order_acquire)) return;
    const auto &live = g_l0_live;
    if (live.dfx == nullptr || physical_core_id >= live.core_count) return;
    l0_dfx_state(live.dfx, physical_core_id)->core_type = is_aic ? L0_DFX_CORE_TYPE_AIC : L0_DFX_CORE_TYPE_AIV;
}

static int redirect_live_l0_capture(const L0ConfigArgs &next) {
    auto &session = g_continuous;
    const bool retired = g_continuous_retired.load(std::memory_order_acquire);
    if (!retired || !session.verified || next.execution_sequence <= session.sequence ||
        next.reg_addr_table != reinterpret_cast<uint64_t>(session.regs) || next.core_count != session.count ||
        next.buffer_len != session.len || next.buffer_capacity != session.capacity) {
        LOG_ERROR(
            "Core Swimlane handoff rejected: sequence=%llu->%llu retired=%u verified=%u same_reg_table=%u cores=%u->%u "
            "ring_len=%u->%u capacity=%u->%u",
            static_cast<unsigned long long>(session.sequence), static_cast<unsigned long long>(next.execution_sequence),
            unsigned(retired), unsigned(session.verified),
            unsigned(next.reg_addr_table == reinterpret_cast<uint64_t>(session.regs)), session.count, next.core_count,
            session.len, next.buffer_len, session.capacity, next.buffer_capacity
        );
        return -1;
    }
    const auto *buffers = reinterpret_cast<const uint64_t *>(next.gm_addr_table);
    auto *initial = reinterpret_cast<L0CoreRegSnapshot *>(next.snapshots);
    auto *ends = reinterpret_cast<L0CoreEndSnapshot *>(next.end_snapshots);
    auto *dfx = reinterpret_cast<L0DataHeader *>(next.dfx_shm);

    // Validate every pair before the first store. A single 32-bit change can
    // address only owned GM even if the sampler writes during the switch.
    for (uint32_t core = 0; core < session.count; ++core) {
        const uint64_t old_base = session.bases[core];
        if (old_base == 0) continue;
        const uint64_t new_base = buffers[core];
        const uint64_t changed = old_base ^ new_base;
        if (new_base == 0 || std::max(old_base, new_base) - std::min(old_base, new_base) < session.capacity ||
            ((changed >> 32) != 0 && static_cast<uint32_t>(changed) != 0)) {
            LOG_ERROR(
                "Core Swimlane handoff rejected: sequence=%llu core=%u old_base=%llx new_base=%llx capacity=%u",
                static_cast<unsigned long long>(next.execution_sequence), core,
                static_cast<unsigned long long>(old_base), static_cast<unsigned long long>(new_base), session.capacity
            );
            return -1;
        }
    }
    g_continuous_retired.store(false, std::memory_order_relaxed);
    for (uint32_t core = 0; core < session.count; ++core) {
        auto &start = initial[core];
        start = {};
        auto *state = l0_dfx_state(dfx, core);
        state->run_retired = 0;
        state->producer_stopped = 0;
        state->core_type = L0_DFX_CORE_TYPE_UNKNOWN;
        state->capture_error = L0_DFX_CAPTURE_OK;
        const uint64_t old_base = session.bases[core];
        const uint64_t base = buffers[core];
        if (old_base == 0) {
            start.preflight_status = L0_DFX_PREFLIGHT_KNOWN_UNAVAILABLE;
            continue;
        }
        if ((base >> 32) != (old_base >> 32)) write_reg(session.regs[core], RegId::L0_BASE_HI, base >> 32);
        else write_reg(session.regs[core], RegId::L0_BASE_LO, static_cast<uint32_t>(base));
        session.bases[core] = base;
        start.requested_base = base;
        start.preflight_status = L0_DFX_PREFLIGHT_LIVE_HANDOFF;
    }
    wmb();
    session.sequence = next.execution_sequence;
    g_l0_live = {
        session.regs,        buffers, initial, ends, dfx, next.execution_sequence, next.core_count, next.buffer_len,
        next.buffer_capacity
    };
    g_l0_live_enabled.store(true, std::memory_order_release);
    return 0;
}

// The session can arm the sampler before AICore launch. Only the native
// execution entry is allowed to lease the ring and publish its sequence.
static uint32_t g_live_slot = L0_EXECUTION_SLOT_COUNT;
static L0ExecutionControl *g_resident_control{};

static bool valid_control(L0ExecutionControl &control) {
    cache_invalidate_range(&control, offsetof(L0ExecutionControl, credits));
    rmb();
    return control.slot_count == (control.continuous ? L0_EXECUTION_SLOT_COUNT : 1u);
}

static bool prepare_config(L0ConfigArgs &config, uint32_t mode, uint64_t sequence) {
    auto *header = reinterpret_cast<L0DataHeader *>(config.dfx_shm);
    if (header == nullptr || config.core_count == 0 || config.core_count > PLATFORM_MAX_CORES ||
        config.snapshots == 0 || config.end_snapshots == 0 || config.execution_sequence != 0)
        return false;

    config.execution_sequence = sequence;
    config.reuse_l0_layout = mode;
    header->config = config;
    auto *starts = reinterpret_cast<L0CoreRegSnapshot *>(config.snapshots);
    auto *ends = reinterpret_cast<L0CoreEndSnapshot *>(config.end_snapshots);
    for (uint32_t core = 0; core < config.core_count; ++core) {
        starts[core] = {};
        ends[core] = {};
    }
    return true;
}

static int warmup_l0_capture(uint64_t control_addr) {
    if (control_addr == 0 || g_resident_control != nullptr) return -1;
    auto &control = *reinterpret_cast<L0ExecutionControl *>(control_addr);
    if (!valid_control(control)) return -1;
    auto first = control.configs[0];
    if (!prepare_config(first, control.continuous ? L0_CONFIG_CONTINUOUS_FIRST : 0u, 0)) return -1;
    const int rc = configure_l0_capture(first);
    if (rc != 0) return rc;
    if (!g_l0_live_enabled.exchange(false, std::memory_order_acq_rel)) return -1;
    g_resident_control = &control;
    return 0;
}

int bind_core_swimlane_execution(uint64_t control_addr) {
    using namespace simpler::dfx::device_execution;
    if (control_addr == 0) return 0;
    constexpr auto feature = DfxExecutionFeature::CoreSwimlane;
    auto fail = [] {
        note_feature_status(DfxExecutionFeature::CoreSwimlane, -1);
        return -1;
    };
    const uint64_t execution = sequence();
    auto &control = *reinterpret_cast<L0ExecutionControl *>(control_addr);
    if (execution == 0 || !enabled(feature) || g_resident_control != &control || !valid_control(control)) return fail();
    const bool first = g_live_slot == L0_EXECUTION_SLOT_COUNT;
    const uint32_t index = first || !control.continuous ? 0 : 1u - g_live_slot;
    auto &credit = control.credits[index];
    cache_invalidate_range(const_cast<const uint64_t *>(&credit.device_lease_sequence), sizeof(uint64_t));
    rmb();
    const uint64_t previous = credit.device_lease_sequence;
    const uint64_t wait_start = get_sys_cnt_aicpu();
    do {
        cache_invalidate_range(const_cast<const uint64_t *>(&credit.host_release_sequence), sizeof(uint64_t));
        rmb();
        if (credit.host_release_sequence == previous) break;
        if (credit.host_release_sequence > previous ||
            get_sys_cnt_aicpu() - wait_start >= PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES) {
            return fail();
        }
        SPIN_WAIT_HINT();
    } while (true);

    auto config = control.configs[index];
    if (!first && !prepare_config(config, control.continuous ? L0_CONFIG_CONTINUOUS_NEXT : 1u, execution))
        return fail();
    if (first && (previous != 0 || g_l0_live.dfx != reinterpret_cast<const L0DataHeader *>(config.dfx_shm) ||
                  g_l0_live.execution_sequence != 0)) {
        return fail();
    }

    credit.device_lease_sequence = execution;
    wmb();
    cache_flush_range(const_cast<const uint64_t *>(&credit.device_lease_sequence), sizeof(uint64_t));
    set_feature_resource(feature, index + 1);
    g_live_slot = index;
    if (first) {
        g_l0_live.dfx->config.execution_sequence = execution;
        g_l0_live.execution_sequence = execution;
        if (control.continuous) g_continuous.sequence = execution;
        g_l0_live_enabled.store(true, std::memory_order_release);
        return 0;
    }

    const int rc = configure_l0_capture(config);
    note_feature_status(feature, rc);
    return rc;
}

void l0_live_capture_task_start(uint32_t core) {
    const auto &live = g_l0_live;
    if (!is_l0_swimlane_enabled() || core >= live.core_count) return;
    auto &start = live.initial[core];
    const bool continuous = g_continuous.regs != nullptr;
    if (continuous) {
        if (g_continuous.bases[core] == 0 || start.preflight_status != L0_DFX_PREFLIGHT_LIVE_HANDOFF) return;
    } else {
        if ((start.preflight_status != L0_DFX_PREFLIGHT_OK &&
             start.preflight_status != L0_DFX_PREFLIGHT_UNSTABLE_CURSOR) ||
            l0_slot_unavailable(start))
            return;
        if (start.observed_base != live.buffers[core] || start.observed_len != live.ring_len ||
            (start.observed_global_en & 1u) == 0) {
            start.preflight_status = L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED;
            return;
        }
    }
    const uint64_t reg = live.regs[core];
    start.initial_samp_wrt = static_cast<uint32_t>(read_reg(reg, RegId::L0_SAMP_WRT));
    start.initial_wptr = static_cast<uint32_t>(read_reg(reg, RegId::L0_WPTR));
    if (start.initial_wptr > live.ring_capacity) {
        start.preflight_status = L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED;
        return;
    }
    if (continuous) {
        const uint32_t guard = l0_readback_guard_offset(start.initial_wptr, live.ring_len);
        if (guard == UINT32_MAX) {
            start.preflight_status = L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED;
            return;
        }
        // A5 GM is coherent. Publish the guard before the first kernel can run.
        *reinterpret_cast<volatile uint32_t *>(g_continuous.bases[core] + guard) = L0_DFX_READBACK_GUARD;
        wmb();
    }
    start.initial_samp_wrt_after = static_cast<uint32_t>(read_reg(reg, RegId::L0_SAMP_WRT));
    start.preflight_status = L0_DFX_PREFLIGHT_LIVE_MEASURED;
    l0_dfx_state(live.dfx, core)->capture_error = L0_DFX_CAPTURE_OK;
}

static int stop_sampler_session(uint64_t ack_addr) {
    if (ack_addr == 0) return -1;
    if (g_continuous.regs == nullptr && g_resident_control && g_live_slot == L0_EXECUTION_SLOT_COUNT) {
        // A canceled first execution can leave a warmed single ring with no
        // native terminal snapshot to disable its sampler.
        g_l0_live_enabled.store(true, std::memory_order_release);
        simpler_aicpu_l0_snapshot();
        if (!g_l0_reuse_ready.load(std::memory_order_acquire)) return -1;
    }
    bool stopped = g_continuous.regs == nullptr || g_continuous.verified;
    for (uint32_t core = 0; g_continuous.regs && core < g_continuous.count; ++core) {
        if (g_continuous.bases[core] == 0) continue;
        const uint64_t reg = g_continuous.regs[core];
        write_reg(reg, RegId::L0_GLOBAL_EN, 0);
        if ((read_reg(reg, RegId::L0_GLOBAL_EN) & 1u) != 0) stopped = false;
    }
    wmb();
    if (!stopped) return -1;
    g_l0_live_enabled.store(false, std::memory_order_release);
    g_continuous_retired.store(false, std::memory_order_release);
    g_continuous.regs = nullptr;
    g_resident_control = nullptr;
    g_live_slot = L0_EXECUTION_SLOT_COUNT;
    *reinterpret_cast<volatile uint32_t *>(ack_addr) = 1;
    wmb();
    return 0;
}

int configure_l0_capture(const L0ConfigArgs &config) {
    if (config.reuse_l0_layout == L0_CONFIG_STOP_SESSION) return stop_sampler_session(config.dfx_shm);
    if (config.reuse_l0_layout == L0_CONFIG_WARMUP) return warmup_l0_capture(config.dfx_shm);
    if (config.reg_addr_table == 0 || config.gm_addr_table == 0 || config.snapshots == 0 || config.end_snapshots == 0 ||
        config.core_count == 0 || config.core_count > PLATFORM_MAX_CORES || config.buffer_len == 0 ||
        config.dfx_shm == 0 || config.buffer_capacity < config.buffer_len) {
        return -1;
    }
    auto *dfx = reinterpret_cast<L0DataHeader *>(config.dfx_shm);
    if (dfx->config.core_count != config.core_count) {
        return -1;
    }

    if (config.reuse_l0_layout == L0_CONFIG_CONTINUOUS_NEXT) return redirect_live_l0_capture(config);
    if (g_continuous.regs != nullptr || config.reuse_l0_layout > L0_CONFIG_CONTINUOUS_FIRST) return -1;
    const bool continuous = config.reuse_l0_layout == L0_CONFIG_CONTINUOUS_FIRST;
    const auto *regs = reinterpret_cast<const uint64_t *>(config.reg_addr_table);
    const bool reuse = config.reuse_l0_layout == 1;
    const bool previous_stopped = g_l0_reuse_ready.exchange(false, std::memory_order_acq_rel);
    if (reuse && (!previous_stopped || g_l0_live.regs != regs || g_l0_live.core_count != config.core_count)) return -1;
    g_l0_live_enabled.store(false, std::memory_order_release);
    const auto *buffers = reinterpret_cast<const uint64_t *>(config.gm_addr_table);
    auto *snapshots = reinterpret_cast<L0CoreRegSnapshot *>(config.snapshots);
    // Record inherited WPTR before configuring every addressable physical
    // sub-core. Values above buf_len are diagnostic, not a reason to omit the
    // base/len/global_en write; the host probes those GM buffers separately.
    // An invalid address table still rejects the whole configuration.
    bool invalid_address = false;
    for (uint32_t i = 0; i < config.core_count; ++i) {
        auto &snapshot = snapshots[i];
        if (reuse && g_l0_unavailable[i]) {
            snapshot.preflight_status = L0_DFX_PREFLIGHT_KNOWN_UNAVAILABLE;
            continue;
        }
        if (regs[i] == 0 || buffers[i] == 0) {
            snapshot.preflight_status = L0_DFX_PREFLIGHT_MISSING_ADDRESS;
            invalid_address = true;
            continue;
        }
        snapshot.pre_config_wptr = static_cast<uint32_t>(read_reg(regs[i], RegId::L0_WPTR));
        if (snapshot.pre_config_wptr > config.buffer_capacity) {
            snapshot.preflight_status = L0_DFX_PREFLIGHT_WPTR_OUT_OF_RANGE;
        }
    }
    if (invalid_address) {
        wmb();
        return continuous ? -1 : 0;
    }
    for (uint32_t i = 0; i < config.core_count; ++i) {
        if (snapshots[i].preflight_status == L0_DFX_PREFLIGHT_KNOWN_UNAVAILABLE) continue;
        const uint64_t reg = regs[i];
        const uint64_t buffer = buffers[i];
        write_reg(reg, RegId::L0_BASE_LO, static_cast<uint32_t>(buffer));
        write_reg(reg, RegId::L0_BASE_HI, static_cast<uint32_t>(buffer >> 32));
        write_reg(reg, RegId::L0_BUF_LEN, config.buffer_len);
        write_reg(reg, RegId::L0_GLITCH_FILTER, 10);
        write_reg(reg, RegId::L0_GLOBAL_EN, 1);

        L0CoreRegSnapshot &snapshot = snapshots[i];
        snapshot.requested_base = buffer;
        snapshot.observed_base = read_reg(reg, RegId::L0_BASE_LO) | (read_reg(reg, RegId::L0_BASE_HI) << 32);
        snapshot.observed_len = static_cast<uint32_t>(read_reg(reg, RegId::L0_BUF_LEN));
        snapshot.observed_global_en = static_cast<uint32_t>(read_reg(reg, RegId::L0_GLOBAL_EN));
        snapshot.observed_en = static_cast<uint32_t>(read_reg(reg, RegId::L0_EN));
        if (!sample_l0_cursor(reg, &snapshot.initial_wptr, &snapshot.initial_samp_wrt)) {
            snapshot.preflight_status = L0_DFX_PREFLIGHT_UNSTABLE_CURSOR;
        }
    }
    if (continuous) {
        g_continuous.regs = regs;
        g_continuous.count = config.core_count;
        g_continuous.len = config.buffer_len;
        g_continuous.capacity = config.buffer_capacity;
        g_continuous.sequence = config.execution_sequence;
        g_continuous.verified = true;
        g_continuous_retired.store(false, std::memory_order_relaxed);
        for (uint32_t core = 0; core < config.core_count; ++core) {
            auto &start = snapshots[core];
            g_continuous.bases[core] = 0;
            if (l0_slot_unavailable(start)) continue;
            if (start.observed_base != buffers[core] || start.observed_len != config.buffer_len ||
                (start.observed_global_en & 1u) == 0) {
                g_continuous.verified = false;
                start.preflight_status = L0_DFX_PREFLIGHT_LIVE_CURSOR_FAILED;
                continue;
            }
            g_continuous.bases[core] = buffers[core];
            start.preflight_status = L0_DFX_PREFLIGHT_LIVE_HANDOFF;
        }
    }
    for (uint32_t core = 0; core < config.core_count; ++core) {
        auto *state = l0_dfx_state(dfx, core);
        state->capture_error = snapshots[core].preflight_status == L0_DFX_PREFLIGHT_UNSTABLE_CURSOR ?
                                   L0_DFX_CAPTURE_RANGE_ERROR :
                                   L0_DFX_CAPTURE_OK;
        state->producer_stopped = 0;
        state->run_retired = 0;
        state->core_type = L0_DFX_CORE_TYPE_UNKNOWN;
    }
    g_l0_live = L0LiveCapture{
        regs,
        buffers,
        snapshots,
        reinterpret_cast<L0CoreEndSnapshot *>(config.end_snapshots),
        dfx,
        config.execution_sequence,
        config.core_count,
        config.buffer_len,
        config.buffer_capacity
    };
    g_l0_live_enabled.store(true, std::memory_order_release);
    wmb();
    return 0;
}

extern "C" void simpler_aicpu_l0_snapshot() {
    if (!g_l0_live_enabled.exchange(false, std::memory_order_acq_rel)) return;
    const auto live = g_l0_live;
    const auto *regs = live.regs;
    auto *out = live.end_snapshots;

    if (g_continuous.regs != nullptr) {
        // A retained run publishes its task window while the sampler continues writing.
        for (uint32_t core = 0; core < live.core_count; ++core) {
            auto *state = l0_dfx_state(live.dfx, core);
            auto &start = live.initial[core];
            auto &end = out[core];
            end = {};
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            if (l0_slot_unavailable(start)) end.reserved = L0_DFX_STATUS_UNAVAILABLE;
            else if (start.preflight_status == L0_DFX_PREFLIGHT_LIVE_HANDOFF &&
                     state->core_type == L0_DFX_CORE_TYPE_UNKNOWN) {
                // This physical slot did not participate in the invocation.
                start.initial_wptr = start.initial_samp_wrt = 0;
                end.reserved = L0_DFX_STATUS_STAGED;
            } else if (start.preflight_status == L0_DFX_PREFLIGHT_LIVE_MEASURED) {
                end.samp_wrt_before = static_cast<uint32_t>(read_reg(regs[core], RegId::L0_SAMP_WRT));
                end.wptr = static_cast<uint32_t>(read_reg(regs[core], RegId::L0_WPTR));
                end.samp_wrt = static_cast<uint32_t>(read_reg(regs[core], RegId::L0_SAMP_WRT));
                const auto range = l0_continuous_ring_range(start, end, live.ring_len, live.ring_capacity);
                if (range.trustworthy()) end.reserved = L0_DFX_STATUS_STAGED;
            }
            state->capture_error =
                end.reserved == L0_DFX_STATUS_UNTRUSTWORTHY ? L0_DFX_CAPTURE_RANGE_ERROR : L0_DFX_CAPTURE_OK;
            state->run_retired = 1;
        }
        wmb();
        g_continuous_retired.store(true, std::memory_order_release);
        simpler::dfx::device_execution::count_ready(DfxExecutionFeature::CoreSwimlane);
        return;
    }

    std::array<bool, PLATFORM_MAX_CORES> producer_stopped{};
    for (uint32_t core = 0; core < live.core_count; ++core) {
        if (l0_slot_unavailable(live.initial[core])) continue;
        const uint64_t reg = regs[core];
        auto &snapshot = out[core];
        snapshot.en = static_cast<uint32_t>(read_reg(reg, RegId::L0_EN));
        snapshot.global_en = static_cast<uint32_t>(read_reg(reg, RegId::L0_GLOBAL_EN));
        write_reg(reg, RegId::L0_GLOBAL_EN, 0);
        const bool stopped = (read_reg(reg, RegId::L0_GLOBAL_EN) & 1u) == 0;
        producer_stopped[core] = stopped;
        snapshot.observed_base = read_reg(reg, RegId::L0_BASE_LO) | (read_reg(reg, RegId::L0_BASE_HI) << 32);
        if (!stopped || !sample_l0_cursor(reg, &snapshot.wptr, &snapshot.samp_wrt)) snapshot.global_en = 0;
        snapshot.samp_wrt_before = snapshot.samp_wrt;  // Stable after GLOBAL_EN was cleared.
        snapshot.buffer_len = static_cast<uint32_t>(read_reg(reg, RegId::L0_BUF_LEN));
        snapshot.reserved = L0_DFX_STATUS_SKIPPED;
    }
    wmb();

    auto *dfx = live.dfx;
    auto *initial = live.initial;
    const auto *buffers = live.buffers;
    bool all_stopped = true;
    for (uint32_t core = 0; core < live.core_count; ++core) {
        auto &start = initial[core];
        auto &end = out[core];
        auto *state = l0_dfx_state(dfx, core);
        g_l0_unavailable[core] = l0_slot_unavailable(start);
        state->producer_stopped = producer_stopped[core] || g_l0_unavailable[core];
        if (!state->producer_stopped) all_stopped = false;
        if (g_l0_unavailable[core]) {
            end.reserved = L0_DFX_STATUS_UNAVAILABLE;
            continue;
        }
        if (buffers[core] == 0) {
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            continue;
        }
        if ((end.global_en & 1u) == 0) {
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            continue;
        }
        if (state->capture_error != L0_DFX_CAPTURE_OK) {
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            continue;
        }
        if (start.preflight_status == L0_DFX_PREFLIGHT_OK && state->core_type == L0_DFX_CORE_TYPE_UNKNOWN) {
            // No handshake and no business kernel on this physical core. Export an empty window.
            start.initial_wptr = end.wptr;
            start.initial_samp_wrt = start.initial_samp_wrt_after = end.samp_wrt;
        } else if (start.preflight_status != L0_DFX_PREFLIGHT_LIVE_MEASURED) {
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            continue;
        }
        const auto range = l0_continuous_ring_range(start, end, live.ring_len, live.ring_capacity);
        if (end.observed_base != start.requested_base || end.buffer_len != live.ring_len || !range.trustworthy()) {
            state->capture_error = L0_DFX_CAPTURE_RANGE_ERROR;
            end.reserved = L0_DFX_STATUS_UNTRUSTWORTHY;
            continue;
        }
        end.reserved = L0_DFX_STATUS_STAGED;
    }
    wmb();
    g_l0_reuse_ready.store(all_stopped, std::memory_order_release);
    simpler::dfx::device_execution::count_ready(DfxExecutionFeature::CoreSwimlane);
}
