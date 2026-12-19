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

/*
 * Per-Role Direct-Call Chain Device Helpers (RUN_ABI v1)
 *
 * Used by compiled per-role chain entries invoked via single CALLR from
 * calendar_loop.h. Provides:
 *   - Selective dirty-register restore matching incore_registers.h
 *   - Context-change-only SSBUF (block_idx, block_num) write + DSB #0
 *   - Local FFTS 0x01/0x21, intra-block 4..15/+16, and SoC SRAM ADD/WAIT edges
 *   - Mandatory DSB_DDR (OUT_OF_ORDER_STORE_BARRIER) on cross-core GM publish
 */
#pragma once

#include <cstdint>
#include "scheduler/calendar_wire.h"
#include "scheduler/soc_sram.h"
#include "scheduler/wire_types.h"
#if defined(__CCE_AICORE__)
#include "incore_registers.h"
#include "inner_kernel.h"
#endif

namespace simpler::percounter {

#if defined(__CCE_AICORE__)
static inline __aicore__ void direct_run_restore_regs(uint16_t dirty_and_req) {
    if (dirty_and_req == 0) return;
    constexpr uint64_t single_copy = (1ULL << 21) | 1ULL;
    constexpr uint64_t pmu_enable = 1ULL;
    constexpr uint64_t fp_saturation = 1ULL << 48;
    constexpr uint64_t default_ctrl = (1ULL << 60) | (1ULL << 3);
    if (dirty_and_req & CALENDAR_REG_CTRL_HF32) set_ctrl((get_ctrl() & (fp_saturation | pmu_enable)) | default_ctrl);
    if (dirty_and_req & CALENDAR_REG_ST_ATOMIC_CFG) set_st_atomic_cfg(0b00100100);
#ifdef __DAV_VEC__
    if (dirty_and_req & CALENDAR_REG_VECTOR_MASK) set_vector_mask(~uint64_t{0}, ~uint64_t{0});
    if (dirty_and_req & CALENDAR_REG_LOOP_UBTOOUT) set_loop_size_ubtoout(single_copy);
    if (dirty_and_req & CALENDAR_REG_LOOP_OUTTOUB) set_loop_size_outtoub(single_copy);
#else
    if (dirty_and_req & CALENDAR_REG_PADDING) set_padding(uint64_t{0});
    if (dirty_and_req & CALENDAR_REG_LOOP_OUTTOL1) set_loop_size_outtol1(single_copy);
#endif
}

static inline __aicore__ void direct_run_sync_ssbuf_block(
    uint64_t ssbuf_base, uint32_t cluster_lane, uint16_t block, uint16_t width, uint16_t &last_block,
    uint16_t &last_width
) {
    if (block == last_block && width == last_width) return;
    auto *region = percounter_ssbuf_region(ssbuf_base);
    auto *ctx = &region->contexts[cluster_lane].value;
    using Word __attribute__((may_alias)) = uint64_t;
    auto *out = reinterpret_cast<PERCOUNTER_SSBUF volatile Word *>(&ctx->local);
    *out = uint64_t{block} | (uint64_t{width} << 32);
    dsb((mem_dsb_t)0);
    last_block = block;
    last_width = width;
}

static inline __aicore__ bool direct_run_exec_edge(
    const __gm__ CalendarDirectEdge &edge, uint64_t ssbuf_base, uint32_t step_mult = 1U,
    uint64_t timeout_cycles = 10ULL * PLATFORM_PROF_SYS_CNT_FREQ
) {
    switch (edge.kind) {
    case CALENDAR_EDGE_FFTS_SAME_TYPE:
#if defined(__DAV_CUBE__)
        ffts_cross_core_sync(PIPE_FIX, (static_cast<uint16_t>(edge.event_id) << 8) | CALENDAR_DIRECT_FFTS_SAME_MODE);
        wait_flag_dev(PIPE_S, edge.event_id);
#else
        ffts_cross_core_sync(PIPE_MTE3, (static_cast<uint16_t>(edge.event_id) << 8) | CALENDAR_DIRECT_FFTS_SAME_MODE);
        wait_flag_dev(PIPE_S, edge.event_id);
#endif
        dsb((mem_dsb_t)0);
        return true;
    case CALENDAR_EDGE_FFTS_CLUSTER:
#if defined(__DAV_CUBE__)
        if (edge.direction == CALENDAR_EDGE_DIR_POST) {
            ffts_cross_core_sync(
                PIPE_FIX, (static_cast<uint16_t>(edge.event_id) << 8) | CALENDAR_DIRECT_FFTS_CLUSTER_MODE
            );
        } else {
            wait_flag_dev(PIPE_S, edge.event_id);
            dsb((mem_dsb_t)0);
        }
#else
        if (edge.direction == CALENDAR_EDGE_DIR_POST) {
            ffts_cross_core_sync(
                PIPE_MTE3, (static_cast<uint16_t>(edge.event_id) << 8) | CALENDAR_DIRECT_FFTS_CLUSTER_MODE
            );
        } else {
            wait_flag_dev(PIPE_S, edge.event_id);
            dsb((mem_dsb_t)0);
        }
#endif
        return true;
    case CALENDAR_EDGE_INTRA_SET:
        set_intra_block(PIPE_S, edge.event_id);
        return true;
    case CALENDAR_EDGE_INTRA_WAIT:
        wait_intra_block(PIPE_S, edge.event_id);
        dsb((mem_dsb_t)0);
        return true;
    case CALENDAR_EDGE_MIX_FULL:
#if defined(__DAV_CUBE__)
        wait_intra_block(PIPE_MTE1, 6);
        wait_intra_block(PIPE_MTE1, 22);
        ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_DIRECT_EV_CUBE_BARRIER << 8) | CALENDAR_DIRECT_FFTS_SAME_MODE);
        wait_flag_dev(PIPE_MTE1, CALENDAR_DIRECT_EV_CUBE_BARRIER);
        set_intra_block(PIPE_MTE1, 7);
        set_intra_block(PIPE_MTE1, 23);
        set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
#else
        set_intra_block(PIPE_S, 6);
        wait_intra_block(PIPE_S, 7);
#endif
        dsb((mem_dsb_t)0);
        return true;
    case CALENDAR_EDGE_SSBUF_SEQ_PUB: {
        if (ssbuf_base == 0 || edge.addr_or_offset == 0) return false;
        const uint32_t seq_base = percounter_ssbuf_region(ssbuf_base)->direct_run_seq_base;
        *reinterpret_cast<PERCOUNTER_SSBUF volatile uint32_t *>(ssbuf_base + edge.addr_or_offset) =
            seq_base + edge.target_value;
        dsb((mem_dsb_t)0);
        return true;
    }
    case CALENDAR_EDGE_SSBUF_SEQ_WAIT: {
        if (ssbuf_base == 0 || edge.addr_or_offset == 0) return false;
        const uint32_t seq_base = percounter_ssbuf_region(ssbuf_base)->direct_run_seq_base;
        const uint32_t want = seq_base + edge.target_value;
        auto *slot = reinterpret_cast<PERCOUNTER_SSBUF volatile uint32_t *>(ssbuf_base + edge.addr_or_offset);
        const uint64_t t0 = get_sys_cnt_aicore();
        while (*slot < want) {
            if (timeout_cycles != 0 && get_sys_cnt_aicore() - t0 > timeout_cycles) return false;
            SPIN_WAIT_HINT();
        }
        dsb((mem_dsb_t)0);
        return true;
    }
    case CALENDAR_EDGE_DDR_STORE_FENCE:
        OUT_OF_ORDER_STORE_BARRIER();
        return true;
    case CALENDAR_EDGE_SRAM_ADD:
        if (edge.addr_or_offset == 0) return false;
        OUT_OF_ORDER_STORE_BARRIER();
        {
            const uint64_t add_addr = percounter_soc_sram_add_address(edge.addr_or_offset);
            __builtin_cce_st_dev(UINT32_C(1), reinterpret_cast<__gm__ uint32_t *>(add_addr), 0);
        }
        return true;
    case CALENDAR_EDGE_SRAM_WAIT: {
        if (edge.addr_or_offset == 0) return false;
        const uint32_t target = (edge.target_value * step_mult) & CALENDAR_COUNT_MASK;
        auto *slot = reinterpret_cast<__gm__ uint32_t *>(edge.addr_or_offset);
        const uint64_t t0 = get_sys_cnt_aicore();
        while ((static_cast<uint32_t>(__builtin_cce_ld_dev(slot, 0)) & CALENDAR_COUNT_MASK) < target) {
            if (timeout_cycles != 0 && get_sys_cnt_aicore() - t0 > timeout_cycles) return false;
            SPIN_WAIT_HINT();
        }
        dsb((mem_dsb_t)0);
        return true;
    }
    default:
        return false;
    }
}
// Clean error-return channel for DirectRun entries (avoids CCEC __builtin_trap() -> abort()).
// Calling this and returning immediately prevents tail DONE publication and surfaces the error to Host.
inline __aicore__ void direct_run_report_error(uint64_t ssbuf_base, uint32_t err_code) {
    if (ssbuf_base == 0) return;
#if defined(__DAV_CUBE__)
    const uint32_t lane = 0U;
#else
    const uint32_t lane = 1U + static_cast<uint32_t>(__cce_scalar::get_subblockid());
#endif
    percounter_ssbuf_region(ssbuf_base)->direct_run_status[lane] =
        err_code != CALENDAR_DIRECT_ERR_NONE ? err_code : CALENDAR_DIRECT_ERR_INVALID_ARGS;
    dsb((mem_dsb_t)0);
}

inline __aicore__ bool direct_run_exec_edge_or_report(
    const __gm__ CalendarDirectEdge &edge, uint64_t ssbuf_base, uint32_t step_mult = 1U,
    uint64_t timeout_cycles = 10000000000ULL
) {
    if (direct_run_exec_edge(edge, ssbuf_base, step_mult, timeout_cycles)) return true;
    const uint32_t code = (edge.kind == CALENDAR_EDGE_SRAM_WAIT || edge.kind == CALENDAR_EDGE_SSBUF_SEQ_WAIT) &&
                                  edge.addr_or_offset != 0 ?
                              CALENDAR_DIRECT_ERR_TIMEOUT :
                              CALENDAR_DIRECT_ERR_INVALID_ARGS;
    direct_run_report_error(ssbuf_base, code);
    return false;
}
#else
inline void direct_run_restore_regs(uint16_t) {}
inline void
direct_run_sync_ssbuf_block(uint64_t, uint32_t, uint16_t block, uint16_t width, uint16_t &lb, uint16_t &lw) {
    lb = block;
    lw = width;
}
inline bool direct_run_exec_edge(const CalendarDirectEdge &edge, uint64_t, uint32_t = 1U, uint64_t = 0) {
    return edge.kind >= CALENDAR_EDGE_FFTS_SAME_TYPE && edge.kind <= CALENDAR_EDGE_DDR_STORE_FENCE;
}
inline void direct_run_report_error(uint64_t, uint32_t) {}
inline bool
direct_run_exec_edge_or_report(const CalendarDirectEdge &edge, uint64_t b, uint32_t m = 1U, uint64_t t = 0) {
    return direct_run_exec_edge(edge, b, m, t);
}
#endif

}  // namespace simpler::percounter
