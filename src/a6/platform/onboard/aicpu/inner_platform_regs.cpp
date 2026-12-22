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
 * @file inner_platform_regs.cpp
 * @brief AICPU register read/write for A6 hardware
 *
 * Each core uses its own MMIO window within the HAL resource.
 *
 * Ordering: read_reg / write_reg emit only the volatile MMIO load/store.
 * ARM64 Device-nGnRnE memory orders accesses within the same region; cross
 * Device <-> Normal-cacheable ordering is the caller's responsibility
 * (wmb() before a publishing register write, rmb() after observing a
 * register hand-off bit).
 */

#include <cstdint>
#include "aicpu/platform_regs.h"
#include "common/platform_config.h"

uint32_t platform_cluster_from_core_id(uint32_t core_id, uint32_t) {
    // Physical IDs in each die: C 0..34, V 35..69, including inactive slots.
    if (core_id >= PLATFORM_PHYSICAL_CORE_IDS) return UINT32_MAX;
    return (core_id / PLATFORM_CORE_IDS_PER_DIE) * PLATFORM_AICORE_PER_DIE + core_id % PLATFORM_AICORE_PER_DIE;
}

uint64_t read_reg(uint64_t reg_base_addr, RegId reg) {
    if (reg == RegId::IPC0 || reg == RegId::IPC4)
        return *reinterpret_cast<volatile uint64_t *>(reg_base_addr + reg_offset(reg));
    return *reinterpret_cast<volatile uint32_t *>(reg_base_addr + reg_offset(reg));
}

void write_reg(uint64_t reg_base_addr, RegId reg, uint64_t value) {
    if (reg == RegId::IPC0 || reg == RegId::IPC4) {
        *reinterpret_cast<volatile uint64_t *>(reg_base_addr + reg_offset(reg)) = value;
        return;
    }
    *reinterpret_cast<volatile uint32_t *>(reg_base_addr + reg_offset(reg)) = static_cast<uint32_t>(value);
}

/**
 * @brief Deinit ACK-wait budget on real hardware: 1 s.
 *
 * On silicon a non-response this long means the op was STARS-killed or the
 * core is wedged; aclrtResetDevice will clean up. The tight budget preserves
 * hardware hang detection. See the declaration in platform_regs.h for the
 * full rationale.
 *
 * @return Timeout in profiling system-counter ticks.
 */
uint64_t inner_get_deinit_timeout_ticks() { return PLATFORM_PROF_SYS_CNT_FREQ; }
