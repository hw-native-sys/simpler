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

#if defined(__CCE_AICORE__)
#include <cce_aicore_intrinsics.h>
#ifndef __aicore__
#define __aicore__ [aicore]
#endif
#endif

#include "intrinsic.h"
#include "layout.h"
#include "tensor.h"

namespace full_wave_test {

inline __aicore__ int32_t stamp_value(int32_t wave, int32_t block, int32_t role) {
    return 1000 * (wave + 1) + kMixRoles * block + role;
}

inline __aicore__ int32_t read_slot(__gm__ int32_t *slot) {
#if defined(__CCE_AICORE__)
    dcci(slot, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return *reinterpret_cast<volatile __gm__ int32_t *>(slot);
#else
    return __atomic_load_n(slot, __ATOMIC_ACQUIRE);
#endif
}

inline __aicore__ void write_slot(__gm__ int32_t *slot, int32_t stamp) {
#if defined(__CCE_AICORE__)
    *slot = stamp;
    dcci(slot, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb(DSB_DDR);
#else
    __atomic_store_n(slot, stamp, __ATOMIC_RELEASE);
#endif
}

inline __aicore__ __gm__ int32_t *output_words(__gm__ int64_t *args) {
    const auto *tensor = reinterpret_cast<const __gm__ Tensor *>(args[0]);
    return reinterpret_cast<__gm__ int32_t *>(tensor->buffer.addr) + tensor->start_offset;
}

inline __aicore__ void stamp_wave(__gm__ int64_t *args, int32_t role) {
    auto *output = output_words(args);
    const int32_t wave = args[1];
    if (wave == kSideWave) {
        write_slot(output + kSlotWords, kSideValue);
        return;
    }

    const int32_t clusters = args[2];
    const int32_t capacity = args[3];
    const int32_t roles = args[4];
    const auto scenario = static_cast<Scenario>(args[5]);
    const bool vector = scenario == Scenario::Aiv;
    const bool handoff = scenario == Scenario::WindowHandoff;
    const int32_t logical_block = get_block_idx(args);
    const int32_t block = vector ? logical_block / kVectorRoles : logical_block;
    if (vector) role = logical_block % kVectorRoles;
    const int32_t wave_words = capacity * kMixRoles * kSlotWords;
    auto *wave_data = output + kWaveBase + wave * wave_words;

    bool ready = get_block_num(args) == clusters * (vector ? kVectorRoles : 1);
    if (handoff ? wave == kHandoffWaitWave : wave == 1 && roles == 1)
        ready &= read_slot(output + kSlotWords) == kSideValue;
    if (wave > 0) {
        auto *previous = wave_data - wave_words;
        const int32_t previous_roles = handoff && wave == kHandoffWaitWave + 1 ? 1 : roles;
        for (int32_t peer = 0; peer < clusters; ++peer) {
            for (int32_t member = 0; member < previous_roles; ++member) {
                const int32_t observed = read_slot(previous + (peer * kMixRoles + member) * kSlotWords);
                ready &= observed == stamp_value(wave - 1, peer, member);
            }
        }
    }

    if (wave == 0 && block == 0 && role == 0) write_slot(output, clusters);
    auto *own = wave_data + (block * kMixRoles + role) * kSlotWords;
    // Replaying the same row must not silently overwrite a successful stamp.
    ready &= read_slot(own) == -1;
    write_slot(own, ready ? stamp_value(wave, block, role) : kBadInput);
}

}  // namespace full_wave_test
