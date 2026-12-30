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
#include "intrinsic.h"
#include "sram_args.h"
#include <chrono>
#include <dlfcn.h>

inline bool await_counter(const uint64_t *word, uint64_t target) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    do {
        if (__atomic_load_n(word, __ATOMIC_ACQUIRE) >= target) return true;
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

inline void counter_protocol(int64_t *args, int role) {
    const bool producer = role == 0 || (role < 0 && get_block_idx(args) == 0);
    const int pe = get_pe_id();
    const int producers = args[3], consumers = args[4], rounds = args[5];
    const uint64_t base = args[6];
    // Producers and consumers each own one result row per physical PE.
    const size_t result_row = producer ? pe : wse::PE_PER_CORE + pe;
    auto &out = *reinterpret_cast<Tensor *>(args[2]);
    auto *record = reinterpret_cast<uint64_t *>(out.buffer.addr) + out.start_offset + result_row * rounds * 6;
    if (uint64_t(rounds) > (UINT64_MAX - base) / producers) {
        record[0] = UINT64_MAX - 3;
        return;
    }
    // The first three words publish payload, acknowledge consumption, and count arrivals.
    // The last PE snapshots them after every participant has stopped using this slot.
    auto *words =
        reinterpret_cast<uint64_t *>(get_kernel_sync_region(args).at(0, 4 * sizeof(uint64_t), alignof(uint64_t)));
    auto &data = *reinterpret_cast<Tensor *>(args[1]);
    auto *payload = reinterpret_cast<uint64_t *>(data.buffer.addr) + data.start_offset;
    auto hook = args[7] ? reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "wse_counter_probe")) : nullptr;
    if (args[7] && !hook) {
        record[0] = UINT64_MAX - 2;
        return;
    }
    if (!producer) {
        record[2] = __atomic_load_n(&words[0], __ATOMIC_ACQUIRE) < static_cast<uint64_t>(producers);
        if (hook) hook(1 + pe);
        __atomic_fetch_add(&words[2], uint64_t{1}, __ATOMIC_ACQ_REL);
    } else {
        if (hook) hook(0);
        if (!await_counter(&words[2], consumers)) return;
    }
    for (int g = 1; g <= rounds; ++g) {
        auto *row = record + (g - 1) * 6;
        row[0] = get_core_id();
        row[1] = pe;
        if (producer) {
            if (!await_counter(&words[1], (g - 1) * consumers)) return;
            const auto value = base + g * 100 + pe;
            payload[pe] = value;
            const auto previous = base + __atomic_fetch_add(&words[0], uint64_t{1}, __ATOMIC_ACQ_REL);
            row[3] = previous;
            row[4] = previous + 1;
            row[5] = value;
            if (!await_counter(&words[1], g * consumers)) return;
        } else {
            if (!await_counter(&words[0], g * producers)) return;
            uint64_t sum = 0;
            for (uint32_t p = 0; p < wse::PE_PER_CORE; ++p)
                sum += payload[p];
            row[5] = sum;
            const auto previous = __atomic_fetch_add(&words[1], uint64_t{1}, __ATOMIC_ACQ_REL);
            row[3] = previous;
            row[4] = previous + 1;
        }
    }
    const auto finished = __atomic_add_fetch(words + 3, uint64_t{1}, __ATOMIC_ACQ_REL);
    if (finished == static_cast<uint64_t>(producers + consumers)) {
        auto &snapshot = *reinterpret_cast<Tensor *>(args[0]);
        auto *output = reinterpret_cast<uint64_t *>(snapshot.buffer.addr) + snapshot.start_offset;
        for (size_t i = 0; i < 3; ++i) {
            output[i] = __atomic_load_n(words + i, __ATOMIC_RELAXED) + (i == 0 ? base : 0);
        }
        for (size_t i = 0; i < 4; ++i)
            __atomic_store_n(words + i, uint64_t{0}, __ATOMIC_RELEASE);
    }
}
