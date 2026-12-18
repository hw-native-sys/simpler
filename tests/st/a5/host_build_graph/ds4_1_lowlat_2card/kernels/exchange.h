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
#include <pto/pto-inst.hpp>

#include "common/platform_config.h"
#include "operation.h"
#include "platform_comm/comm_context.h"

namespace lowlat {
constexpr int kTP = 8;
constexpr int kWords = 32;
constexpr int kMeshCount = 88;
constexpr int kEngramCount = 2;
// Eight mesh counters (128 B apart), eight Engram counters, two sets
// of eight head counters, padding, then a snapshot taken before reset.
constexpr int kEngram = kTP * kWords;
constexpr int kHead = kEngram + kTP;
constexpr int kSnapshot = kEngram + kWords;
constexpr int kPackets = kSnapshot + kWords;
// Local replay reserves three words in rank zero's unused Mesh counter padding.
constexpr int kLocalTimeouts = 1;
constexpr int kDropFirstMeshNotify = 2;
constexpr int kSecondMeshOrder = 3;

using Signal = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>>;
using Packet = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>>;

inline __aicore__ void snapshot(__gm__ int32_t *base, Operation op) {
    const int first = op == Operation::CLEAR_MESH ? 0 : op == Operation::CLEAR_ENGRAM ? kTP : 2 * kTP;
    const int count = op == Operation::CLEAR_HEAD ? 2 * kTP : kTP;
    auto *words = reinterpret_cast<__gm__ uint32_t *>(base);
    for (int i = first; i < first + count; ++i) {
        auto *counter = words + (i < kTP ? i * kWords : kEngram + i - kTP);
        const auto epoch = __builtin_cce_ld_dev(counter, 0);
        __builtin_cce_st_dev(epoch, words + kSnapshot + i, 0);
    }
}

// Communication rows append the physical context, validation window and epoch.
using Meta = __gm__ int64_t *;
inline __aicore__ __gm__ int32_t *control(Meta meta) { return reinterpret_cast<__gm__ int32_t *>(meta[1]); }

struct Route {
    int source;
    int rank;
    int64_t delta;
};

inline __aicore__ Route route(Meta meta, int logical_peer) {
    auto *ctx = reinterpret_cast<__gm__ const CommContext *>(meta[0]);
    if (!ctx) return {logical_peer, 0, 0};
    const int rank = ctx->rankId;
    if (logical_peer == rank) return {rank, rank, 0};
    const int peer = 1 - rank;
    // Exchange the physical rank labels. Each receiver gets seven
    // distinct source slots and retains its own slot for the local head.
    const int src = logical_peer == peer ? rank : logical_peer;
    return {src, rank, static_cast<int64_t>(ctx->windowsIn[peer] - ctx->windowsIn[rank])};
}

inline __aicore__ int64_t offset(Meta meta, int logical_peer, int stride) {
    const auto dest = route(meta, logical_peer);
    return dest.delta + (dest.source - dest.rank) * stride;
}

template <class T>
inline __aicore__ void publish(Meta meta, int logical_peer, T &signal, Operation op) {
    const auto dest = route(meta, logical_peer);
    const int epoch = meta[2];
    const int round = (op == Operation::MESH      ? 0 :
                       op == Operation::HEAD_SEND ? kMeshCount + kEngramCount :
                                                    kMeshCount) +
                      epoch - 1;
    const int slot = kPackets + (round * kTP + dest.source) * 2 * kWords;
    auto *base = control(meta);
    auto *remote = base + dest.delta / 4;
    pto::Tile<pto::TileType::Vec, int32_t, 1, kWords> tile;
    TASSIGN(tile, 0);
    Packet input(base + slot), output(remote + slot + kWords);
    pto::comm::TPUT(output, input, tile);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    const bool drop = !meta[0] && op == Operation::MESH && epoch == 1 && dest.source == 1 &&
                      __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(base + kDropFirstMeshNotify), 0);
    if (!drop) pto::comm::TNOTIFY(signal, 1, pto::comm::NotifyOp::AtomicAdd);
}

template <class T>
inline __aicore__ bool wait_for(Meta meta, T &signal, int target) {
    if (meta[0]) {
        pto::comm::TWAIT(signal, target, pto::comm::WaitCmp::GE);
        return true;
    }
    Signal timeouts(control(meta) + kLocalTimeouts);
    const auto begin = get_sys_cnt();
    while (!pto::comm::TTEST(signal, target, pto::comm::WaitCmp::GE)) {
        if (pto::comm::TTEST(timeouts, 1, pto::comm::WaitCmp::GE)) return false;
        if (get_sys_cnt() - begin >= PLATFORM_PROF_SYS_CNT_FREQ) {
            pto::comm::TNOTIFY(timeouts, 1, pto::comm::NotifyOp::AtomicAdd);
            return false;
        }
    }
    return true;
}

// In the fault test, block 7 exits the failed wait before block 0 writes
// source 1's second payload. The two increments record that order.
inline __aicore__ void hold_second_mesh_send(Meta meta, int block) {
    if (block != 0 || meta[2] != 2 || meta[0]) return;
    auto *base = control(meta);
    if (!__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(base + kDropFirstMeshNotify), 0)) return;
    Signal order(base + kSecondMeshOrder);
    const auto begin = get_sys_cnt();
    while (!pto::comm::TTEST(order, 1, pto::comm::WaitCmp::GE)) {
        if (get_sys_cnt() - begin >= PLATFORM_PROF_SYS_CNT_FREQ) return;
    }
    pto::comm::TNOTIFY(order, 1, pto::comm::NotifyOp::AtomicAdd);
}

inline __aicore__ void record_second_mesh_skip(Meta meta, int block) {
    if (block != 7 || meta[2] != 2 || meta[0]) return;
    Signal order(control(meta) + kSecondMeshOrder);
    pto::comm::TNOTIFY(order, 1, pto::comm::NotifyOp::AtomicAdd);
}
}  // namespace lowlat
