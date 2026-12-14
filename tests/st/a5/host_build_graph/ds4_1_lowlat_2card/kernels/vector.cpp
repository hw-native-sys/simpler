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

#include "stamp.h"
#include "platform_comm/comm_context.h"

namespace {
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
// Local replay reserves two words in rank zero's unused Mesh counter padding.
constexpr int kLocalTimeouts = 1;
constexpr int kDropFirstMeshNotify = 2;

enum Operation {
    COMPUTE,
    MESH,
    ENGRAM_SEND,
    ENGRAM_GATHER,
    HEAD_SEND,
    HEAD_GATHER,
    CLEAR_MESH,
    CLEAR_ENGRAM,
    CLEAR_HEAD
};
using Signal = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>>;
using Packet = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>>;

inline __aicore__ void clear_signals(__gm__ int32_t *base, int op) {
    const int first = op == CLEAR_MESH ? 0 : op == CLEAR_ENGRAM ? kTP : 2 * kTP;
    const int count = op == CLEAR_HEAD ? 2 * kTP : kTP;
    auto *words = reinterpret_cast<__gm__ uint32_t *>(base);
    for (int i = first; i < first + count; ++i) {
        auto *counter = words + (i < kTP ? i * kWords : kEngram + i - kTP);
        const auto epoch = __builtin_cce_ld_dev(counter, 0);
        __builtin_cce_st_dev(epoch, words + kSnapshot + i, 0);
        __builtin_cce_st_dev(0u, counter, 0);
    }
}

inline __aicore__ bool exchange(__gm__ int64_t *args, int op, uint64_t begin) {
    const int block = get_block_idx(args);
    auto *ctx = reinterpret_cast<__gm__ const CommContext *>(args[10]);
    auto *base = words(args[1]);
    const int rank = ctx ? ctx->rankId : 0;
    const int epoch = args[9];
    const bool head = op == HEAD_SEND || op == HEAD_GATHER;
    const int stride = op == MESH ? kWords : 1;
    const int counters = op == MESH ? 0 : head ? kHead + (epoch - 1) * kTP : kEngram;

    if (op == HEAD_SEND || ((op == MESH || op == ENGRAM_SEND) && block < kTP - 1)) {
        // A local replay publishes into rank zero's receive slots in the same GM window.
        const int peer = !ctx || (head && block == rank) ? rank : 1 - rank;
        const int src = head ? (block == peer ? rank : block) : block + (block >= peer);
        auto *remote = base;
        if (peer != rank) {
            const auto offset = reinterpret_cast<uint64_t>(base) - ctx->windowsIn[rank];
            remote = reinterpret_cast<__gm__ int32_t *>(ctx->windowsIn[peer] + offset);
        }
        const int round = (op == MESH ? 0 : head ? kMeshCount + kEngramCount : kMeshCount) + epoch - 1;
        const int slot = kPackets + (round * kTP + src) * 2 * kWords;
        pto::Tile<pto::TileType::Vec, int32_t, 1, kWords> tile;
        TASSIGN(tile, 0);
        Packet input(base + slot), output(remote + slot + kWords);
        pto::comm::TPUT(output, input, tile);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        // The local fault test drops one notification after delivering its packet.
        const bool drop = !ctx && op == MESH && epoch == 1 && src == 1 &&
                          __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(base + kDropFirstMeshNotify), 0);
        if (!drop) {
            Signal signal(remote + counters + src * stride);
            pto::comm::TNOTIFY(signal, 1, pto::comm::NotifyOp::AtomicAdd);
        }
    }
    if (op == ENGRAM_SEND || op == HEAD_SEND) return true;
    // Mesh sends and waits inside one kernel. Engram binds one block
    // to each source. Each head gather block waits on all eight words.
    const int first = op == ENGRAM_GATHER ? block : 0;
    const int end = op == ENGRAM_GATHER ? block + 1 : kTP;
    for (int src = first; src < end; ++src) {
        if (!head && src == rank) continue;
        Signal signal(base + counters + src * stride);
        const int target = head ? 1 : epoch;
        if (ctx) {
            pto::comm::TWAIT(signal, target, pto::comm::WaitCmp::GE);
        } else {
            // A missed cumulative notification would otherwise stall every later
            // epoch. Racing waiters can all publish the same round failure.
            Signal timeouts(base + kLocalTimeouts);
            while (!pto::comm::TTEST(signal, target, pto::comm::WaitCmp::GE)) {
                if (pto::comm::TTEST(timeouts, 1, pto::comm::WaitCmp::GE)) return false;
                if (get_sys_cnt() - begin >= PLATFORM_PROF_SYS_CNT_FREQ) {
                    pto::comm::TNOTIFY(timeouts, 1, pto::comm::NotifyOp::AtomicAdd);
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    const auto begin = get_sys_cnt();
    const int role = args[4] ? get_sub_block_id(args) + 1 : 0;
    const int op = args[8];
    if (op >= CLEAR_MESH) clear_signals(words(args[1]), op);
    else if (op != COMPUTE && !exchange(args, op, begin)) return;
    finish(args, role, begin, args[role == 2 ? 7 : 6]);
}
