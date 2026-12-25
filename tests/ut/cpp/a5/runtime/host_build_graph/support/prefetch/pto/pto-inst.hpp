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

#include <cstdint>
#include <vector>

constexpr int PIPE_ALL = 0, PIPE_V = 1, PIPE_MTE3 = 2, EVENT_ID0 = 0;
inline void pipe_barrier(int) {}
inline void set_flag(int, int, int) {}
inline void wait_flag(int, int, int) {}

namespace pto {
struct PrefetchQueue {
    int reject_at = 0;
    bool wait_timeout = false;
    int attempts = 0;
    int waited = -1;
    std::vector<int> polls;
};

namespace comm {
struct AsyncSession {
    PrefetchQueue &queue;
    struct {
        struct {
            int channelGroupIdx = 0;
        } sdma;
    } cfg{};
};

struct AsyncEvent {
    int id = 0;
    bool valid() const { return id != 0; }
    bool Wait(const AsyncSession &session) const {
        session.queue.waited = id;
        return !session.queue.wait_timeout;
    }
    bool Test(const AsyncSession &session) const {
        auto &polls = session.queue.polls;
        polls.push_back(id);
        return polls.size() > 1;
    }
    int CompletionRecordCount(const AsyncSession &) const { return 1; }
    struct Record {
        int expected;
        int *addr;
    };
    Record CompletionRecordAt(const AsyncSession &session, int) const { return {id, &session.queue.waited}; }
};
}  // namespace comm

struct PrefetchAsyncContext {
    comm::AsyncSession session;
    explicit PrefetchAsyncContext(uint8_t *workspace) :
        session{*reinterpret_cast<PrefetchQueue *>(workspace)} {}
};

template <typename T>
comm::AsyncEvent TPREFETCH_ASYNC(T &, PrefetchAsyncContext &ctx) {
    auto &queue = ctx.session.queue;
    ++queue.attempts;
    return {queue.attempts == queue.reject_at ? 0 : queue.attempts};
}

// One element represents each vector tile at the instruction boundary.
constexpr int DYNAMIC = -1;
enum class TileType { Vec };
template <int... Dims>
struct Shape {
    template <typename... Args>
    explicit Shape(Args...) {}
};
template <int... Dims>
using Stride = Shape<Dims...>;
template <typename T, typename S, typename D>
struct GlobalTensor {
    T *ptr;
    explicit GlobalTensor(T *addr, S = S(), D = D()) :
        ptr(addr) {}
};
template <TileType, typename T, int, int>
struct Tile {
    T value{};
};
template <typename T>
void TASSIGN(T &, int) {}
template <typename T>
void TEXPANDS(T &dst, float value) {
    dst.value = value;
}
template <typename T>
void TADDS(T &dst, const T &src, float value) {
    dst.value = src.value + value;
}
template <typename T, typename G>
void TLOAD(T &dst, const G &src) {
    dst.value = *src.ptr;
}
template <typename T>
void TADD(T &dst, const T &a, const T &b) {
    dst.value = a.value + b.value;
}
template <typename G, typename T>
void TSTORE(G &dst, const T &src) {
    *dst.ptr = src.value;
}
}  // namespace pto
