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

#include "comm/sdma_cmo_workspace_types.h"
#include "common/dma_workspace.h"

namespace sdma_cmo {
// This binding is immutable for the A5 Worker's lifetime. Each AIV invalidates its
// scalar data cache at HBG launch or TMR dispatch, including AIVs outside warmup.
inline __aicore__ __gm__ uint8_t *workspace_for(__gm__ uint8_t *isa) {
    if (!isa) return nullptr;
    const auto *prefix = reinterpret_cast<__gm__ const uint64_t *>(isa - kA5SdmaPrefixBytes);
    return reinterpret_cast<__gm__ uint8_t *>(*prefix);
}
}  // namespace sdma_cmo

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
namespace sdma_cmo {
inline __aicore__ bool valid(__gm__ const Header *h, uint32_t id) {
    return h && h->magic == kMagic && h->version == kVersion && id < h->channel_count;
}

// The first barrier publishes all SQEs, the marker payload and the producer
// cursor. The second orders successive writes to the same STARS doorbell.
inline __aicore__ void ring(uint64_t reg, uint32_t tail) {
    dsb(DSB_DDR);
    __builtin_cce_st_dev(tail, reinterpret_cast<__gm__ uint32_t *>(reg), 0);
    dsb(DSB_DDR);
}

// An outstanding transfer still borrows its source. Only the device watchdog
// may interrupt this drain. A normal kernel return would allow source reuse.
inline __aicore__ void drain(__gm__ State *state, uint64_t id) {
    while (__builtin_cce_ld_dev(&state->done, 0) < id) {}
    // Reusing an SQ slot, marker payload or source depends on observing completion.
    dsb(DSB_DDR);
}

inline __aicore__ void flush(__gm__ void *line) {
    __asm__ __volatile__("" ::: "memory");
    dcci(line, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    __asm__ __volatile__("" ::: "memory");
}

inline __aicore__ uint32_t
append(__gm__ const Channel *c, uint32_t tail, uint32_t opcode, uint64_t src, uint64_t dst, uint32_t bytes) {
    auto *slot = reinterpret_cast<__gm__ uint64_t *>(c->sq_base) + 8ULL * tail;
    write_sqe(static_cast<volatile __gm__ uint64_t *>(slot), c->stream_id, tail - c->sq_head, opcode, src, dst, bytes);
    flush(slot);
    return tail + 1 == c->sq_depth ? 0 : tail + 1;
}
}  // namespace sdma_cmo

inline __aicore__ bool a5_sdma_cmo_warmup_channel(__gm__ uint8_t *ws, uint32_t id) {
    using namespace sdma_cmo;
    auto *h = reinterpret_cast<__gm__ Header *>(ws);
    if (!valid(h, id)) return false;
    auto *c = reinterpret_cast<__gm__ Channel *>(ws + sizeof(Header)) + id;
    if (!c->sq_base || !c->sq_reg_base || !c->sq_depth || c->sq_head != c->sq_tail) return false;
    const uint64_t end = c->sq_base + 64ULL * c->sq_depth;
    for (uint64_t addr = c->sq_base; addr < end; addr = (addr & ~4095ULL) + 4096) {
        auto *words = reinterpret_cast<volatile __gm__ uint64_t *>(addr);
        for (int i = 0; i < 8; ++i)
            words[i] = words[i];
        flush(reinterpret_cast<__gm__ void *>(addr));
    }
    ring(c->sq_reg_base, c->sq_tail);
    return true;
}
#endif

inline __aicore__ uint32_t a5_sdma_cmo_physical_aiv_id() {
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    return static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid());
#else
    return 0;
#endif
}

// A zero return signals failure. Only recorded submissions return waitable IDs.
// A final recorded submission and wait must precede reuse of any source allocation.
inline __aicore__ uint64_t a5_sdma_cmo_prefetch_submit(
    __gm__ uint8_t *ws, __gm__ const void *src, uint64_t bytes, bool record_completion = false
) {
    if (!ws || !src || !bytes) return 0;
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    using namespace sdma_cmo;
    const uint32_t id = a5_sdma_cmo_physical_aiv_id();
    auto *h = reinterpret_cast<__gm__ Header *>(ws);
    if (!valid(h, id)) return 0;
    auto *c = reinterpret_cast<__gm__ Channel *>(ws + sizeof(Header)) + id;
    auto *state = reinterpret_cast<__gm__ State *>(ws + h->state_offset) + id;
    const uint64_t chunks = (bytes - 1) / kChunkBytes + 1;
    const uint32_t half = c->sq_depth / 2;
    if (chunks + 1 >= half) return 0;
    const uint32_t threshold = half < 512 ? half : 512;
    uint64_t post = __builtin_cce_ld_dev(&state->producer.post_id, 0);
    const uint64_t cursor = __builtin_cce_ld_dev(&state->producer.tail_used, 0);
    uint32_t tail = static_cast<uint32_t>(cursor >> 32);
    uint32_t used = static_cast<uint32_t>(cursor);

    // A batch that reaches the threshold ends in a marker and drains before
    // the next submit. Otherwise used is below half the SQ. Each submission
    // including its marker also fits below half, so their sum fits the ring.
    if (used >= threshold) {
        drain(state, post);
        used = 0;
    }
    used += static_cast<uint32_t>(chunks);
    const bool mark = record_completion || used >= threshold;
    if (mark) {
        ++post;
        if (post > kPayloadDepth) drain(state, post - kPayloadDepth);
    }

    uint64_t addr = reinterpret_cast<uint64_t>(src);
    while (bytes) {
        const auto size = static_cast<uint32_t>(bytes < kChunkBytes ? bytes : kChunkBytes);
        tail = append(c, tail, 6, addr, 0, size);
        bytes -= size;
        addr += size;
    }
    if (mark) {
        auto *payload =
            reinterpret_cast<__gm__ uint64_t *>(ws + h->payload_offset) + id * kPayloadDepth + post % kPayloadDepth;
        __builtin_cce_st_dev(post, payload, 0);
        tail = append(c, tail, 0, reinterpret_cast<uint64_t>(payload), reinterpret_cast<uint64_t>(&state->done), 8);
        ++used;
    }
    __builtin_cce_st_dev(post, &state->producer.post_id, 0);
    __builtin_cce_st_dev((uint64_t(tail) << 32) | used, &state->producer.tail_used, 0);
    ring(c->sq_reg_base, tail);
    return record_completion ? post : kUnrecorded;
#elif defined(__CPU_SIM) && defined(__DAV_VEC__)
    return record_completion ? 1 : sdma_cmo::kUnrecorded;
#else
    (void)record_completion;
    return 0;
#endif
}

inline __aicore__ bool a5_sdma_cmo_prefetch_wait(__gm__ uint8_t *ws, uint64_t post) {
    if (!ws || !post || post == sdma_cmo::kUnrecorded) return false;
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    using namespace sdma_cmo;
    const uint32_t id = a5_sdma_cmo_physical_aiv_id();
    auto *h = reinterpret_cast<__gm__ Header *>(ws);
    if (!valid(h, id)) return false;
    auto *state = reinterpret_cast<__gm__ State *>(ws + h->state_offset) + id;
    if (post > __builtin_cce_ld_dev(&state->producer.post_id, 0)) return false;
    drain(state, post);
    return true;
#elif defined(__CPU_SIM) && defined(__DAV_VEC__)
    return post == 1;
#else
    return false;
#endif
}
