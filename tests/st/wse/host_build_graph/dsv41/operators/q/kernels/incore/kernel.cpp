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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../orchestration/frontend_abi.hpp"
#include "q_path.hpp"

namespace dsv41_frontend {
inline constexpr uint32_t PostCommBytes = 24576u;
inline constexpr uint32_t NotifyAreaBytes = 1152u;

struct alignas(64) PostPlanHeader {
    uint32_t hop_recv_count;
    uint32_t send_pair_count;
    uint32_t recv_pair_count;
    uint32_t self_copy_count;
    uint32_t payload_sram_off;
};

struct SelfCopy {
    uint32_t src_offset;
    uint32_t dst_offset;
    uint32_t bytes;
};

struct PairSend {
    wse::CollectiveGroup<2> pair;
    uint32_t first_send;
    uint32_t send_count;
};

struct PairRecv {
    wse::CollectiveGroup<2> pair;
    uint32_t notify_offset;
    uint32_t bytes;
};

inline uint32_t decode_bytes(uint32_t code) {
    if (code == 0u) return 64u;
    if (code == 1u) return 128u;
    if (code == 2u) return 256u;
    if (code == 3u) return 512u;
    __builtin_trap();
}

inline uint8_t *address(int64_t argument) {
    const auto &t = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}

template <int Width>
inline void project(const Projection &p, uint8_t *base, uint8_t *codes, uint8_t *scales) {
    dsv41_q_path::project_qb_rope<Width>(
        base, reinterpret_cast<__fp8_e4m3 *>(codes), reinterpret_cast<__fp8_e4m3 *>(base + p.weight),
        reinterpret_cast<__fp8_e8m0 *>(scales), reinterpret_cast<__fp8_e8m0 *>(base + p.scales),
        reinterpret_cast<float *>(base + p.sine), reinterpret_cast<float *>(base + p.cosine), p.output, p.channel
    );
}

inline void post(const Post &p, uint8_t *base, uint8_t *rope, uint8_t *control) {
    const auto offset = p.rope;
    auto *output = base + p.record;
#ifdef DSV41_C2_FUSED_Q
    auto *sine = reinterpret_cast<float *>(control + sizeof(Post));
    dsv41_q_path::quantize_fused_q(output, reinterpret_cast<float *>(rope + offset), p.heads, sine, sine + 64);
#else
    auto *input = reinterpret_cast<__bf16 *>(rope + offset);
    if (p.profile == 2) dsv41_q_path::quantize_roped_q(output, input, p.heads);
    else if (p.profile == 0)
        dsv41_q_path::hadamard_quant_q<true>(
            output, input, reinterpret_cast<__bf16 *>(control + p.hadamard), p.heads, p.factor
        );
    else if (p.profile == 1)
        dsv41_q_path::hadamard_quant_q<false>(
            output, input, reinterpret_cast<__bf16 *>(control + p.hadamard), p.heads, p.factor
        );
    else __builtin_trap();
#endif
}
}  // namespace dsv41_frontend

extern "C" void frontend_entry4threads(int64_t *args) {
    using namespace dsv41_frontend;
    operator_linx::invoke(args, [&] {
        const uint64_t tag = static_cast<uint64_t>(args[3]);
        const unsigned mode = static_cast<unsigned>(tag & 0xffu);
        if (mode == 4u) {
            if (get_pe_id() == 0) {
                const uint32_t local_core = static_cast<uint32_t>((tag >> 8) & 0xffu);
                const uint32_t count = static_cast<uint32_t>((tag >> 16) & 0xffu);
                const uint32_t device = static_cast<uint32_t>(tag >> 32);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t p = i / 2u;
                    const uint64_t lo = static_cast<uint64_t>(args[4 + 3 * p + (i % 2u)]);
                    const uint64_t hi =
                        (static_cast<uint64_t>(args[4 + 3 * p + 2u]) >> (32u * (i % 2u))) & 0xffffffffull;
                    const uint32_t src_off = static_cast<uint32_t>(lo & 0xfffffffu);
                    const uint32_t dst_off = static_cast<uint32_t>((lo >> 28) & 0xfffffffu);
                    const uint32_t dst_core = static_cast<uint32_t>(lo >> 56);
                    const uint32_t notify_off = static_cast<uint32_t>(hi & 0xfffffffu);
                    const uint32_t bytes = decode_bytes(static_cast<uint32_t>((hi >> 28) & 0x3u));
                    wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
                    wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
                    wse::alltoallv(args, pair, &send, 1u, {});
                }
            }
            pipe_sync();
            return;
        }
        uint8_t *base = address(args[0]), *source = address(args[1]), *control = address(args[2]);
        if (mode == 1u) {
            const auto *tasks = reinterpret_cast<const Projection *>(base);
            for (unsigned i = 0; i < tasks[0].count; ++i) {
                const auto &p = tasks[i];
                if (p.width == 1280) project<1280>(p, base, source, control);
                else if (p.width == 128) project<128>(p, base, source, control);
                else __builtin_trap();
            }
        } else if (mode == 2u || mode == 3u) {
            if (mode == 3u) {
                if (get_pe_id() == 0) {
                    const auto &payload = *reinterpret_cast<const Tensor *>(args[0]);
                    const uint8_t *comm = base + payload.nbytes() - PostCommBytes + NotifyAreaBytes;
                    const auto &hdr = *reinterpret_cast<const PostPlanHeader *>(comm);
                    const auto *hops = reinterpret_cast<const PairRecv *>(comm + sizeof(hdr));
                    const auto *spairs = reinterpret_cast<const PairSend *>(hops + hdr.hop_recv_count);
                    uint32_t total_sends = 0;
                    for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
                        total_sends += spairs[i].send_count;
                    const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(spairs + hdr.send_pair_count);
                    const auto *rpairs = reinterpret_cast<const PairRecv *>(sends + total_sends);
                    const auto *copies = reinterpret_cast<const SelfCopy *>(rpairs + hdr.recv_pair_count);
                    const uint64_t local_base = reinterpret_cast<uint64_t>(base) - hdr.payload_sram_off;
                    for (uint32_t i = 0; i < hdr.hop_recv_count; ++i)
                        wse::alltoallv(args, hops[i].pair, nullptr, 0, {hops[i].notify_offset, hops[i].bytes});
                    for (uint32_t i = 0; i < hdr.self_copy_count; ++i)
                        wse::detail::tile_copy(
                            local_base + copies[i].dst_offset, local_base + copies[i].src_offset, copies[i].bytes
                        );
                    for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
                        wse::alltoallv(args, spairs[i].pair, sends + spairs[i].first_send, spairs[i].send_count, {});
                    for (uint32_t i = 0; i < hdr.recv_pair_count; ++i)
                        wse::alltoallv(args, rpairs[i].pair, nullptr, 0, {rpairs[i].notify_offset, rpairs[i].bytes});
                }
                pipe_sync();
                wse::init_block_group(args).sync();
            }
            const auto *tasks = reinterpret_cast<const Post *>(control);
            for (unsigned i = 0; i < tasks[0].count; ++i)
                post(tasks[i], base, mode == 2u ? source : base, control);
        } else __builtin_trap();
        pipe_sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { frontend_entry4threads(args); }
