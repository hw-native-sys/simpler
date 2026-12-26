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
#include <array>
#include <cstring>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "../../../../common/linx_core_context.h"
#include "../orchestration/frontend_abi.hpp"
#include "q_path.hpp"

namespace dsv41_frontend {
inline uint8_t *address(int64_t argument) {
    const auto &t = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}

struct QBcastDesc {
    std::array<uint32_t, 16> indices;
    std::array<wse::CollectiveBuffer, 16> buffers;
};

struct QPostPlan {
    uint32_t mode;
    uint32_t half_bytes;
    uint32_t in_gather;
    uint32_t is_rep;
    uint32_t in_scatter;
    uint32_t scatter_n;
    uint32_t is_w_home;
    uint32_t is_receiver;
    uint32_t copy_weight;
    uint32_t pack_src_rel;
    uint32_t gather_dst_rel;
    uint32_t a2a_src_rel;
    uint32_t a2a_dst_rel;
    uint32_t packet_src_rel;
    uint32_t packet_dst_rel;
    uint32_t w_scatter_src_rel;
    uint32_t bcast_count;
    uint32_t bcast_token[2];
    uint32_t bcast_size[2];
    uint32_t bcast_local[2];
    uint32_t pad;
    uint64_t src_half_addrs[8];
    uint64_t w_home_addr;
    uint64_t dst_rope_addr;
    uint64_t dst_weight_addr;
    uint8_t half_map[64];
    uint8_t w_scatter_tok[9];
    uint8_t w_pad[3];
    std::array<uint32_t, 8> gather_indices;
    std::array<wse::CollectiveBuffer, 8> gather_buffers;
    std::array<uint32_t, 8> a2a_indices;
    std::array<wse::CollectiveBuffer, 8> a2a_buffers;
    std::array<uint32_t, 9> scatter_indices;
    std::array<wse::CollectiveBuffer, 9> scatter_buffers;
    QBcastDesc bcast[2];
};
static_assert(sizeof(QPostPlan) == 2312);

template <unsigned N>
inline void run_qbcast(const int64_t *args, wse::Group group, const QBcastDesc &d, uint32_t bytes) {
    std::array<uint32_t, N> idx{};
    std::array<wse::CollectiveBuffer, N> buf{};
    for (unsigned i = 0; i < N; ++i) {
        idx[i] = d.indices[i];
        buf[i] = d.buffers[i];
    }
    wse::broadcast(args, dsv41::collective_group(group, idx), buf, bytes);
}

inline void dispatch_qbcast(const int64_t *args, wse::Group group, const QBcastDesc &d, unsigned n, uint32_t bytes) {
    switch (n) {
    case 2:
        run_qbcast<2>(args, group, d, bytes);
        break;
    case 3:
        run_qbcast<3>(args, group, d, bytes);
        break;
    case 4:
        run_qbcast<4>(args, group, d, bytes);
        break;
    case 5:
        run_qbcast<5>(args, group, d, bytes);
        break;
    case 6:
        run_qbcast<6>(args, group, d, bytes);
        break;
    case 7:
        run_qbcast<7>(args, group, d, bytes);
        break;
    case 8:
        run_qbcast<8>(args, group, d, bytes);
        break;
    case 9:
        run_qbcast<9>(args, group, d, bytes);
        break;
    case 10:
        run_qbcast<10>(args, group, d, bytes);
        break;
    case 11:
        run_qbcast<11>(args, group, d, bytes);
        break;
    case 12:
        run_qbcast<12>(args, group, d, bytes);
        break;
    case 13:
        run_qbcast<13>(args, group, d, bytes);
        break;
    case 14:
        run_qbcast<14>(args, group, d, bytes);
        break;
    case 15:
        run_qbcast<15>(args, group, d, bytes);
        break;
    case 16:
        run_qbcast<16>(args, group, d, bytes);
        break;
    default:
        __builtin_trap();
    }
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
#ifdef DSV41_C2_FUSED_Q
    if (p.profile != 3) __builtin_trap();
#endif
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
        uint8_t *base = address(args[0]), *source = address(args[1]), *control = address(args[2]);
        if (args[3] == 1) {
            const auto *tasks = reinterpret_cast<const Projection *>(base);
            for (unsigned i = 0; i < tasks[0].count; ++i) {
                const auto &p = tasks[i];
                if (p.width == 1280) project<1280>(p, base, source, control);
                else if (p.width == 128) project<128>(p, base, source, control);
                else __builtin_trap();
            }
        } else if ((args[3] & 0xff) == 2 || (args[3] & 0xff) == 3) {
            const auto *tasks = reinterpret_cast<const Post *>(control);
            const auto block = wse::init_block_group(args);
            const unsigned lease = args[3] >> 8;
            const unsigned pe = get_pe_id();
            if (lease) {
                const auto &plan_t = *reinterpret_cast<const Tensor *>(args[1]);
                auto *plan_bytes = reinterpret_cast<uint8_t *>(plan_t.buffer.addr) + plan_t.start_offset;
                auto group = wse::init_group(args, lease - 1);
                pipe_sync();
                group.sync();
                const auto *words = reinterpret_cast<const uint32_t *>(plan_bytes);
                if (words[0] == 1) {
                    const auto &p = *reinterpret_cast<const QPostPlan *>(plan_bytes);
                    const uint32_t hb = p.half_bytes;
                    const uint32_t block_bytes = 8u * hb;
                    const uint32_t packet_bytes = 64u * hb + 64u;
                    if (pe == 0) {
                        if (p.in_gather) {
                            auto *pack = plan_bytes + p.pack_src_rel;
                            for (unsigned t = 0; t < 8; ++t) {
                                if (p.src_half_addrs[t]) {
                                    std::memcpy(
                                        pack + t * hb, reinterpret_cast<const uint8_t *>(p.src_half_addrs[t]), hb
                                    );
                                }
                            }
                            pipe_sync();
                            wse::gather(
                                args, dsv41::collective_group(group, p.gather_indices), p.gather_buffers, block_bytes
                            );
                        }
                        if (p.is_rep) {
                            pipe_sync();
                            const auto *gd = plan_bytes + p.gather_dst_rel;
                            auto *as = plan_bytes + p.a2a_src_rel;
                            auto *ad = plan_bytes + p.a2a_dst_rel;
                            for (unsigned dt = 0; dt < 8; ++dt) {
                                for (unsigned m = 0; m < 8; ++m) {
                                    std::memcpy(as + (dt * 8u + m) * hb, gd + (m * 8u + dt) * hb, hb);
                                }
                            }
                            pipe_sync();
                            wse::alltoall(
                                args, dsv41::collective_group(group, p.a2a_indices), p.a2a_buffers, block_bytes
                            );
                            pipe_sync();
                            auto *ps = plan_bytes + p.packet_src_rel;
                            for (unsigned slot = 0; slot < 64; ++slot) {
                                std::memcpy(ps + unsigned(p.half_map[slot]) * hb, ad + slot * hb, hb);
                            }
                            pipe_sync();
                        }
                        if (p.is_w_home) {
                            const auto *w_src = reinterpret_cast<const uint8_t *>(p.w_home_addr);
                            auto *ws = plan_bytes + p.w_scatter_src_rel;
                            for (unsigned i = 0; i < p.scatter_n; ++i) {
                                const unsigned tok = p.w_scatter_tok[i];
                                if (tok < 8) std::memcpy(ws + i * 64u, w_src + tok * 64u, 64u);
                            }
                            pipe_sync();
                        }
                        if (p.in_scatter) {
                            if (p.scatter_n == 8) {
                                std::array<uint32_t, 8> idx{};
                                std::array<wse::CollectiveBuffer, 8> buf{};
                                for (unsigned i = 0; i < 8; ++i) {
                                    idx[i] = p.scatter_indices[i];
                                    buf[i] = p.scatter_buffers[i];
                                }
                                wse::scatter(args, dsv41::collective_group(group, idx), buf, 64u);
                            } else {
                                wse::scatter(
                                    args, dsv41::collective_group(group, p.scatter_indices), p.scatter_buffers, 64u
                                );
                            }
                        }
                        for (unsigned tok = 0; tok < 8; ++tok) {
                            for (unsigned s = 0; s < p.bcast_count; ++s) {
                                if (p.bcast_token[s] != tok) continue;
                                if (p.bcast_local[s]) {
                                    pipe_sync();
                                    std::memcpy(
                                        plan_bytes + p.packet_dst_rel, plan_bytes + p.packet_src_rel, packet_bytes
                                    );
                                    pipe_sync();
                                } else {
                                    dispatch_qbcast(args, group, p.bcast[s], p.bcast_size[s], packet_bytes);
                                }
                            }
                        }
                    }
                    pipe_sync();
                    block.sync();
                    if (p.is_receiver) {
                        const auto *pd = plan_bytes + p.packet_dst_rel;
                        auto *rope = reinterpret_cast<uint8_t *>(p.dst_rope_addr);
                        const uint32_t quarter = 16u * hb;
                        std::memcpy(rope + pe * quarter, pd + pe * quarter, quarter);
                        if (pe == 0 && p.copy_weight) {
                            std::memcpy(reinterpret_cast<uint8_t *>(p.dst_weight_addr), pd + 64u * hb, 64u);
                        }
                        pipe_sync();
                        block.sync();
                    }
                } else {
                    if (pe == 0) {
                        static constexpr auto indices = [] {
                            std::array<uint32_t, 120> ranks{};
                            for (unsigned i = 0; i < 120; ++i)
                                ranks[i] = 4 * i;
                            return ranks;
                        }();
                        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 4);
                        wse::alltoallv(
                            args, dsv41::collective_group(group, indices), sends, words[1], {words[2], words[3]}
                        );
                    }
                    block.sync();
                }
                if ((args[3] & 0xff) == 3) return;
            }
            for (unsigned i = 0; i < tasks[0].count; ++i)
                post(tasks[i], base, lease ? base : source, control);
        } else __builtin_trap();
        pipe_sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { frontend_entry4threads(args); }
