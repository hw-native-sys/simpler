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
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <pto/cpu/linx/runtime.hpp>
#include <wse/group.h>
#include <cstdint>
#include <type_traits>
#include <wse/pipe_sync.h>

namespace {
namespace operator_linx {
struct Session {
    std::shared_ptr<pto::linx_cpu::CoreContext> core = std::make_shared<pto::linx_cpu::CoreContext>();
    unsigned entered = 0;
    unsigned departed = 0;
};
struct Registry {
    std::mutex mutex;
    std::map<void *, std::shared_ptr<Session>> sessions;
};
inline Registry &registry() {
    static Registry value;
    return value;
}
inline std::shared_ptr<Session> acquire(void *key, unsigned pe) {
    auto &pool = registry();
    std::lock_guard lock(pool.mutex);
    auto found = pool.sessions.find(key);
    if (found == pool.sessions.end()) {
        auto fresh = std::make_shared<Session>();
        found = pool.sessions.emplace(key, fresh).first;
    }
    auto &entry = found->second;
    if (entry->entered & (1u << pe)) throw std::logic_error("LINX Core4 PE entered the same block twice");
    entry->entered |= 1u << pe;
    return entry;
}
inline void release(void *key, const std::shared_ptr<Session> &session, unsigned pe) {
    auto &pool = registry();
    std::lock_guard lock(pool.mutex);
    session->departed |= 1u << pe;
    if (session->departed == session->entered) {
        const auto found = pool.sessions.find(key);
        if (found != pool.sessions.end() && found->second == session) pool.sessions.erase(found);
    }
}
inline void fail(pto::linx_cpu::CoreContext &core, std::exception_ptr error) {
    std::lock_guard lock(core.mutex);
    if (!core.error) core.error = error;
    core.changed.notify_all();
}
inline std::exception_ptr depart(pto::linx_cpu::CoreContext &core, unsigned pe) {
    std::lock_guard lock(core.mutex);
    core.finished |= 1u << pe;
    pto::linx_cpu::retireSharedExchanges(core);
    if ((core.arrived || core.barrierArrived) && !core.error)
        core.error = std::make_exception_ptr(std::invalid_argument("LINX Core4 participant left a collective"));
    if (core.finished == core.activeMask && !core.error) {
        for (const auto &[key, exchange] : core.sharedExchanges) {
            (void)key;
            if (!exchange->cells.empty() && !exchange->ready) {
                core.error =
                    std::make_exception_ptr(std::invalid_argument("LINX Core4 has an incomplete Shared writer"));
                break;
            }
        }
    }
    core.changed.notify_all();
    return core.error;
}
template <class Function>
void invoke(const int64_t *args, Function body) {
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    const auto pe = get_pe_id();
    if (!local || !local->block_group.context || local->block_group.size != 4 || pe < 0 || pe >= 4 ||
        local->block_group.rank != static_cast<unsigned>(pe) ||
        pto::linx_cpu::threadIndex() != static_cast<unsigned>(pe))
        throw std::invalid_argument("LINX Core4 requires the existing four physical WSE PEs");
    auto *key = local->block_group.context;
    auto session = acquire(key, static_cast<unsigned>(pe));
    auto *previous = pto::linx_cpu::currentCore;
    pto::linx_cpu::currentCore = session->core.get();
    try {
        // The runtime's bounded Block barrier admits the full cohort before PTO can wait on peers.
        wse::init_block_group(args).sync();
        body();
    } catch (...) {
        fail(*session->core, std::current_exception());
    }
    auto error = depart(*session->core, static_cast<unsigned>(pe));
    pto::linx_cpu::currentCore = previous;
    release(key, session, static_cast<unsigned>(pe));
    if (error) std::rethrow_exception(error);
}
}  // namespace operator_linx
}  // namespace

namespace dsv41 {
// Each PE owns both nibbles of every output byte. Publish whole bytes so
// the first store never needs the previous contents of the record.
template <int StrideBytes, class Group>
[[gnu::always_inline]] inline void store_fp4_group32(uint8_t *dst, Group &packed) {
    static_assert(std::is_same_v<typename Group::DType, __fp4_e2m1x2>);
    static_assert(Group::Loc == pto::Location::Vec && Group::Cols == 32 && Group::ValidCol == 32);
    static_assert(Group::BFractal == pto::BLayout::CubeM16 || Group::BFractal == pto::BLayout::CubeM32);
    static_assert(StrideBytes >= 16);
    using Bytes = pto::Tile<pto::Location::Vec, uint8_t, Group::Rows, 16, Group::BFractal, pto::DYNAMIC, 16>;
    static_assert(Group::LogicalTileBytes == Bytes::LogicalTileBytes);
    const int rows = packed.GetValidRow();
    Bytes bytes(rows);
    // Select all four bytes of each word in logical order, including on M16.
    // Channel 2i occupies the low nibble and channel 2i+1 the high nibble.
    pto::TUNPACK(bytes, packed, 0x0400);
    pto::global_tensor<uint8_t, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> output(dst, rows, 16, StrideBytes);
    pto::TSTORE(output, bytes);
}
}  // namespace dsv41

namespace index_cache_tile {
using namespace pto;
using BF = __bf16;

inline float expanded(uint16_t bits) { return __builtin_bit_cast(float, uint32_t(bits) << 16); }

using PackedPairs = VecTileM32<uint16_t, 32, 2, 16, 2>;

template <class Input>
__attribute__((always_inline)) inline void rotate_pairs(Input &packed, PackedPairs &interleaved, const float *cs) {
    using Words = VecTileM32<uint32_t, 32, 1, 16, 1>;
    using Pairs = VecTileM32<float, 32, 1, 16, 1>;
    using Bf16Pairs = VecTileM32<BF, 32, 2, 16, 1>;
    global_tensor<float, RowMajor<16, 2>> cos_mem(const_cast<float *>(cs)), sin_mem(const_cast<float *>(cs + 1));
    Pairs cosine, sine;
    TLOAD(cosine, cos_mem);
    TLOAD(sine, sin_mem);

    Words even_bits, odd_bits, even_wide, odd_wide;
    TUNPACK(even_bits, packed, 0x0200);
    TUNPACK(odd_bits, packed, 0x0202);
    TSHLS(even_wide, even_bits, 16);
    TSHLS(odd_wide, odd_bits, 16);
    auto x = reinterpret_tile<float>(even_wide);
    auto y = reinterpret_tile<float>(odd_wide);
    Pairs direct, cross, even, odd;
    TMUL(direct, x, cosine);
    TMUL(cross, y, sine);
    TSUB(even, direct, cross);
    TMUL(direct, y, cosine);
    TMUL(cross, x, sine);
    TADD(odd, direct, cross);

    Bf16Pairs even_bf16, odd_bf16;
    TCVT<LINX_RNE>(even_bf16, even);
    TCVT<LINX_RNE>(odd_bf16, odd);
    TCVT(even, even_bf16);
    TCVT(odd, odd_bf16);
    auto even_words = reinterpret_tile<uint32_t>(even);
    auto odd_words = reinterpret_tile<uint32_t>(odd);
    TUNPACK(even_bits, even_words, 0x0202);
    TUNPACK(odd_bits, odd_words, 0x0202);
    TPACK(interleaved, even_bits, odd_bits, 0x0202);
}

__attribute__((noinline)) inline void rotate(const uint16_t *input, uint16_t *output, const float *cs) {
    global_tensor<uint16_t, RowMajor<16, 2>> source(const_cast<uint16_t *>(input)), dest(output);
    PackedPairs packed, interleaved;
    TLOAD(packed, source);
    rotate_pairs(packed, interleaved, cs);
    TSTORE(dest, interleaved);
}
__attribute__((noinline)) inline uint16_t encode_main_group(const uint16_t *source, uint8_t *output) {
    using Bits = VecTileM16<uint16_t, 1, 16>;
    using Peak = VecTileM16<uint16_t, 1, 16, 1, 1>;
    using Values = VecTileM16<float, 1, 16>;
    using F4 = __fp4_e2m1x2;
    using Codes = VecTileM16<F4, 1, 16>;
    Bits bits, exponents;
    Peak maximum;
    uint16_t max_bits;
    global_tensor<uint16_t, RowMajor<1, 16>> in(const_cast<uint16_t *>(source));
    global_tensor<uint16_t, RowMajor<1, 1>> peak(&max_bits);
    TLOAD(bits, in);
    TANDS(exponents, bits, uint16_t(0x7f80));
    TROWMAX(maximum, exponents);
    TSTORE(peak, maximum);
    const unsigned e = *static_cast<volatile uint16_t *>(&max_bits) >> 7;
    const uint16_t scale = e == 255 ? 0x7f81 : e > 2 ? (e - 2) << 7 : 0;
    VecTileM16<uint8_t, 1, 8> bytes;
    global_tensor<uint8_t, RowMajor<1, 8>> payload(output);
    if (e == 255) {
        TEXPANDS(bytes, uint8_t{0});
        TSTORE(payload, bytes);
        return scale;
    }
    if (e == 0) TANDS(bits, bits, uint16_t(0x8000));
    auto input = reinterpret_tile<BF>(bits);
    Values values, scaled;
    TCVT(values, input);
    TMULS(scaled, values, expanded(0x7f00 - scale));
    Codes codes;
    Values lower, bounded;
    // Native packed-four overflow represents 4.0; finite saturation preserves
    // the source conversion's positive and negative 6.0 endpoints.
    TMAXS(lower, scaled, -6.0f);
    TMINS(bounded, lower, 6.0f);
    TCVT<LINX_RNE>(codes, bounded);
    // A packed TLSU store uses a wider transaction than this 8-byte Bailu
    // group. Stage the codes locally, then publish exactly the owned bytes.
    alignas(16) uint8_t packed[16];
    global_tensor<F4, RowMajor<1, 16>> dst(reinterpret_cast<F4 *>(packed));
    TSTORE(dst, codes);
    global_tensor<uint8_t, RowMajor<1, 8>> staging(packed);
    TLOAD(bytes, staging);
    TSTORE(payload, bytes);
    return scale;
}

}  // namespace index_cache_tile

namespace dsv41::indices {
template <class Index>
inline void row_indices(Index &out) {
    static constexpr uint32_t rows[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                          16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    pto::CubeTileM32<uint32_t, 32, 1, Index::ValidRow, 1> indices;
    pto::global_tensor<const uint32_t, pto::RowMajor<32, 1>> source(rows);
    pto::TLOAD(indices, source);
    pto::TROWEXPAND(out, indices);
}
}  // namespace dsv41::indices

namespace dsv41 {
using Ocp32Input = pto::VecTileM16<__bf16, 1, 32>;
using Ocp32Codes = pto::VecTileM16<__fp8_e4m3, 1, 32>;
using Ocp32Scale = pto::VecTileM16<uint8_t, 1, 1>;

// OCP MX32 derives its scale from the largest BF16 exponent in each group.
// Preserve scale-underflow, nonfinite and clipping semantics from the scalar exponent path.
template <unsigned Groups>
[[gnu::always_inline]] inline void quantize_ocp32_groups(
    pto::VecTileM16<__bf16, Groups, 32> &input, pto::VecTileM16<__fp8_e4m3, Groups, 32> &codes,
    pto::VecTileM16<uint8_t, Groups, 1> &scale
) {
    using namespace pto;
    using Word = VecTileM16<uint16_t, Groups, 1>;
    using Float = VecTileM16<float, Groups, 32>;
    VecTileM16<uint16_t, Groups, 32> masked;
    auto &magnitude = masked;
    VecTileM16<uint16_t, Groups, 32, Groups, 1> maximum;
    auto bits = reinterpret_tile<uint16_t>(input);
    TANDS(magnitude, bits, uint16_t{0x7f80});
    TROWMAX(maximum, magnitude);
    Word peak, exponent, clamped, byte, max_byte, zero_bits, nan_bits;
    Word biased, reciprocal_exponent, reciprocal_bits;
    TROWEXPAND(peak, maximum);
    TSHRS(exponent, peak, 7);
    TMAXS(clamped, exponent, 8);
    TSUBS(byte, clamped, 8);
    PredicateTile<Word> underflow, nonfinite;
    TCMPS<CmpMode::EQ>(underflow, byte, 0);
    TCMPS<CmpMode::EQ>(nonfinite, exponent, 255);
    TEXPANDS(max_byte, 255);
    TSEL(byte, nonfinite, max_byte, byte);
    TCVT(scale, byte);

    TEXPANDS(biased, 254);
    TSUB(reciprocal_exponent, biased, byte);
    TSHLS(reciprocal_bits, reciprocal_exponent, 7);
    TEXPANDS(zero_bits, 0);
    TEXPANDS(nan_bits, 0x7fc0);
    TSEL(reciprocal_bits, underflow, zero_bits, reciprocal_bits);
    TSEL(reciprocal_bits, nonfinite, nan_bits, reciprocal_bits);
    auto bf_reciprocal = reinterpret_tile<__bf16>(reciprocal_bits);
    VecTileM16<float, Groups, 1> reciprocal;
    TCVT(reciprocal, bf_reciprocal);
    Float values, scaled, lower, clipped;
    TCVT(values, input);
    TROWEXPANDMUL(scaled, values, reciprocal);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(codes, clipped);
}

[[gnu::always_inline]] inline void quantize_ocp32(Ocp32Input &input, Ocp32Codes &codes, Ocp32Scale &scale) {
    quantize_ocp32_groups<1>(input, codes, scale);
}

[[gnu::always_inline]] inline void
store_ocp32(Ocp32Codes &codes, Ocp32Scale &scale, __fp8_e4m3 *output, __fp8_e8m0 *output_scale) {
    pto::global_tensor<__fp8_e4m3, pto::RowMajor<1, 32>> dst(output);
    pto::global_tensor<uint8_t, pto::RowMajor<1, 1>> dst_scale(reinterpret_cast<uint8_t *>(output_scale));
    TSTORE(dst, codes);
    TSTORE(dst_scale, scale);
}

[[gnu::always_inline]] inline void quantize_ocp32(Ocp32Input &input, __fp8_e4m3 *output, __fp8_e8m0 *output_scale) {
    Ocp32Codes codes;
    Ocp32Scale scale;
    quantize_ocp32(input, codes, scale);
    store_ocp32(codes, scale, output, output_scale);
}

[[gnu::always_inline]] inline void quantize_ocp32(__bf16 *source, __fp8_e4m3 *codes, __fp8_e8m0 *scale) {
    Ocp32Input input;
    pto::global_tensor<__bf16, pto::RowMajor<1, 32>> in(source);
    TLOAD(input, in);
    quantize_ocp32(input, codes, scale);
}
}  // namespace dsv41

namespace dsv41 {
// Each PE publishes its local tile with a singleton TMOV. Mask bit (8 >> k)
// selects PE k for slot k. A PE completes all four reads only after all four
// members have published.
// The payload stays in shared tile registers and does not pass through SRAM.
template <class Local>
__attribute__((always_inline)) inline void
relay_core4(Local &from0, Local &from1, Local &from2, Local &from3, Local &local) {
    pto::SharedTile<Local> s0, s1, s2, s3;
    pto::TMOV<8>(s0, local);
    pto::TMOV<4>(s1, local);
    pto::TMOV<2>(s2, local);
    pto::TMOV<1>(s3, local);
    pto::TMOV(from0, s0);
    pto::TMOV(from1, s1);
    pto::TMOV(from2, s2);
    pto::TMOV(from3, s3);
}

// The compressor folds FP32 partials in increasing PE order.
template <class Local>
__attribute__((always_inline)) inline void sum_core4_ordered(Local &sum, Local &local) {
    Local s0, s1, s2, s3, s01, s012;
    relay_core4(s0, s1, s2, s3, local);
    pto::TADD(s01, s0, s1);
    pto::TADD(s012, s01, s2);
    pto::TADD(sum, s012, s3);
}
}  // namespace dsv41

namespace peer {
// The valid-column mask makes tails exact, including packed query records and
// headers.
inline void copy_bytes(void *destination, const void *source, uint64_t bytes) {
    auto *dst = reinterpret_cast<uint8_t *>(destination);
    auto *src = reinterpret_cast<const uint8_t *>(source);
    while (bytes) {
        const auto count = bytes < 128 ? bytes : 128;
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> value(count);
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> from(const_cast<uint8_t *>(src)), to(dst);
        pto::TLOAD(value, from);
        pto::TSTORE(to, value);
        src += count;
        dst += count;
        bytes -= count;
    }
}

// Each PE owns a disjoint byte interval. Mask the last tile so adjacent fields stay intact.
inline void zero_bytes(void *destination, uint64_t bytes, unsigned pe) {
    auto *dst = static_cast<uint8_t *>(destination);
    const uint64_t end = bytes * (pe + 1) / 4;
    for (uint64_t start = bytes * pe / 4; start < end; start += 128) {
        const auto width = end - start < 128 ? end - start : 128;
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> value(width);
        pto::TEXPANDS(value, uint8_t{0});
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> output(dst + start);
        pto::TSTORE(output, value);
    }
}
}  // namespace peer
