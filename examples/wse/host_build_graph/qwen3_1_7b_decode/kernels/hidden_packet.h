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
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace qwen::hidden_packet {
constexpr unsigned ROWS = 32;

// Fixed-size exponent-delta blocks keep each PE's archive prefix contiguous.
// A sentinel requests the corresponding raw block from the fallback window.
template <unsigned Bits = 4>
inline bool encode_archive(const uint16_t *src, uint8_t *out) {
    unsigned low = 255;
    unsigned high = 0;
    for (unsigned j = 0; j < ROWS; ++j) {
        if ((src[j] & 0x7fff) == 0) continue;
        const unsigned exponent = (src[j] >> 7) & 255u;
        low = std::min(low, exponent);
        high = std::max(high, exponent);
    }
    if (low > high) low = high;
    if (low == 255 || high - low > ((1u << Bits) - 2)) {
        out[0] = 255;
        std::fill_n(out + 1, ROWS + ROWS * Bits / 8, 0);
        return false;
    }
    out[0] = static_cast<uint8_t>(low);
    auto delta = [low](uint16_t value) {
        return (value & 0x7fff) == 0 ? 0u : ((value >> 7) & 255u) - low + 1;
    };
    for (unsigned j = 0; j < ROWS; ++j)
        out[1 + j] = ((src[j] >> 8) & 0x80) | (src[j] & 0x7f);
    if constexpr (Bits == 4) {
        for (unsigned j = 0; j < ROWS; j += 2)
            out[1 + ROWS + j / 2] = delta(src[j]) | (delta(src[j + 1]) << 4);
    } else {
        for (unsigned block = 0; block < ROWS; block += 8) {
            uint64_t deltas = 0;
            for (unsigned j = 0; j < 8; ++j)
                deltas |= uint64_t(delta(src[block + j])) << (Bits * j);
            for (unsigned byte = 0; byte < Bits; ++byte)
                out[1 + ROWS + block / 8 * Bits + byte] = deltas >> (8 * byte);
        }
    }
    return true;
}
template <unsigned Bits = 4>
inline bool decode_archive(const uint8_t *src, uint16_t *out) {
    if (src[0] == 255) return false;
    auto restore = [src, out](unsigned j, unsigned delta) {
        const unsigned sign_frac = src[1 + j];
        const unsigned exponent = delta == 0 ? 0u : src[0] + delta - 1;
        out[j] = ((sign_frac & 0x80) << 8) | (exponent << 7) | (sign_frac & 0x7f);
    };
    if constexpr (Bits == 4) {
        for (unsigned j = 0; j < ROWS; ++j)
            restore(j, (src[1 + ROWS + j / 2] >> (4 * (j % 2))) & 15u);
    } else {
        for (unsigned block = 0; block < ROWS; block += 8) {
            uint64_t deltas = 0;
            for (unsigned byte = 0; byte < Bits; ++byte)
                deltas |= uint64_t(src[1 + ROWS + block / 8 * Bits + byte]) << (8 * byte);
            for (unsigned j = 0; j < 8; ++j)
                restore(block + j, (deltas >> (Bits * j)) & ((1u << Bits) - 1));
        }
    }
    return true;
}

// The high bit selects the four-bit format with four absolute exponents.
// Both formats occupy 53 bytes, so each collector range is a contiguous copy.
constexpr unsigned FFN_OUTLIERS = 4;
constexpr unsigned FFN_BYTES = 1 + ROWS + ROWS / 2 + FFN_OUTLIERS;
constexpr unsigned FFN_ESCAPE = 15;
constexpr unsigned FFN_ESCAPE_FORMAT = 128;
static_assert(FFN_BYTES == 1 + ROWS + ROWS * 5 / 8);

inline unsigned exponent(uint16_t value) { return (value >> 7) & 255u; }

template <unsigned Outliers, bool Tagged = false>
inline bool encode_escape_archive(const uint16_t *src, uint8_t *out) {
    unsigned highs[Outliers + 1]{};
    for (unsigned j = 0; j < ROWS; ++j) {
        unsigned e = exponent(src[j]);
        for (auto &high : highs) {
            if (e <= high) continue;
            const unsigned previous = high;
            high = e;
            e = previous;
        }
    }
    constexpr unsigned span = FFN_ESCAPE - 2;
    unsigned low = 255;
    for (unsigned high : highs) {
        const unsigned first = high - std::min(span, high);
        if (Tagged && first >= FFN_ESCAPE_FORMAT - 1) continue;
        unsigned outside = 0;
        for (unsigned j = 0; j < ROWS; ++j) {
            if ((src[j] & 0x7fffu) != 0 && exponent(src[j]) - first > span && ++outside > Outliers) break;
        }
        if (outside <= Outliers) {
            low = first;
            break;
        }
    }
    out[0] = low | (Tagged ? FFN_ESCAPE_FORMAT : 0);
    std::fill_n(out + 1, ROWS + ROWS / 2 + Outliers, 0);
    if (low == 255) return false;
    unsigned exceptions = 0;
    for (unsigned j = 0; j < ROWS; ++j) {
        out[1 + j] = ((src[j] >> 8) & 0x80) | (src[j] & 0x7f);
        if ((src[j] & 0x7fffu) == 0) continue;
        const unsigned exp = exponent(src[j]);
        unsigned delta = exp - low;
        if (delta > span) {
            delta = FFN_ESCAPE - 1;
            out[1 + ROWS + ROWS / 2 + exceptions++] = exp;
        }
        out[1 + ROWS + j / 2] |= (delta + 1) << (4 * (j % 2));
    }
    return true;
}

template <bool Tagged = false>
inline bool decode_escape_archive(const uint8_t *src, uint16_t *out) {
    if (src[0] == 255) return false;
    const unsigned base = Tagged ? src[0] & (FFN_ESCAPE_FORMAT - 1) : src[0];
    unsigned exceptions = 0;
    for (unsigned j = 0; j < ROWS; ++j) {
        const unsigned delta = (src[1 + ROWS + j / 2] >> (4 * (j % 2))) & 15u;
        unsigned exp = delta ? base + delta - 1 : 0;
        if (delta == FFN_ESCAPE) exp = src[1 + ROWS + ROWS / 2 + exceptions++];
        const unsigned sign_frac = src[1 + j];
        out[j] = ((sign_frac & 0x80) << 8) | (exp << 7) | (sign_frac & 0x7f);
    }
    return true;
}

inline bool encode_ffn_archive(const uint16_t *src, uint8_t *out) {
    if (encode_archive<5>(src, out) && out[0] < FFN_ESCAPE_FORMAT) return true;
    return encode_escape_archive<FFN_OUTLIERS, true>(src, out);
}

inline bool decode_ffn_archive(const uint8_t *src, uint16_t *out) {
    if (src[0] < FFN_ESCAPE_FORMAT) return decode_archive<5>(src, out);
    return decode_escape_archive<true>(src, out);
}

constexpr unsigned FFN_MAX_RECORD_BYTES = 1 + ROWS * sizeof(uint16_t);
// Codes 0 to 7 hold deltas -8 to -1, codes 8 to 14 hold 7 to 13, and 15 holds exponent zero.
constexpr unsigned STREAM_NIBBLE_ESCAPE = 0x83;
constexpr unsigned STREAM_RESIDUAL_PREFIX = 0x82;
constexpr unsigned STREAM_RAW = 255;

template <unsigned Bits, unsigned Count, bool NibbleEscape = false>
inline unsigned encode_codes(const uint16_t *src, uint8_t *out, unsigned base) {
    static_assert(!NibbleEscape || Bits == 3);
    constexpr unsigned escape = (1u << Bits) - 1;
    auto *codes = out + (Count + 2);
    auto *outliers = codes + Count * Bits / 8;
    unsigned exceptions = 0;
    static_assert(Count % 8 == 0 && (Bits == 3 || Bits == 4));
    out[0] = NibbleEscape ? STREAM_NIBBLE_ESCAPE : Bits;
    out[1] = base;
    const auto append_escape = [&](unsigned exp) {
        if constexpr (NibbleEscape) {
            const unsigned code = exp == 0 ? 15 : exp < base ? exp + 8 - base : exp + 1 - base;
            if (exceptions++ % 2) *outliers++ |= code << 4;
            else *outliers = code;
        } else {
            *outliers++ = exp;
        }
    };
#if defined(__aarch64__)
    if constexpr (Count >= 128) {
        using Words = uint32_t __attribute__((vector_size(16)));
        using Lanes = uint16_t __attribute__((vector_size(16)));
        using Halfwords = uint16_t __attribute__((vector_size(8)));
        using Bytes = uint8_t __attribute__((vector_size(8)));
        const Words low_shifts{0, Bits, 2 * Bits, 3 * Bits};
        const Words high_shifts{4 * Bits, 5 * Bits, 6 * Bits, 7 * Bits};
        const uint16_t first = base;
        constexpr uint32_t escape_positions = Bits == 3 ? 0x249249 : 0x11111111;
        for (unsigned block = 0; block < Count; block += 8) {
            Lanes words;
            std::memcpy(&words, src + block, sizeof(words));
            const auto deltas = ((words >> 7) & uint16_t(255)) - first;
            const auto clipped = static_cast<Lanes>(deltas > uint16_t(escape));
            const auto codes8 = (deltas & ~clipped) | (clipped & uint16_t(escape));
            const Halfwords low = __builtin_shufflevector(codes8, codes8, 0, 1, 2, 3);
            const Halfwords high = __builtin_shufflevector(codes8, codes8, 4, 5, 6, 7);
            const auto lo = __builtin_convertvector(low, Words) << low_shifts;
            const auto hi = __builtin_convertvector(high, Words) << high_shifts;
            const auto parts = lo | hi;
            const uint32_t packed = parts[0] | parts[1] | parts[2] | parts[3];
            const auto sig = __builtin_convertvector(((words >> 8) & uint16_t(128)) | (words & uint16_t(127)), Bytes);
            std::memcpy(out + 2 + block, &sig, sizeof(sig));
            for (unsigned byte = 0; byte < Bits; ++byte)
                *codes++ = packed >> (8 * byte);
            uint32_t marks = packed;
            for (unsigned bit = 1; bit < Bits; ++bit)
                marks &= packed >> bit;
            marks &= escape_positions;
            while (marks) {
                append_escape(exponent(src[block + static_cast<unsigned>(__builtin_ctz(marks)) / Bits]));
                marks &= marks - 1;
            }
        }
        return outliers - out + exceptions % 2;
    }
#endif
    for (unsigned block = 0; block < Count; block += 8) {
        uint32_t packed = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            const unsigned i = block + lane;
            const unsigned exp = exponent(src[i]);
            unsigned delta = exp - base;
            if (delta >= escape) {
                append_escape(exp);
                delta = escape;
            }
            out[2 + i] = (src[i] & 0x7f) | ((src[i] >> 8) & 0x80);
            packed |= delta << (lane * Bits);
        }
        for (unsigned byte = 0; byte < Bits; ++byte)
            *codes++ = packed >> (byte * 8);
    }
    return outliers - out + exceptions % 2;
}

template <unsigned Count = ROWS>
inline unsigned encode_stream(const uint16_t *src, uint8_t *out) {
    constexpr unsigned raw_bytes = 1 + Count * sizeof(uint16_t);
    constexpr unsigned three_bit_bytes = Count + 2 + Count * 3 / 8;
    unsigned total = 0, nonzero = 0;
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned exp = exponent(src[i]);
        total += exp;
        nonzero += exp != 0;
    }
    const unsigned center = nonzero ? (total + nonzero / 2) / nonzero : 0;
    unsigned base3 = std::min(249u, center - std::min(center, 3u));
    unsigned exceptions3 = 0;
    unsigned drop = 0, gain = 0;
    bool nibble = base3 >= 8 && base3 <= 241;
    bool lower_nibble = base3 >= 9 && base3 <= 242;
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned exp = exponent(src[i]);
        const unsigned delta = exp - base3;
        exceptions3 += delta >= 7;
        nibble &= exp == 0 || exp + 8 - base3 < 22;
        drop += delta == 6;
        gain += exp + 1 == base3;
        lower_nibble &= exp == 0 || exp + 9 - base3 < 22;
    }
    auto stream_size = [](unsigned count, bool compact) {
        return three_bit_bytes + (compact ? (count + 1) / 2 : count);
    };
    unsigned bytes3 = stream_size(exceptions3, nibble);
    // A lower base replaces the upper endpoint with the exponent just below the window.
    const unsigned lower = stream_size(exceptions3 + drop - gain, lower_nibble);
    if (base3 && lower < bytes3) {
        --base3;
        bytes3 = lower;
        nibble = lower_nibble;
    }
    constexpr unsigned four_bit_bytes = Count + 2 + Count / 2;
    if (bytes3 <= four_bit_bytes)
        return nibble ? encode_codes<3, Count, true>(src, out, base3) : encode_codes<3, Count>(src, out, base3);
    const unsigned base4 = std::min(241u, center - std::min(center, 7u));
    unsigned bytes4 = four_bit_bytes;
    for (unsigned i = 0; i < Count; ++i)
        bytes4 += exponent(src[i]) - base4 >= 15;
    if (std::min(bytes3, bytes4) >= raw_bytes) {
        out[0] = STREAM_RAW;
        std::memcpy(out + 1, src, Count * sizeof(uint16_t));
        return raw_bytes;
    }
    if (bytes4 < bytes3) return encode_codes<4, Count>(src, out, base4);
    return nibble ? encode_codes<3, Count, true>(src, out, base3) : encode_codes<3, Count>(src, out, base3);
}

template <unsigned Bits, unsigned Count, bool NibbleEscape = false>
inline unsigned decode_codes(const uint8_t *src, unsigned available, uint16_t *out) {
    static_assert(!NibbleEscape || Bits == 3);
    constexpr unsigned fixed_bytes = (Count + 2) + Count * Bits / 8;
    constexpr unsigned escape = (1u << Bits) - 1;
    if (available < fixed_bytes) return 0;
    const auto *codes = src + (Count + 2);
    const auto *outliers = src + fixed_bytes;
    const auto *end = src + available;
    unsigned exceptions = 0;
    if constexpr (NibbleEscape)
        if (src[1] < 8 || src[1] > 241) return 0;
    static_assert(Count % 8 == 0 && (Bits == 3 || Bits == 4));
    constexpr uint32_t escape_positions = Bits == 3 ? 0x249249 : 0x11111111;
#if defined(__aarch64__)
    using Words = uint32_t __attribute__((vector_size(16)));
    using Halfwords = uint16_t __attribute__((vector_size(8)));
    using Lanes = uint16_t __attribute__((vector_size(16)));
    using Bytes = uint8_t __attribute__((vector_size(8)));
    const Words low_shifts{0, Bits, 2 * Bits, 3 * Bits};
    const Words high_shifts{4 * Bits, 5 * Bits, 6 * Bits, 7 * Bits};
    const uint16_t base = src[1];
#endif
    for (unsigned block = 0; block < Count; block += 8, codes += Bits) {
        uint32_t packed = 0;
        for (unsigned byte = 0; byte < Bits; ++byte)
            packed |= uint32_t(codes[byte]) << (byte * 8);
#if defined(__aarch64__)
        // Expand the eight fixed-width exponents together before patching escape codes.
        const Words word{packed, packed, packed, packed};
        const auto lo = __builtin_convertvector(word >> low_shifts, Halfwords);
        const auto hi = __builtin_convertvector(word >> high_shifts, Halfwords);
        const Lanes deltas = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
        const auto exponents = ((deltas & uint16_t(escape)) + base) & uint16_t(255);
        Bytes bytes;
        std::memcpy(&bytes, src + 2 + block, sizeof(bytes));
        const auto sig = __builtin_convertvector(bytes, Lanes);
        const auto values = ((sig & uint16_t(128)) << 8) | (exponents << 7) | (sig & uint16_t(127));
        std::memcpy(out + block, &values, sizeof(values));
#else
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned exp = src[1] + ((packed >> (i * Bits)) & escape);
            const unsigned sig = src[2 + block + i];
            out[block + i] = ((sig & 0x80) << 8) | ((exp & 255) << 7) | (sig & 0x7f);
        }
#endif
        uint32_t marks = packed;
        for (unsigned bit = 1; bit < Bits; ++bit)
            marks &= packed >> bit;
        marks &= escape_positions;
        while (marks) {
            if (outliers == end) return 0;
            const unsigned index = block + static_cast<unsigned>(__builtin_ctz(marks)) / Bits;
            unsigned exp;
            if constexpr (NibbleEscape) {
                const unsigned code = (*outliers >> (4 * (exceptions % 2))) & 15;
                exp = code == 15 ? 0 : code < 8 ? src[1] + code - 8 : src[1] + code - 1;
                outliers += exceptions++ % 2;
            } else {
                exp = *outliers++;
            }
            out[index] = (out[index] & 0x807f) | (uint16_t(exp) << 7);
            marks &= marks - 1;
        }
    }
    return outliers - src + exceptions % 2;
}

template <unsigned Count = ROWS>
inline unsigned decode_residual_prefix(const uint8_t *src, unsigned available, uint16_t *out) {
    if (available < Count + 2) return 0;
    const auto *cursor = src + Count + 2;
    const auto *last = src + available;
    uint32_t bits = 0;
    unsigned ready = 0;
    constexpr int deltas[] = {0, 1, -1, 2, -2, -3, -4, 3};
    for (unsigned index = 0; index < Count; ++index) {
        while (ready < 15 && cursor < last) {
            bits |= uint32_t(*cursor++) << ready;
            ready += 8;
        }
        const unsigned first = bits & 3u;
        unsigned code = first;
        unsigned width = 2;
        if (first == 3) {
            const unsigned zeros = (~bits) & 127u;
            width = zeros ? unsigned(__builtin_ctz(zeros)) + 1 : 15;
            code = width;
        }
        if (ready < width) return 0;
        const int exp = width == 15 ? int((bits >> 7) & 255u) : src[1] + deltas[code];
        if (exp < 0 || exp > 255) return 0;
        const unsigned sig = src[2 + index];
        out[index] = ((sig & 0x80) << 8) | unsigned(exp << 7) | (sig & 0x7f);
        bits >>= width;
        ready -= width;
    }
    return cursor - src - ready / 8;
}

template <unsigned Count>
inline unsigned encode_residual_stream(const uint16_t *src, uint8_t *out) {
    const unsigned fixed_size = encode_stream<Count>(src, out);
    unsigned sum = 0;
    unsigned nonzero = 0;
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned exp = exponent(src[i]);
        sum += exp;
        nonzero += exp != 0;
    }
    const int center = nonzero ? int((sum + nonzero / 2) / nonzero) : 0;
    constexpr unsigned widths[] = {6, 5, 4, 2, 2, 2, 3, 7};
    constexpr unsigned codes[] = {31, 15, 7, 2, 0, 1, 3, 63};
    unsigned bit_count = 0;
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned delta = unsigned(int(exponent(src[i])) - center + 4);
        bit_count += delta < 8 ? widths[delta] : 15;
    }
    const unsigned size = 2 + Count + (bit_count + 7) / 8;
    if (size >= fixed_size) return fixed_size;

    // The sign and fraction stay verbatim. A short prefix encodes common exponent deltas.
    out[0] = STREAM_RESIDUAL_PREFIX;
    out[1] = center;
    auto *cursor = out + Count + 2;
    uint32_t bits = 0;
    unsigned ready = 0;
    for (unsigned i = 0; i < Count; ++i) {
        const unsigned exp = exponent(src[i]);
        const unsigned delta = unsigned(int(exp) - center + 4);
        bits |= (delta < 8 ? codes[delta] : (exp << 7) | 127u) << ready;
        ready += delta < 8 ? widths[delta] : 15;
        while (ready >= 8) {
            *cursor++ = bits & 255u;
            bits >>= 8;
            ready -= 8;
        }
        out[2 + i] = (src[i] & 0x7f) | ((src[i] >> 8) & 0x80);
    }
    if (ready) *cursor = bits & 255u;
    return size;
}

template <unsigned Count = ROWS>
inline unsigned decode_stream(const uint8_t *src, unsigned available, uint16_t *out) {
    if (!available) return 0;
    if (src[0] == 3) return decode_codes<3, Count>(src, available, out);
    if (src[0] == 4) return decode_codes<4, Count>(src, available, out);
    if (src[0] == STREAM_NIBBLE_ESCAPE) return decode_codes<3, Count, true>(src, available, out);
    if (src[0] == STREAM_RESIDUAL_PREFIX) return decode_residual_prefix<Count>(src, available, out);
    if (src[0] != STREAM_RAW || available < (1 + Count * sizeof(uint16_t))) return 0;
    std::memcpy(out, src + 1, Count * sizeof(uint16_t));
    return 1 + Count * sizeof(uint16_t);
}
}  // namespace qwen::hidden_packet
