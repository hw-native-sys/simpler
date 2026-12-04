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
#include "layout.h"
#include "gemv.h"
#include "intrinsic.h"
#include "hidden_packet.h"
#include "qwen_trace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace qwen {
static_assert(FFN_ARCHIVE_BYTES_PER_BLOCK == hidden_packet::FFN_BYTES);
namespace {
float fp(BF16 value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

BF16 bf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<BF16>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float reduce_dot_lanes(const float (&lanes)[8]) {
    return ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
}

float dot(const BF16 *a, const BF16 *b, int n) {
    float lanes[8]{};
    for (int j = 0; j < n; j += 8)
        for (int i = 0; i < 8; ++i)
            lanes[i] = std::fma(fp(a[j + i]), fp(b[j + i]), lanes[i]);
    return reduce_dot_lanes(lanes);
}

std::array<float, 2> query_dot_pair(const BF16 *query0, const BF16 *query1, const BF16 *key) {
    static_assert(HEAD % 8 == 0);
    float lanes0[8]{}, lanes1[8]{};
    for (unsigned block = 0; block < HEAD; block += 8) {
        for (unsigned lane = 0; lane < 8; ++lane) {
            const unsigned column = block + lane;
            const float value = fp(key[column]);
            lanes0[lane] = std::fma(fp(query0[column]), value, lanes0[lane]);
            lanes1[lane] = std::fma(fp(query1[column]), value, lanes1[lane]);
        }
    }
    return {reduce_dot_lanes(lanes0), reduce_dot_lanes(lanes1)};
}

void norm(const BF16 *input, const BF16 *gamma, BF16 *out, unsigned n, unsigned begin, unsigned end) {
    const float inv = 1.0f / std::sqrt(dot(input, input, n) / n + 1e-6f);
    for (unsigned j = begin; j < end; ++j)
        out[j] = bf(fp(bf(fp(input[j]) * inv)) * fp(gamma[j]));
}

bool better(Scratch::Candidate x, Scratch::Candidate y) {
    return x.score > y.score || (x.score == y.score && x.id < y.id);
}

struct Run {
    const Metadata &meta;
    BF16 *kv;
    uint32_t *sync_ready;
    unsigned layer, phase, mode, token, pos, core, pe;
    const LayerWeights &w;
    unsigned root, rank, group, quarter;
    unsigned end_layer;

    bool resident() const { return end_layer > meta.initial_layer + 1; }
    bool has_next_layer() const { return layer + 1 < end_layer; }
    bool column_qkv() const { return resident() && layer > meta.initial_layer; }
    bool packed_embedding() const { return resident() && meta.initial_layer == 0; }
    bool paired_queries() const { return column_qkv() || packed_embedding(); }
    static unsigned qkv_first(unsigned rank) { return rank % 2 == 0 ? QKV_COLUMN_SPLIT : 0; }
    static unsigned qkv_end(unsigned rank) { return rank % 2 == 0 ? HIDDEN : QKV_COLUMN_SPLIT; }
    static bool qkv_input_lane(unsigned rank, unsigned lane) {
        return qkv_first(rank) < (lane + 1) * RESIDUAL_LANE_ROWS && lane * RESIDUAL_LANE_ROWS < qkv_end(rank);
    }

    uint8_t *base(unsigned c) const { return reinterpret_cast<uint8_t *>(meta.local_base[c]); }
    Scratch &scratch(unsigned c) const { return *reinterpret_cast<Scratch *>(base(c) + SCRATCH_OFFSET); }
    const BF16 *weight(uint64_t off) const { return reinterpret_cast<const BF16 *>(base(core) + off); }
    unsigned group_core(unsigned index) const { return (root + index) % CORES; }
    unsigned leader() const { return group_core(group * 4); }
    size_t offset(int owner, const void *address) const {
        auto origin = owner < 0 ? reinterpret_cast<uintptr_t>(kv) : reinterpret_cast<uintptr_t>(base(owner));
        return reinterpret_cast<uintptr_t>(address) - origin;
    }
    // Data-movement tracing uses the exact source and destination of each completed copy.
    void move(int from, const void *src, int to, void *dst, size_t bytes) const {
        if (src == dst) return;
        if (from == to) {
            std::memcpy(dst, src, bytes);
            return;
        }
        const auto t = qwen_trace::begin();
        std::memcpy(dst, src, bytes);
        qwen_trace::transfer(t, layer, phase, core, pe, from, offset(from, src), to, offset(to, dst), bytes);
    }
    void pull(int from, const void *src, void *private_buffer, size_t bytes) const {
        if (from == static_cast<int>(core)) {
            std::memcpy(private_buffer, src, bytes);
            return;
        }
        const auto t = qwen_trace::begin();
        std::memcpy(private_buffer, src, bytes);
        qwen_trace::transfer(t, layer, phase, core, pe, from, offset(from, src), core, UINT64_MAX, bytes);
    }
    BF16 *kv_row(bool value, unsigned index) const {
        return kv + ((((layer * 8 + group) * 2 + value) * CONTEXT + index) * HEAD);
    }
    unsigned ready_slot(unsigned index) const { return slot_on(index, core); }
    void publish_ready(unsigned index) const {
        const unsigned slot = ready_slot(index) + pe;
        const auto publish = qwen_trace::begin();
        __atomic_store_n(sync_ready + slot, 1u, __ATOMIC_RELEASE);
        qwen_trace::sync(publish, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), true, 1);
    }
    void wait_ready(unsigned index) const {
        const unsigned slot = ready_slot(index);
        const auto start = qwen_trace::now_ns();
        for (unsigned p = 0; p < PES; ++p) {
            const auto wait = qwen_trace::begin();
            unsigned spins = 0;
            uint32_t observed;
            while ((observed = __atomic_load_n(sync_ready + slot + p, __ATOMIC_ACQUIRE)) != 1u) {
                if (++spins % 1024 == 0) {
                    if (qwen_trace::now_ns() - start > 60000000000ULL) {
                        throw std::runtime_error("Qwen PE synchronization timed out");
                    }
                    std::this_thread::yield();
                }
            }
            qwen_trace::sync(
                wait, layer, phase, core, pe, SYNC_READY_OFFSET + (slot + p) * sizeof(uint32_t), false, observed
            );
        }
    }
    void rendezvous(unsigned index) const {
        publish_ready(index);
        wait_ready(index);
    }
    float local_rms_partial(const BF16 *input) const {
        const auto *lane = input + pe * RESIDUAL_LANE_ROWS;
        return dot(lane, lane, RESIDUAL_LANE_ROWS);
    }
    static float rms_inverse(float sum) { return 1.0f / std::sqrt(sum / HIDDEN + 1e-6f); }
    void normalize_columns(
        Scratch &s, const BF16 *input, uint64_t weight_offset, float inverse, unsigned first, unsigned end
    ) const {
        const auto *gamma = weight(weight_offset);
        for (unsigned j = first; j < end; ++j)
            s.normalized[j] = bf(fp(bf(fp(input[j]) * inverse)) * fp(gamma[j]));
    }
    void normalize_lane(Scratch &s, const BF16 *input, uint64_t weight_offset, float inverse) const {
        normalize_columns(s, input, weight_offset, inverse, pe * RESIDUAL_LANE_ROWS, (pe + 1) * RESIDUAL_LANE_ROWS);
    }
    void parallel_norm(Scratch &s, const BF16 *input, uint64_t weight_offset, unsigned index, float partial) const {
        s.rms_partial[pe] = partial;
        rendezvous(index);
        float sum = 0;
        for (float local : s.rms_partial)
            sum += local;
        normalize_lane(s, input, weight_offset, rms_inverse(sum));
    }
    static constexpr unsigned EMBED_SPLIT_LANE = QKV_COLUMN_SPLIT / RESIDUAL_LANE_ROWS;
    static constexpr unsigned EMBED_PREFIX_ROWS = QKV_COLUMN_SPLIT % RESIDUAL_LANE_ROWS;
    static constexpr unsigned EMBED_SUFFIX_ROWS = RESIDUAL_LANE_ROWS - EMBED_PREFIX_ROWS;
    static_assert(EMBED_SPLIT_LANE == 1 && EMBED_PREFIX_ROWS > 0);
    static constexpr unsigned EMBED_RECORDS = PES + 1;
    static constexpr unsigned EMBED_CUTS[EMBED_RECORDS + 1] = {
        0, RESIDUAL_LANE_ROWS, QKV_COLUMN_SPLIT, 2 * RESIDUAL_LANE_ROWS, 3 * RESIDUAL_LANE_ROWS, HIDDEN
    };
    static constexpr unsigned EMBED_HEADER_BYTES = sizeof(float) + EMBED_RECORDS * sizeof(uint16_t);
    static constexpr unsigned EMBED_PACKET_BYTES = EMBED_HEADER_BYTES + HIDDEN * sizeof(BF16);
    static constexpr unsigned EMBED_SUFFIX_OFFSET = sizeof(uint16_t) + 1 + EMBED_PREFIX_ROWS * sizeof(BF16);
    static_assert((PES + 1) * EMBED_PACKET_BYTES <= sizeof(Scratch::hidden_archive));
    static_assert(
        EMBED_SUFFIX_OFFSET + sizeof(uint16_t) + 1 + EMBED_SUFFIX_ROWS * sizeof(BF16) <=
        sizeof(Scratch::hidden_packet) / PES
    );

    // The resident decoder stores its layer outputs in hidden_fallback. The fixed-record
    // archive holds the embedding inbox followed by one staging packet per sending PE.
    static uint8_t *embedding_inbox(Scratch &s) { return reinterpret_cast<uint8_t *>(&s.hidden_archive); }

    template <unsigned Rows>
    static void stage_embedding_record(const BF16 *input, uint8_t *record) {
        const unsigned encoded = hidden_packet::encode_stream<Rows>(input, record + sizeof(uint16_t));
        const uint16_t bytes = std::min(encoded, unsigned(Rows * sizeof(BF16)));
        std::memcpy(record, &bytes, sizeof(bytes));
    }

    void prepare_embedding(Scratch &s, const BF16 *input) const {
        const auto *lane_input = input + pe * RESIDUAL_LANE_ROWS;
        auto *record = s.hidden_packet[pe];
        if (pe == EMBED_SPLIT_LANE) {
            stage_embedding_record<EMBED_PREFIX_ROWS>(lane_input, record);
            stage_embedding_record<EMBED_SUFFIX_ROWS>(lane_input + EMBED_PREFIX_ROWS, record + EMBED_SUFFIX_OFFSET);
        } else {
            stage_embedding_record<RESIDUAL_LANE_ROWS>(lane_input, record);
        }
        s.rms_partial[pe] = dot(lane_input, lane_input, RESIDUAL_LANE_ROWS);
        rendezvous(EMBEDDING_LANE_READY);
    }

    static unsigned embedding_records(unsigned target_rank) {
        unsigned records = 0;
        for (unsigned i = 0; i < EMBED_RECORDS; ++i) {
            const unsigned first = EMBED_CUTS[i], stop = EMBED_CUTS[i + 1];
            const unsigned lane = first / RESIDUAL_LANE_ROWS;
            if ((qkv_first(target_rank) < stop && first < qkv_end(target_rank)) ||
                output_rank(PES - 1, lane, false) == target_rank)
                records |= 1u << i;
        }
        return records;
    }

    unsigned encode_embedding(const Scratch &s, const BF16 *input, unsigned selected, uint8_t *packet) const {
        unsigned offset = EMBED_HEADER_BYTES;
        std::array<uint16_t, EMBED_RECORDS> lengths{};
        for (unsigned i = 0; i < EMBED_RECORDS; ++i) {
            if (!(selected & (1u << i))) continue;
            const unsigned lane = EMBED_CUTS[i] / RESIDUAL_LANE_ROWS;
            const unsigned raw_bytes = (EMBED_CUTS[i + 1] - EMBED_CUTS[i]) * sizeof(BF16);
            const auto *record = s.hidden_packet[lane] + (i == EMBED_SPLIT_LANE + 1 ? EMBED_SUFFIX_OFFSET : 0);
            std::memcpy(&lengths[i], record, sizeof(lengths[i]));
            const void *data =
                lengths[i] == raw_bytes ? static_cast<const void *>(input + EMBED_CUTS[i]) : record + sizeof(uint16_t);
            std::memcpy(packet + offset, data, lengths[i]);
            offset += lengths[i];
        }
        float sum = 0;
        for (float partial : s.rms_partial)
            sum += partial;
        const float inverse = rms_inverse(sum);
        std::memcpy(packet, &inverse, sizeof(inverse));
        std::memcpy(packet + sizeof(inverse), lengths.data(), sizeof(lengths));
        return offset;
    }

    template <unsigned Rows>
    static void decode_embedding_record(const uint8_t *record, unsigned bytes, BF16 *out) {
        if (bytes == Rows * sizeof(BF16)) std::memcpy(out, record, bytes);
        else if (bytes && hidden_packet::decode_stream<Rows>(record, bytes, out) != bytes)
            throw std::logic_error("Invalid Qwen packed embedding record");
    }

    void project_embedding_qkv(Scratch &s) const {
        const auto *packet = embedding_inbox(s);
        std::array<uint16_t, EMBED_RECORDS> lengths;
        float inverse;
        std::memcpy(&inverse, packet, sizeof(inverse));
        std::memcpy(lengths.data(), packet + sizeof(inverse), sizeof(lengths));
        const unsigned selected = embedding_records(rank);
        const unsigned first = pe + (pe > EMBED_SPLIT_LANE);
        const unsigned last = first + (pe == EMBED_SPLIT_LANE);
        unsigned offset = EMBED_HEADER_BYTES;
        for (unsigned i = 0; i <= last; ++i) {
            const bool present = selected & (1u << i);
            const unsigned raw_bytes = (EMBED_CUTS[i + 1] - EMBED_CUTS[i]) * sizeof(BF16);
            if (present != (lengths[i] != 0) || lengths[i] > raw_bytes)
                throw std::logic_error("Invalid Qwen embedding record length");
            if (i < first) offset += lengths[i];
        }
        const unsigned lane = pe * RESIDUAL_LANE_ROWS;
        auto *rows = s.hidden + lane;
        if (pe == EMBED_SPLIT_LANE) {
            decode_embedding_record<EMBED_PREFIX_ROWS>(packet + offset, lengths[first], rows);
            decode_embedding_record<EMBED_SUFFIX_ROWS>(
                packet + offset + lengths[first], lengths[last], rows + EMBED_PREFIX_ROWS
            );
        } else {
            decode_embedding_record<RESIDUAL_LANE_ROWS>(packet + offset, lengths[first], rows);
        }
        if (qkv_input_lane(rank, pe)) {
            normalize_columns(
                s, s.hidden, w.pre_norm, inverse, std::max(qkv_first(rank), lane),
                std::min(qkv_end(rank), lane + RESIDUAL_LANE_ROWS)
            );
            publish_ready(QKV_INPUT_READY);
        }
        project_qkv_columns(s);
    }
    bool owns_token_embedding() const {
        return token >= meta.vocab_first && token < meta.vocab_first + meta.vocab_count;
    }
    void embed(Scratch &s) const {
        if (!owns_token_embedding()) return;
        const BF16 *src = weight(meta.vocab_offset) + (token - meta.vocab_first) * HIDDEN;
        if (packed_embedding()) {
            prepare_embedding(s, src);
            auto *packet = embedding_inbox(s) + (pe + 1) * EMBED_PACKET_BYTES;
            unsigned mask = 0, bytes = 0;
            for (unsigned c = pe; c < CORES; c += PES) {
                const unsigned target_rank = (c + CORES - root) % CORES;
                if (target_rank >= QKV_CORES) continue;
                const unsigned records = embedding_records(target_rank);
                if (records != mask) {
                    bytes = encode_embedding(s, src, records, packet);
                    mask = records;
                }
                move(core, packet, c, embedding_inbox(scratch(c)), bytes);
            }
            return;
        }
        const unsigned bytes = HIDDEN * sizeof(BF16);
        for (unsigned c = pe; c < CORES; c += PES) {
            if (mode && (c + CORES - root) % CORES >= QKV_CORES) continue;
            move(core, src, c, scratch(c).hidden, bytes);
        }
    }
    void project(
        const BF16 *weights, const BF16 *x, unsigned k, unsigned first, float (&out)[32],
        const float *prepared = nullptr, unsigned prepared_col = 0
    ) const {
        auto &s = scratch(core);
        gemv::project(
            weights, x, k, first, s.gemv_store[pe], PROJECTION_ROUND_STEP,
            [](float x) {
                return fp(bf(x));
            },
            prepared, prepared_col
        );
        std::copy_n(s.gemv_store[pe], 32, out);
    }
    void store_ready(unsigned slot, unsigned value) const {
        const auto t = qwen_trace::begin();
        __atomic_store_n(sync_ready + slot, value, __ATOMIC_RELEASE);
        qwen_trace::sync(t, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), true, value);
    }
    void clear_slot(unsigned slot) const { store_ready(slot, 0); }
    void clear_consumed(unsigned owner, unsigned index, unsigned producer_pe) const {
        clear_slot(((layer * SYNC_ROLES + index) * CORES + owner) * PES + producer_pe);
    }
    void clear_consumed(unsigned index, unsigned producer_pe) const { clear_consumed(core, index, producer_pe); }
    using RotaryCoefficients = std::array<BF16, HEAD>;
    RotaryCoefficients rotary_coefficients() const {
        RotaryCoefficients coefficients;
        for (unsigned j = 0; j < HEAD / 2; ++j) {
            const float angle = static_cast<float>(pos) / std::pow(1e6f, 2.0f * j / HEAD);
            coefficients[j] = bf(std::cos(angle));
            coefficients[j + HEAD / 2] = bf(std::sin(angle));
        }
        return coefficients;
    }
    void prepare_rotary(Scratch &s) const {
        static_assert(sizeof(RotaryCoefficients) <= sizeof(Scratch::context_archive));
        const auto begin = qwen_trace::begin();
        const auto coefficients = rotary_coefficients();
        // Context uses the stream archive in resident decode, leaving this scratch available.
        std::memcpy(s.context_archive, coefficients.data(), sizeof(coefficients));
        qwen_trace::stage(begin, layer, QKV_ROTARY_PREPARE, core, pe);
    }
    void prepare_head(Scratch &s, unsigned projection, const BF16 *head) const {
        auto *prepared = s.prepared[projection];
        if (projection < 3) {
            BF16 normalized[HEAD];
            norm(head, weight(projection == 2 ? w.k_norm : w.q_norm), normalized, HEAD, 0, HEAD);
            RotaryCoefficients coefficients;
            if (column_qkv()) std::memcpy(coefficients.data(), s.context_archive, sizeof(coefficients));
            else coefficients = rotary_coefficients();
            for (unsigned j = 0; j < HEAD / 2; ++j) {
                const float cosine = fp(coefficients[j]), sine = fp(coefficients[j + HEAD / 2]);
                const float x = fp(normalized[j]), y = fp(normalized[j + HEAD / 2]);
                prepared[j] = bf(fp(bf(x * cosine)) + fp(bf(-y * sine)));
                prepared[j + HEAD / 2] = bf(fp(bf(y * cosine)) + fp(bf(x * sine)));
            }
        } else {
            std::copy_n(head, HEAD, prepared);
        }
        if (projection >= 2) move(core, prepared, -1, kv_row(projection == 3, pos), HEAD * sizeof(BF16));
    }
    static constexpr unsigned QKV_CARRY_VALUES = 2 * OUTPUT_ROWS_PER_PE;
    static constexpr unsigned QKV_CARRY_FRAGMENT_BYTES = QKV_CARRY_VALUES * sizeof(BF16);
    static constexpr uint32_t QKV_CARRY_RAW = 0x7f7f7f7fu;
    static_assert(QKV_CARRY_FRAGMENT_BYTES == 128 && PES == 4 && HEAD == 2 * QKV_CARRY_VALUES);

    static uint8_t *qkv_carry_fragment(Scratch &s, unsigned pair, unsigned member) {
        return reinterpret_cast<uint8_t *>(s.gathered[pair + member / 2] + (member % 2) * QKV_CARRY_VALUES);
    }
    void pack_qkv_carry(Scratch &s, unsigned pair, unsigned carry_pair, unsigned row) const {
        BF16 raw[QKV_CARRY_VALUES];
        for (unsigned p = 0; p < 2; ++p)
            std::copy_n(s.gathered[carry_pair + p] + row, OUTPUT_ROWS_PER_PE, raw + p * OUTPUT_ROWS_PER_PE);
        uint8_t encoded[QKV_CARRY_FRAGMENT_BYTES + 1];
        const unsigned packed = hidden_packet::encode_stream<QKV_CARRY_VALUES>(raw, encoded);
        const unsigned size = std::min(packed, QKV_CARRY_FRAGMENT_BYTES);
        const void *data =
            packed < QKV_CARRY_FRAGMENT_BYTES ? static_cast<const void *>(encoded) : static_cast<const void *>(raw);
        std::memcpy(qkv_carry_fragment(s, pair, pe), data, size);
        s.qkv_fragment[pe][0] = size - 1;
    }
    void send_qkv_carry(Scratch &s, unsigned target, unsigned pair, unsigned carry_pair) const {
        uint32_t lengths = 0;
        for (unsigned member = 0; member < PES; ++member)
            lengths |= uint32_t(s.qkv_fragment[member][0]) << (8 * member);
        auto *destination = scratch(target).gathered + carry_pair;
        if (lengths == QKV_CARRY_RAW) {
            move(core, s.gathered + carry_pair, target, destination, PES * QKV_CARRY_FRAGMENT_BYTES);
        } else {
            auto *packet = s.hidden_packet[pe];
            unsigned offset = 0;
            for (unsigned member = 0; member < PES; ++member) {
                const unsigned size = s.qkv_fragment[member][0] + 1;
                std::memcpy(packet + offset, qkv_carry_fragment(s, pair, member), size);
                offset += size;
            }
            move(core, packet, target, destination, offset);
        }
        store_ready(slot_on(QKV_CARRY_READY, target), lengths);
    }
    void receive_qkv_carry(Scratch &s, unsigned pair, unsigned carry_pair, unsigned row) const {
        const uint32_t lengths = wait_shards(ready_slot(QKV_CARRY_READY), 1);
        if (lengths == QKV_CARRY_RAW) {
            for (unsigned p = 0; p < 2; ++p)
                std::copy_n(s.gathered[carry_pair + p] + row, OUTPUT_ROWS_PER_PE, s.gathered[pair + p] + row);
            return;
        }
        if (lengths & 0x80808080u) throw std::logic_error("Invalid QKV carry length");
        unsigned offset = 0;
        for (unsigned member = 0; member < pe; ++member)
            offset += ((lengths >> (8 * member)) & 0xffu) + 1;
        const unsigned size = ((lengths >> (8 * pe)) & 0xffu) + 1;
        const auto *packet =
            reinterpret_cast<const uint8_t *>(&s.gathered) + carry_pair * sizeof(s.gathered[0]) + offset;
        BF16 raw[QKV_CARRY_VALUES];
        if (size == QKV_CARRY_FRAGMENT_BYTES) std::memcpy(raw, packet, size);
        else if (hidden_packet::decode_stream<QKV_CARRY_VALUES>(packet, size, raw) != size)
            throw std::logic_error("Invalid QKV packed carry");
        for (unsigned p = 0; p < 2; ++p)
            std::copy_n(raw + p * OUTPUT_ROWS_PER_PE, OUTPUT_ROWS_PER_PE, s.gathered[pair + p] + row);
    }
    void project_qkv_columns(Scratch &s, bool key_prefetched = false) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE, projections = 2;
        static_assert(QKV_CHUNKS * rows * projections <= MAX_VOCAB / PES);
        const unsigned first = qkv_first(rank), end = qkv_end(rank), width = end - first;
        const unsigned low_chunk = first / PROJECTION_ROUND_STEP;
        const unsigned high_chunk = (end + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        unsigned pending = (1u << high_chunk) - (1u << low_chunk);
        unsigned acquired = 0;
        std::array<unsigned, QKV_CHUNKS> required{};
        unsigned needed = 0;
        for (unsigned chunk = low_chunk; chunk < high_chunk; ++chunk) {
            const unsigned begin = chunk * PROJECTION_ROUND_STEP;
            const unsigned stop = std::min(begin + PROJECTION_ROUND_STEP, end);
            const unsigned low = begin / RESIDUAL_LANE_ROWS, high = (stop - 1) / RESIDUAL_LANE_ROWS;
            required[chunk] = (1u << (high + 1)) - (1u << low);
            needed |= required[chunk];
        }
        const uint64_t offsets[] = {w.q0, w.q1, w.k, w.v};
        const unsigned pair = quarter / projections * projections;
        const unsigned first_row = pe * rows;
        gemv::PairedProjection projection(
            {weight(offsets[pair]) + first_row * width, weight(offsets[pair + 1]) + first_row * width},
            s.normalized + first, width, nullptr
        );
        auto *partials = temporary_partial_sums(s);
        while (pending) {
            acquired |= acquire_projection_inputs(QKV_INPUT_READY, needed & ~acquired, false);
            unsigned batch = 0;
            for (unsigned mask = pending; mask; mask &= mask - 1) {
                const unsigned chunk = __builtin_ctz(mask);
                if (!(required[chunk] & ~acquired)) batch |= 1u << chunk;
            }
            if (!batch) {
                acquired |= acquire_projection_inputs(QKV_INPUT_READY, needed & ~acquired, true);
                continue;
            }
            const auto begin = qwen_trace::begin();
            unsigned boundary = 1;
            for (unsigned mask = batch; mask; mask &= mask - 1) {
                const unsigned chunk = __builtin_ctz(mask), col = chunk * PROJECTION_ROUND_STEP - first;
                auto *sum = partials + chunk * rows;
                auto *other = sum + QKV_CHUNKS * rows;
                std::fill_n(sum, rows, 0.f);
                std::fill_n(other, rows, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, {sum, other});
            }
            qwen_trace::stage(begin, layer, QKV_CHUNK_COMPUTE + batch - 1, core, pe);
            pending &= ~batch;
        }
        const bool finish = first != 0;
        // The other pair's gathered rows are idle on this Core.
        const unsigned carry_pair = pair ^ projections;
        // The existing K prefix is readable while the Q0/Q1 column carry is still in flight.
        if (finish && quarter == 0 && !key_prefetched) prefetch_kv_prefix(s, false);
        if (finish) receive_qkv_carry(s, pair, carry_pair, first_row);
        for (unsigned p = 0; p < projections; ++p) {
            auto *out = s.gathered[(finish ? pair : carry_pair) + p] + first_row;
            if (!finish) std::fill_n(out, rows, BF16{0});
            for (unsigned chunk = low_chunk; chunk < high_chunk; ++chunk)
                for (unsigned row = 0; row < rows; ++row)
                    out[row] = bf(fp(out[row]) + partials[(p * QKV_CHUNKS + chunk) * rows + row]);
        }
        if (!finish) pack_qkv_carry(s, pair, carry_pair, first_row);
        const unsigned ready = ready_slot(QKV_PROJECTION_READY);
        if (!publish_shard(ready, PES)) return;
        if (finish) {
            for (unsigned p = pair; p < pair + projections; ++p)
                prepare_head(s, p, s.gathered[p]);
            clear_slot(ready_slot(QKV_CARRY_READY));
        } else {
            send_qkv_carry(s, group_core(rank - 1), pair, carry_pair);
        }
        clear_slot(ready);
    }
    void qkv(Scratch &s) const {
        const uint64_t offsets[] = {w.q0, w.q1, w.k, w.v};
        const unsigned first = pe * OUTPUT_ROWS_PER_PE;
        const auto *rows = weight(offsets[resident() ? quarter : pe]);
        float block[OUTPUT_ROWS_PER_PE];
        project(rows, s.normalized, HIDDEN, resident() ? first : 0, block);
        auto *values = resident() ? s.gathered[quarter] + first : s.qkv_fragment[pe];
        for (unsigned j = 0; j < OUTPUT_ROWS_PER_PE; ++j)
            values[j] = bf(block[j]);

        if (!resident()) return;
        const unsigned ready = ready_slot(QKV_PROJECTION_READY);
        if (publish_shard(ready, PES)) {
            prepare_head(s, quarter, s.gathered[quarter]);
            clear_slot(ready);
        }
    }
    void prepare(Scratch &s) const {
        const unsigned from = group_core(group * PES + pe);
        move(from, scratch(from).qkv_fragment, core, s.gathered[pe], sizeof(s.gathered[pe]));
        rendezvous(6);
        BF16 head[HEAD];
        for (unsigned j = 0; j < PES; ++j)
            std::copy_n(s.gathered[j] + pe * OUTPUT_ROWS_PER_PE, OUTPUT_ROWS_PER_PE, head + j * OUTPUT_ROWS_PER_PE);
        prepare_head(s, pe, head);
    }
    unsigned attention_first() const { return (pos + 1) * pe / PES; }
    unsigned attention_end() const { return (pos + 1) * (pe + 1) / PES; }
    void prefetch_kv_prefix(Scratch &s, bool value) const {
        const unsigned first = attention_first(), end = std::min(attention_end(), pos);
        if (first < end) move(-1, kv_row(value, first), core, s.kv_page[pe], (end - first) * HEAD * sizeof(BF16));
    }
    template <typename Consume>
    void attention_rows(Scratch &s, bool value, bool prefetched, Consume consume) const {
        if (!prefetched) prefetch_kv_prefix(s, value);
        const unsigned first = attention_first(), end = attention_end();
        auto &page = s.kv_page[pe];
        for (unsigned row = first; row < std::min(end, pos); ++row)
            consume(row, page[row - first]);
        if (end > pos) {
            // The completed QKV task has appended this token.
            move(-1, kv_row(value, pos), core, page[0], HEAD * sizeof(BF16));
            consume(pos, page[0]);
        }
    }
    template <bool TrackMax>
    void scores(Scratch &s, bool prefetched) const {
        constexpr float empty = -std::numeric_limits<float>::infinity();
        std::array<float, 2> peaks{empty, empty};
        attention_rows(s, false, prefetched, [&](unsigned token_index, const BF16 *key) {
            const auto pair = query_dot_pair(s.prepared[0], s.prepared[1], key);
            for (unsigned h = 0; h < pair.size(); ++h) {
                const float score = fp(bf(fp(bf(pair[h])) * (1.f / std::sqrt(128.f))));
                s.scores[h][token_index] = score;
                if constexpr (TrackMax) peaks[h] = std::max(peaks[h], score);
            }
        });
        if constexpr (TrackMax) std::copy(peaks.cbegin(), peaks.cend(), s.score_max[pe]);
    }
    static float score_max(const Scratch &s, unsigned head) {
        float maximum = s.scores[head][0];
        for (unsigned member = 0; member < PES; ++member)
            maximum = std::max(maximum, s.score_max[member][head]);
        return maximum;
    }
    unsigned first_softmax_pe() const { return (layer + group) % PES; }
    unsigned softmax_head() const { return (pe + PES - first_softmax_pe()) % PES; }
    void prepare_softmax(Scratch &s, unsigned head) const {
        const unsigned n = pos + 1;
        const float maximum = score_max(s, head);
        float denominator = 0;
        for (unsigned t = 0; t < n; ++t) {
            const float numerator = std::exp(s.scores[head][t] - maximum);
            s.scores[head][t] = numerator;
            denominator += numerator;
        }
        // Attention retains its head denominators until all PEs finish consuming V.
        s.rms_partial[head] = denominator;
        publish_ready(ATTENTION_EXPONENTS_READY);
    }
    template <bool CachedExponents>
    void values(Scratch &s, bool prefetched = false) const {
        const unsigned n = pos + 1;
        float maximum[2]{}, denominator[2]{};
        for (unsigned h = 0; h < 2; ++h) {
            if constexpr (CachedExponents) {
                denominator[h] = s.rms_partial[h];
            } else {
                maximum[h] = *std::max_element(s.scores[h], s.scores[h] + n);
                for (unsigned t = 0; t < n; ++t)
                    denominator[h] += std::exp(s.scores[h][t] - maximum[h]);
            }
            std::fill_n(s.weighted[pe][h], HEAD, 0.f);
        }
        auto &weighted = s.weighted[pe];
        attention_rows(s, true, prefetched, [&](unsigned token_index, const BF16 *value) {
            float probability[2];
            for (unsigned h = 0; h < 2; ++h) {
                const float score = s.scores[h][token_index];
                const float numerator = CachedExponents ? score : std::exp(score - maximum[h]);
                probability[h] = fp(bf(numerator / denominator[h]));
            }
            for (unsigned column = 0; column < HEAD; ++column) {
                const float x = fp(value[column]);
                weighted[0][column] += probability[0] * x;
                weighted[1][column] += probability[1] * x;
            }
        });
    }
    void merge(Scratch &s) const {
        for (unsigned h = 0; h < 2; ++h) {
            for (unsigned j = pe * 32; j < (pe + 1) * 32; ++j) {
                float sum = 0;
                for (unsigned p = 0; p < PES; ++p)
                    sum += s.weighted[p][h][j];
                s.context[h * HEAD + j] = bf(sum);
            }
            if (!resident()) {
                const unsigned block = h * (HEAD / OUTPUT_ROWS_PER_PE) + pe;
                const auto *rows = s.context + h * HEAD + pe * OUTPUT_ROWS_PER_PE;
                hidden_packet::encode_archive<5>(rows, s.context_archive[block]);
            }
        }
        if (resident()) publish_context(s);
    }
    void attention(Scratch &s, bool key_prefetched = false) const {
        if (!paired_queries()) {
            prepare(s);
            rendezvous(7);
        }
        if (resident()) {
            scores<true>(s, key_prefetched);
            publish_ready(8);
            const unsigned head = softmax_head();
            const bool value_prefetched = head >= 2;
            if (value_prefetched) {
                prefetch_kv_prefix(s, true);
            } else {
                wait_ready(8);
                prepare_softmax(s, head);
            }
            const unsigned ready = ready_slot(ATTENTION_EXPONENTS_READY);
            for (unsigned h = 0; h < 2; ++h)
                wait_shards(ready + (first_softmax_pe() + h) % PES, 1);
            values<true>(s, value_prefetched);
        } else {
            scores<false>(s, key_prefetched);
            rendezvous(8);
            values<false>(s);
        }
        rendezvous(9);
        merge(s);
    }
    unsigned output_index() const {
        if (!column_qkv()) return rank / OUTPUT_RANK_STRIDE;
        for (unsigned index = 0; index < PES * PES; ++index)
            if (OUTPUT_CONTEXT_RANKS[index] == rank) return index;
        return PES * PES;
    }
    bool owns_output_rows() const {
        if (column_qkv()) return output_index() < PES * PES;
        return rank < QKV_CORES && rank % OUTPUT_RANK_STRIDE == 0;
    }
    unsigned attention_owner(unsigned owner_layer, unsigned lane) const {
        const unsigned owner_rank =
            resident() ? output_rank(PES - 1, lane, owner_layer > meta.initial_layer) : lane * (QKV_CORES / PES);
        return (layer_root(owner_layer) + owner_rank) % CORES;
    }
    unsigned attention_slot(unsigned lane) const {
        return ((layer * SYNC_ROLES + ATTENTION_OUTPUT_READY) * CORES + root) * PES + lane;
    }
    static constexpr unsigned ATTENTION_LANE_SHARDS = HIDDEN / PES / OUTPUT_ROWS_PER_CORE;
    unsigned collector_slot(unsigned owner_layer, unsigned lane) const {
        return ((owner_layer * SYNC_ROLES + FFN_COLLECTOR_READY) * CORES + layer_root(owner_layer)) * PES + lane;
    }
    unsigned hidden_slot(unsigned owner_layer, unsigned lane) const {
        return ((owner_layer * SYNC_ROLES + HIDDEN_LANE_READY) * CORES + layer_root(owner_layer)) * PES + lane;
    }
    unsigned head_slot(unsigned owner_layer, unsigned head, unsigned role) const {
        const unsigned owner = (layer_root(owner_layer) + head * PES) % CORES;
        return ((owner_layer * SYNC_ROLES + role) * CORES + owner) * PES;
    }
    bool publish_shard(unsigned slot, unsigned count) const {
        const auto start = qwen_trace::begin();
        const uint32_t prior = __atomic_fetch_add(sync_ready + slot, 1u, __ATOMIC_ACQ_REL);
        qwen_trace::sync(start, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), true, prior + 1);
        if (prior >= count) throw std::logic_error("Qwen archive completion overflow");
        return prior + 1 == count;
    }
    uint32_t wait_shards(unsigned slot, unsigned count) const {
        const auto start = qwen_trace::now_ns();
        const auto trace = qwen_trace::begin();
        unsigned spins = 0;
        uint32_t value;
        while ((value = __atomic_load_n(sync_ready + slot, __ATOMIC_ACQUIRE)) < count) {
            if (++spins % 1024 == 0) {
                if (qwen_trace::now_ns() - start > 60000000000ULL) throw std::runtime_error("Qwen archive timed out");
                std::this_thread::yield();
            }
        }
        qwen_trace::sync(trace, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), false, value);
        return value;
    }
    static constexpr unsigned CONTEXT_HEAD_COLUMNS = 2 * HEAD;
    static constexpr unsigned CONTEXT_SLOT_BYTES = 2 + CONTEXT_HEAD_COLUMNS * sizeof(BF16);
    static constexpr unsigned CONTEXT_LENGTH_BITS = 16;
    static_assert(KV_HEADS == 2 * PES);
    static_assert(CONTEXT_SLOT_BYTES <= sizeof(Scratch::attention_archive));
    static_assert(CONTEXT_SLOT_BYTES <= sizeof(Scratch::hidden_packet) / PES);

    static uint8_t *context_packets(Scratch &s) { return reinterpret_cast<uint8_t *>(&s.attention_archive); }

    static constexpr unsigned context_split(unsigned head) {
        for (unsigned group = 1; group < PES; ++group)
            if (OUTPUT_COLUMN_CUTS[group] / CONTEXT_HEAD_COLUMNS == head)
                return OUTPUT_COLUMN_CUTS[group] % CONTEXT_HEAD_COLUMNS;
        return 0;
    }
    template <unsigned Split>
    static unsigned pack_context(Scratch &s) {
        auto *packet = context_packets(s);
        if constexpr (Split == 0) {
            return hidden_packet::encode_stream<CONTEXT_HEAD_COLUMNS>(s.context, packet);
        } else {
            const unsigned left = hidden_packet::encode_stream<Split>(s.context, packet);
            const unsigned right =
                hidden_packet::encode_stream<CONTEXT_HEAD_COLUMNS - Split>(s.context + Split, packet + left);
            return left | (right << CONTEXT_LENGTH_BITS);
        }
    }
    void publish_context(Scratch &s) const {
        const unsigned slot = head_slot(layer, group, CONTEXT_HEAD_READY);
        if (!publish_shard(slot, PES)) return;
        unsigned lengths;
        switch (context_split(group)) {
        case 0:
            lengths = pack_context<0>(s);
            break;
        case OUTPUT_COLUMN_CUTS[1] % CONTEXT_HEAD_COLUMNS:
            lengths = pack_context<OUTPUT_COLUMN_CUTS[1] % CONTEXT_HEAD_COLUMNS>(s);
            break;
        case OUTPUT_COLUMN_CUTS[2] % CONTEXT_HEAD_COLUMNS:
            lengths = pack_context<OUTPUT_COLUMN_CUTS[2] % CONTEXT_HEAD_COLUMNS>(s);
            break;
        case OUTPUT_COLUMN_CUTS[3] % CONTEXT_HEAD_COLUMNS:
            lengths = pack_context<OUTPUT_COLUMN_CUTS[3] % CONTEXT_HEAD_COLUMNS>(s);
            break;
        default:
            throw std::logic_error("Invalid Qwen Context split");
        }
        store_ready(slot, lengths);
    }
    template <unsigned Count>
    void pull_context_slice(Scratch &s, unsigned owner, unsigned column, unsigned offset, unsigned bytes) const {
        if (!bytes || bytes > 1 + Count * sizeof(BF16)) throw std::logic_error("Invalid Qwen Context slice length");
        auto *input = s.hidden_packet[pe];
        move(owner, context_packets(scratch(owner)) + offset, core, input, bytes);
        auto *output = s.output_column_input + pe * CONTEXT_HEAD_COLUMNS + column;
        if (hidden_packet::decode_stream<Count>(input, bytes, output) != bytes)
            throw std::logic_error("Invalid Qwen Context slice");
    }
    template <unsigned Split>
    void gather_context_slice(Scratch &s, unsigned owner, unsigned lengths, bool left) const {
        if constexpr (Split == 0) {
            pull_context_slice<CONTEXT_HEAD_COLUMNS>(s, owner, 0, 0, lengths);
        } else {
            const unsigned left_bytes = lengths & ((1u << CONTEXT_LENGTH_BITS) - 1);
            if (!left_bytes || left_bytes > 1 + Split * sizeof(BF16))
                throw std::logic_error("Invalid Qwen Context boundary record");
            if (left) pull_context_slice<Split>(s, owner, 0, 0, left_bytes);
            else
                pull_context_slice<CONTEXT_HEAD_COLUMNS - Split>(
                    s, owner, Split, left_bytes, lengths >> CONTEXT_LENGTH_BITS
                );
        }
    }
    void gather_output_context(Scratch &s, unsigned first_column) const {
        const unsigned head = first_column / CONTEXT_HEAD_COLUMNS + pe;
        const unsigned owner = group_core(head * PES);
        const unsigned lengths = wait_shards(head_slot(layer, head, CONTEXT_HEAD_READY), PES + 1);
        const unsigned split = context_split(head);
        const bool left = first_column < head * CONTEXT_HEAD_COLUMNS + split;
        if (owner == core) {
            const unsigned first = left ? 0 : split;
            const unsigned count = split && left ? split : CONTEXT_HEAD_COLUMNS - first;
            std::copy_n(s.context + first, count, s.output_column_input + pe * CONTEXT_HEAD_COLUMNS + first);
            return;
        }
        switch (split) {
        case 0:
            gather_context_slice<0>(s, owner, lengths, left);
            break;
        case OUTPUT_COLUMN_CUTS[1] % CONTEXT_HEAD_COLUMNS:
            gather_context_slice<OUTPUT_COLUMN_CUTS[1] % CONTEXT_HEAD_COLUMNS>(s, owner, lengths, left);
            break;
        case OUTPUT_COLUMN_CUTS[2] % CONTEXT_HEAD_COLUMNS:
            gather_context_slice<OUTPUT_COLUMN_CUTS[2] % CONTEXT_HEAD_COLUMNS>(s, owner, lengths, left);
            break;
        case OUTPUT_COLUMN_CUTS[3] % CONTEXT_HEAD_COLUMNS:
            gather_context_slice<OUTPUT_COLUMN_CUTS[3] % CONTEXT_HEAD_COLUMNS>(s, owner, lengths, left);
            break;
        default:
            throw std::logic_error("Invalid Qwen Context split");
        }
    }
    static constexpr unsigned output_context_lanes(unsigned group) {
        return (OUTPUT_COLUMN_CUTS[group + 1] - 1) / CONTEXT_HEAD_COLUMNS -
               OUTPUT_COLUMN_CUTS[group] / CONTEXT_HEAD_COLUMNS + 1;
    }
    static constexpr bool split_output_context(unsigned first, unsigned last) {
        const unsigned head = first / CONTEXT_HEAD_COLUMNS;
        const unsigned middle = first + PROJECTION_ROUND_STEP;
        return middle / CONTEXT_HEAD_COLUMNS == head + 1 && middle % CONTEXT_HEAD_COLUMNS != 0 &&
               (last - 1) / CONTEXT_HEAD_COLUMNS == head + 2 && last <= middle + PROJECTION_ROUND_STEP;
    }
    void gather_context_legacy(Scratch &s) const {
        for (unsigned head = pe; head < KV_HEADS; head += PES) {
            const unsigned leader_core = group_core(head * PES);
            const auto &source = scratch(leader_core);
            constexpr unsigned blocks = 2 * HEAD / OUTPUT_ROWS_PER_PE;
            auto *packet = s.hidden_packet[pe];
            auto *output = s.output_input + head * 2 * HEAD;
            constexpr unsigned stride = CONTEXT_ARCHIVE_BYTES_PER_BLOCK;
            move(leader_core, source.context_archive, core, packet, blocks * stride);
            for (unsigned i = 0; i < blocks; ++i) {
                auto *rows = output + i * OUTPUT_ROWS_PER_PE;
                const auto *packed = packet + i * stride;
                const bool decoded = hidden_packet::decode_archive<5>(packed, rows);
                if (!decoded) {
                    const unsigned h = i / (HEAD / OUTPUT_ROWS_PER_PE);
                    const unsigned row = i % (HEAD / OUTPUT_ROWS_PER_PE) * OUTPUT_ROWS_PER_PE;
                    move(leader_core, source.context + h * HEAD + row, core, rows, OUTPUT_ROWS_PER_PE * sizeof(BF16));
                }
            }
        }
    }
    static BF16 *output_carry(Scratch &s) { return s.output_column_input + HIDDEN - RESIDUAL_LANE_ROWS; }

    static constexpr unsigned OUTPUT_CARRY_ROWS = RESIDUAL_LANE_ROWS / PES;
    static constexpr unsigned OUTPUT_CARRY_BYTES = OUTPUT_CARRY_ROWS * sizeof(BF16);
    static constexpr unsigned OUTPUT_CARRY_PES = 2;
    static constexpr unsigned OUTPUT_PAIR_BYTES = OUTPUT_CARRY_PES * OUTPUT_CARRY_BYTES;
    static constexpr unsigned CARRY_LENGTH_BITS = 16;
    static constexpr unsigned CARRY_LENGTH_MASK = (1u << CARRY_LENGTH_BITS) - 1;
    static constexpr unsigned FRAGMENT_STRIDE = OUTPUT_CARRY_ROWS + 1;
    static constexpr unsigned TAIL_CARRY_BITS = 10;
    static constexpr unsigned TAIL_FRAGMENT_BITS = 9;
    static constexpr unsigned TAIL_CARRY_MASK = (1u << TAIL_CARRY_BITS) - 1;
    static constexpr unsigned TAIL_FRAGMENT_MASK = (1u << TAIL_FRAGMENT_BITS) - 1;
    static constexpr unsigned OUTPUT_TAIL_PREFIX_BYTES = (OUTPUT_TAIL_ROWS - OUTPUT_CARRY_ROWS) * sizeof(BF16);
    static_assert(
        OUTPUT_TAIL_LANE == 1 && OUTPUT_TAIL_ROWS > OUTPUT_CARRY_ROWS &&
        OUTPUT_TAIL_ROWS < OUTPUT_CARRY_ROWS * OUTPUT_CARRY_PES
    );
    static_assert(OUTPUT_CONTEXT_RANKS[(PES - 2) * PES + OUTPUT_TAIL_LANE] % 2 == 0);
    static_assert(
        OUTPUT_CONTEXT_RANKS[(PES - 1) * PES] % 2 == 1 && OUTPUT_CONTEXT_RANKS[(PES - 1) * PES + 1] % 2 == 1 &&
        OUTPUT_CONTEXT_RANKS[(PES - 1) * PES + 2] % 2 == 0 && OUTPUT_CONTEXT_RANKS[(PES - 1) * PES + 3] % 2 == 0
    );
    static_assert(OUTPUT_PAIR_BYTES <= TAIL_CARRY_MASK && OUTPUT_CARRY_BYTES <= TAIL_FRAGMENT_MASK);
    static_assert(sizeof(Scratch::output_tail_packet) >= OUTPUT_PAIR_BYTES + OUTPUT_TAIL_ROWS * sizeof(BF16));
    static_assert(sizeof(Scratch::output_tail_packet) <= sizeof(Scratch::hidden_packet) / PES);
    static_assert(PES % OUTPUT_CARRY_PES == 0 && OUTPUT_PAIR_BYTES <= CARRY_LENGTH_MASK);
    static_assert(2 * HEAD * PES + 2 * RESIDUAL_LANE_ROWS <= HIDDEN);
    static_assert(PES * (FRAGMENT_STRIDE + 1) <= INTERMEDIATE);
    static_assert(OUTPUT_PAIR_BYTES <= sizeof(Scratch::hidden_packet) / PES);

    static uint8_t *packed_output_carry(Scratch &s, unsigned first) {
        return reinterpret_cast<uint8_t *>(output_carry(s) - RESIDUAL_LANE_ROWS + first);
    }
    // Output projection owns these even ranks. Only the odd Down ranks use their FFN input buffer.
    static uint8_t *output_fragment(Scratch &s, unsigned owner) {
        return reinterpret_cast<uint8_t *>(s.ffn_input + owner * FRAGMENT_STRIDE);
    }
    static BF16 *output_fragment_lengths(Scratch &s) { return s.ffn_input + PES * FRAGMENT_STRIDE; }

    static void pack_output_tail(Scratch &s) {
        auto *payload = s.output_tail_packet + sizeof(uint16_t);
        const auto *residual = s.hidden + QKV_COLUMN_SPLIT;
        std::memcpy(payload, residual, OUTPUT_TAIL_PREFIX_BYTES);
        auto *record = payload + OUTPUT_TAIL_PREFIX_BYTES;
        residual += OUTPUT_TAIL_ROWS - OUTPUT_CARRY_ROWS;
        const unsigned size = hidden_packet::encode_stream<OUTPUT_CARRY_ROWS>(residual, record);
        if (size >= OUTPUT_CARRY_BYTES) std::memcpy(record, residual, OUTPUT_CARRY_BYTES);
        const uint16_t bytes = OUTPUT_TAIL_PREFIX_BYTES + std::min(size, OUTPUT_CARRY_BYTES);
        std::memcpy(s.output_tail_packet, &bytes, sizeof(bytes));
    }
    static void receive_output_tail(Scratch &s, const uint8_t *packet, unsigned size, unsigned member) {
        if (size <= OUTPUT_TAIL_PREFIX_BYTES || size > OUTPUT_TAIL_PREFIX_BYTES + OUTPUT_CARRY_BYTES)
            throw std::logic_error("Invalid Qwen output residual payload");
        auto *out = s.hidden + QKV_COLUMN_SPLIT;
        if (member == 0) {
            std::memcpy(out, packet, OUTPUT_TAIL_PREFIX_BYTES);
            return;
        }
        out += OUTPUT_TAIL_ROWS - OUTPUT_CARRY_ROWS;
        packet += OUTPUT_TAIL_PREFIX_BYTES;
        const unsigned fragment = size - OUTPUT_TAIL_PREFIX_BYTES;
        if (fragment == OUTPUT_CARRY_BYTES) std::memcpy(out, packet, fragment);
        else if (hidden_packet::decode_stream<OUTPUT_CARRY_ROWS>(packet, fragment, out) != fragment)
            throw std::logic_error("Invalid Qwen output residual record");
    }
    void receive_output_carry(Scratch &s, unsigned first, bool has_tail) const {
        const unsigned pair = pe / OUTPUT_CARRY_PES, member = pe % OUTPUT_CARRY_PES;
        const unsigned ready = wait_shards(ready_slot(OUTPUT_CARRY_READY) + pair, 1);
        if (!has_tail && ready == OUTPUT_PAIR_BYTES) return;
        const unsigned bytes = ready & (has_tail ? TAIL_CARRY_MASK : CARRY_LENGTH_MASK);
        const unsigned prefix = has_tail ? (ready >> TAIL_CARRY_BITS) & TAIL_FRAGMENT_MASK : ready >> CARRY_LENGTH_BITS;
        if (bytes > OUTPUT_PAIR_BYTES || !prefix || prefix > OUTPUT_CARRY_BYTES || bytes <= prefix ||
            bytes - prefix > OUTPUT_CARRY_BYTES)
            throw std::logic_error("Invalid Qwen output carry lengths");
        const unsigned fragment_bytes = member ? bytes - prefix : prefix;
        const auto *packet =
            has_tail ? s.output_tail_packet : packed_output_carry(s, first - member * OUTPUT_CARRY_ROWS);
        const auto *fragment = packet + (member ? prefix : 0);
        auto *carry = output_carry(s) + first;
        if (fragment_bytes == OUTPUT_CARRY_BYTES) {
            std::memcpy(carry, fragment, fragment_bytes);
        } else if (hidden_packet::decode_stream<OUTPUT_CARRY_ROWS>(fragment, fragment_bytes, carry) != fragment_bytes) {
            throw std::logic_error("Invalid Qwen output carry record");
        }
        if (has_tail) receive_output_tail(s, packet + bytes, ready >> (TAIL_CARRY_BITS + TAIL_FRAGMENT_BITS), member);
    }
    void send_output_carry(Scratch &s, unsigned dst, unsigned first, bool has_tail) const {
        const unsigned pair = pe / OUTPUT_CARRY_PES, first_pe = pair * OUTPUT_CARRY_PES;
        auto *lengths = output_fragment_lengths(s);
        lengths[pe] = std::min(
            OUTPUT_CARRY_BYTES,
            hidden_packet::encode_stream<OUTPUT_CARRY_ROWS>(output_carry(s) + first, output_fragment(s, pe))
        );
        const unsigned ready = ready_slot(OUTPUT_PACKET_READY) + pair;
        if (!publish_shard(ready, OUTPUT_CARRY_PES)) return;

        auto &target = scratch(dst);
        const unsigned first_row = first_pe * OUTPUT_CARRY_ROWS;
        const unsigned prefix = lengths[first_pe], bytes = prefix + lengths[first_pe + 1];
        if (!has_tail && bytes == OUTPUT_PAIR_BYTES) {
            move(core, output_carry(s) + first_row, dst, output_carry(target) + first_row, bytes);
            store_ready(slot_on(OUTPUT_CARRY_READY, dst, pair), bytes);
        } else {
            auto *packet = s.hidden_packet[pe];
            for (unsigned member = first_pe; member < first_pe + OUTPUT_CARRY_PES; ++member) {
                const unsigned n = lengths[member];
                const void *fragment = n == OUTPUT_CARRY_BYTES ?
                                           static_cast<const void *>(output_carry(s) + member * OUTPUT_CARRY_ROWS) :
                                           static_cast<const void *>(output_fragment(s, member));
                std::memcpy(packet + (member == first_pe ? 0 : prefix), fragment, n);
            }
            if (has_tail) {
                uint16_t tail;
                std::memcpy(&tail, s.output_tail_packet, sizeof(tail));
                if (tail <= OUTPUT_TAIL_PREFIX_BYTES || tail > OUTPUT_TAIL_PREFIX_BYTES + OUTPUT_CARRY_BYTES)
                    throw std::logic_error("Invalid packed Qwen output residual");
                std::memcpy(packet + bytes, s.output_tail_packet + sizeof(tail), tail);
                move(core, packet, dst, target.output_tail_packet, bytes + tail);
                const unsigned word =
                    bytes | (prefix << TAIL_CARRY_BITS) | (unsigned(tail) << (TAIL_CARRY_BITS + TAIL_FRAGMENT_BITS));
                store_ready(slot_on(OUTPUT_CARRY_READY, dst, pair), word);
            } else {
                move(core, packet, dst, packed_output_carry(target, first_row), bytes);
                store_ready(slot_on(OUTPUT_CARRY_READY, dst, pair), bytes | (prefix << CARRY_LENGTH_BITS));
            }
        }
        clear_slot(ready);
    }
    void compute_output_chunks(
        Scratch &s, unsigned width, unsigned first, const BF16 *input, float *partials, unsigned batch
    ) const {
        constexpr unsigned rows = OUTPUT_CARRY_ROWS;
        const auto begin = qwen_trace::begin();
        for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
            gemv::Projection projection(weight(w.output) + (first + row) * width, input, width, nullptr);
            unsigned boundary = 1;
            for (unsigned remaining = batch; remaining; remaining &= remaining - 1) {
                const unsigned chunk = __builtin_ctz(remaining), col = chunk * PROJECTION_ROUND_STEP;
                auto *sum = partials + chunk * rows + row;
                std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, sum);
            }
        }
        qwen_trace::stage(begin, layer, OUTPUT_CHUNK_COMPUTE + batch - 1, core, pe);
    }
    void output_column_project(Scratch &s) const {
        constexpr unsigned rows = OUTPUT_CARRY_ROWS;
        static_assert(rows * 2 <= MAX_VOCAB / PES);
        static_assert(
            split_output_context(OUTPUT_COLUMN_CUTS[0], OUTPUT_COLUMN_CUTS[1]) &&
            split_output_context(OUTPUT_COLUMN_CUTS[1], OUTPUT_COLUMN_CUTS[2]) &&
            split_output_context(OUTPUT_COLUMN_CUTS[2], OUTPUT_COLUMN_CUTS[3]) &&
            HIDDEN - OUTPUT_COLUMN_CUTS[3] <= PROJECTION_ROUND_STEP
        );
        const unsigned index = output_index();
        const unsigned column_group = index / PES, row_lane = index % PES;
        const unsigned col0 = OUTPUT_COLUMN_CUTS[column_group], col1 = OUTPUT_COLUMN_CUTS[column_group + 1];
        const unsigned lanes = output_context_lanes(column_group);
        if (pe < lanes) {
            gather_output_context(s, col0);
            publish_ready(OUTPUT_CONTEXT_READY);
        }
        const unsigned width = col1 - col0, first = pe * rows;
        const auto *input = s.output_column_input + col0 % CONTEXT_HEAD_COLUMNS;
        auto *partials = temporary_partial_sums(s);
        const unsigned chunks = (width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        const unsigned ready = ready_slot(OUTPUT_CONTEXT_READY);
        if (chunks == 1) {
            for (unsigned lane = 0; lane < lanes; ++lane)
                wait_shards(ready + lane, 1);
            compute_output_chunks(s, width, first, input, partials, 1);
        } else {
            wait_shards(ready + 1, 1);
            const unsigned edges = acquire_projection_inputs(OUTPUT_CONTEXT_READY, 0b101, true);
            const unsigned batch = (edges & 1) | (edges >> 1);
            compute_output_chunks(s, width, first, input, partials, batch);
            if (batch != 0b11) {
                wait_shards(ready + (batch == 1 ? 2 : 0), 1);
                compute_output_chunks(s, width, first, input, partials, 0b11 ^ batch);
            }
        }

        const bool tail_pair = column_qkv() && row_lane == OUTPUT_TAIL_LANE && pe >= PES - OUTPUT_CARRY_PES;
        const bool sends_tail = tail_pair && column_group == PES - 2;
        const bool receives_tail = tail_pair && column_group == PES - 1;
        // QKV has acquired the residual lane. The pair publishes the suffix with its carry.
        if (sends_tail && pe == PES - 1) pack_output_tail(s);
        auto *carry = output_carry(s) + first;
        if (column_group) receive_output_carry(s, first, receives_tail);
        else std::fill_n(carry, rows, BF16{0});
        for (unsigned chunk = 0; chunk < chunks; ++chunk)
            for (unsigned row = 0; row < rows; ++row)
                carry[row] = bf(fp(carry[row]) + partials[chunk * rows + row]);

        if (column_group + 1 < PES) {
            const unsigned dst = group_core(output_rank(column_group + 1, row_lane, column_qkv()));
            send_output_carry(s, dst, first, sends_tail);
        } else {
            const unsigned out = row_lane * RESIDUAL_LANE_ROWS + first;
            for (unsigned row = 0; row < rows; ++row)
                s.attention_fallback[out + row] = bf(fp(s.hidden[out + row]) + fp(carry[row]));
            const unsigned slot = attention_slot(row_lane);
            if (publish_shard(slot, PES))
                publish_residual_input(s.attention_fallback, row_lane, slot, ATTENTION_RMS_READY);
        }
    }
    void output_project(Scratch &s) const {
        if (resident()) {
            output_column_project(s);
            return;
        }
        gather_context_legacy(s);
        rendezvous(OUTPUT_CONTEXT_READY);

        const unsigned first = pe * OUTPUT_ROWS_PER_PE;
        const unsigned output_start = rank / OUTPUT_RANK_STRIDE * OUTPUT_ROWS_PER_CORE + first;
        auto *shard = s.output_shard + first;
        float block[OUTPUT_ROWS_PER_PE];
        project(weight(w.output), s.output_input, HIDDEN, first, block);
        for (unsigned j = 0; j < OUTPUT_ROWS_PER_PE; ++j)
            shard[j] = bf(fp(s.hidden[output_start + j]) + block[j]);
        const unsigned lane = output_start / (HIDDEN / PES);
        const unsigned target = attention_owner(layer, lane);
        auto &archive = scratch(target);
        if (write_archive_rows(s, target, shard, output_start, archive.attention_archive, archive.attention_fallback))
            publish_shard(attention_slot(lane), ATTENTION_LANE_SHARDS);
    }
    unsigned ffn_begin(unsigned c) const {
        const unsigned wide_begin = (layer * 12) % CORES;
        const unsigned wide_cores = std::min(c, wide_begin + 12) - std::min(c, wide_begin);
        return c * 160 + wide_cores * 32;
    }
    unsigned ffn_collector(unsigned group) const {
        const unsigned begin = group * FFN_COLLECTOR_WIDTH;
        if (resident()) return meta.ffn_collectors[layer][group];
        for (unsigned core = begin; core < begin + FFN_COLLECTOR_WIDTH; ++core)
            if (owns_down_rows((core + CORES - root) % CORES)) return core;
        throw std::logic_error("FFN group has no down projection owner");
    }
    static constexpr unsigned FFN_MAX_RECORDS = MAX_FFN / OUTPUT_ROWS_PER_PE;
    static constexpr unsigned FFN_HEADER_BYTES = sizeof(uint16_t) + FFN_MAX_RECORDS;
    static constexpr unsigned FFN_PAIR_HEADER_BYTES = sizeof(uint16_t) + 2 * FFN_MAX_RECORDS;
    static constexpr unsigned FFN_MAX_PAYLOAD = MAX_FFN / OUTPUT_ROWS_PER_PE * hidden_packet::FFN_MAX_RECORD_BYTES;
    static constexpr unsigned FFN_SOURCE_SLOT_BYTES = FFN_HEADER_BYTES + FFN_MAX_PAYLOAD;
    static constexpr unsigned FFN_SOURCE_BYTES = FFN_COLLECTOR_WIDTH * FFN_SOURCE_SLOT_BYTES;
    static constexpr unsigned FFN_PACKED_BYTES = FFN_COLLECTOR_WIDTH * FFN_MAX_PAYLOAD;
    static constexpr unsigned FFN_LOCAL_RECORD_BYTES = 1 + hidden_packet::FFN_MAX_RECORD_BYTES;
    static constexpr unsigned FFN_RECORDS_PER_PE = (MAX_FFN / OUTPUT_ROWS_PER_PE + PES - 1) / PES;
    static_assert(FFN_SOURCE_BYTES + FFN_PACKED_BYTES <= sizeof(Scratch::ffn_archive));
    static_assert(
        FFN_SOURCE_SLOT_BYTES + FFN_RECORDS_PER_PE * FFN_LOCAL_RECORD_BYTES <= sizeof(Scratch::hidden_packet) / PES
    );
    static_assert(FFN_PACKED_BYTES <= sizeof(Scratch::Panel));
    static constexpr unsigned FFN_RANGE_BITS = 12;
    static constexpr unsigned FFN_SPILL_OFFSET_BITS = 10;
    static constexpr uint32_t FFN_SPILL_TAG = 1u << 31;
    static_assert(FFN_SPILL_BYTES <= 1u << FFN_SPILL_OFFSET_BITS);
    static_assert(CORES <= FFN_SPILL_TAG >> (FFN_RANGE_BITS + FFN_SPILL_OFFSET_BITS));
    static_assert(FFN_PACKED_BYTES < 1u << FFN_RANGE_BITS);

    unsigned down_column_group() const { return meta.down_position[layer] / PES; }
    unsigned down_row_lane() const { return meta.down_position[layer] % PES; }
    unsigned down_rank(unsigned column_group, unsigned row_lane) const {
        return meta.down_ranks[layer][column_group][row_lane];
    }
    unsigned slot_on(unsigned role, unsigned owner, unsigned index = 0) const {
        return ((layer * SYNC_ROLES + role) * CORES + owner) * PES + index;
    }
    bool ffn_lane_overlaps(unsigned lane, unsigned begin, unsigned end) const {
        return begin < ffn_begin((lane + 1) * FFN_COLLECTOR_WIDTH) && ffn_begin(lane * FFN_COLLECTOR_WIDTH) < end;
    }
    std::pair<unsigned, unsigned> ffn_range(unsigned lane, unsigned column_group) const {
        const auto *cuts = meta.down_cuts[layer];
        const unsigned low = std::max(cuts[column_group], ffn_begin(lane * FFN_COLLECTOR_WIDTH));
        const unsigned high = std::min(cuts[column_group + 1], ffn_begin((lane + 1) * FFN_COLLECTOR_WIDTH));
        if (low >= high) return {0, 0};
        return {
            low / OUTPUT_ROWS_PER_PE * OUTPUT_ROWS_PER_PE,
            (high + OUTPUT_ROWS_PER_PE - 1) / OUTPUT_ROWS_PER_PE * OUTPUT_ROWS_PER_PE
        };
    }

    unsigned ffn_spill_packet(unsigned band, unsigned group, unsigned first, unsigned stop) const {
        if (band != group && first < stop) {
            const unsigned end = (band + 1) * FFN_COLLECTOR_WIDTH;
            for (unsigned logical = band * FFN_COLLECTOR_WIDTH; logical < end;) {
                const unsigned count = meta.gate_partners[layer][logical] ? 2 : 1;
                if (ffn_begin(logical) <= first && stop <= ffn_begin(logical + count)) return logical;
                logical += count;
            }
        }
        return CORES;
    }

    void upload_ffn_packet(
        Scratch &s, unsigned collector, unsigned logical, uint8_t *packet, unsigned header, unsigned bytes
    ) const {
        constexpr unsigned block_rows = OUTPUT_ROWS_PER_PE;
        const unsigned band = logical / FFN_COLLECTOR_WIDTH;
        const unsigned begin = ffn_begin(logical);
        const unsigned count = meta.gate_partners[layer][logical] ? 2 : 1;
        const unsigned end = ffn_begin(logical + count);
        unsigned kept_first = end, kept_stop = begin;
        auto *sizes = packet + sizeof(uint16_t);
        auto *payload = packet + header;
        bool copied = false;
        for (unsigned group = 0; group < PES; ++group) {
            const auto [first, stop] = ffn_range(band, group);
            if (first >= end || stop <= begin) continue;
            const unsigned spill = ffn_spill_packet(band, group, first, stop);
            if (spill != logical) {
                kept_first = std::min(kept_first, std::max(begin, first));
                kept_stop = std::max(kept_stop, std::min(end, stop));
                continue;
            }
            unsigned offset = 0, length = 0;
            for (unsigned row = begin; row < first; row += block_rows)
                offset += sizes[(row - begin) / block_rows];
            for (unsigned row = first; row < stop; row += block_rows)
                length += sizes[(row - begin) / block_rows];
            if (!length || offset + length > bytes || bytes > FFN_SPILL_BYTES)
                throw std::logic_error("Qwen FFN spill range is invalid");
            if (!copied) std::memcpy(s.ffn_spill[layer], payload, bytes);
            copied = true;
            const auto word = FFN_SPILL_TAG | (core << (FFN_RANGE_BITS + FFN_SPILL_OFFSET_BITS)) |
                              (offset << FFN_RANGE_BITS) | length;
            store_ready(slot_on(FFN_RANGE_READY, collector, group), word);
        }

        if (kept_first != begin || kept_stop != end) {
            unsigned prefix = 0, kept_bytes = 0;
            for (unsigned row = begin; row < end; row += block_rows) {
                auto &size = sizes[(row - begin) / block_rows];
                if (row < kept_first) prefix += size;
                if (row >= kept_first && row < kept_stop) kept_bytes += size;
                else size = 0;
            }
            if (kept_bytes) std::memmove(payload, payload + prefix, kept_bytes);
            bytes = kept_bytes;
            const auto packed_size = static_cast<uint16_t>(bytes);
            std::memcpy(packet, &packed_size, sizeof(packed_size));
        }
        auto *archive = reinterpret_cast<uint8_t *>(&scratch(collector).ffn_archive);
        move(core, packet, collector, archive + logical % FFN_COLLECTOR_WIDTH * FFN_SOURCE_SLOT_BYTES, bytes + header);
    }

    static uint8_t *ffn_record(Scratch &s, unsigned producer, unsigned index) {
        return s.hidden_packet[producer] + FFN_SOURCE_SLOT_BYTES + index * FFN_LOCAL_RECORD_BYTES;
    }

    void export_ffn_stream(Scratch &s, unsigned collector) const {
        auto *packet = s.hidden_packet[pe];
        std::fill_n(packet, FFN_HEADER_BYTES, 0);
        uint16_t bytes = 0;
        for (unsigned block = 0; block < w.ffn_width / OUTPUT_ROWS_PER_PE; ++block) {
            const auto *record = ffn_record(s, (block + core + layer) % PES, block / PES);
            const unsigned size = *record;
            if (!size || size >= FFN_LOCAL_RECORD_BYTES) throw std::logic_error("Qwen FFN PE record size is invalid");
            packet[sizeof(uint16_t) + block] = size;
            std::memcpy(packet + FFN_HEADER_BYTES + bytes, record + 1, size);
            bytes += size;
        }
        std::memcpy(packet, &bytes, sizeof(bytes));
        upload_ffn_packet(s, collector, core, packet, FFN_HEADER_BYTES, bytes);
    }

    void pack_ffn_stream(Scratch &s) const {
        wait_shards(collector_slot(layer, pe), FFN_PACKETS_PER_COLLECTOR);
        auto *archive = reinterpret_cast<uint8_t *>(&s.ffn_archive);
        auto *packed = archive + FFN_SOURCE_BYTES;
        std::array<unsigned, FFN_COLLECTOR_WIDTH * FFN_MAX_RECORDS + 1> offsets;
        offsets[0] = 0;
        unsigned size = 0, records = 0;
        const unsigned first_shard = meta.ffn_first_shards[layer][pe];
        const auto pack = [&](unsigned begin, unsigned end) {
            for (unsigned i = begin; i < end;) {
                const auto *slot = archive + i * FFN_SOURCE_SLOT_BYTES;
                const unsigned first = pe * FFN_COLLECTOR_WIDTH + i;
                const unsigned cores = meta.gate_partners[layer][first] ? 2 : 1;
                const unsigned header = cores == 2 ? FFN_PAIR_HEADER_BYTES : FFN_HEADER_BYTES;
                uint16_t bytes;
                std::memcpy(&bytes, slot, sizeof(bytes));
                if (bytes > cores * FFN_MAX_PAYLOAD) throw std::logic_error("Qwen FFN source payload size is invalid");
                // A reordered archive publishes one range covering the whole packed payload.
                if (!first_shard) {
                    const unsigned count = (ffn_begin(first + cores) - ffn_begin(first)) / OUTPUT_ROWS_PER_PE;
                    unsigned offset = size;
                    for (unsigned block = 0; block < count; ++block) {
                        const unsigned length = slot[sizeof(uint16_t) + block];
                        if (length > hidden_packet::FFN_MAX_RECORD_BYTES)
                            throw std::logic_error("Qwen FFN archive has an invalid record size");
                        offset += length;
                        offsets[++records] = offset;
                    }
                    if (offset != size + bytes) throw std::logic_error("Qwen FFN record sizes do not match the shard");
                }
                std::memcpy(packed + size, slot + header, bytes);
                size += bytes;
                i += cores;
            }
        };
        pack(first_shard, FFN_COLLECTOR_WIDTH);
        if (first_shard) pack(0, first_shard);
        const unsigned source = ffn_begin(pe * FFN_COLLECTOR_WIDTH);
        for (unsigned group = 0; group < PES; ++group) {
            const auto [first, stop] = ffn_range(pe, group);
            if (first == stop || ffn_spill_packet(pe, group, first, stop) != CORES) continue;
            if (first_shard && group != pe) throw std::logic_error("Rotated FFN archive has multiple ranges");
            const unsigned offset = first_shard ? 0 : offsets[(first - source) / OUTPUT_ROWS_PER_PE];
            const unsigned length = first_shard ? size : offsets[(stop - source) / OUTPUT_ROWS_PER_PE] - offset;
            store_ready(slot_on(FFN_RANGE_READY, core, group), (offset << FFN_RANGE_BITS) | length);
        }
    }

    unsigned ffn_first_row(unsigned band, unsigned group, unsigned first) const {
        const unsigned shard = meta.ffn_first_shards[layer][band];
        return shard && band == group ? ffn_begin(band * FFN_COLLECTOR_WIDTH + shard) : first;
    }

    std::pair<unsigned, unsigned> ffn_local_edge(unsigned first, unsigned stop, unsigned split) const {
        const int partner = gate_partner();
        const unsigned logical = partner ? std::min(core, gate_neighbour()) : core;
        const unsigned low = std::max(first, ffn_begin(logical));
        const unsigned high = std::min(stop, ffn_begin(logical + (partner ? 2 : 1)));
        if (low >= high || (low == first && high == stop)) return {0, 0};
        if (split == first ? low != first && high != stop : low != split && high != split) return {0, 0};
        return {low, high};
    }

    std::pair<unsigned, unsigned> down_local_prefix() const {
        const auto &columns = meta.down_prefixes[layer];
        return {columns[0], columns[1]};
    }

    // The collective publication covers the original record lengths and the producer's local rows.
    void reuse_ffn_edge(
        Scratch &s, unsigned first, unsigned stop, unsigned &row, unsigned &rows, unsigned &offset, unsigned &bytes
    ) const {
        const int partner = gate_partner();
        if (partner > 0 || core / FFN_COLLECTOR_WIDTH != pe) return;
        const auto [local_first, local_stop] = ffn_local_edge(first, stop, row);
        if (local_first == local_stop) return;
        const unsigned start = ffn_begin(partner ? std::min(core, gate_neighbour()) : core);

        unsigned reused = 0;
        for (unsigned row = local_first; row < local_stop; row += OUTPUT_ROWS_PER_PE) {
            const unsigned block = (row - start) / OUTPUT_ROWS_PER_PE;
            const auto *record =
                partner ? s.gate_records[block] : ffn_record(s, (block + core + layer) % PES, block / PES);
            const unsigned size = *record;
            if (!size || size >= FFN_LOCAL_RECORD_BYTES) throw std::logic_error("Invalid local FFN edge record size");
            reused += size;
        }
        if (!partner) std::copy_n(s.ffn + (local_first - start), local_stop - local_first, s.ffn_input + local_first);
        if (reused >= bytes) throw std::logic_error("Local FFN edge exceeds the collector range");
        bytes -= reused;
        rows -= local_stop - local_first;
        if (row == local_first) {
            row = local_stop == stop ? first : local_stop;
            offset += reused;
        }
    }

    void read_ffn_stream(Scratch &s, unsigned collector, unsigned column_group) const {
        const auto [first, stop] = ffn_range(pe, column_group);
        if (first == stop) return;
        const unsigned range = wait_shards(slot_on(FFN_RANGE_READY, collector, column_group), 1);
        unsigned bytes = range & ((1u << FFN_RANGE_BITS) - 1);
        const bool direct = range & FFN_SPILL_TAG;
        const unsigned source =
            direct ? (range & ~FFN_SPILL_TAG) >> (FFN_RANGE_BITS + FFN_SPILL_OFFSET_BITS) : collector;
        unsigned offset =
            direct ? (range >> FFN_RANGE_BITS) & ((1u << FFN_SPILL_OFFSET_BITS) - 1) : range >> FFN_RANGE_BITS;
        if (source >= CORES || !bytes || offset + bytes > (direct ? FFN_SPILL_BYTES : FFN_PACKED_BYTES))
            throw std::logic_error("Qwen FFN archive range is invalid");
        auto &data = scratch(source);
        const auto *archive =
            direct ? data.ffn_spill[layer] : reinterpret_cast<const uint8_t *>(&data.ffn_archive) + FFN_SOURCE_BYTES;
        unsigned row = direct ? first : ffn_first_row(pe, column_group, first);
        unsigned rows = stop - first;
        if (source != core && !direct) reuse_ffn_edge(s, first, stop, row, rows, offset, bytes);
        const auto *packet = archive + offset;
        if (source != core) {
            auto *local = reinterpret_cast<uint8_t *>(&s.panel[pe]);
            move(source, packet, core, local, bytes);
            packet = local;
        }
        unsigned read = 0;
        const auto decode = [&](unsigned begin, unsigned end) {
            for (unsigned i = begin; i < end; i += OUTPUT_ROWS_PER_PE) {
                const unsigned n = hidden_packet::decode_stream(packet + read, bytes - read, s.ffn_input + i);
                if (!n) throw std::logic_error("Qwen FFN archive record is invalid");
                read += n;
            }
        };
        const unsigned head = std::min(rows, stop - row);
        decode(row, row + head);
        if (rows > head) decode(first, first + rows - head);
        if (read != bytes) throw std::logic_error("Qwen FFN archive size does not match its records");
        publish_ready(FFN_INPUT_READY);
    }

    void export_ffn(Scratch &s) const {
        publish_ready(FFN_SHARD_READY);
        if (pe != (core + layer) % PES) return;

        wait_ready(FFN_SHARD_READY);
        const unsigned lane = core / FFN_COLLECTOR_WIDTH;
        const unsigned collector = ffn_collector(lane);
        if (resident()) {
            if (down_local_prefix().second) store_ready(ready_slot(GATE_PART_DONE) + DOWN_LOCAL_READY_SLOT, 1);
            export_ffn_stream(s, collector);
        } else {
            auto &target = scratch(collector);
            const unsigned begin = ffn_begin(core);
            auto *packet = s.hidden_packet[pe];
            for (unsigned i = 0; i < w.ffn_width; i += OUTPUT_ROWS_PER_PE) {
                if (!hidden_packet::encode_ffn_archive(
                        s.ffn + i, packet + i / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK
                    ))
                    move(core, s.ffn + i, collector, target.ffn_input + begin + i, OUTPUT_ROWS_PER_PE * sizeof(BF16));
            }
            move(
                core, packet, collector, target.ffn_archive[begin / OUTPUT_ROWS_PER_PE],
                w.ffn_width / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK
            );
        }
        publish_shard(collector_slot(layer, lane), resident() ? FFN_PACKETS_PER_COLLECTOR : FFN_COLLECTOR_WIDTH);
        for (unsigned producer = 0; producer < PES; ++producer) {
            if (!resident()) clear_consumed(1, producer);
            clear_consumed(FFN_NORM_READY, producer);
            clear_consumed(FFN_SHARD_READY, producer);
        }
    }
    void down_project_legacy(Scratch &s) const {
        const unsigned collector = ffn_collector(pe);
        wait_shards(collector_slot(layer, pe), FFN_COLLECTOR_WIDTH);
        const unsigned begin = ffn_begin(pe * FFN_COLLECTOR_WIDTH);
        const unsigned end = ffn_begin((pe + 1) * FFN_COLLECTOR_WIDTH);
        const auto &source = scratch(collector);
        auto *packet = s.hidden_packet[pe];
        move(
            collector, source.ffn_archive[begin / OUTPUT_ROWS_PER_PE], core, packet,
            (end - begin) / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK
        );
        for (unsigned i = begin; i < end; i += OUTPUT_ROWS_PER_PE) {
            if (!hidden_packet::decode_ffn_archive(
                    packet + (i - begin) / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK, s.ffn_input + i
                ))
                move(collector, source.ffn_input + i, core, s.ffn_input + i, OUTPUT_ROWS_PER_PE * sizeof(BF16));
        }
        const auto round = [](float x) {
            return fp(bf(x));
        };
        const unsigned first = pe * OUTPUT_ROWS_PER_PE;
        std::array<unsigned, CORES + 1> column_boundaries;
        for (unsigned c = 0; c <= CORES; ++c)
            column_boundaries[c] = ffn_begin(c);
        gemv::Projection down(
            weight(w.down) + first * INTERMEDIATE, s.ffn_input, INTERMEDIATE, column_boundaries.data()
        );
        rendezvous(FFN_INPUT_READY);
        clear_consumed(group_core(rank - 1), OUTPUT_CONTEXT_READY, pe);
        // All four collectors have finished, so every FFN PE has acquired its attention lane.
        if (rank == 1) clear_consumed(root, ATTENTION_OUTPUT_READY, pe);

        const unsigned output_start = rank / OUTPUT_RANK_STRIDE * OUTPUT_ROWS_PER_CORE + first;
        auto *shard = s.output_shard + first;
        down.finish(DOWN_ROUND_STEP, round, s.gemv_store[pe]);
        for (unsigned j = 0; j < OUTPUT_ROWS_PER_PE; ++j)
            shard[j] = bf(fp(s.after_attention[output_start + j]) + s.gemv_store[pe][j]);
        const unsigned lane = output_start / RESIDUAL_LANE_ROWS;
        const unsigned target = hidden_archive_core(layer, lane);
        auto &archive = scratch(target);
        write_archive_rows(
            s, target, shard, output_start, archive.hidden_archive[layer], archive.hidden_fallback[layer]
        );
    }
    unsigned acquire_projection_inputs(unsigned role, unsigned missing, bool block) const {
        if (!missing) return 0;
        const unsigned base = ready_slot(role);
        if (block && !(missing & (missing - 1))) {
            wait_shards(base + __builtin_ctz(missing), 1);
            return missing;
        }
        const auto start = block ? qwen_trace::begin() : 0;
        const auto timeout_start = block ? qwen_trace::now_ns() : 0;
        unsigned spins = 0;
        while (true) {
            unsigned ready = 0;
            for (unsigned mask = missing; mask; mask &= mask - 1) {
                const unsigned lane = __builtin_ctz(mask), slot = base + lane;
                const auto probe = block && !ready ? start : qwen_trace::begin();
                const auto observed = __atomic_load_n(sync_ready + slot, __ATOMIC_ACQUIRE);
                if (!observed) continue;
                qwen_trace::sync(
                    probe, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), false, observed
                );
                ready |= 1u << lane;
            }
            if (ready || !block) return ready;
            if (++spins % 1024 == 0 && qwen_trace::now_ns() - timeout_start > 60000000000ULL)
                throw std::runtime_error("Qwen projection input timed out");
#if defined(__aarch64__)
            __asm__ volatile("yield");
#elif defined(__x86_64__)
            __asm__ volatile("pause");
#endif
        }
    }
    void compute_down_chunks(
        Scratch &s, unsigned first, unsigned col0, unsigned width, const unsigned *boundaries, unsigned batch,
        float *partials, std::pair<unsigned, unsigned> prefix
    ) const {
        constexpr unsigned rows = RESIDUAL_LANE_ROWS / PES;
        const auto begin = qwen_trace::begin();
        for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
            gemv::Projection down(weight(w.down) + (first + row) * width, s.ffn_input + col0, width, boundaries);
            unsigned next_boundary = 1;
            for (unsigned remaining = batch; remaining; remaining &= remaining - 1) {
                const unsigned chunk = __builtin_ctz(remaining), col = chunk * DOWN_ROUND_STEP;
                auto *sum = partials + chunk * rows + row;
                const unsigned end_column = std::min(width, col + DOWN_ROUND_STEP);
                if (prefix.second <= prefix.first || prefix.first < col0 + col || prefix.first >= col0 + end_column) {
                    std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                    down.accumulate(col, end_column, next_boundary, sum);
                    continue;
                }
                if (prefix.first != col0 + col) {
                    // Fold the cached producer's sum at its original position in the FP32 accumulation.
                    std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                    down.accumulate(col, prefix.first - col0, next_boundary, sum);
                    const auto *local = partials + MAX_DOWN_CHUNKS * rows + row;
                    for (unsigned n = 0; n < OUTPUT_ROWS_PER_PE; ++n)
                        sum[n] += local[n];
                }
                const unsigned begin_column = prefix.second - col0;
                if (begin_column < end_column) down.accumulate(begin_column, end_column, next_boundary, sum);
            }
        }
        // The stage record encodes the set of K blocks completed by this PE.
        qwen_trace::stage(begin, layer, DOWN_CHUNK_COMPUTE + batch - 1, core, pe);
    }
    static constexpr unsigned DOWN_CARRY_BYTES = RESIDUAL_LANE_ROWS * sizeof(BF16);
    static constexpr unsigned DOWN_CARRY_FRAGMENT_BYTES = OUTPUT_CARRY_BYTES + 2;
    static constexpr uint32_t DOWN_CARRY_RAW = std::numeric_limits<uint32_t>::max();
    static_assert(2 * DOWN_CARRY_BYTES + PES * DOWN_CARRY_FRAGMENT_BYTES <= sizeof(Scratch::output_input));
    static_assert(OUTPUT_CARRY_BYTES == 256 && PES == sizeof(uint32_t));
    static uint8_t *down_carry_fragment(Scratch &s, unsigned member) {
        auto *staging = reinterpret_cast<uint8_t *>(s.output_input + RESIDUAL_LANE_ROWS);
        return staging + member * DOWN_CARRY_FRAGMENT_BYTES;
    }
    static uint8_t *down_carry_packet(Scratch &s) { return down_carry_fragment(s, PES); }
    void receive_down_carry(Scratch &s, BF16 *carry) const {
        const uint32_t lengths = wait_shards(ready_slot(DOWN_CARRY_READY), 1);
        if (lengths == DOWN_CARRY_RAW) return;
        const auto *packet = down_carry_packet(s);
        unsigned offset = 0;
        for (unsigned member = 0; member < pe; ++member)
            offset += ((lengths >> (8 * member)) & 255u) + 1;
        const unsigned fragment = ((lengths >> (8 * pe)) & 255u) + 1;
        if (fragment == OUTPUT_CARRY_BYTES) std::memcpy(carry, packet + offset, fragment);
        else if (hidden_packet::decode_stream<OUTPUT_CARRY_ROWS>(packet + offset, fragment, carry) != fragment)
            throw std::logic_error("Invalid Qwen Down carry fragment");
    }
    void send_down_carry(Scratch &s, unsigned target, const BF16 *carry) const {
        auto *fragment = down_carry_fragment(s, pe);
        const unsigned packed = hidden_packet::encode_stream<OUTPUT_CARRY_ROWS>(carry, fragment + 1);
        fragment[0] = std::min(packed, OUTPUT_CARRY_BYTES) - 1;
        const unsigned rows_done = ready_slot(OUTPUT_PACKET_READY);
        if (!publish_shard(rows_done, PES)) return;

        auto *packet = down_carry_packet(s);
        uint32_t lengths = 0;
        for (unsigned member = 0; member < PES; ++member)
            lengths |= uint32_t(down_carry_fragment(s, member)[0]) << (8 * member);
        auto &destination = scratch(target);
        if (lengths != DOWN_CARRY_RAW) {
            unsigned offset = 0;
            for (unsigned member = 0; member < PES; ++member) {
                const auto *part = down_carry_fragment(s, member);
                const unsigned size = part[0] + 1;
                const void *data = size == OUTPUT_CARRY_BYTES ?
                                       static_cast<const void *>(s.output_input + member * OUTPUT_CARRY_ROWS) :
                                       static_cast<const void *>(part + 1);
                std::memcpy(packet + offset, data, size);
                offset += size;
            }
            move(core, packet, target, down_carry_packet(destination), offset);
        } else {
            move(core, s.output_input, target, destination.output_input, DOWN_CARRY_BYTES);
        }
        store_ready(slot_on(DOWN_CARRY_READY, target), lengths);
        clear_slot(rows_done);
    }
    void down_column_project(Scratch &s) const {
        const unsigned column_group = down_column_group(), row_lane = down_row_lane();
        const auto prefix = down_local_prefix();
        if (!prefix.second) read_ffn_stream(s, ffn_collector(pe), column_group);

        constexpr unsigned rows = RESIDUAL_LANE_ROWS / PES;
        constexpr unsigned max_chunks = MAX_DOWN_CHUNKS;
        static_assert(rows % OUTPUT_ROWS_PER_PE == 0);
        static_assert(PES * rows * (max_chunks + 1) <= MAX_VOCAB);
        const unsigned first = pe * rows;
        const auto *cuts = meta.down_cuts[layer];
        const unsigned col0 = cuts[column_group], col1 = cuts[column_group + 1];
        const unsigned width = col1 - col0;
        const unsigned chunks = (width + DOWN_ROUND_STEP - 1) / DOWN_ROUND_STEP;
        if (!width || chunks > max_chunks) throw std::logic_error("Qwen Down column range is invalid");
        std::array<unsigned, CORES + 1> boundaries;
        unsigned count = 1;
        for (unsigned c = 1; c < CORES; ++c) {
            const unsigned boundary = ffn_begin(c);
            if (col0 < boundary && boundary < col1) boundaries[count++] = boundary - col0;
        }
        boundaries[count] = width;
        auto *partials = temporary_partial_sums(s);
        if (prefix.first < prefix.second) {
            wait_shards(ready_slot(GATE_PART_DONE) + DOWN_LOCAL_READY_SLOT, 1);
            const auto begin = qwen_trace::begin();
            const unsigned local_begin = prefix.first - col0, local_end = prefix.second - col0;
            const unsigned chunk = local_begin % DOWN_ROUND_STEP ? max_chunks : local_begin / DOWN_ROUND_STEP;
            const bool pair_output = gate_partner() != 0;
            const unsigned weight_first = pair_output ? 0 : local_begin;
            const auto *input = pair_output ? s.ffn_input + col0 : s.ffn + (prefix.first - ffn_begin(core));
            for (unsigned row = 0; row < rows; row += OUTPUT_ROWS_PER_PE) {
                gemv::Projection down(
                    weight(w.down) + (first + row) * width + weight_first, input, width,
                    pair_output ? boundaries.data() : nullptr
                );
                auto *sum = partials + chunk * rows + row;
                std::fill_n(sum, OUTPUT_ROWS_PER_PE, 0.f);
                unsigned next_boundary = 1;
                down.accumulate(local_begin - weight_first, local_end - weight_first, next_boundary, sum);
            }
            qwen_trace::stage(begin, layer, DOWN_LOCAL_PREFIX_COMPUTE, core, pe);
            read_ffn_stream(s, ffn_collector(pe), column_group);
        }
        std::array<unsigned, max_chunks> inputs{};
        unsigned needed = 0;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            const unsigned low = col0 + chunk * DOWN_ROUND_STEP, high = std::min(col1, low + DOWN_ROUND_STEP);
            for (unsigned lane = 0; lane < PES; ++lane) {
                if (ffn_lane_overlaps(lane, low, high)) inputs[chunk] |= 1u << lane;
            }
            needed |= inputs[chunk];
        }
        unsigned completed = 0, acquired = 0;
        const unsigned all_chunks = (1u << chunks) - 1;
        while (completed != all_chunks) {
            acquired |= acquire_projection_inputs(FFN_INPUT_READY, needed & ~acquired, false);
            unsigned ready = 0;
            for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                if (!(inputs[chunk] & ~acquired)) ready |= 1u << chunk;
            }
            const unsigned batch = ready & ~completed;
            if (!batch) {
                acquired |= acquire_projection_inputs(FFN_INPUT_READY, needed & ~acquired, true);
                continue;
            }
            compute_down_chunks(s, first, col0, width, boundaries.data(), batch, partials, prefix);
            completed |= batch;
        }

        // A Down core owns a single contiguous 512-row carry in its output-input scratch.
        auto *carry = s.output_input + first;
        if (column_group) receive_down_carry(s, carry);
        else std::fill_n(carry, rows, BF16{0});
        for (unsigned chunk = 0; chunk < chunks; ++chunk)
            for (unsigned row = 0; row < rows; ++row)
                carry[row] = bf(fp(carry[row]) + partials[chunk * rows + row]);

        if (column_group + 1 < PES) {
            const unsigned target = group_core(down_rank(column_group + 1, row_lane));
            send_down_carry(s, target, carry);
        } else {
            auto *raw = s.hidden_fallback[layer];
            const unsigned out = row_lane * RESIDUAL_LANE_ROWS + first;
            if (gate_partner()) restore_down_residual(s, row_lane, out, out + rows);
            for (unsigned row = 0; row < rows; ++row)
                raw[out + row] = bf(fp(s.after_attention[out + row]) + fp(carry[row]));
            const unsigned slot = hidden_slot(layer, row_lane);
            if (publish_shard(slot, PES)) publish_residual_input(raw, row_lane, slot, HIDDEN_RMS_READY);
        }
    }
    unsigned layer_root(unsigned layer_id) const { return (4 * layer_id + layer_id % 4) % CORES; }
    unsigned hidden_archive_core(unsigned layer_id, unsigned lane) const {
        if (resident()) return (layer_root(layer_id) + meta.down_ranks[layer_id][PES - 1][lane]) % CORES;
        return (layer_root(layer_id) + lane * (QKV_CORES / PES) + HIDDEN_ARCHIVE_RANK) % CORES;
    }
    using ArchiveBlock = uint8_t[ARCHIVE_BYTES_PER_BLOCK];
    bool write_archive_rows(
        Scratch &s, unsigned target, const BF16 *rows, unsigned offset, ArchiveBlock *archive, BF16 *raw
    ) const {
        if (!resident()) {
            auto *packet = s.output_packet[pe];
            if (!hidden_packet::encode_archive(rows, packet))
                move(core, rows, target, raw + offset, OUTPUT_ROWS_PER_PE * sizeof(BF16));
        }
        const unsigned slot = ready_slot(OUTPUT_PACKET_READY);
        if (!publish_shard(slot, PES)) return false;
        const unsigned first = (offset / OUTPUT_ROWS_PER_CORE) * OUTPUT_ROWS_PER_CORE;
        if (resident()) {
            move(core, s.output_shard, target, raw + first, sizeof(s.output_shard));
        } else {
            move(core, s.output_packet, target, archive[first / OUTPUT_ROWS_PER_PE], sizeof(s.output_packet));
        }
        clear_slot(slot);
        return true;
    }
    void read_archive_lane(Scratch &s, unsigned source, const ArchiveBlock *archive, const BF16 *raw, BF16 *out) const {
        constexpr unsigned lane = HIDDEN / PES;
        constexpr unsigned blocks = lane / OUTPUT_ROWS_PER_PE;
        auto *packet = s.hidden_packet[pe];
        move(source, archive[pe * blocks], core, packet, blocks * ARCHIVE_BYTES_PER_BLOCK);
        for (unsigned i = 0; i < blocks; ++i) {
            const unsigned offset = pe * lane + i * OUTPUT_ROWS_PER_PE;
            if (!hidden_packet::decode_archive(packet + i * ARCHIVE_BYTES_PER_BLOCK, out + offset))
                move(source, raw + offset, core, out + offset, OUTPUT_ROWS_PER_PE * sizeof(BF16));
        }
    }
    static constexpr unsigned RESIDUAL_PACKED_BYTES = 1 + RESIDUAL_LANE_ROWS * sizeof(BF16);
    static constexpr unsigned QKV_RESIDUAL_FIRST = QKV_COLUMN_SPLIT % RESIDUAL_LANE_ROWS;
    static constexpr unsigned QKV_RESIDUAL_LANE = QKV_COLUMN_SPLIT / RESIDUAL_LANE_ROWS;
    static_assert(RESIDUAL_PACKED_BYTES + 1 <= HIDDEN / 2 * sizeof(BF16));
    static_assert(RESIDUAL_PACKED_BYTES <= sizeof(Scratch::hidden_packet) / PES);

    static unsigned packed_residual_offset(unsigned lane) { return lane < PES / 2 ? HIDDEN / 2 : 0; }
    static constexpr uint32_t RMS_READY = 1u << 31;
    unsigned residual_rms_slot(unsigned owner_layer, unsigned role, unsigned lane) const {
        const unsigned owner_root = layer_root(owner_layer);
        const unsigned owner = role == ATTENTION_RMS_READY ? attention_owner(owner_layer, lane) :
                               lane == 0                   ? owner_root :
                                                             hidden_archive_core(owner_layer, lane);
        return ((owner_layer * SYNC_ROLES + role) * CORES + owner) * PES + lane;
    }
    void publish_rms(unsigned slot, float value) const {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        // Squared sums and RMS scales are nonnegative, so a high bit can mark publication.
        store_ready(slot, bits | RMS_READY);
    }
    static float decode_rms(uint32_t bits) {
        bits &= ~RMS_READY;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    float acquire_rms(unsigned slot) const { return decode_rms(wait_shards(slot, RMS_READY)); }
    unsigned attention_partial_slot(unsigned owner_layer, unsigned lane) const {
        return residual_rms_slot(owner_layer, ATTENTION_RMS_READY, lane) + (lane == 0);
    }
    unsigned attention_arrivals_slot(unsigned owner_layer) const {
        return residual_rms_slot(owner_layer, ATTENTION_RMS_READY, 0) + 2;
    }
    float load_attention_partial(unsigned lane) const {
        const unsigned slot = attention_partial_slot(layer, lane);
        const auto begin = qwen_trace::begin();
        const uint32_t word = __atomic_load_n(sync_ready + slot, __ATOMIC_ACQUIRE);
        if (!(word & RMS_READY)) throw std::logic_error("Attention RMS partial missing after the last arrival");
        qwen_trace::sync(begin, layer, phase, core, pe, SYNC_READY_OFFSET + slot * sizeof(uint32_t), false, word);
        return decode_rms(word);
    }
    void publish_attention_partial(unsigned row_lane, float partial) const {
        publish_rms(attention_partial_slot(layer, row_lane), partial);
        if (!publish_shard(attention_arrivals_slot(layer), PES)) return;
        float sum = load_attention_partial(0);
        for (unsigned lane = 1; lane < PES; ++lane)
            sum += load_attention_partial(lane);
        publish_rms(residual_rms_slot(layer, ATTENTION_RMS_READY, 0), rms_inverse(sum));
    }
    void publish_residual_input(BF16 *raw, unsigned row_lane, unsigned slot, unsigned role) const {
        const auto *lane = raw + row_lane * RESIDUAL_LANE_ROWS;
        const float partial = dot(lane, lane, RESIDUAL_LANE_ROWS);
        if (role == ATTENTION_RMS_READY) publish_attention_partial(row_lane, partial);
        else if (row_lane != 0) publish_rms(residual_rms_slot(layer, role, row_lane), partial);

        auto *packet = reinterpret_cast<uint8_t *>(raw + packed_residual_offset(row_lane));
        unsigned lengths;
        if (role == HIDDEN_RMS_READY && has_next_layer() && row_lane == QKV_RESIDUAL_LANE) {
            const unsigned first = hidden_packet::encode_residual_stream<QKV_RESIDUAL_FIRST>(lane, packet);
            const unsigned second = hidden_packet::encode_residual_stream<RESIDUAL_LANE_ROWS - QKV_RESIDUAL_FIRST>(
                lane + QKV_RESIDUAL_FIRST, packet + first
            );
            lengths = first | (second << 16);
        } else if (role == ATTENTION_RMS_READY && row_lane == GATE_SPLIT_LANE) {
            const unsigned first = hidden_packet::encode_residual_stream<GATE_LANE_PREFIX>(lane, packet);
            const unsigned second = hidden_packet::encode_residual_stream<RESIDUAL_LANE_ROWS - GATE_LANE_PREFIX>(
                lane + GATE_LANE_PREFIX, packet + first
            );
            lengths = first | (second << 16);
        } else {
            lengths = hidden_packet::encode_residual_stream<RESIDUAL_LANE_ROWS>(lane, packet);
        }
        store_ready(slot, lengths);
        if (role == ATTENTION_RMS_READY || row_lane != 0) return;
        float sum = partial;
        for (unsigned other = 1; other < PES; ++other)
            sum += acquire_rms(residual_rms_slot(layer, role, other));
        publish_rms(residual_rms_slot(layer, role, 0), rms_inverse(sum));
    }
    template <unsigned Columns = RESIDUAL_LANE_ROWS>
    void pull_residual_record(Scratch &s, unsigned source, const uint8_t *data, BF16 *out, unsigned bytes) const {
        if (!bytes || bytes > 1 + Columns * sizeof(BF16)) throw std::logic_error("Invalid Qwen packed residual size");
        if (source != core) {
            auto *packet = s.hidden_packet[pe];
            move(source, data, core, packet, bytes);
            data = packet;
        }
        if (hidden_packet::decode_stream<Columns>(data, bytes, out) != bytes)
            throw std::logic_error("Qwen packed residual record is invalid");
    }
    void read_residual_input(Scratch &s, unsigned source, const BF16 *raw, BF16 *out, unsigned slot) const {
        const unsigned bytes = wait_shards(slot, PROJECTION_CORES_PER_LANE + 1);
        const unsigned first = pe * RESIDUAL_LANE_ROWS;
        if (source == core) {
            std::copy_n(raw + first, RESIDUAL_LANE_ROWS, out + first);
        } else {
            pull_residual_record(
                s, source, reinterpret_cast<const uint8_t *>(raw + packed_residual_offset(pe)), out + first, bytes
            );
        }
    }
    bool receive_qkv_input(Scratch &s, unsigned previous) const {
        if (!qkv_input_lane(rank, pe)) return false;
        const unsigned source = hidden_archive_core(previous, pe);
        const auto *data = scratch(source).hidden_fallback[previous];
        const unsigned slot = hidden_slot(previous, pe);
        const unsigned lane = pe * RESIDUAL_LANE_ROWS;
        const unsigned first = std::max(qkv_first(rank), lane),
                       end = std::min(qkv_end(rank), lane + RESIDUAL_LANE_ROWS);
        if (source == core && pe == QKV_RESIDUAL_LANE) {
            wait_shards(slot, PES + 1);
            std::copy_n(data + first, end - first, s.hidden + first);
        } else if (pe == QKV_RESIDUAL_LANE) {
            const uint32_t lengths = wait_shards(slot, PES + 1);
            const unsigned prefix = lengths & 0xffffu;
            if (prefix == 0 || prefix > 1 + QKV_RESIDUAL_FIRST * sizeof(BF16))
                throw std::logic_error("Invalid Qwen residual prefix length");
            const auto *packet = reinterpret_cast<const uint8_t *>(data + packed_residual_offset(pe));
            if (first == lane) pull_residual_record<QKV_RESIDUAL_FIRST>(s, source, packet, s.hidden + first, prefix);
            else
                pull_residual_record<RESIDUAL_LANE_ROWS - QKV_RESIDUAL_FIRST>(
                    s, source, packet + prefix, s.hidden + first, lengths >> 16
                );
        } else {
            read_residual_input(s, source, data, s.hidden, slot);
        }
        const unsigned scale = residual_rms_slot(previous, HIDDEN_RMS_READY, 0);
        const bool prefetch_key = quarter == 0 && !(__atomic_load_n(sync_ready + scale, __ATOMIC_RELAXED) & RMS_READY);
        if (prefetch_key) prefetch_kv_prefix(s, false);
        const float inverse = acquire_rms(scale);
        normalize_columns(s, s.hidden, w.pre_norm, inverse, first, end);
        publish_ready(QKV_INPUT_READY);
        return prefetch_key;
    }
    void receive_normalized_hidden(Scratch &s, unsigned source_layer) const {
        const unsigned source = hidden_archive_core(source_layer, pe);
        read_residual_input(
            s, source, scratch(source).hidden_fallback[source_layer], s.hidden, hidden_slot(source_layer, pe)
        );
        const float inverse = acquire_rms(residual_rms_slot(source_layer, HIDDEN_RMS_READY, 0));
        normalize_lane(s, s.hidden, phase == QKV ? w.pre_norm : meta.final_norm, inverse);
    }
    float receive_layer_hidden(Scratch &s, unsigned source_layer) const {
        const unsigned source = hidden_archive_core(source_layer, pe);
        const auto &archive = scratch(source);
        read_archive_lane(
            s, source, archive.hidden_archive[source_layer], archive.hidden_fallback[source_layer], s.hidden
        );
        return local_rms_partial(s.hidden);
    }
    void project_qkv(Scratch &s, float partial) const {
        parallel_norm(s, s.hidden, w.pre_norm, 0, partial);
        rendezvous(3);
        qkv(s);
    }
    Run for_stage(unsigned target, unsigned stage) const {
        const unsigned target_root = layer_root(target);
        const unsigned target_rank = (core + CORES - target_root) % CORES;
        return {
            meta,
            kv,
            sync_ready,
            target,
            stage,
            mode,
            token,
            pos,
            core,
            pe,
            meta.layers[target],
            target_root,
            target_rank,
            target_rank / PES,
            target_rank % PES,
            end_layer
        };
    }
    bool first_rotary_use() const {
        if (pe != 0 || quarter % 2 != 0) return false;
        for (unsigned previous = meta.initial_layer + 1; previous < layer; ++previous) {
            const unsigned rank = (core + CORES - layer_root(previous)) % CORES;
            if (rank < QKV_CORES && rank % 2 == 0) return false;
        }
        return true;
    }
    void clear_decoder_words() const {
        if (packed_embedding() && owns_token_embedding())
            clear_slot(for_stage(meta.initial_layer, EMBED).ready_slot(EMBEDDING_LANE_READY) + pe);
        for (unsigned ended = meta.initial_layer; ended < layer; ++ended) {
            const Run next = for_stage(ended + 1, VOCAB);
            if (next.rank == 0) {
                clear_slot(collector_slot(ended, pe));
                clear_slot(hidden_slot(ended, pe));
            }
        }
        for (unsigned current = meta.initial_layer; current <= layer; ++current) {
            const Run source = for_stage(current, VOCAB);
            if (source.rank == 0) clear_slot(source.attention_slot(pe));
            if (source.gate_partner()) {
                const auto [first, end] = source.gate_columns();
                if (first < (pe + 1) * RESIDUAL_LANE_ROWS && pe * RESIDUAL_LANE_ROWS < end)
                    clear_slot(source.ready_slot(FFN_NORM_READY) + pe);
            }
            if (pe != 0 && core == source.hidden_archive_core(current, pe))
                clear_slot(residual_rms_slot(current, HIDDEN_RMS_READY, pe));
            if (core == source.attention_owner(current, pe)) {
                clear_slot(attention_partial_slot(current, pe));
                if (pe == 0) {
                    clear_slot(residual_rms_slot(current, ATTENTION_RMS_READY, 0));
                    clear_slot(attention_arrivals_slot(current));
                }
            }
            if (source.owns_output_rows()) {
                const unsigned output_group = source.output_index() / PES;
                if (pe < output_context_lanes(output_group)) clear_slot(source.ready_slot(OUTPUT_CONTEXT_READY) + pe);
                if (output_group && pe % OUTPUT_CARRY_PES == 0)
                    clear_slot(source.ready_slot(OUTPUT_CARRY_READY) + pe / OUTPUT_CARRY_PES);
            }
            if (source.rank < QKV_CORES && source.quarter == 0) {
                if (source.softmax_head() < 2) clear_slot(source.ready_slot(ATTENTION_EXPONENTS_READY) + pe);
                for (unsigned role = source.paired_queries() ? 8 : 7; role < 10; ++role)
                    clear_slot(source.ready_slot(role) + pe);
            }
            if (source.w.down != 0) {
                const auto *cuts = meta.down_cuts[current];
                const unsigned group = source.down_column_group();
                if (source.ffn_lane_overlaps(pe, cuts[group], cuts[group + 1]))
                    clear_slot(source.ready_slot(FFN_INPUT_READY) + pe);
                if (source.down_column_group() && pe == 0) clear_slot(source.ready_slot(DOWN_CARRY_READY));
                if (pe == 0 && source.down_local_prefix().second)
                    clear_slot(source.ready_slot(GATE_PART_DONE) + DOWN_LOCAL_READY_SLOT);
            }
            if (core == source.ffn_collector(pe)) {
                for (unsigned group = 0; group < PES; ++group) {
                    const auto [first, end] = source.ffn_range(pe, group);
                    if (first != end) clear_slot(source.slot_on(FFN_RANGE_READY, core, group));
                }
            }
            if (source.rank >= QKV_CORES || source.quarter != 0 || pe != (current + source.group) % PES) continue;
            const unsigned slot = head_slot(current, source.group, CONTEXT_HEAD_READY);
            clear_slot(slot);
        }
    }
    // A PE can enter Down while its peers still hold their Gate/up partial sums.
    float *temporary_partial_sums(Scratch &s) const { return s.logits + pe * (MAX_VOCAB / PES); }
    unsigned gate_up_first_row() const { return (pe + PES - (core + layer) % PES) % PES * OUTPUT_ROWS_PER_PE; }
    bool other_lane_is_pending() const {
        for (unsigned lane = 0; lane < PES; ++lane)
            if (lane != pe && __atomic_load_n(sync_ready + ready_slot(FFN_NORM_READY) + lane, __ATOMIC_RELAXED) != 1)
                return true;
        return false;
    }
    float *prepare_gate_up(Scratch &s, unsigned col) const {
        auto *partial = temporary_partial_sums(s);
        constexpr unsigned block = OUTPUT_ROWS_PER_PE, stride = PES * block;
        static_assert(2 * ((MAX_FFN + stride - 1) / stride) * block <= MAX_VOCAB / PES);
        const auto begin = qwen_trace::begin();
        for (unsigned row = gate_up_first_row(); row < w.ffn_width; row += stride) {
            gemv::PairedProjection projection(
                {weight(w.gate) + row * HIDDEN, weight(w.up) + row * HIDDEN}, s.normalized, HIDDEN, nullptr
            );
            unsigned boundary = 1;
            std::fill_n(partial, 2 * block, 0.f);
            projection.accumulate(
                col, std::min(col + PROJECTION_ROUND_STEP, HIDDEN), boundary, {partial, partial + block}
            );
            partial += 2 * block;
        }
        qwen_trace::stage(begin, layer, GATE_UP_EARLY_COMPUTE, core, pe);
        return temporary_partial_sums(s);
    }
    int gate_partner() const { return meta.gate_partners[layer][core]; }
    std::pair<unsigned, unsigned> gate_columns() const {
        const int partner = gate_partner();
        return {partner < 0 ? GATE_COLUMN_SPLIT : 0, partner > 0 ? GATE_COLUMN_SPLIT : HIDDEN};
    }
    unsigned gate_neighbour() const {
        const int partner = gate_partner();
        return (partner > 0 ? partner : -partner) - 1;
    }
    static constexpr unsigned GATE_SPLIT_LANE = GATE_COLUMN_SPLIT / RESIDUAL_LANE_ROWS;
    static constexpr unsigned GATE_LANE_PREFIX = GATE_COLUMN_SPLIT % RESIDUAL_LANE_ROWS;
    static_assert(GATE_LANE_PREFIX != 0);
    void receive_gate_input(Scratch &s) const {
        const auto [first, end] = gate_columns();
        const unsigned lane = pe * RESIDUAL_LANE_ROWS;
        const unsigned low = std::max(first, lane), high = std::min(end, lane + RESIDUAL_LANE_ROWS);
        if (low >= high) return;
        const unsigned source = attention_owner(layer, pe);
        const auto *raw = scratch(source).attention_fallback;
        if (source == core) {
            wait_shards(attention_slot(pe), PROJECTION_CORES_PER_LANE + 1);
            std::copy_n(raw + low, high - low, s.after_attention + low);
        } else if (pe != GATE_SPLIT_LANE) {
            read_residual_input(s, source, raw, s.after_attention, attention_slot(pe));
        } else {
            const uint32_t lengths = wait_shards(attention_slot(pe), PROJECTION_CORES_PER_LANE + 1);
            const unsigned first_bytes = lengths & 0xffffu, last_bytes = lengths >> 16;
            if (first_bytes == 0 || first_bytes > 1 + GATE_LANE_PREFIX * sizeof(BF16) || last_bytes == 0 ||
                last_bytes > 1 + (RESIDUAL_LANE_ROWS - GATE_LANE_PREFIX) * sizeof(BF16))
                throw std::logic_error("Invalid attention residual split length");
            const auto *source_packet = reinterpret_cast<const uint8_t *>(raw + packed_residual_offset(pe));
            auto *out = s.after_attention + low;
            if (gate_partner() > 0) {
                pull_residual_record<GATE_LANE_PREFIX>(s, source, source_packet, out, first_bytes);
            } else if (gate_partner() < 0) {
                pull_residual_record<RESIDUAL_LANE_ROWS - GATE_LANE_PREFIX>(
                    s, source, source_packet + first_bytes, out, last_bytes
                );
            } else {
                auto *packet = s.hidden_packet[pe];
                move(source, source_packet, core, packet, first_bytes + last_bytes);
                if (hidden_packet::decode_stream<GATE_LANE_PREFIX>(packet, first_bytes, out) != first_bytes ||
                    hidden_packet::decode_stream<RESIDUAL_LANE_ROWS - GATE_LANE_PREFIX>(
                        packet + first_bytes, last_bytes, out + GATE_LANE_PREFIX
                    ) != last_bytes)
                    throw std::logic_error("Invalid packed attention residual");
            }
        }
        const float inverse = acquire_rms(residual_rms_slot(layer, ATTENTION_RMS_READY, 0));
        normalize_columns(s, s.after_attention, w.post_norm, inverse, low, high);
        if (gate_partner()) publish_ready(FFN_NORM_READY);
    }
    void restore_down_residual(Scratch &s, unsigned lane, unsigned first, unsigned end) const {
        const auto [low, high] = gate_columns();
        // Gate/up acquired every local input lane before folding its accumulators.
        const unsigned missing_begin = gate_partner() > 0 ? std::max(first, high) : first;
        const unsigned missing_end = gate_partner() > 0 ? end : std::min(end, low);
        if (missing_begin >= missing_end) return;
        const unsigned source = attention_owner(layer, lane);
        wait_shards(attention_slot(lane), PROJECTION_CORES_PER_LANE + 1);
        move(
            source, scratch(source).attention_fallback + missing_begin, core, s.after_attention + missing_begin,
            (missing_end - missing_begin) * sizeof(BF16)
        );
    }
    void write_gate_stream(Scratch &s, unsigned collector, unsigned logical_core, unsigned blocks) const {
        auto *packet = s.hidden_packet[pe];
        std::fill_n(packet, FFN_PAIR_HEADER_BYTES, 0);
        uint16_t bytes = 0;
        for (unsigned block = 0; block < blocks; ++block) {
            const auto *record = s.gate_records[block];
            const unsigned size = *record;
            if (!size || size >= FFN_LOCAL_RECORD_BYTES) throw std::logic_error("Invalid Gate/up activation size");
            packet[sizeof(uint16_t) + block] = size;
            std::memcpy(packet + FFN_PAIR_HEADER_BYTES + bytes, record + 1, size);
            bytes += size;
        }
        std::memcpy(packet, &bytes, sizeof(bytes));
        upload_ffn_packet(s, collector, logical_core, packet, FFN_PAIR_HEADER_BYTES, bytes);
    }
    void compute_gate_chunks(
        Scratch &s, unsigned col0, unsigned width, unsigned blocks, unsigned chunks, unsigned batch, float *partials
    ) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE;
        const auto begin = qwen_trace::begin();
        for (unsigned block = pe; block < blocks; block += PES) {
            gemv::PairedProjection projection(
                {weight(w.gate) + block * rows * width, weight(w.up) + block * rows * width}, s.normalized + col0,
                width, nullptr
            );
            unsigned boundary = 1;
            for (unsigned mask = batch; mask; mask &= mask - 1) {
                const unsigned chunk = __builtin_ctz(mask), col = chunk * PROJECTION_ROUND_STEP;
                auto *sum = partials + (block / PES * 2 * chunks + chunk) * rows;
                auto *up = sum + chunks * rows;
                std::fill_n(sum, rows, 0.f);
                std::fill_n(up, rows, 0.f);
                projection.accumulate(col, std::min(col + PROJECTION_ROUND_STEP, width), boundary, {sum, up});
            }
        }
        qwen_trace::stage(begin, layer, GATE_CHUNK_COMPUTE + batch - 1, core, pe);
    }
    static constexpr unsigned GATE_VALUES_PER_BLOCK = 2 * OUTPUT_ROWS_PER_PE;
    static unsigned gate_pe_values(unsigned blocks, unsigned member) {
        return ((blocks + PES - 1 - member) / PES) * GATE_VALUES_PER_BLOCK;
    }
    static unsigned gate_pe_offset(unsigned blocks, unsigned member) {
        return (blocks / PES * member + std::min(blocks % PES, member)) * GATE_VALUES_PER_BLOCK;
    }
    static unsigned gate_minimum_bytes(unsigned values) { return 2 + values * 11 / 8; }
    static constexpr unsigned GATE_LENGTH_BITS = 7;
    static constexpr uint32_t GATE_LENGTH_MASK = (1u << GATE_LENGTH_BITS) - 1;
    static constexpr uint32_t GATE_LENGTH_TAG = 1u << (GATE_LENGTH_BITS * PES);
    static_assert(GATE_MAX_PE_VALUES * sizeof(BF16) - (2 + GATE_MAX_PE_VALUES * 11 / 8) <= GATE_LENGTH_MASK);
    template <unsigned Values>
    static unsigned pack_gate_fragment(BF16 *raw) {
        constexpr unsigned raw_bytes = Values * sizeof(BF16);
        uint8_t encoded[1 + raw_bytes];
        const unsigned size = hidden_packet::encode_stream<Values>(raw, encoded);
        if (size >= raw_bytes) return raw_bytes;
        std::memcpy(raw, encoded, size);
        return size;
    }
    template <unsigned Values>
    static void decode_gate_fragment(const uint8_t *fragment, unsigned size, BF16 *raw) {
        if (size == Values * sizeof(BF16)) std::memcpy(raw, fragment, size);
        else if (hidden_packet::decode_stream<Values>(fragment, size, raw) != size)
            throw std::logic_error("Invalid Gate/up BF16 packet");
    }
    void pack_gate_carry(Scratch &s, unsigned blocks) const {
        const unsigned values = gate_pe_values(blocks, pe);
        auto *raw = s.gate_carry + gate_pe_offset(blocks, pe);
        s.gate_lengths[pe] = values == GATE_MAX_PE_VALUES ? pack_gate_fragment<GATE_MAX_PE_VALUES>(raw) :
                                                            pack_gate_fragment<2 * GATE_VALUES_PER_BLOCK>(raw);
    }
    void send_gate_carry(Scratch &s, unsigned target, unsigned blocks) const {
        uint32_t word = GATE_LENGTH_TAG;
        unsigned offset = 0;
        for (unsigned member = 0; member < PES; ++member) {
            const unsigned size = s.gate_lengths[member];
            const unsigned delta = size - gate_minimum_bytes(gate_pe_values(blocks, member));
            word |= uint32_t(delta) << (GATE_LENGTH_BITS * member);
            std::memcpy(s.gate_wire + offset, s.gate_carry + gate_pe_offset(blocks, member), size);
            offset += size;
        }
        move(core, s.gate_wire, target, scratch(target).gate_wire, offset);
        store_ready(slot_on(GATE_CARRY_READY, target), word);
    }
    void receive_gate_carry(Scratch &s, unsigned blocks) const {
        const unsigned values = gate_pe_values(blocks, pe);
        const uint32_t word = wait_shards(ready_slot(GATE_CARRY_READY), 1);
        if ((word >> (GATE_LENGTH_BITS * PES)) != 1) throw std::logic_error("Invalid Gate/up packet tag");
        unsigned offset = 0, size = 0;
        for (unsigned member = 0; member <= pe; ++member) {
            size = gate_minimum_bytes(gate_pe_values(blocks, member)) +
                   ((word >> (GATE_LENGTH_BITS * member)) & GATE_LENGTH_MASK);
            if (size > gate_pe_values(blocks, member) * sizeof(BF16))
                throw std::logic_error("Invalid Gate/up packet range");
            if (member < pe) offset += size;
        }
        auto *raw = s.gate_carry + gate_pe_offset(blocks, pe);
        if (values == GATE_MAX_PE_VALUES) decode_gate_fragment<GATE_MAX_PE_VALUES>(s.gate_wire + offset, size, raw);
        else decode_gate_fragment<2 * GATE_VALUES_PER_BLOCK>(s.gate_wire + offset, size, raw);
    }
    void gate_up_columns(Scratch &s) const {
        constexpr unsigned rows = OUTPUT_ROWS_PER_PE;
        constexpr unsigned max_width = std::max(GATE_COLUMN_SPLIT, HIDDEN - GATE_COLUMN_SPLIT);
        constexpr unsigned max_chunks = (max_width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        constexpr unsigned max_blocks = GATE_PAIR_ROWS / rows;
        static_assert(PES * 2 * max_chunks * ((max_blocks + PES - 1) / PES) * rows <= MAX_VOCAB);
        const unsigned other = gate_neighbour(), low_core = std::min(core, other), high_core = std::max(core, other);
        const unsigned blocks = (ffn_begin(high_core + 1) - ffn_begin(low_core)) / rows;
        const auto [col0, col1] = gate_columns();
        const unsigned width = col1 - col0;
        const unsigned chunks = (width + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
        const unsigned needed = (1u << ((col1 - 1) / RESIDUAL_LANE_ROWS + 1)) - (1u << (col0 / RESIDUAL_LANE_ROWS));
        std::array<unsigned, max_chunks> requirements;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            const unsigned first = col0 + chunk * PROJECTION_ROUND_STEP;
            const unsigned last = std::min(col1, first + PROJECTION_ROUND_STEP) - 1;
            requirements[chunk] = (1u << (last / RESIDUAL_LANE_ROWS + 1)) - (1u << (first / RESIDUAL_LANE_ROWS));
        }

        auto *partials = temporary_partial_sums(s);
        unsigned pending = (1u << chunks) - 1, acquired = 0;
        while (pending) {
            acquired |= acquire_projection_inputs(FFN_NORM_READY, needed & ~acquired, false);
            unsigned batch = 0;
            for (unsigned mask = pending; mask; mask &= mask - 1) {
                const unsigned chunk = __builtin_ctz(mask);
                if (!(requirements[chunk] & ~acquired)) batch |= 1u << chunk;
            }
            if (!batch) {
                acquired |= acquire_projection_inputs(FFN_NORM_READY, needed & ~acquired, true);
                continue;
            }
            compute_gate_chunks(s, col0, width, blocks, chunks, batch, partials);
            pending &= ~batch;
        }

        const bool finish = col0 != 0;
        if (finish) receive_gate_carry(s, blocks);
        unsigned keep_begin = 0, keep_end = 0;
        const unsigned band = core / FFN_COLLECTOR_WIDTH;
        if (finish && w.down != 0 && core != ffn_collector(band)) {
            const auto [first, stop] = ffn_range(band, down_column_group());
            const auto local = ffn_local_edge(first, stop, ffn_first_row(band, down_column_group(), first));
            keep_begin = local.first;
            keep_end = local.second;
        }
        const unsigned first_row = ffn_begin(low_core);
        const auto begin = qwen_trace::begin();
        auto *lane_carry = s.gate_carry + gate_pe_offset(blocks, pe);
        unsigned count = 0;
        for (unsigned block = pe; block < blocks; block += PES) {
            BF16 *carry = lane_carry + count * 2 * rows;
            if (!finish) std::fill_n(carry, 2 * rows, BF16{0});
            for (unsigned p = 0; p < 2; ++p) {
                auto *out = carry + p * rows;
                for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                    const auto *sum = partials + ((count * 2 + p) * chunks + chunk) * rows;
                    for (unsigned row = 0; row < rows; ++row)
                        out[row] = bf(fp(out[row]) + sum[row]);
                }
            }
            if (finish) {
                const unsigned first = first_row + block * rows;
                BF16 temporary[rows];
                auto *out = keep_begin <= first && first < keep_end ? s.ffn_input + first : temporary;
                for (unsigned row = 0; row < rows; ++row) {
                    const float gate = fp(carry[row]), up = fp(carry[rows + row]);
                    out[row] = bf(fp(bf(gate / (1.f + std::exp(-gate)))) * up);
                }
                auto *record = s.gate_records[block];
                record[0] = hidden_packet::encode_stream(out, record + 1);
            }
            ++count;
        }
        if (!finish) pack_gate_carry(s, blocks);
        qwen_trace::stage(begin, layer, GATE_CARRY_FOLD, core, pe);
        s.ffn_tiles[layer][pe] = count;

        const unsigned all = ready_slot(GATE_PART_DONE);
        if (!publish_shard(all, PES)) return;
        if (finish) {
            const unsigned lane = core / FFN_COLLECTOR_WIDTH, collector = ffn_collector(lane);
            if (down_local_prefix().second) store_ready(all + DOWN_LOCAL_READY_SLOT, 1);
            write_gate_stream(s, collector, low_core, blocks);
            publish_shard(collector_slot(layer, lane), FFN_PACKETS_PER_COLLECTOR);
            clear_slot(ready_slot(GATE_CARRY_READY));
        } else {
            send_gate_carry(s, other, blocks);
        }
        clear_slot(all);
    }
    void gate_up(Scratch &s) const {
        // Each selected block is wholly inside the PE's normalized input lane.
        static_assert(2 * PROJECTION_ROUND_STEP >= RESIDUAL_LANE_ROWS);
        static_assert((2 * (PES - 2) + 1) * PROJECTION_ROUND_STEP <= (PES - 1) * RESIDUAL_LANE_ROWS);
        static_assert(2 * (PES - 1) * PROJECTION_ROUND_STEP < HIDDEN);
        const unsigned early_col = pe * 2 * PROJECTION_ROUND_STEP;
        const float *partial = nullptr;
        publish_ready(FFN_NORM_READY);
        if (resident() && other_lane_is_pending()) partial = prepare_gate_up(s, early_col);
        wait_ready(FFN_NORM_READY);

        float gate[32], up[32];
        unsigned blocks = 0;
        for (unsigned first = gate_up_first_row(); first < w.ffn_width; first += PES * OUTPUT_ROWS_PER_PE) {
            project(weight(w.gate), s.normalized, HIDDEN, first, gate, partial, early_col);
            project(
                weight(w.up), s.normalized, HIDDEN, first, up, partial ? partial + OUTPUT_ROWS_PER_PE : nullptr,
                early_col
            );
            if (partial) partial += 2 * OUTPUT_ROWS_PER_PE;
            for (unsigned j = 0; j < 32; ++j) {
                float g = fp(bf(gate[j])), u = fp(bf(up[j]));
                s.ffn[first + j] = bf(fp(bf(g / (1.f + std::exp(-g)))) * u);
            }
            if (resident()) {
                auto *record = ffn_record(s, pe, blocks);
                record[0] = hidden_packet::encode_stream(s.ffn + first, record + 1);
            }
            ++blocks;
        }
        s.ffn_tiles[layer][pe] = blocks;
    }
    void store_vocab_logit(Scratch &s, unsigned index, float rounded, Scratch::Candidate &best) const {
        const BF16 bits = bf(rounded);
        // The FP32 projection workspace has retired once all PEs publish their normalized lanes.
        auto *output = reinterpret_cast<uint8_t *>(s.logits);
        std::memcpy(output + index * sizeof(bits), &bits, sizeof(bits));
        const Scratch::Candidate match{fp(bits), static_cast<int32_t>(meta.vocab_first + index)};
        if (better(match, best)) best = match;
    }
    void vocab(Scratch &s) const {
        Scratch::Candidate best{-std::numeric_limits<float>::infinity(), INT32_MAX};
        for (unsigned first = pe * 32; first < meta.vocab_count; first += PES * 32) {
            float out[32];
            project(weight(meta.vocab_offset), s.normalized, HIDDEN, first, out);
            for (unsigned j = 0; j < 32; ++j)
                store_vocab_logit(s, first + j, out[j], best);
        }
        s.candidate[pe] = best;
    }
    void project_vocab(Scratch &s) const {
        if (resident()) receive_normalized_hidden(s, layer);
        else parallel_norm(s, s.hidden, meta.final_norm, 2, receive_layer_hidden(s, layer));
        rendezvous(5);
        if (resident()) clear_decoder_words();
        if (rank == 0) clear_slot(collector_slot(layer, pe));
        vocab(s);
    }
    void local_best(Scratch &s) const {
        for (unsigned p = 0; p < PES; ++p) {
            if (!resident()) clear_consumed(2, p);
            clear_consumed(5, p);
        }
        auto best = s.candidate[0];
        for (unsigned p = 1; p < PES; ++p)
            if (better(s.candidate[p], best)) best = s.candidate[p];
        s.best = best;
    }
    static constexpr uint64_t CANDIDATE_ID_MASK = (1ULL << CANDIDATE_ID_BITS) - 1;
    static void pack_candidate(Scratch &s) {
        const uint64_t id = s.best.id == INT32_MAX ? CANDIDATE_ID_MASK : static_cast<uint64_t>(s.best.id);
        const uint64_t packed = (id << 16) | bf(s.best.score);
        for (unsigned i = 0; i < CANDIDATE_BYTES; ++i)
            s.best_packet[i] = static_cast<uint8_t>(packed >> (i * 8));
    }
    Scratch::Candidate candidate_from(unsigned c) const {
        if (!resident()) {
            Scratch::Candidate candidate;
            pull(c, &scratch(c).best, &candidate, sizeof(candidate));
            return candidate;
        }
        uint8_t packet[CANDIDATE_BYTES];
        pull(c, scratch(c).best_packet, packet, sizeof(packet));
        uint64_t packed = 0;
        for (unsigned i = 0; i < CANDIDATE_BYTES; ++i)
            packed |= uint64_t(packet[i]) << (i * 8);
        const uint64_t id = packed >> 16;
        return {fp(static_cast<BF16>(packed)), id == CANDIDATE_ID_MASK ? INT32_MAX : static_cast<int32_t>(id)};
    }
    void select_token(Scratch &s) const {
        auto best = s.best;
        for (unsigned c = 0; c < CORES; ++c) {
            if (c == core) continue;
            const auto candidate = candidate_from(c);
            if (better(candidate, best)) best = candidate;
        }
        s.best = best;
    }
    void clear_qkv_inputs() const {
        const unsigned first = output_index() * OUTPUT_RANK_STRIDE;
        for (unsigned offset = 0; offset < OUTPUT_RANK_STRIDE; ++offset) {
            if (!packed_embedding() && (!resident() || layer == meta.initial_layer))
                clear_consumed(group_core(first + offset), 0, pe);
            if (!resident() || qkv_input_lane(first + offset, pe))
                clear_consumed(group_core(first + offset), QKV_INPUT_READY, pe);
        }
    }
    void project_gate_up(Scratch &s) const {
        if (resident() || gate_partner()) {
            receive_gate_input(s);
            if (gate_partner()) gate_up_columns(s);
        } else {
            const unsigned source = attention_owner(layer, pe);
            const auto &archive = scratch(source);
            wait_shards(attention_slot(pe), ATTENTION_LANE_SHARDS);
            read_archive_lane(s, source, archive.attention_archive, archive.attention_fallback, s.after_attention);
            parallel_norm(s, s.after_attention, w.post_norm, 1, local_rms_partial(s.after_attention));
        }
        if (!gate_partner()) {
            gate_up(s);
            export_ffn(s);
        }
    }
    void dispatch() const {
        auto &s = scratch(core);
        switch (phase) {
        case EMBED:
            embed(s);
            break;
        case QKV:
            if (resident()) {
                if (layer == meta.initial_layer) {
                    project_embedding_qkv(s);
                } else {
                    if (first_rotary_use()) prepare_rotary(s);
                    const bool key_prefetched = receive_qkv_input(s, layer - 1);
                    project_qkv_columns(s, key_prefetched);
                }
            } else if (layer != meta.initial_layer) {
                if (rank == 0) clear_slot(collector_slot(layer - 1, pe));
                project_qkv(s, receive_layer_hidden(s, layer - 1));
            } else {
                project_qkv(s, local_rms_partial(s.hidden));
            }
            break;
        case ATTENTION:
            attention(s, resident());
            break;
        case OUTPUT_PROJECTION:
            for_stage(layer, O_FFN_DOWN).output_project(s);
            break;
        case GATE_UP: {
            const auto ffn = for_stage(layer, O_FFN_DOWN);
            if (owns_output_rows()) ffn.clear_qkv_inputs();
            ffn.project_gate_up(s);
            break;
        }
        case DOWN: {
            const auto ffn = for_stage(layer, O_FFN_DOWN);
            if (core == ffn_collector(pe)) ffn.pack_ffn_stream(s);
            ffn.down_column_project(s);
            break;
        }
        case O_FFN_DOWN: {
            if (owns_output_rows()) {
                output_project(s);
                clear_qkv_inputs();
                if (!resident() && quarter == 0)
                    for (unsigned role = 6; role < 10; ++role)
                        clear_consumed(role, pe);
            }
            if (!resident() && owns_down_rows(rank)) clear_consumed(FFN_INPUT_READY, pe);
            project_gate_up(s);
            if (resident()) {
                if (core == ffn_collector(pe)) pack_ffn_stream(s);
                if (w.down != 0) down_column_project(s);
            } else if (owns_down_rows(rank)) {
                down_project_legacy(s);
            }
            break;
        }
        case VOCAB:
            project_vocab(s);
            break;
        case LOCAL_BEST:
            local_best(s);
            if (resident()) pack_candidate(s);
            break;
        case GREEDY:
            select_token(s);
            if (resident()) {
                for (unsigned lane = 0; lane < PES; ++lane)
                    clear_slot(hidden_slot(layer, lane));
                for (unsigned current = meta.initial_layer; current <= layer; ++current)
                    clear_slot(residual_rms_slot(current, HIDDEN_RMS_READY, 0));
            }
            break;
        }
    }
};
}  // namespace
}  // namespace qwen

extern "C" void kernel_entry(int64_t *args) {
    using namespace qwen;
    auto &m = *reinterpret_cast<const Metadata *>(args[1]);
    const unsigned layer = args[2], core = get_core_id(args), pe = get_pe_id(args);
    const unsigned root = (4 * layer + layer % 4) % CORES, rank = (core + CORES - root) % CORES;
    auto sync = get_kernel_sync_region(args);
    const uint64_t ready = sync.at(SYNC_READY_OFFSET, SYNC_BYTES - SYNC_READY_OFFSET, alignof(uint32_t));
    const Run run{
        m,
        reinterpret_cast<BF16 *>(args[0]),
        reinterpret_cast<uint32_t *>(ready),
        layer,
        static_cast<unsigned>(args[3]),
        static_cast<unsigned>(args[4]),
        static_cast<unsigned>(args[5]),
        static_cast<unsigned>(args[6]),
        core,
        pe,
        m.layers[layer],
        root,
        rank,
        rank / 4,
        rank % 4,
        static_cast<unsigned>(args[7])
    };
    run.dispatch();
}
