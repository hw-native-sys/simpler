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
#include <type_traits>

namespace qwen {
constexpr unsigned CORES = 36;
constexpr unsigned PES = 4;
constexpr unsigned LAYERS = 28;
constexpr unsigned HIDDEN = 2048;
constexpr unsigned HEAD = 128;
constexpr unsigned CONTEXT = 512;
constexpr unsigned KV_PAGE_ROWS = (CONTEXT + PES - 1) / PES;
constexpr unsigned MAX_FFN = 192;
constexpr unsigned INTERMEDIATE = 6144;
constexpr unsigned MAX_VOCAB = 4224;
constexpr unsigned SYNC_READY_OFFSET = 0;
constexpr unsigned SYNC_ROLES = 29;
constexpr unsigned SYNC_BYTES = SYNC_READY_OFFSET + LAYERS * SYNC_ROLES * CORES * PES * sizeof(uint32_t);
constexpr unsigned METADATA_BYTES = 8192;
constexpr uint64_t SCRATCH_OFFSET = 96ULL << 20;
constexpr unsigned QKV_CORES = 32;
constexpr unsigned KV_HEADS = QKV_CORES / PES;
constexpr unsigned OUTPUT_ROWS_PER_PE = 32;
constexpr unsigned OUTPUT_ROWS_PER_CORE = PES * OUTPUT_ROWS_PER_PE;
constexpr unsigned OUTPUT_RANK_STRIDE = QKV_CORES / (HIDDEN / OUTPUT_ROWS_PER_CORE);
constexpr unsigned ARCHIVE_BYTES_PER_BLOCK = 49;
constexpr unsigned CONTEXT_ARCHIVE_BYTES_PER_BLOCK = 53;
constexpr unsigned FFN_ARCHIVE_BYTES_PER_BLOCK = 53;
constexpr unsigned HIDDEN_ARCHIVE_RANK = 5;
constexpr unsigned RESIDUAL_LANE_ROWS = HIDDEN / PES;
constexpr unsigned PROJECTION_CORES_PER_LANE = HIDDEN / PES / OUTPUT_ROWS_PER_CORE;
constexpr unsigned FFN_COLLECTOR_WIDTH = CORES / PES;
constexpr unsigned FFN_PACKETS_PER_COLLECTOR = (FFN_COLLECTOR_WIDTH + 1) / 2;
constexpr unsigned EMBEDDING_LANE_READY = 0;
constexpr unsigned ATTENTION_EXPONENTS_READY = 2;
constexpr unsigned QKV_INPUT_READY = 3;
constexpr unsigned FFN_NORM_READY = 4;
constexpr unsigned QKV_PROJECTION_READY = 6;
constexpr unsigned OUTPUT_CONTEXT_READY = 10;
constexpr unsigned FFN_SHARD_READY = 11;
constexpr unsigned FFN_INPUT_READY = 12;
constexpr unsigned ATTENTION_OUTPUT_READY = 13;
constexpr unsigned FFN_COLLECTOR_READY = 14;
constexpr unsigned OUTPUT_PACKET_READY = 15;
constexpr unsigned HIDDEN_LANE_READY = 16;
constexpr unsigned QKV_HEAD_READY = 17;
constexpr unsigned CONTEXT_HEAD_READY = 18;
constexpr unsigned VOCAB_PE_DONE = 19;
constexpr unsigned VOCAB_CORE_DONE = 20;
constexpr unsigned FFN_RANGE_READY = 21;
constexpr unsigned DOWN_CARRY_READY = 22;
constexpr unsigned HIDDEN_RMS_READY = 23;
constexpr unsigned ATTENTION_RMS_READY = 24;
constexpr unsigned OUTPUT_CARRY_READY = 25;
constexpr unsigned QKV_CARRY_READY = 26;
constexpr unsigned GATE_PART_DONE = 27;
constexpr unsigned GATE_CARRY_READY = 28;
constexpr unsigned DOWN_LOCAL_READY_SLOT = 1;
constexpr unsigned PROJECTION_ROUND_STEP = 296;
constexpr unsigned GATE_COLUMN_SPLIT = 3 * PROJECTION_ROUND_STEP;
constexpr unsigned GATE_PAIR_ROWS = 2 * MAX_FFN;
constexpr unsigned GATE_MAX_PE_VALUES = 2 * GATE_PAIR_ROWS / PES;
constexpr unsigned FFN_SPILL_BYTES = GATE_PAIR_ROWS / OUTPUT_ROWS_PER_PE * (1 + 2 * OUTPUT_ROWS_PER_PE);

constexpr unsigned QKV_COLUMN_SPLIT = 3 * PROJECTION_ROUND_STEP;
constexpr unsigned OUTPUT_TAIL_LANE = QKV_COLUMN_SPLIT / RESIDUAL_LANE_ROWS;
constexpr unsigned OUTPUT_TAIL_ROWS = (OUTPUT_TAIL_LANE + 1) * RESIDUAL_LANE_ROWS - QKV_COLUMN_SPLIT;
constexpr unsigned OUTPUT_COLUMN_CUTS[] = {0, 592, 1184, 1776, HIDDEN};
constexpr unsigned DOWN_ROUND_STEP = 324;
constexpr unsigned CANDIDATE_ID_BITS = 18;
constexpr unsigned CANDIDATE_BYTES = (16 + CANDIDATE_ID_BITS + 7) / 8;
constexpr unsigned VOCAB_SIZE = 151936;
static_assert(VOCAB_SIZE < (1u << CANDIDATE_ID_BITS) - 1);

constexpr unsigned OUTPUT_CONTEXT_RANKS[] = {0, 2, 4, 6, 8, 10, 12, 16, 14, 24, 20, 22, 25, 27, 28, 30};

inline unsigned output_rank(unsigned column_group, unsigned lane, bool partitioned_qkv) {
    const unsigned index = column_group * PES + lane;
    return partitioned_qkv ? OUTPUT_CONTEXT_RANKS[index] : index * OUTPUT_RANK_STRIDE;
}
inline bool owns_down_rows(unsigned rank) { return rank < QKV_CORES && rank % OUTPUT_RANK_STRIDE == 1; }

enum Phase : uint32_t { EMBED, QKV, ATTENTION, O_FFN_DOWN, VOCAB, LOCAL_BEST, GREEDY, PHASE_COUNT };
constexpr unsigned OUTPUT_PROJECTION = 1000;
constexpr unsigned GATE_UP = 1001;
constexpr unsigned DOWN = 1002;
constexpr unsigned DOWN_LOCAL_COMPUTE = PHASE_COUNT;
constexpr unsigned DOWN_CHUNK_COMPUTE = DOWN_LOCAL_COMPUTE + 1;
constexpr unsigned MAX_DOWN_CHUNKS = 5;
constexpr unsigned GATE_UP_EARLY_COMPUTE = DOWN_CHUNK_COMPUTE + (1u << MAX_DOWN_CHUNKS) - 1;
constexpr unsigned OUTPUT_COLUMN_COMPUTE = GATE_UP_EARLY_COMPUTE + 1;
constexpr unsigned QKV_CHUNKS = (HIDDEN + PROJECTION_ROUND_STEP - 1) / PROJECTION_ROUND_STEP;
constexpr unsigned QKV_CHUNK_COMPUTE = OUTPUT_COLUMN_COMPUTE + 1;
constexpr unsigned QKV_ROTARY_PREPARE = QKV_CHUNK_COMPUTE + (1u << QKV_CHUNKS) - 1;
constexpr unsigned GATE_SLICE_COMPUTE = QKV_ROTARY_PREPARE + 1;
constexpr unsigned GATE_CARRY_FOLD = GATE_SLICE_COMPUTE + 1;
constexpr unsigned OUTPUT_CHUNK_COMPUTE = GATE_CARRY_FOLD + 1;
constexpr unsigned GATE_CHUNK_COMPUTE = OUTPUT_CHUNK_COMPUTE + 3;
constexpr unsigned DOWN_LOCAL_PREFIX_COMPUTE = GATE_CHUNK_COMPUTE + 15;

// All offsets are bytes relative to the owning Core's local window.
struct LayerWeights {
    uint64_t pre_norm, post_norm, q0, q1, k, v, output, q_norm, k_norm, gate, up, down, ffn_width;
};

struct Metadata {
    uint64_t local_base[CORES];
    uint64_t vocab_offset, vocab_first, vocab_count, final_norm;
    LayerWeights layers[LAYERS];
    uint64_t initial_layer;
    uint32_t down_cuts[LAYERS][PES + 1];
    int8_t gate_partners[LAYERS][CORES];
    uint8_t ffn_collectors[LAYERS][PES];
    uint8_t down_ranks[LAYERS][PES][PES];
    uint8_t down_position[LAYERS];
    uint8_t ffn_first_shards[LAYERS][PES];
    uint16_t down_prefixes[LAYERS][2];
};
static_assert(sizeof(Metadata) <= METADATA_BYTES);

using BF16 = uint16_t;

// Fields persist through their final consumer. PE-private KV pages occupy disjoint slots.
struct alignas(64) Scratch {
    BF16 hidden[HIDDEN], normalized[HIDDEN], after_attention[HIDDEN];
    BF16 qkv_fragment[4][32], gathered[4][HEAD], prepared[4][HEAD], context[2 * HEAD];
    BF16 output_input[HIDDEN], output_shard[OUTPUT_ROWS_PER_CORE];
    BF16 ffn[MAX_FFN], ffn_input[INTERMEDIATE];
    float scores[2][CONTEXT], weighted[PES][2][HEAD];
    BF16 kv_page[PES][KV_PAGE_ROWS][HEAD];
    float logits[MAX_VOCAB];
    struct Candidate {
        float score;
        int32_t id;
    } candidate[PES], best;
    float rms_partial[PES];
    alignas(64) float gemv_store[PES][32];
    uint32_t ffn_tiles[LAYERS][PES];
    struct alignas(64) Panel {
        BF16 weights[32][128];
        BF16 input[128][16];
    } panel[PES][2];
    uint8_t hidden_packet[PES][FFN_COLLECTOR_WIDTH * MAX_FFN / OUTPUT_ROWS_PER_PE * FFN_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t ffn_archive[INTERMEDIATE / OUTPUT_ROWS_PER_PE][FFN_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t context_archive[2 * HEAD / OUTPUT_ROWS_PER_PE][CONTEXT_ARCHIVE_BYTES_PER_BLOCK];
    uint8_t attention_archive[HIDDEN / OUTPUT_ROWS_PER_PE][ARCHIVE_BYTES_PER_BLOCK];
    BF16 attention_fallback[HIDDEN];
    uint8_t hidden_archive[LAYERS][HIDDEN / OUTPUT_ROWS_PER_PE][ARCHIVE_BYTES_PER_BLOCK];
    BF16 hidden_fallback[LAYERS][HIDDEN];
    uint8_t output_packet[PES][ARCHIVE_BYTES_PER_BLOCK];
    uint8_t best_packet[CANDIDATE_BYTES];
    BF16 gate_carry[2 * GATE_PAIR_ROWS];
    uint8_t gate_records[GATE_PAIR_ROWS / OUTPUT_ROWS_PER_PE][2 + 2 * OUTPUT_ROWS_PER_PE];
    uint8_t gate_wire[2 * GATE_PAIR_ROWS * sizeof(BF16)];
    uint16_t gate_lengths[PES];
    BF16 output_column_input[HIDDEN];
    // Each layer keeps its producer's packed slice live until all Down PEs have read it.
    uint8_t ffn_spill[LAYERS][FFN_SPILL_BYTES];
    uint8_t output_tail_packet[(RESIDUAL_LANE_ROWS / 2 + OUTPUT_TAIL_ROWS) * sizeof(BF16)];
    float score_max[PES][2];
};
static_assert(std::is_standard_layout_v<Scratch>);
static_assert(SCRATCH_OFFSET + sizeof(Scratch) < (100ULL << 20) - (256ULL << 10));
}  // namespace qwen
