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
#include "../peer.h"

namespace dsv41::compressor_wkv::collective {
template <unsigned Rows, unsigned QueryShards, unsigned QueryRowBytes, unsigned ComputeCores>
inline void gather_published_q(const peer::Group &lane, unsigned pe, const uint8_t *local_source, uint8_t *output) {
    constexpr unsigned Pes = 4, RowsPerPe = Rows / Pes;
    static_assert(Rows % Pes == 0);
    if (pe >= Pes || lane.size() != ComputeCores) __builtin_trap();
    using QueryTile = pto::VecTileM32<uint8_t, QueryRowBytes, 1>;
    using QueryMemory = pto::global_tensor<uint8_t, pto::RowMajor<QueryRowBytes, 1>>;
    const unsigned first_row = pe * RowsPerPe;
    for (unsigned peer = 0; peer < ComputeCores; ++peer) {
        const auto *source =
            reinterpret_cast<const uint8_t *>(lane.peer_address(peer, reinterpret_cast<uint64_t>(local_source)));
        for (unsigned shard = peer; shard < QueryShards; shard += ComputeCores, source += Rows * QueryRowBytes) {
            for (unsigned row = first_row; row < first_row + RowsPerPe; ++row) {
                QueryTile values;
                QueryMemory from(const_cast<uint8_t *>(source + row * QueryRowBytes));
                QueryMemory to(output + (row * QueryShards + shard) * QueryRowBytes);
                pto::TLOAD(values, from);
                pto::TSTORE(to, values);
            }
        }
    }
}

template <unsigned Rows, unsigned QueryShards, unsigned QueryRowBytes, unsigned ComputeCores, unsigned LatentRowBytes>
inline void gather_index_q_c1(
    const peer::Group &lane, unsigned pe, const uint8_t *q_source, uint8_t *q_gather, uint8_t *latent_out
) {
    constexpr unsigned Pes = 4, LatentBytesPerPe = LatentRowBytes / Pes;
    static_assert(LatentRowBytes % Pes == 0 && LatentBytesPerPe % 32 == 0);
    const unsigned rank = lane.rank();
    if (lane.size() != ComputeCores || rank >= ComputeCores || pe >= Pes) __builtin_trap();
    gather_published_q<Rows, QueryShards, QueryRowBytes, ComputeCores>(lane, pe, q_source, q_gather);
    using LatentTile = pto::VecTileM32<uint8_t, 32, LatentBytesPerPe / 32>;
    using LatentMemory = pto::global_tensor<uint8_t, pto::RowMajor<32, LatentBytesPerPe / 32>>;
    auto *latent = latent_out + pe * LatentBytesPerPe;
    for (unsigned row = 0; row < Rows; ++row) {
        if (row == rank) continue;
        auto *dest = latent + row * LatentRowBytes;
        auto *source = reinterpret_cast<uint8_t *>(lane.peer_address(row, reinterpret_cast<uint64_t>(dest)));
        LatentTile values;
        LatentMemory from(source), to(dest);
        pto::TLOAD(values, from);
        pto::TSTORE(to, values);
    }
}
}  // namespace dsv41::compressor_wkv::collective
