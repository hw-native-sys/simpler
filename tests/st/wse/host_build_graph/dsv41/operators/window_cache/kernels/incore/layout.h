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

namespace dsv41_cache {
constexpr unsigned Devices = 4;
constexpr unsigned Tokens = 8;
constexpr unsigned ShardsPerToken = 4;
constexpr unsigned ProducerCores = 8;
constexpr unsigned ReceiverCores = 20;
constexpr unsigned PeCount = 4;
constexpr unsigned ReticleCores = 30;
constexpr unsigned WindowSlots = 256;
constexpr unsigned RecordBytes = 544;
constexpr unsigned CodeBytes = 128;
constexpr unsigned ScaleBytes = 8;
constexpr unsigned GmShardStride = 256;
constexpr unsigned GmOffset = 4096;

constexpr unsigned Partial = 0;
constexpr unsigned Rotation = 16384;
constexpr unsigned Gamma = 18432;
constexpr unsigned RmsScratch = 18688;
constexpr unsigned Shard = 18816;
constexpr unsigned ArenaBytes = 19072;

static_assert(ProducerCores * Devices == Tokens * ShardsPerToken);
static_assert(PeCount == ShardsPerToken);
static_assert(RecordBytes == ShardsPerToken * (CodeBytes + ScaleBytes));
static_assert(ArenaBytes >= Shard + CodeBytes + ScaleBytes);
static_assert(GmShardStride >= CodeBytes + ScaleBytes);

inline unsigned producer_core(unsigned index) { return 6 * (index / 2) + 3 * (index % 2) + 2; }

inline unsigned receiver_core(unsigned index) { return 3 * (index / 2) + index % 2; }
}  // namespace dsv41_cache
