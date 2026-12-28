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
#include "complete.h"
#include "tensor.h"
#include <algorithm>

namespace {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Capacity = 260 * KiB;
constexpr uint32_t Word = sizeof(uint32_t);
// The second word of ACK/Ready carries Paused/Release, never permission to reuse.
constexpr uint32_t GateOffset = Word;
constexpr uint32_t Layers = 40;
enum class Mode { Write, Oversize, Read };

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

uint32_t size_bytes(uint32_t epoch, bool lower) {
    // Only the lower Device skips the second stage after a full three-part transfer.
    constexpr uint32_t sizes[] = {240, 256, 260, 240};
    return lower && epoch % 4 == 0 ? 0 : sizes[(epoch - 1) % 4] * KiB;
}

uint32_t pattern(uint32_t epoch, bool lower) { return epoch * 1000000 + (lower ? 0 : 100000); }

void notify(
    int64_t *args, wse::UrmaWindow from, wse::UrmaWindow to, wse::UrmaWindow notice, uint32_t offset, uint32_t epoch
) {
    complete(args, wse::urma_submit(args, {from, to, 0, 0, 0, 0, 0, 0, notice, offset, epoch}));
}

uint32_t check_payload(const uint32_t *target, uint32_t epoch, bool sender_lower) {
    const auto bytes = size_bytes(epoch, sender_lower);
    // An empty round consumes nothing and must preserve the preceding full transfer.
    const auto words = (bytes ? bytes : Capacity) / Word;
    const auto base = pattern(bytes ? epoch : epoch - 1, sender_lower);
    for (uint32_t i = 0; i < words; ++i)
        if (target[i] != base + i) throw std::runtime_error("URMA stale or overwritten SRAM payload");
    return bytes ? target[words - 1] : 0;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[5], peer = args[6];
    const auto mode = static_cast<Mode>(args[7]);
    const wse::UrmaWindow src{device, 2, 1, 1}, peer_src{peer, 2, 1, 1};
    const wse::UrmaWindow dst{device, 8, 2, 1}, peer_dst{peer, 8, 2, 1};
    const wse::UrmaWindow ack{device, 2, 3, 1}, peer_ack{peer, 2, 3, 1};
    const wse::UrmaWindow ready{device, 8, 4, 1}, peer_ready{peer, 8, 4, 1};
    const bool lower = device < peer;

    if (mode == Mode::Oversize) {
        if (lower && get_core_id() == 2)
            complete(args, wse::urma_submit(args, {src, peer_dst, 0, 0, 1, Capacity, 0, 0}));
        return;
    }

    for (uint32_t epoch = 1; epoch <= Layers * 2; ++epoch) {
        if (get_core_id() == 2) {
            if (__atomic_load_n(data(args[2]), __ATOMIC_ACQUIRE) != epoch - 1)
                throw std::runtime_error("URMA SRAM reused before consumption ACK");
            const auto bytes = size_bytes(epoch, lower);
            auto *source = data(args[0]);
            for (uint32_t i = 0; i < bytes / Word; ++i)
                source[i] = pattern(epoch, lower) + i;
            if (mode == Mode::Write) {
                // A single ticket at 240/256 KiB; 128 + 128 + 4 KiB above the limit.
                const auto chunk = bytes == Capacity ? 128 * KiB : bytes;
                for (uint32_t offset = 0; offset < bytes; offset += chunk) {
                    const auto count = std::min(chunk, bytes - offset);
                    complete(args, wse::urma_submit(args, {src, peer_dst, offset, offset, 1, count, 0, 0}));
                }
            }
            // Publish only after all writes complete, or once the Read source is stable.
            notify(args, src, peer_dst, peer_ready, 0, epoch);
            if (lower) {
                // Ready's Event is complete and the peer has finished any Reads, but cannot ACK yet.
                wse::urma_wait_notify(args, ack, GateOffset, epoch);
                if (__atomic_load_n(data(args[2]), __ATOMIC_ACQUIRE) != epoch - 1)
                    throw std::runtime_error("URMA consumption ACK arrived while consumer paused");
                notify(args, src, peer_dst, peer_ready, GateOffset, epoch);
            }
            wse::urma_wait_notify(args, ack, 0, epoch);
            continue;
        }

        wse::urma_wait_notify(args, ready, 0, epoch);
        const auto bytes = size_bytes(epoch, !lower);
        if (mode == Mode::Read) {
            for (uint32_t offset = 0; offset < bytes; offset += 128 * KiB) {
                const auto count = std::min(128 * KiB, bytes - offset);
                complete(
                    args, wse::urma_submit(
                              args, {peer_src, dst, offset, offset, 1, count, 0, 0, {}, 0, 0, wse::UrmaOperation::Read}
                          )
                );
            }
        }
        const auto *target = data(args[1]);
        if (!lower) {
            check_payload(target, epoch, !lower);
            notify(args, dst, peer_src, peer_ack, GateOffset, epoch);
            wse::urma_wait_notify(args, ready, GateOffset, epoch);
        }
        data(args[4])[epoch - 1] = check_payload(target, epoch, !lower);
        notify(args, dst, peer_src, peer_ack, 0, epoch);
    }
}
