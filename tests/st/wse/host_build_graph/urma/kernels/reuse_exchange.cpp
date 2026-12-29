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
#include "wse/urma.h"
#include "tensor.h"
#include <algorithm>
#include <stdexcept>

namespace {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Capacity = 260 * KiB;
constexpr uint32_t Word = sizeof(uint32_t);
// The second ACK/Ready words carry Paused/Release, never permission to reuse.
constexpr uint32_t GateOffset = Word;
enum class Mode { Write, Oversize, Read };

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

uint32_t size_bytes(uint32_t epoch, uint32_t sender) {
    constexpr uint32_t sizes[] = {240, 256, 260, 240};
    return sender == 0 && epoch % 4 == 0 ? 0 : sizes[(epoch - 1) % 4] * KiB;
}

uint32_t pattern(uint32_t epoch, uint32_t sender) { return epoch * 1000000 + sender * 100000; }

uint32_t check_payload(const uint32_t *target, uint32_t epoch, uint32_t sender) {
    const auto bytes = size_bytes(epoch, sender);
    // An empty epoch must preserve the preceding full transfer.
    const auto words = (bytes ? bytes : Capacity) / Word;
    const auto base = pattern(bytes ? epoch : epoch - 1, sender);
    for (uint32_t i = 0; i < words; ++i)
        if (target[i] != base + i) throw std::runtime_error("URMA stale or overwritten SRAM payload");
    return bytes ? target[words - 1] : 0;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t peer = args[5], rank = 1 - peer, rounds = args[7];
    const auto mode = static_cast<Mode>(args[6]);
    const uint64_t src = args[8], dst = args[9], ack = args[10], ready = args[11];
    const uint64_t peer_src = args[12], peer_dst = args[13], peer_ack = args[14], peer_ready = args[15];
    const bool producer = get_core_id() == 2;
    auto complete = [&](wse::UrmaEvent event) {
        wse::urma_wait(args, event);
        if (!wse::urma_test(args, event)) throw std::runtime_error("URMA event incomplete after wait");
        wse::urma_release(args, event);
    };
    auto notify = [&](uint32_t offset, uint32_t epoch) {
        const auto notice = (producer ? peer_ready : peer_ack) + offset;
        complete(wse::urma_write(args, producer ? src : dst, peer, producer ? peer_dst : peer_src, 0, notice, epoch));
    };

    if (mode == Mode::Oversize) {
        if (rank == 0 && producer) complete(wse::urma_write(args, src, peer, peer_dst, Capacity));
        return;
    }

    for (uint32_t epoch = 1; epoch <= rounds; ++epoch) {
        if (producer) {
            if (__atomic_load_n(data(args[2]), __ATOMIC_ACQUIRE) != epoch - 1)
                throw std::runtime_error("URMA SRAM reused before consumption ACK");
            const auto bytes = size_bytes(epoch, rank);
            auto *source = data(args[0]);
            for (uint32_t i = 0; i < bytes / Word; ++i)
                source[i] = pattern(epoch, rank) + i;
            if (mode == Mode::Write) {
                // Single ticket at 240/256 KiB; 128 + 128 + 4 KiB above the limit.
                const auto chunk = bytes == Capacity ? 128 * KiB : bytes;
                for (uint32_t offset = 0; offset < bytes; offset += chunk) {
                    const auto count = std::min(chunk, bytes - offset);
                    complete(wse::urma_write(args, src + offset, peer, peer_dst + offset, count));
                }
            }
            notify(0, epoch);
            if (rank == 0) {
                // All transport events have completed, but the consumer still owns the slot.
                wse::urma_wait_notify(args, ack + GateOffset, epoch);
                if (__atomic_load_n(data(args[2]), __ATOMIC_ACQUIRE) != epoch - 1)
                    throw std::runtime_error("URMA consumption ACK arrived while consumer paused");
                notify(GateOffset, epoch);
            }
            wse::urma_wait_notify(args, ack, epoch);
            continue;
        }

        wse::urma_wait_notify(args, ready, epoch);
        const auto bytes = size_bytes(epoch, peer);
        if (mode == Mode::Read) {
            for (uint32_t offset = 0; offset < bytes; offset += 128 * KiB) {
                const auto count = std::min(128 * KiB, bytes - offset);
                complete(wse::urma_read(args, peer, peer_src + offset, dst + offset, count));
            }
        }
        const auto *target = data(args[1]);
        if (rank == 1) {
            check_payload(target, epoch, peer);
            notify(GateOffset, epoch);
            wse::urma_wait_notify(args, ready + GateOffset, epoch);
        }
        data(args[4])[epoch - 1] = check_payload(target, epoch, peer);
        notify(0, epoch);
    }
}
