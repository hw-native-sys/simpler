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
#include <stdexcept>

namespace {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Capacity = 260 * KiB;
constexpr uint32_t Word = sizeof(uint32_t);
// Both cores receive an epoch and a separate pause/release gate, each with its own counter.
enum Control : uint32_t { Epoch, Gate, EpochBytes, GateBytes, Outgoing, PayloadBytes };
enum class Mode { Write, Read };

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
    const auto local = producer ? ack : ready;
    const auto remote = producer ? peer_ready : peer_ack;
    auto *control = data(args[producer ? 2 : 3]);
    auto send = [&](Control slot) {
        const auto counter = remote + (EpochBytes + slot) * Word;
        wse::urma_wait_source(
            args, wse::urma_write(args, remote + slot * Word, local + Outgoing * Word, peer, Word, counter)
        );
    };
    auto receive = [&](Control slot, uint32_t epoch) {
        const auto counter = local + (EpochBytes + slot) * Word;
        wse::urma_wait_notify(args, wse::urma_subscribe(args, counter, epoch * Word));
        if (control[slot] != epoch) throw std::runtime_error("URMA stale control epoch");
    };

    uint32_t received = 0;
    for (uint32_t epoch = 1; epoch <= rounds; ++epoch) {
        control[Outgoing] = epoch;
        if (producer) {
            if (control[Epoch] != epoch - 1) throw std::runtime_error("URMA SRAM reused before consumption ACK");
            const auto bytes = size_bytes(epoch, rank);
            auto *source = data(args[0]);
            for (uint32_t i = 0; i < bytes / Word; ++i)
                source[i] = pattern(epoch, rank) + i;
            if (mode == Mode::Write && bytes) {
                // One request even at 260 KiB: the engine stages it across the 256 KiB boundary.
                const auto counter = peer_ready + PayloadBytes * Word;
                wse::urma_wait_source(args, wse::urma_write(args, peer_dst, src, peer, bytes, counter));
            }
            send(Epoch);
            if (rank == 0) {
                // All transport events have completed, but the consumer still owns the slot.
                receive(Gate, epoch);
                const auto consumed = wse::urma_subscribe(args, ack + EpochBytes * Word, epoch * Word);
                if (wse::urma_test(args, consumed) || control[Epoch] != epoch - 1)
                    throw std::runtime_error("URMA consumption ACK arrived while consumer paused");
                send(Gate);
            }
            receive(Epoch, epoch);
            continue;
        }

        receive(Epoch, epoch);
        const auto bytes = size_bytes(epoch, peer);
        const auto counter = ready + PayloadBytes * Word;
        if (mode == Mode::Read && bytes)
            wse::urma_wait_source(args, wse::urma_read(args, dst, peer_src, peer, bytes, counter));
        received += bytes;
        wse::urma_wait_notify(args, wse::urma_subscribe(args, counter, received));
        const auto *target = data(args[1]);
        if (rank == 1) {
            check_payload(target, epoch, peer);
            send(Gate);
            receive(Gate, epoch);
        }
        data(args[4])[epoch - 1] = check_payload(target, epoch, peer);
        send(Epoch);
    }
}
