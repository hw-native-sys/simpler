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
#include "urma_test_utils.h"
#include "tensor.h"
#include <algorithm>

namespace {
constexpr uint64_t Word = sizeof(uint32_t);
constexpr uint32_t Guard = UINT32_MAX;
constexpr uint32_t ReuseWords = 4096;
constexpr uint32_t Layers = 40;
constexpr uint32_t RowWords = 10240 / Word;
constexpr uint32_t BatchRows = 26;
constexpr uint32_t FullRows = 24;
constexpr uint32_t TailRows = 3;
static_assert(FullRows * RowWords * Word < wse::UrmaMaxPayloadBytes);
static_assert(BatchRows * RowWords * Word > wse::UrmaMaxPayloadBytes);

enum class Signal : uint32_t { Ready, SourceComplete, Consumed };

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

uint32_t pattern(uint32_t origin, uint32_t epoch, uint32_t i) { return (origin + 1) * 100000000 + epoch * 100000 + i; }

struct Stream {
    const int64_t *args;
    uint32_t *source, *destination;
    uint32_t rank, peer;
    uint64_t local_src, local_notice, remote_dst, remote_notice;

    wse::UrmaEvent write(uint64_t start_row, uint64_t rows, uint64_t row_words, uint32_t epoch = 0) const {
        const uint64_t width = row_words * Word, offset = start_row * width;
        return wse::urma_submit(
            args,
            {local_src + offset, remote_dst + offset, peer, rows, width, width, width, epoch ? remote_notice : 0, epoch}
        );
    }

    void signal(Signal signal_id, uint32_t epoch) const {
        urma_test::complete(
            args,
            wse::urma_write(
                args, local_src, peer, remote_dst, 0, remote_notice + static_cast<uint32_t>(signal_id) * Word, epoch
            )
        );
    }

    void wait(Signal signal_id, uint32_t epoch) const {
        wse::urma_wait_notify(args, local_notice + static_cast<uint32_t>(signal_id) * Word, epoch);
    }

    void fill(uint32_t words, uint32_t epoch) const {
        for (uint32_t i = 0; i < words; ++i)
            source[i] = pattern(rank, epoch, i);
    }
};

void reuse(const Stream &stream) {
    for (uint32_t layer = 0; layer < Layers; ++layer) {
        // Dispatch and Combine share the same pair of SRAM buffers.
        for (uint32_t stage = 0; stage < 2; ++stage) {
            const uint32_t epoch = 2 * layer + stage + 1;
            stream.fill(ReuseWords, epoch);
            urma_test::complete(stream.args, stream.write(0, 1, ReuseWords, epoch));
            // The source is reusable at Event completion, even when the peer
            // application has not consumed the destination.
            std::fill_n(stream.source, ReuseWords, Guard);
            stream.signal(Signal::SourceComplete, epoch);
            stream.wait(Signal::Ready, epoch);
            stream.wait(Signal::SourceComplete, epoch);

            // Alternate the slow receiver. Its validation runs only after the
            // other receiver consumes the reverse payload and acknowledges it.
            // The fast sender then waits for this receiver's ACK before reuse.
            const bool slow = stream.rank == layer % 2;
            if (slow) stream.wait(Signal::Consumed, epoch);
            for (uint32_t i = 0; i < ReuseWords; ++i)
                if (stream.destination[i] != pattern(stream.peer, epoch, i))
                    throw std::runtime_error("URMA SRAM payload changed before consumer ACK");
            stream.signal(Signal::Consumed, epoch);
            if (!slow) stream.wait(Signal::Consumed, epoch);
        }
    }
}

uint32_t rows_for(uint32_t rank, uint32_t epoch) {
    if (epoch == 1) return FullRows;
    if (epoch == 2) return BatchRows;
    return rank == 0 ? 0 : TailRows;
}

void batch(const Stream &stream) {
    for (uint32_t epoch = 1; epoch <= 3; ++epoch) {
        stream.fill(BatchRows * RowWords, epoch);
        const auto rows = rows_for(stream.rank, epoch);
        if (epoch == 2) {
            bool rejected = false;
            try {
                (void)stream.write(0, rows, RowWords);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            if (!rejected) throw std::runtime_error("URMA 260 KiB request was not rejected");

            const auto first = stream.write(0, 10, RowWords);
            const auto second = stream.write(10, 10, RowWords);
            urma_test::complete(stream.args, first);
            // The issuing PE reuses the released ticket with the second still owned.
            const auto third = stream.write(20, rows - 20, RowWords);
            urma_test::complete(stream.args, second);
            urma_test::complete(stream.args, third);
        } else if (rows) {
            urma_test::complete(stream.args, stream.write(0, rows, RowWords));
        }
        // Batch Ready is a separate, zero-payload request, including empty routes.
        std::fill_n(stream.source, BatchRows * RowWords, Guard);
        stream.signal(Signal::Ready, epoch);
        stream.wait(Signal::Ready, epoch);
        for (uint32_t i = 0; i < BatchRows * RowWords; ++i) {
            const auto row = i / RowWords;
            uint32_t expected = Guard;
            // Rows omitted by this epoch retain the last valid payload.
            for (uint32_t old = 1; old <= epoch; ++old)
                if (row < rows_for(stream.peer, old)) expected = pattern(stream.peer, old, i);
            if (stream.destination[i] != expected)
                throw std::runtime_error("URMA batch payload mismatch at aggregate Ready");
        }
        stream.signal(Signal::Consumed, epoch);
        stream.wait(Signal::Consumed, epoch);
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const Stream stream{
        args,
        data(args[0]),
        data(args[1]),
        static_cast<uint32_t>(args[3]),
        static_cast<uint32_t>(args[4]),
        static_cast<uint64_t>(args[5]),
        static_cast<uint64_t>(args[6]),
        static_cast<uint64_t>(args[7]),
        static_cast<uint64_t>(args[8])
    };
    if (args[9] == 0) reuse(stream);
    else batch(stream);
}
