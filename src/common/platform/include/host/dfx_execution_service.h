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

#include <atomic>
#include <chrono>
#include <optional>

#include "common/dfx_execution.h"
#include "common/memory_barrier.h"

namespace simpler::dfx {

// Host endpoint for one serialized device execution domain. The feature
// supplies the transport and receives an END before it can be acknowledged.
class ExecutionService {
public:
    enum class Admission { Accepted, Busy, Invalid };
    uint64_t allocate_recording_key() {
        uint64_t ordinal = next_recording_ordinal_.load(std::memory_order_relaxed);
        while (ordinal <= DFX_MAX_RECORDING_ORDINAL) {
            if (next_recording_ordinal_.compare_exchange_weak(ordinal, ordinal + 1, std::memory_order_relaxed))
                return DFX_RECORDING_KEY_TAG | ordinal;
        }
        return 0;
    }

    static uint64_t recording_ordinal(uint64_t key) { return key & ~DFX_RECORDING_KEY_TAG; }

    static bool is_recording_key(uint64_t key) {
        const uint64_t ordinal = recording_ordinal(key);
        return (key & DFX_RECORDING_KEY_TAG) != 0 && ordinal != 0 && ordinal <= DFX_MAX_RECORDING_ORDINAL;
    }

    // The control region was replaced. Recording keys are never reused.
    void reset_transport() {
        head_ = 0;
        accepted_sequence_ = 0;
        ack_stalled_since_ = {};
    }

    // Only the reader thread touches the transport. A transient read or ACK
    // failure preserves head and delivery state for the next poll.
    uint64_t acknowledged() const { return head_; }

    template <typename Read, typename Write, typename Receive>
    const char *drain(
        DfxExecutionEndQueue &queue, Read read, Write write, Receive receive, std::optional<uint64_t> &observed_tail
    ) {
        constexpr size_t producer_bytes =
            offsetof(DfxExecutionEndQueue, records) - offsetof(DfxExecutionEndQueue, tail);
        if (read(&queue.tail, producer_bytes) != 0) return nullptr;
        rmb();
        const bool device_failed = queue.failed != 0;
        const uint64_t tail = queue.tail;
        if (tail < accepted_sequence_ || tail - head_ > DFX_EXECUTION_END_CAPACITY)
            return "invalid device execution-end queue positions";
        observed_tail = tail;
        while (head_ != tail) {
            const uint64_t next = head_ + 1;
            if (accepted_sequence_ == head_) {
                auto &record = queue.records[head_ % DFX_EXECUTION_END_CAPACITY];
                if (read(&record, sizeof(record)) != 0) return nullptr;
                rmb();
                if (record.execution_sequence != next || !is_recording_key(record.recording_key) ||
                    record.end_cycle < record.start_cycle)
                    return "invalid device execution-end record";
                // Retry the same device slot once a publisher returns credit.
                // An accepted slot is never delivered again on an ACK retry.
                const auto admission = receive(record);
                if (admission == Admission::Busy) return nullptr;
                if (admission != Admission::Accepted) return "execution end has no unique open owner";
                accepted_sequence_ = next;
            }
            queue.head = next;
            wmb();
            if (write(&queue.head, sizeof(queue.head)) != 0) {
                if (read(&queue.head, sizeof(queue.head)) != 0)
                    return "execution-end queue acknowledgement could not be established";
                rmb();
                const uint64_t device_head = queue.head;
                if (device_head == head_) {
                    const auto now = std::chrono::steady_clock::now();
                    if (ack_stalled_since_ == std::chrono::steady_clock::time_point{}) ack_stalled_since_ = now;
                    if (now - ack_stalled_since_ >= std::chrono::seconds(1))
                        return "execution-end queue acknowledgement timed out";
                    return nullptr;
                }
                if (device_head != next) return "invalid execution-end queue acknowledgement";
            }
            head_ = next;
            ack_stalled_since_ = {};
        }
        return device_failed ? "device failed to publish an execution end" : nullptr;
    }

private:
    std::atomic<uint64_t> next_recording_ordinal_{1};
    uint64_t head_{};
    uint64_t accepted_sequence_{};
    std::chrono::steady_clock::time_point ack_stalled_since_{};
};

}  // namespace simpler::dfx
