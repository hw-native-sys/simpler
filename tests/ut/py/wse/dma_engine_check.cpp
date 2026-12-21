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

#include "dma_engine.h"
#include <array>
#include <cassert>
#include <future>

namespace {
template <typename Action>
void must_reject(Action action) {
    try {
        action();
    } catch (const std::logic_error &) {
        return;
    }
    assert(false && "invalid DMA operation was accepted");
}
}  // namespace

int main() {
    using namespace wse;
    std::array<uint8_t, 32> src{}, dst{};
    std::array<uint8_t, 64> gm{};
    dst.fill(0xff);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = i;
    for (size_t i = 0; i < gm.size(); ++i)
        gm[i] = 100 + i;
    const uint64_t from = reinterpret_cast<uint64_t>(src.data());
    const uint64_t to = reinterpret_cast<uint64_t>(dst.data());
    const std::vector<MemoryWindow> windows{{from, src.size()}, {to, dst.size()}};
    // Adjacent 32-byte home and peer domains share one host mapping.
    const MemoryWindow home_gm{reinterpret_cast<uint64_t>(gm.data()), gm.size() / 2};
    DmaEngine engine(1, windows, home_gm);
    auto port = engine.port();
    DmaDescriptor slots[DmaSlotsPerCore]{};
    DmaCompletionWord done[DmaSlotsPerCore]{};
    uint32_t notices[2]{};
    const auto notify = reinterpret_cast<uint64_t>(notices);

    // A cannot start its first row until B is admitted. Suspend the engine after B's
    // publication so that the consumer can inspect both events before A completes.
    std::promise<void> a_begun, admit_b, b_finished, resume_a;
    auto a_gate = admit_b.get_future();
    auto b_gate = resume_a.get_future();
    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
        if (e.pe == 2 && e.phase == DmaPhase::Begin) {
            a_begun.set_value();
            a_gate.wait();
        }
        if (e.pe == 3 && e.phase == DmaPhase::Complete) {
            assert(e.src_core == 0 && e.core == 1 && e.dst_offset == 24);
            b_finished.set_value();
            b_gate.wait();
        }
    });

    const DmaTransfer a{to, from, 3, 4, 8, 6, notify, 7};
    DmaTransfer invalid = a;
    invalid.rows = UINT64_MAX;
    invalid.dst_stride_bytes = 0;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.src_stride_bytes = UINT64_MAX;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.dst = to + 31;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.notify_address += 1;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid = a;
    invalid.src = to;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });

    const auto first = port.submit(port.engine, 2, a);
    a_begun.get_future().wait();
    const auto second = port.submit(port.engine, 3, {to + 24, from + 20, 1, 4, 0, 0, notify + 4, 9});
    assert(!port.test(port.engine, first));
    must_reject([&] {
        port.release(port.engine, first);
    });
    admit_b.set_value();
    b_finished.get_future().wait();
    assert(port.test(port.engine, second) && !port.test(port.engine, first));
    assert(__atomic_load_n(notices + 1, __ATOMIC_ACQUIRE) == 9);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 0);
    for (size_t i = 0; i < 4; ++i)
        assert(dst[24 + i] == src[20 + i]);

    port.release(port.engine, second);
    must_reject([&] {
        port.test(port.engine, second);
    });
    resume_a.set_value();
    port.wait(port.engine, first);
    assert(__atomic_load_n(notices, __ATOMIC_ACQUIRE) == 7);
    for (size_t row = 0; row < 3; ++row) {
        for (size_t i = 0; i < 4; ++i)
            assert(dst[6 * row + i] == src[8 * row + i]);
        assert(dst[6 * row + 4] == 0xff && dst[6 * row + 5] == 0xff);
    }
    port.release(port.engine, first);
    engine.unbind();
    engine.unbind();

    engine.bind(slots, done, {notify, sizeof(notices)}, [&](const DmaTraceEntry &e) {
        assert(e.src_core == GLOBAL_MEMORY && e.src_offset == 12 && e.dst_offset == 0);
    });
    auto prefetch = a;
    prefetch.src = home_gm.base + 12;  // The last strided row ends at the home domain's last byte.
    invalid = prefetch;
    ++invalid.src;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    invalid.src = home_gm.base + home_gm.bytes;
    must_reject([&] {
        port.submit(port.engine, 2, invalid);
    });
    const auto reused = port.submit(port.engine, 2, prefetch);
    assert(reused.slot == first.slot && reused.id != first.id);
    must_reject([&] {
        port.test(port.engine, first);
    });
    DmaEngine other(1, windows, {});
    auto other_port = other.port();
    must_reject([&] {
        other_port.test(other_port.engine, reused);
    });
    engine.unbind();
    assert(done[reused.slot] == reused.id);
    for (size_t row = 0; row < prefetch.rows; ++row) {
        for (size_t i = 0; i < prefetch.row_bytes; ++i)
            assert(dst[row * prefetch.dst_stride_bytes + i] == gm[12 + row * prefetch.src_stride_bytes + i]);
        assert(dst[row * prefetch.dst_stride_bytes + 4] == 0xff && dst[row * prefetch.dst_stride_bytes + 5] == 0xff);
    }
}
