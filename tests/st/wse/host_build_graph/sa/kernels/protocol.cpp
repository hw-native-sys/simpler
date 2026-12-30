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
#include "protocol.h"
#include <wse/group.h>
#include <wse/tstore_with_notify.h>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace {
template <class Error, class Operation>
void expect_error(Operation operation, std::string_view message = {}) {
    try {
        operation();
    } catch (const Error &error) {
        if (!message.empty() && error.what() != message) throw;
        return;
    }
    throw std::runtime_error("invalid WSE SA operation succeeded");
}

void notify_test(int fd, char phase) {
    if (write(fd, &phase, 1) != 1) throw std::runtime_error("SA test notification failed");
}

void cancel_blocked_waiter(const wse::SaHandle &sa, int fd) {
    try {
        sa.wait(6);
    } catch (const std::logic_error &error) {
        // The second PE can see the claim only after the first releases the mutex in its wait.
        if (std::string_view(error.what()) != "WSE SA event has no available subscription") throw;
        notify_test(fd, 'B');
        throw std::runtime_error("SA producer failed");
    } catch (const std::runtime_error &error) {
        if (std::string_view(error.what()) != "WSE SA wait cancelled") throw;
        notify_test(fd, 'C');
        return;
    }
    throw std::runtime_error("unsatisfied SA wait succeeded");
}

void store_bytes(const int64_t *args, uintptr_t address, int fd) {
    // Only the valid 3 x 5 rectangle contributes, despite the 32-element row stride.
    alignas(64) float input[32 * 32] = {}, output[32 * 32] = {};
    using GM = pto::global_tensor<float, pto::RowMajor<32, 32>>;
    GM src(input), dst(output);
    pto::VecTileM32<float, 32, 32, 3, 5> tile;
    input[2 * 32 + 4] = 17;
    output[5] = 42;
    pto::TLOAD(tile, src);
    const auto sa = wse::bind_sa(args);
    sa.init(address, UINT32_MAX - 3 * 5 * sizeof(float));
    // A rejected store must leave the byte counter unchanged.
    pto::global_tensor<float, pto::RowMajor<2, 32>> too_small(output);
    expect_error<std::invalid_argument>([&] {
        wse::tstore_publish(args, too_small, tile, address);
    });
    wse::tstore_publish(args, dst, tile, address);
    sa.subscribe(address, UINT32_MAX, 0);
    sa.wait(0);
    if (output[2 * 32 + 4] != 17 || output[5] != 42) throw std::runtime_error("unexpected partial TSTORE contents");
    notify_test(fd, 'S');
}

void ordered_tasks(const wse::SaHandle &sa, uintptr_t address, int fd) {
    if (get_core_id() == 2) {
        sa.publish(address, 64);
        sa.publish(address, 128);
    } else {
        sa.subscribe(address, 192, 6);
        sa.wait(6);
        notify_test(fd, 'W');
    }
}

void peer_exit(const wse::SaHandle &sa, const int64_t *args, uintptr_t address, uintptr_t other) {
    if (get_core_id() == 6) {
        sa.init(address);
        sa.init(other);
        sa.subscribe(address, 1, 6);
        wse::init_group(args, 0).sync();
        sa.subscribe(other, 1, 0);
        sa.wait(0);
        // The producer has retired, but this Core's outstanding event still pins the counter.
        expect_error<std::logic_error>(
            [&] {
                sa.init(address);
            },
            "WSE SA counter still has subscribers"
        );
        sa.wait(6);
    } else if (get_core_id() == 2) {
        wse::init_group(args, 0).sync();
        sa.publish(address, 1);
    } else {
        sa.publish(other, 1);
    }
}

void check_binding(const int64_t *args) {
    expect_error<std::logic_error>([] {
        wse::bind_sa(nullptr);
    });
    int64_t slots[SPMD_GLOBAL_CONTEXT_INDEX + 1]{};
    slots[SPMD_LOCAL_CONTEXT_INDEX] = args[SPMD_LOCAL_CONTEXT_INDEX];
    expect_error<std::logic_error>([&] {
        wse::bind_sa(slots);
    });
    slots[SPMD_GLOBAL_CONTEXT_INDEX] = args[SPMD_GLOBAL_CONTEXT_INDEX];
    slots[SPMD_LOCAL_CONTEXT_INDEX] = 0;
    expect_error<std::logic_error>([&] {
        wse::bind_sa(slots);
    });
}

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto scenario = static_cast<Scenario>(args[0]);
    const auto base = get_kernel_sync_region(args).at(0, 32, 8);
    const bool separate = scenario == Scenario::CoreEvents || scenario == Scenario::Unconsumed;
    const auto address = base + (separate && get_core_id() == 6 ? 16 : 0);
    const auto other = address + 8;
    if (scenario == Scenario::StoreBytes) return store_bytes(args, address, static_cast<int>(args[1]));
    const auto sa = wse::bind_sa(args);
    if (scenario == Scenario::InitReceiver) {
        // A new Run starts with an empty counter table, even on the same Worker.
        expect_error<std::logic_error>([&] {
            sa.publish(address, 1);
        });
        sa.init(address);
        return;
    }
    if (scenario == Scenario::OrderedTasks) return ordered_tasks(sa, address, static_cast<int>(args[1]));
    if (scenario == Scenario::PeerExit) return peer_exit(sa, args, address, other);
    if (scenario == Scenario::SingleBlockLeak || scenario == Scenario::SameCoreBlocks ||
        scenario == Scenario::DistributedLeafLeak) {
        if (get_block_idx(args) == 0) {
            sa.init(address, 1);
            sa.subscribe(address, 1, 0);
        } else if (scenario == Scenario::SameCoreBlocks) {
            sa.wait(0);
        }
        return;
    }
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    if (scenario == Scenario::CancelWaiters) {
        if (rank == 0) {
            sa.init(address);
            sa.subscribe(address, 1, 6);
        }
        group.sync();
        if (rank < 2) cancel_blocked_waiter(sa, static_cast<int>(args[1]));
        return;
    }
    if (get_pe_id() == 1) {
        expect_error<std::logic_error>([&] {
            sa.publish(address, 1);
        });
        expect_error<std::logic_error>([&] {
            sa.subscribe(address, 0, 0);
        });
        expect_error<std::logic_error>([&] {
            sa.wait(0);
        });
        expect_error<std::invalid_argument>([&] {
            sa.init(4088);
        });
        expect_error<std::invalid_argument>([&] {
            sa.init(address + 4);
        });
        check_binding(args);
        sa.init(address, 2);
        sa.init(other, UINT32_MAX - 1);
        expect_error<std::overflow_error>([&] {
            sa.publish(other, 2);
        });
        sa.publish(other, 1);
        sa.publish(other, 0);
        expect_error<std::overflow_error>([&] {
            sa.publish(other, 1);
        });
        expect_error<std::out_of_range>([&] {
            sa.subscribe(address, 2, 7);
        });
        expect_error<std::out_of_range>([&] {
            sa.wait(UINT32_MAX);
        });
        if (rank == 0) sa.subscribe(address, 2, 6);
    }
    group.sync();
    // Core 6 cannot consume Core 2's ready notification.
    if (rank == 2) {
        expect_error<std::logic_error>([&] {
            sa.subscribe(base, 2, 0);
        });
        expect_error<std::logic_error>([&] {
            sa.init(base);
        });
        expect_error<std::logic_error>([&] {
            sa.wait(6);
        });
    }
    group.sync();
    if (rank == 0) sa.wait(6);
    // Both Cores arm the same event. PE 3 consumes the subscription made by PE 1 on its Core.
    if (get_pe_id() == 1) sa.subscribe(address, 5, 6);
    group.sync();
    if (scenario == Scenario::Unconsumed) return;
    if (rank == 0) {
        sa.publish(base, 4);
        sa.publish(base + 16, 4);
    }
    if (get_pe_id() == 3) {
        expect_error<std::logic_error>([&] {
            sa.init(address);
        });
        expect_error<std::logic_error>([&] {
            sa.subscribe(other, 1, 6);
        });
        expect_error<std::logic_error>([&] {
            sa.subscribe(address, 1, 0);
        });
        sa.subscribe(other, UINT32_MAX, 0);
        sa.wait(6);
        sa.wait(0);
        expect_error<std::logic_error>([&] {
            sa.wait(6);
        });
        for (unsigned event = 0; event <= 6; ++event) {
            sa.subscribe(address, 6, event);
            sa.wait(event);
        }
    }
    group.sync();
    if (rank == 0) {
        sa.init(address);
        sa.subscribe(address, 0, 0);
        sa.wait(0);
    }
}
