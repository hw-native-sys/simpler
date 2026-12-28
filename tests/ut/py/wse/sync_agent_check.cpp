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
#include "wse/host/notification_state.h"
#include "wse/host/sync_agent.h"
#include <cassert>
#include <chrono>
#include <future>
#include <stdexcept>
#include <string_view>

namespace {
using namespace std::chrono_literals;
constexpr uintptr_t Key = 4096;
constexpr uint64_t Producer = 0, Consumer = 1;

template <class Error, class Operation>
void expect_error(Operation operation, std::string_view message) {
    try {
        operation();
    } catch (const Error &error) {
        assert(error.what() == message);
        return;
    }
    throw std::logic_error("expected operation to fail");
}

void check_early_and_late_subscribers() {
    wse::NotificationState state;
    state.init(2, Key);
    state.subscribe(Producer, 2, Key, 2, 6);
    auto publish = [&] {
        state.publish(Key);
    };
    auto first = std::async(std::launch::async, publish);
    auto second = std::async(std::launch::async, publish);
    first.get();
    second.get();

    state.subscribe(Consumer, 6, Key, 2, 6);
    state.wait(Producer, 2, 6, 0ms);
    assert(!state.has_pending_events(Producer, 2));
    assert(state.has_pending_events(Consumer, 6));
    expect_error<std::logic_error>(
        [&] {
            state.init(2, Key);
        },
        "WSE SA counter still has subscribers"
    );
    state.wait(Consumer, 6, 6, 0ms);
    assert(!state.has_pending_events(Consumer, 6));
}

void check_instance_isolation() {
    wse::NotificationState first, second;
    first.init(2, Key, UINT32_MAX);
    second.init(2, Key);
    first.subscribe(Producer, 2, Key, UINT32_MAX, 6);
    second.subscribe(Producer, 2, Key, 1, 6);
    expect_error<std::overflow_error>(
        [&] {
            first.publish(Key);
        },
        "WSE SA arrival count overflow"
    );
    first.abort();
    second.publish(Key);
    second.wait(Producer, 2, 6, 0ms);
    assert(first.has_pending_events(Producer, 2));
    expect_error<std::runtime_error>(
        [&] {
            first.wait(Producer, 2, 6, 0ms);
        },
        "WSE SA wait cancelled"
    );
}

void check_timeout() {
    wse::NotificationState state;
    state.init(2, Key);
    state.subscribe(Producer, 2, Key, 1, 6);
    auto wait = [&] {
        state.wait(Producer, 2, 6, 0ms);
    };
    expect_error<std::runtime_error>(wait, "WSE SA wait timed out");
    state.publish(Key);
    expect_error<std::logic_error>(wait, "WSE SA event has no available subscription");
    assert(state.has_pending_events(Producer, 2));
}

void check_event_ownership() {
    wse::SyncAgent agent;
    const auto port = agent.port();
    port.init(port.context, 2, Key, 0);
    port.init(port.context, 6, Key + 8, 0);
    port.subscribe(port.context, Consumer, 6, Key, 1, 0);
    port.publish(port.context, Key, 1);
    port.depart(port.context, Producer, 6);
    port.depart(port.context, Consumer, 2);
    expect_error<std::logic_error>(
        [&] {
            port.wait(port.context, Producer, 6, 0);
        },
        "WSE SA event has no available subscription"
    );
    expect_error<std::logic_error>(
        [&] {
            port.subscribe(port.context, Producer, 6, Key + 8, 1, 0);
        },
        "WSE SA event is occupied"
    );
    expect_error<std::logic_error>(
        [&] {
            port.subscribe(port.context, Producer, 6, Key, 1, 1);
        },
        "WSE Core already subscribed to this SA counter"
    );
    expect_error<std::logic_error>(
        [&] {
            port.depart(port.context, Consumer, 6);
        },
        "WSE SA task left an unconsumed event"
    );
    port.wait(port.context, Consumer, 6, 0);
    port.depart(port.context, Consumer, 6);
    port.init(port.context, 6, Key, 2);
    port.subscribe(port.context, Producer, 6, Key, 2, 0);
    port.wait(port.context, Producer, 6, 0);
    port.depart(port.context, Producer, 6);
}

void check_core_local_ids() {
    wse::NotificationState state;
    // Each home Core allocates slot zero independently. More keys on Core 2 must preserve that binding.
    state.init(2, Key, 3);
    state.init(6, Key + 8);
    state.subscribe(Consumer, 10, Key, 3, 0);
    state.subscribe(Consumer, 10, Key + 8, 1, 1);
    for (unsigned i = 2; i < 64; ++i)
        state.init(2, Key + 8 * i);
    state.wait(Consumer, 10, 0, 0ms);
    expect_error<std::runtime_error>(
        [&] {
            state.wait(Consumer, 10, 1, 0ms);
        },
        "WSE SA wait timed out"
    );
}
}  // namespace

int main() {
    check_early_and_late_subscribers();
    check_instance_isolation();
    check_timeout();
    check_event_ownership();
    check_core_local_ids();
}
