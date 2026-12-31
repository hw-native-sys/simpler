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
#include <dlfcn.h>
#include <poll.h>
#include <pthread.h>
#include <unistd.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static std::atomic<bool> gated{false};

// Hold Core 6 before it dequeues the transfer. A compiler can inline memcpy.
// Both Device processes inherit the gate, so leave its release byte readable.
#ifdef __APPLE__
static int gate_setname(const char *name) {
    const auto status = pthread_setname_np(name);
    const auto thread = pthread_self();
#else
extern "C" int pthread_setname_np(pthread_t thread, const char *name) noexcept {
    static auto set_name = reinterpret_cast<decltype(&pthread_setname_np)>(dlsym(RTLD_NEXT, "pthread_setname_np"));
    const auto status = set_name(thread, name);
#endif
    const auto *gate = std::getenv("SIMPLER_DMA_TEST_GATE_FD");
    if (gate && pthread_equal(thread, pthread_self()) && std::strcmp(name, "wse-dma-6") == 0) {
        pollfd fd{std::atoi(gate), POLLIN, 0};
        gated = true;
        if (poll(&fd, 1, 90000) != 1 || !(fd.revents & POLLIN)) _exit(91);
        gated = false;
    }
    return status;
}

#ifdef __APPLE__
__attribute__((used, section("__DATA,__interpose,interposing"))) const struct {
    const void *replacement;
    const void *original;
} gate_binding = {reinterpret_cast<const void *>(gate_setname), reinterpret_cast<const void *>(pthread_setname_np)};
#endif

// Announce only after the native engine has accepted the request.
extern "C" void wse_dma_submitted(bool complete) {
    const auto *arrival = std::getenv("SIMPLER_DMA_TEST_ARRIVAL_FD");
    const uint64_t pid = complete ? 0 : getpid();
    if (!arrival || write(std::atoi(arrival), &pid, sizeof(pid)) != sizeof(pid)) _exit(92);
}

// A fresh process watches the single managed send on Core 6, PE 0.
using HasTickets = bool (*)(void *, uint32_t);
static std::atomic<HasTickets> has_tickets{nullptr};
static void *engine;

extern "C" void wse_watch_dma(void *owner, HasTickets query) {
    engine = owner;
    has_tickets.store(query, std::memory_order_release);
}

extern "C" int wse_dma_state() {
    const auto query = has_tickets.load(std::memory_order_acquire);
    if (!query || !gated) return 0;
    try {
        return query(engine, 0) ? 1 : 0;
    } catch (const std::logic_error &error) {
        // After joining execution threads, unbind closes admission before waiting for pending copies.
        return std::strcmp(error.what(), "WSE DMA port is unavailable") == 0 ? 2 : -1;
    }
}
