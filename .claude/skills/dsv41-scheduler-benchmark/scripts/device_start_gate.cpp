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

// Test-only facade over the runtime linked as libhost_runtime_impl.so.
// All unwrapped exports resolve through that DT_NEEDED dependency. A facade is
// limited to one explicitly declared communicator and serial native runs.
#include <acl/acl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include "worker/runtime_c_api.h"

namespace {
namespace fs = std::filesystem;
constexpr size_t kWindowBytes = 512;
constexpr size_t kCalendarGateOffset = kWindowBytes;
constexpr size_t kResultOffset = 256;
constexpr int kHostTimeoutSeconds = 10;
constexpr int kStreamTimeoutMs = 50000;

fs::path module_directory() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&module_directory), &info) == 0 || info.dli_fname == nullptr)
        throw std::runtime_error("cannot locate device-start-gate facade");
    return fs::absolute(info.dli_fname).parent_path();
}

template <typename Fn>
Fn required(void *module, const char *name) {
    dlerror();
    void *symbol = dlsym(module, name);
    const char *error = dlerror();
    if (error != nullptr || symbol == nullptr) throw std::runtime_error(std::string("missing implementation: ") + name);
    return reinterpret_cast<Fn>(symbol);
}

struct Api {
    void *module;
    decltype(&comm_init) init;
    decltype(&comm_destroy) destroy;
    decltype(&comm_alloc_windows) alloc;
    decltype(&simpler_prepare_run) prepare;
    decltype(&simpler_prepare_run_with_calendar_start_gate) prepare_calendar{};
    decltype(&simpler_prepare_run_with_calendar_selection) prepare_selection{};
    decltype(&simpler_launch_run_on_stream) launch;

    Api() {
        const auto path = module_directory() / "libhost_runtime_impl.so";
        module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (module == nullptr) throw std::runtime_error(std::string("cannot load implementation: ") + dlerror());
        init = required<decltype(init)>(module, "comm_init");
        destroy = required<decltype(destroy)>(module, "comm_destroy");
        alloc = required<decltype(alloc)>(module, "comm_alloc_windows");
        prepare = required<decltype(prepare)>(module, "simpler_prepare_run");
        launch = required<decltype(launch)>(module, "simpler_launch_run_on_stream");
        if (dlsym(module, "runtime_calendar_phase_selection_supported_impl") != nullptr) {
            prepare_selection =
                required<decltype(prepare_selection)>(module, "simpler_prepare_run_with_calendar_selection");
        }
        if (dlsym(module, "set_run_calendar_start_gate_impl") != nullptr) {
            prepare_calendar =
                required<decltype(prepare_calendar)>(module, "simpler_prepare_run_with_calendar_start_gate");
        }
    }
};

Api &api() {
    static Api instance;
    return instance;
}

void check(int rc, const char *operation) {
    if (rc != 0) throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(rc));
}

struct Gate {
    CommHandle business{};
    CommHandle communicator{};
    aclrtStream stream{};
    aclrtBinHandle binary{};
    aclrtFuncHandle function{};
    aclrtContext context{};
    DeviceContextHandle runner{};
    std::string marker_prefix;
    uint64_t local_base{};
    uint64_t peer_base{};
    uint64_t epoch{};
    uint64_t verified_epoch{};
    int rank{-1};
    uint32_t ranks{0};
    uint64_t group_id{0};
    uint64_t exchange_sequence{0};
    int device{-1};
    bool failed{};
};

std::mutex gate_mutex;
std::unique_ptr<Gate> gate;

void marker(const fs::path &path) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("cannot create unique gate marker: " + path.string());
    if (close(fd) != 0) throw std::runtime_error("cannot close gate marker: " + path.string());
}

fs::path marker_path(const Gate &state, const std::string &phase, int rank) {
    return state.marker_prefix + phase + ".rank" + std::to_string(rank);
}

void rendezvous(const Gate &state, const std::string &phase) {
    marker(marker_path(state, phase, state.rank));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kHostTimeoutSeconds);
    for (uint32_t rank = 0; rank < state.ranks; ++rank) {
        if (rank == static_cast<uint32_t>(state.rank)) continue;
        const auto peer = marker_path(state, phase, static_cast<int>(rank));
        const auto failed = marker_path(state, "failed", static_cast<int>(rank));
        while (!fs::exists(peer)) {
            if (fs::exists(failed)) throw std::runtime_error("peer failed before device-start gate release");
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("device-start gate enqueue rendezvous timed out: " + phase);
            std::this_thread::yield();
        }
    }
}

// The fixture's communicator already has a private root-info generation.
// The runtime's scoring callback is transport-neutral; this adapter exchanges
// equal-sized host messages in that private generation, not physical card IDs.
int phase_allgather(void *opaque, const void *local, size_t bytes, void *peers, size_t peer_bytes) {
    auto &state = *static_cast<Gate *>(opaque);
    try {
        if (bytes == 0 || state.ranks == 0 || bytes > SIZE_MAX / state.ranks || peer_bytes != bytes * state.ranks)
            return -1;
        const auto phase = "phase-selection-" + std::to_string(state.exchange_sequence++);
        const auto path = marker_path(state, phase, state.rank);
        const auto tmp = path.string() + ".tmp";
        if (fs::exists(path)) throw std::runtime_error("stale phase-selection message");
        {
            std::ofstream output(tmp, std::ios::binary | std::ios::trunc);
            output.write(static_cast<const char *>(local), static_cast<std::streamsize>(bytes));
            output.close();
            if (!output) throw std::runtime_error("publish phase-selection message");
        }
        fs::rename(tmp, path);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (uint32_t rank = 0; rank < state.ranks; ++rank) {
            const auto peer = marker_path(state, phase, static_cast<int>(rank));
            while (!fs::exists(peer)) {
                if (fs::exists(marker_path(state, "failed", static_cast<int>(rank))) ||
                    std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("phase-selection exchange timed out");
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            if (fs::file_size(peer) != bytes) throw std::runtime_error("phase-selection message shape mismatch");
            std::ifstream input(peer, std::ios::binary);
            input.read(static_cast<char *>(peers) + rank * bytes, static_cast<std::streamsize>(bytes));
            if (!input) throw std::runtime_error("read phase-selection message");
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "[calendar-phase-exchange] %s\n", error.what());
        state.failed = true;
        return -1;
    }
}

void report_failure(const char *operation, const char *reason) noexcept {
    std::fprintf(stderr, "[device-start-gate] %s failed: %s; sample invalid\n", operation, reason);
    if (!gate) return;
    gate->failed = true;
    try {
        if (!gate->marker_prefix.empty()) {
            const auto path = marker_path(*gate, "failed", gate->rank);
            const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
            if (fd >= 0) close(fd);
        }
    } catch (...) {}
}

void require_context(const Gate &state) {
    aclrtContext current{};
    check(aclrtGetCurrentContext(&current), "aclrtGetCurrentContext");
    if (current != state.context) throw std::runtime_error("multiple execution contexts are unsupported");
}

void verify_gate(const Gate &state, size_t offset, const char *label) {
    std::array<uint64_t, 4> result{};
    check(
        aclrtMemcpy(
            result.data(), sizeof(result), reinterpret_cast<void *>(state.local_base + offset + kResultOffset),
            sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST
        ),
        "read completed device-start gate evidence"
    );
    if (result[0] != state.epoch || result[1] != state.epoch || result[2] == 0 || result[3] < result[2])
        throw std::runtime_error("device-start gate did not confirm this epoch's peer arrival");
    std::fprintf(
        stderr,
        "[%s] rank=%d device=%d epoch=%llu peer_epoch=%llu gate_begin_cycles=%llu "
        "gate_end_cycles=%llu\n",
        label, state.rank, state.device, static_cast<unsigned long long>(result[0]),
        static_cast<unsigned long long>(result[1]), static_cast<unsigned long long>(result[2]),
        static_cast<unsigned long long>(result[3])
    );
}

void verify_previous_gate(Gate &state) {
    if (state.epoch == state.verified_epoch) return;
    if (api().prepare_calendar != nullptr) verify_gate(state, kCalendarGateOffset, "CALENDAR_START_GATE");
    else verify_gate(state, 0, "DEVICE_START_GATE");
    state.verified_epoch = state.epoch;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) CommHandle
comm_init(int rank, int nranks, void *stream, const char *rootinfo_path) {
    std::unique_lock<std::mutex> lock(gate_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        std::fprintf(stderr, "[device-start-gate] concurrent communicator initialization is unsupported\n");
        return nullptr;
    }
    try {
        const bool native_gate = api().prepare_calendar != nullptr;
        if (gate || nranks < 2 || nranks > static_cast<int>(COMM_MAX_RANK_NUM) || (!native_gate && nranks != 2) ||
            rank < 0 || rank >= nranks || stream == nullptr || rootinfo_path == nullptr || *rootinfo_path == '\0')
            throw std::runtime_error("invalid device-start participant group");
        auto state = std::make_unique<Gate>();
        state->rank = rank;
        state->ranks = static_cast<uint32_t>(nranks);
        check(aclrtGetCurrentContext(&state->context), "aclrtGetCurrentContext");
        check(aclrtGetDevice(&state->device), "aclrtGetDevice");
        gate = std::move(state);
        gate->business = api().init(rank, nranks, stream, rootinfo_path);
        if (gate->business == nullptr) throw std::runtime_error("business comm_init returned null");
        check(aclrtSetCurrentContext(gate->context), "restore execution context");
        const char *gate_root = std::getenv("DSPARK_GATE_ROOTINFO");
        if (gate_root == nullptr || *gate_root == '\0' || std::string(rootinfo_path) == gate_root)
            throw std::runtime_error("device-start gate requires a separate communication generation");
        gate->marker_prefix = std::string(gate_root) + ".gate-";
        gate->group_id = UINT64_C(14695981039346656037);
        for (const unsigned char c : gate->marker_prefix) {
            gate->group_id = (gate->group_id ^ c) * UINT64_C(1099511628211);
        }
        if (gate->group_id == 0) gate->group_id = 1;
        gate->communicator = api().init(rank, nranks, stream, gate_root);
        if (gate->communicator == nullptr) throw std::runtime_error("gate comm_init returned null");
        check(aclrtSetCurrentContext(gate->context), "restore gate context");
        uint64_t context_address{};
        static_assert(CALENDAR_START_GATE_MAX_RANKS == COMM_MAX_RANK_NUM);
        const size_t config_bytes = sizeof(CalendarStartGateConfig) + gate->ranks * sizeof(uint64_t);
        const size_t arrivals_offset =
            (CALENDAR_START_GATE_CONFIG_OFFSET + config_bytes + CALENDAR_START_GATE_ALIGNMENT - 1) &
            ~(size_t{CALENDAR_START_GATE_ALIGNMENT} - 1);
        const size_t window_bytes =
            native_gate ? kCalendarGateOffset + arrivals_offset + gate->ranks * CALENDAR_START_GATE_ALIGNMENT :
                          kWindowBytes;
        check(api().alloc(gate->communicator, window_bytes, &context_address), "gate comm_alloc_windows");
        check(aclrtSetCurrentContext(gate->context), "restore allocated gate context");
        check(aclrtCreateStream(&gate->stream), "aclrtCreateStream");
        CommContext context{};
        check(
            aclrtMemcpy(
                &context, sizeof(context), reinterpret_cast<void *>(context_address), sizeof(context),
                ACL_MEMCPY_DEVICE_TO_HOST
            ),
            "read gate CommContext"
        );
        if (context.rankId != static_cast<uint32_t>(rank) || context.rankNum != gate->ranks ||
            context.winSize < window_bytes)
            throw std::runtime_error("gate communication topology mismatch");
        gate->local_base = context.windowsIn[rank];
        for (uint32_t peer = 0; peer < gate->ranks; ++peer)
            if (context.windowsIn[peer] == 0 || context.windowsIn[peer] % CALENDAR_START_GATE_ALIGNMENT != 0)
                throw std::runtime_error("gate requires aligned participant windows");
        check(
            aclrtMemset(reinterpret_cast<void *>(gate->local_base), window_bytes, 0, window_bytes), "zero gate window"
        );
        if (native_gate) {
            std::vector<uint64_t> config((config_bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
            CalendarStartGateConfig header{static_cast<uint32_t>(rank), gate->ranks, arrivals_offset};
            std::memcpy(config.data(), &header, sizeof(header));
            for (uint32_t peer = 0; peer < gate->ranks; ++peer)
                config[sizeof(header) / sizeof(uint64_t) + peer] = context.windowsIn[peer] + kCalendarGateOffset;
            const uint64_t destination = gate->local_base + kCalendarGateOffset + CALENDAR_START_GATE_CONFIG_OFFSET;
            check(
                aclrtMemcpy(
                    reinterpret_cast<void *>(destination), config_bytes, config.data(), config_bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE
                ),
                "configure calendar start participants"
            );
        } else {
            gate->peer_base = context.windowsIn[1 - rank];
            const auto kernel = module_directory() / "device_start_gate.o";
            check(aclrtBinaryLoadFromFile(kernel.c_str(), nullptr, &gate->binary), "load gate binary");
            check(
                aclrtBinaryGetFunction(gate->binary, "dsv41_device_start_gate", &gate->function), "resolve gate entry"
            );
        }
        rendezvous(*gate, "initialized");
        std::fprintf(
            stderr, "[device-start-gate] rank=%d device=%d ready; device barrier precedes RunWall\n", rank, gate->device
        );
        return gate->business;
    } catch (const std::exception &error) {
        report_failure("comm_init", error.what());
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default"))) int simpler_prepare_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
) {
    if (api().prepare_calendar == nullptr || descriptor == nullptr)
        return api().prepare(ctx, runtime, callable_id, args, config, descriptor);
    std::unique_lock<std::mutex> lock(gate_mutex, std::try_to_lock);
    if (!lock.owns_lock() || !gate || gate->failed || gate->epoch >= INT_MAX) return PTO_RUNTIME_ERR_INVALID_STATE;
    const uint64_t local = gate->local_base + kCalendarGateOffset;
    const CalendarStartGate start{local, local + CALENDAR_START_GATE_CONFIG_OFFSET, gate->epoch + 1};
    const char *selection = std::getenv("DSPARK_PHASE_SELECTION");
    const bool coordinate = selection == nullptr || std::string(selection) == "group";
    if (!coordinate && std::string(selection) != "independent") return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (coordinate && api().prepare_selection != nullptr) {
        const CalendarPhaseGroup group{
            gate->group_id, static_cast<uint32_t>(gate->rank), gate->ranks, gate.get(), phase_allgather
        };
        return api().prepare_selection(ctx, runtime, callable_id, args, config, descriptor, &group, &start);
    }
    return api().prepare_calendar(ctx, runtime, callable_id, args, config, descriptor, &start);
}

extern "C" __attribute__((visibility("default"))) int
simpler_launch_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    std::unique_lock<std::mutex> lock(gate_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        std::fprintf(stderr, "[device-start-gate] concurrent launch is unsupported; sample invalid\n");
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    try {
        if (!gate || gate->failed) throw std::runtime_error("no healthy device-start group");
        require_context(*gate);
        if (gate->runner != nullptr && gate->runner != ctx)
            throw std::runtime_error("multiple runners are unsupported");
        gate->runner = ctx;
        aclrtStreamStatus status{};
        check(aclrtStreamQuery(gate->stream, &status), "query gate caller stream");
        if (status != ACL_STREAM_STATUS_COMPLETE) throw std::runtime_error("overlapping native runs are unsupported");
        verify_previous_gate(*gate);
        if (gate->epoch >= INT_MAX) throw std::runtime_error("gate epoch exhausted");
        const uint64_t epoch = ++gate->epoch;
        if (api().prepare_calendar != nullptr) {
            check(api().launch(ctx, runtime, gate->stream, nullptr), "enqueue native run with calendar start gate");
            rendezvous(*gate, "enqueued-" + std::to_string(epoch));
            return 0;
        }
        std::array<uint64_t, 3> args{gate->local_base, gate->peer_base, epoch};
        aclrtLaunchKernelAttr engine{};
        engine.id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
        engine.value.engineType = ACL_RT_ENGINE_TYPE_AIV;
        aclrtLaunchKernelCfg config{&engine, 1};
        check(
            aclrtLaunchKernelWithHostArgs(
                gate->function, 1, gate->stream, &config, args.data(), sizeof(args), nullptr, 0
            ),
            "enqueue device-start gate"
        );
        check(api().launch(ctx, runtime, gate->stream, nullptr), "enqueue native run after device-start gate");
        rendezvous(*gate, "enqueued-" + std::to_string(epoch));
        // A synchronous copy uses its own transfer path. Queueing this behind
        // the prelude on gate->stream would deadlock its local release wait.
        const int32_t release = static_cast<int32_t>(epoch);
        check(
            aclrtMemcpy(
                reinterpret_cast<void *>(gate->local_base), sizeof(release), &release, sizeof(release),
                ACL_MEMCPY_HOST_TO_DEVICE
            ),
            "release local device-start gate"
        );
        return 0;
    } catch (const std::exception &error) {
        report_failure("simpler_launch_run", error.what());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

// Explicit rejection prevents callers from bypassing the facade through its
// implementation dependency. The facade calls the implementation symbol itself.
extern "C" __attribute__((visibility("default"))) int
simpler_launch_run_on_stream(DeviceContextHandle, RuntimeHandle, void *, RuntimeHandle) {
    std::fprintf(stderr, "[device-start-gate] external caller streams are unsupported; sample invalid\n");
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}

extern "C" __attribute__((visibility("default"))) int
simpler_launch_run_joined(DeviceContextHandle, RuntimeHandle, RuntimeHandle) {
    std::fprintf(stderr, "[device-start-gate] joined launches are unsupported; sample invalid\n");
    return PTO_RUNTIME_ERR_UNSUPPORTED;
}

extern "C" __attribute__((visibility("default"))) int comm_destroy(CommHandle handle) {
    std::unique_lock<std::mutex> lock(gate_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return COMM_RECLAMATION_UNCONFIRMED;
    try {
        if (!gate || gate->business != handle) throw std::runtime_error("unknown communicator");
        if (gate->failed) throw std::runtime_error("failed gate resources are retained until process teardown");
        require_context(*gate);
        check(aclrtSynchronizeStreamWithTimeout(gate->stream, kStreamTimeoutMs), "drain gate caller stream");
        verify_previous_gate(*gate);
        // The communicator owns its window; it cannot be released until all
        // commands that might access either peer's window have completed.
        rendezvous(*gate, "drained");
        check(api().destroy(gate->communicator), "destroy gate communicator");
        gate->communicator = nullptr;
        check(aclrtSetCurrentContext(gate->context), "restore destruction context");
        if (gate->binary != nullptr) check(aclrtBinaryUnLoad(gate->binary), "unload gate binary");
        gate->binary = nullptr;
        check(aclrtDestroyStream(gate->stream), "destroy gate caller stream");
        gate->stream = nullptr;
        check(api().destroy(gate->business), "destroy business communicator");
        check(aclrtSetCurrentContext(gate->context), "restore business destruction context");
        gate.reset();
        return 0;
    } catch (const std::exception &error) {
        report_failure("comm_destroy", error.what());
        return COMM_RECLAMATION_UNCONFIRMED;
    }
}
