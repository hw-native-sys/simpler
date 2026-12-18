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

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "orchestrator.h"
#include "ring.h"
#include "scope.h"
#include "tensormap.h"
#include "worker_manager.h"

#define private public
#include "mpi_direct_transport.h"
#include "remote_endpoint.h"
#undef private

#include "worker.h"

namespace {

volatile sig_atomic_t g_sigpipe_count = 0;

void count_sigpipe(int) { ++g_sigpipe_count; }

// Owns a helper server thread and the stop flag it polls, for the whole
// lifetime of a test body.
//
// The stop flag lives here rather than on the test's stack because
// start_stalling_server() captures it by reference: an unwind that destroyed
// the flag while the thread still polled it would be a use-after-free. Joining
// from the destructor covers the other unwind hazard — every socket test
// constructs a RemoteL3SocketTransport after starting the server, and that
// constructor throws on a connect or HELLO timeout, which a plain
// `std::thread` local would meet while still joinable (std::terminate).
//
// Declare before the transport so the transport is destroyed first.
class ScopedServerThread {
public:
    explicit ScopedServerThread(std::atomic<bool> *join_observed = nullptr) :
        join_observed_(join_observed) {}
    ~ScopedServerThread() { stop_and_join(); }

    ScopedServerThread(const ScopedServerThread &) = delete;
    ScopedServerThread &operator=(const ScopedServerThread &) = delete;

    std::thread &thread() { return thread_; }
    std::atomic<bool> &stop_flag() { return stop_; }

    // Idempotent: tests that need the server reaped mid-body call this, and the
    // destructor then finds nothing joinable.
    void stop_and_join() {
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) {
            thread_.join();
            if (join_observed_ != nullptr) join_observed_->store(true, std::memory_order_release);
        }
    }

private:
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> *join_observed_{nullptr};
};

class ScopedSigpipeCounter {
public:
    ScopedSigpipeCounter() {
        struct sigaction action{};
        action.sa_handler = count_sigpipe;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        if (sigaction(SIGPIPE, &action, &old_action_) != 0) {
            throw std::runtime_error(std::string("sigaction failed: ") + std::strerror(errno));
        }
        g_sigpipe_count = 0;
    }

    ~ScopedSigpipeCounter() { (void)sigaction(SIGPIPE, &old_action_, nullptr); }

    ScopedSigpipeCounter(const ScopedSigpipeCounter &) = delete;
    ScopedSigpipeCounter &operator=(const ScopedSigpipeCounter &) = delete;

private:
    struct sigaction old_action_{};
};

void append_i32(std::vector<uint8_t> &out, int32_t v) {
    uint32_t raw = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((raw >> (8 * i)) & 0xffU));
}

void append_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

std::vector<uint8_t>
malloc_result(int32_t worker_id, uint64_t buffer_id, uint64_t generation, int32_t address_space, uint64_t nbytes) {
    std::vector<uint8_t> out;
    append_i32(out, worker_id);
    append_u64(out, buffer_id);
    append_u64(out, generation);
    append_i32(out, address_space);
    append_u64(out, nbytes);
    append_u64(out, 0x1000);
    append_u64(out, 0x2000);
    append_u64(out, 0x3000);
    return out;
}

// Accept one connection, giving up once `stop` is set.
//
// A bare blocking accept() cannot be reaped: when a client never connects — the
// case when a transport constructor throws before or during connect — the
// thread parks in accept() forever and stop_and_join() would hang. Polling in
// short slices bounds that. A connection already pending always wins over
// `stop`, because poll() runs before the flag is read, so teardown still reaps
// a connection queued before the stop request.
//
// Returns the accepted fd, or -1 on stop / error / the hard cap.
constexpr int SERVER_POLL_SLICE_MS = 20;
constexpr int SERVER_MAX_SLICES = 500;
constexpr auto SERVER_ACCEPT_TIMEOUT = std::chrono::milliseconds(SERVER_POLL_SLICE_MS * SERVER_MAX_SLICES);

int accept_until_stop(int listener, std::atomic<bool> &stop) {
    for (int i = 0; i < SERVER_MAX_SLICES; ++i) {
        struct pollfd pfd{};
        pfd.fd = listener;
        pfd.events = POLLIN;
        int ready = ::poll(&pfd, 1, SERVER_POLL_SLICE_MS);
        if (ready > 0) return ::accept(listener, nullptr, nullptr);
        if (ready < 0 && errno != EINTR) return -1;
        if (stop.load(std::memory_order_acquire)) return -1;
    }
    return -1;
}

// Accept one connection and keep it open until `close_now` requests an RST or
// `stop` requests graceful teardown. `accepted` is the caller's barrier that
// the server owns the connected socket.
uint16_t start_closing_server(
    std::thread &server_thread, std::atomic<bool> &stop, std::atomic<bool> &accepted, std::atomic<bool> &close_now
) {
    int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) throw std::runtime_error(std::string("socket failed: ") + std::strerror(errno));
    int one = 1;
    (void)::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("bind failed: ") + std::strerror(err));
    }
    if (::listen(listener, 1) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("listen failed: ") + std::strerror(err));
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("getsockname failed: ") + std::strerror(err));
    }
    server_thread = std::thread([listener, &stop, &accepted, &close_now]() {
        int fd = accept_until_stop(listener, stop);
        if (fd >= 0) {
            accepted.store(true, std::memory_order_release);
            // The caller releases this gate only after its transport constructor
            // returns. An earlier RST can become the nonblocking connect's
            // SO_ERROR and bypass the error-path assertions that need a live
            // transport.
            while (!close_now.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            if (close_now.load(std::memory_order_acquire)) {
                struct linger rst{};
                rst.l_onoff = 1;
                rst.l_linger = 0;
                (void)::setsockopt(fd, SOL_SOCKET, SO_LINGER, &rst, sizeof(rst));
            }
            ::close(fd);
        }
        ::close(listener);
    });
    return ntohs(addr.sin_port);
}

bool wait_until_server_accepted(std::atomic<bool> &accepted) {
    auto deadline = std::chrono::steady_clock::now() + SERVER_ACCEPT_TIMEOUT;
    while (!accepted.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return accepted.load(std::memory_order_acquire);
}

int make_loopback_listener(uint16_t &port_out) {
    int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) throw std::runtime_error(std::string("socket failed: ") + std::strerror(errno));
    int one = 1;
    (void)::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("bind failed: ") + std::strerror(err));
    }
    if (::listen(listener, 1) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("listen failed: ") + std::strerror(err));
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
        int err = errno;
        ::close(listener);
        throw std::runtime_error(std::string("getsockname failed: ") + std::strerror(err));
    }
    port_out = ntohs(addr.sin_port);
    return listener;
}

// Accept one connection and hold it open (sending nothing) until `stop` is set,
// so a client blocked in read_frame can only end by timing out on its own
// deadline — never on EOF. Holding well past any client timeout is what lets a
// test tell an attach-bounded read from a runtime-bounded one; a hard safety cap
// keeps a failing test from hanging the suite.
uint16_t start_stalling_server(std::thread &server_thread, std::atomic<bool> &stop) {
    uint16_t port = 0;
    int listener = make_loopback_listener(port);
    server_thread = std::thread([listener, &stop]() {
        int fd = accept_until_stop(listener, stop);
        for (int i = 0; i < 500 && !stop.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (fd >= 0) ::close(fd);
        ::close(listener);
    });
    return port;
}

// Accept one connection, wait delay_ms, then send a single COMPLETION frame with
// the given sequence so a client's wait_for_reply(COMPLETION, seq) succeeds.
uint16_t
start_delayed_reply_server(std::thread &server_thread, std::atomic<bool> &stop, int delay_ms, uint64_t sequence) {
    uint16_t port = 0;
    int listener = make_loopback_listener(port);
    server_thread = std::thread([listener, &stop, delay_ms, sequence]() {
        int fd = accept_until_stop(listener, stop);
        if (fd >= 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::COMPLETION;
            header.session_id = 1;
            header.worker_id = 0;
            header.sequence = sequence;
            std::vector<uint8_t> frame = remote_l3::encode_frame(header, {});
            size_t off = 0;
            while (off < frame.size()) {
                ssize_t n = ::send(fd, frame.data() + off, frame.size() - off, MSG_NOSIGNAL);
                if (n <= 0) break;
                off += static_cast<size_t>(n);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            ::close(fd);
        }
        ::close(listener);
    });
    return port;
}

uint16_t start_gated_reply_server(
    std::thread &server_thread, std::atomic<bool> &stop, std::atomic<bool> &request_received,
    std::atomic<bool> &send_reply, uint64_t sequence
) {
    uint16_t port = 0;
    int listener = make_loopback_listener(port);
    server_thread = std::thread([listener, &stop, &request_received, &send_reply, sequence]() {
        int fd = accept_until_stop(listener, stop);
        if (fd >= 0) {
            std::array<uint8_t, remote_l3::FRAME_HEADER_BYTES> request{};
            size_t offset = 0;
            while (offset < request.size()) {
                ssize_t n = ::recv(fd, request.data() + offset, request.size() - offset, 0);
                if (n <= 0) break;
                offset += static_cast<size_t>(n);
            }
            if (offset == request.size()) {
                request_received.store(true, std::memory_order_release);
                while (!send_reply.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                if (!stop.load(std::memory_order_acquire)) {
                    remote_l3::FrameHeader header;
                    header.frame_type = remote_l3::FrameType::COMPLETION;
                    header.session_id = 1;
                    header.worker_id = 0;
                    header.sequence = sequence;
                    std::vector<uint8_t> frame = remote_l3::encode_frame(header, {});
                    offset = 0;
                    while (offset < frame.size()) {
                        ssize_t n = ::send(fd, frame.data() + offset, frame.size() - offset, MSG_NOSIGNAL);
                        if (n <= 0) break;
                        offset += static_cast<size_t>(n);
                    }
                }
            }
            ::close(fd);
        }
        ::close(listener);
    });
    return port;
}

uint16_t start_split_header_reply_server(
    std::thread &server_thread, std::atomic<bool> &stop, std::atomic<bool> &prefix_sent, std::atomic<bool> &send_suffix,
    uint64_t sequence
) {
    uint16_t port = 0;
    int listener = make_loopback_listener(port);
    server_thread = std::thread([listener, &stop, &prefix_sent, &send_suffix, sequence]() {
        int fd = accept_until_stop(listener, stop);
        if (fd >= 0) {
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::COMPLETION;
            header.session_id = 1;
            header.worker_id = 0;
            header.sequence = sequence;
            std::vector<uint8_t> frame = remote_l3::encode_frame(header, {});
            const size_t prefix_size = remote_l3::FRAME_HEADER_BYTES / 2;
            size_t offset = 0;
            while (offset < prefix_size) {
                ssize_t n = ::send(fd, frame.data() + offset, prefix_size - offset, MSG_NOSIGNAL);
                if (n <= 0) break;
                offset += static_cast<size_t>(n);
            }
            if (offset == prefix_size) {
                prefix_sent.store(true, std::memory_order_release);
                while (!send_suffix.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (!stop.load(std::memory_order_acquire)) {
                    while (offset < frame.size()) {
                        ssize_t n = ::send(fd, frame.data() + offset, frame.size() - offset, MSG_NOSIGNAL);
                        if (n <= 0) break;
                        offset += static_cast<size_t>(n);
                    }
                }
            }
            ::close(fd);
        }
        ::close(listener);
    });
    return port;
}

class FakeRemoteTransport : public RemoteL3Transport {
public:
    std::vector<remote_l3::FrameHeader> cancellations;
    void request_task_cancel(const remote_l3::FrameHeader &header) override { cancellations.push_back(header); }
    int32_t next_error_code{0};
    std::string next_error_message;
    std::vector<uint8_t> next_control_result_bytes;
    std::vector<uint8_t> next_host_writeback;
    std::vector<uint8_t> last_frame;
    int progress_polls_before_ready{0};
    bool deferred{false};
    bool supports_deferred_progress() const override { return deferred; }
    remote_l3::ControlName last_control_name{remote_l3::ControlName::PREPARE_CALLABLE};
    remote_l3::RemoteRegistryTarget last_target_registry{remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER};
    CallableKind last_callable_kind{CallableKind::PYTHON_IMPORT};
    int shutdown_calls{0};

    void submit_frame(const std::vector<uint8_t> &frame) override {
        if (shutdown_calls != 0) throw std::runtime_error("FakeRemoteTransport: submit after shutdown");
        last_frame = frame;
    }
    void submit_progress_frame(const std::vector<uint8_t> &frame) override { submit_frame(frame); }
    void shutdown() override { ++shutdown_calls; }

    bool poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) override {
        if (progress_polls_before_ready > 0) {
            --progress_polls_before_ready;
            return false;
        }
        reply = wait_for_reply(frame_type, sequence);
        return true;
    }

    std::vector<uint8_t> wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double = -1.0) override {
        auto submitted = remote_l3::decode_frame(last_frame);
        EXPECT_EQ(submitted.header.sequence, sequence);
        if (submitted.header.frame_type == remote_l3::FrameType::CONTROL) {
            EXPECT_EQ(frame_type, remote_l3::FrameType::CONTROL_REPLY);
            auto control = remote_l3::decode_control(submitted.payload.data(), submitted.payload.size());
            last_control_name = control.control_name;
            if (control.control_name == remote_l3::ControlName::PREPARE_REGISTER_CALLABLE ||
                control.control_name == remote_l3::ControlName::PREPARE_CALLABLE) {
                if (control.command_bytes.size() < 8u) {
                    ADD_FAILURE() << "PREPARE_REGISTER_CALLABLE command is truncated";
                    return {};
                }
                uint32_t raw_target = static_cast<uint32_t>(control.command_bytes[0]) |
                                      (static_cast<uint32_t>(control.command_bytes[1]) << 8) |
                                      (static_cast<uint32_t>(control.command_bytes[2]) << 16) |
                                      (static_cast<uint32_t>(control.command_bytes[3]) << 24);
                uint32_t raw_kind = static_cast<uint32_t>(control.command_bytes[4]) |
                                    (static_cast<uint32_t>(control.command_bytes[5]) << 8) |
                                    (static_cast<uint32_t>(control.command_bytes[6]) << 16) |
                                    (static_cast<uint32_t>(control.command_bytes[7]) << 24);
                last_target_registry = static_cast<remote_l3::RemoteRegistryTarget>(raw_target);
                last_callable_kind = static_cast<CallableKind>(static_cast<int32_t>(raw_kind));
            }
            remote_l3::ControlReplyPayload payload;
            payload.sequence = sequence;
            payload.control_name = control.control_name;
            payload.control_version = control.control_version;
            payload.error_code = next_error_code;
            payload.error_message = next_error_message;
            payload.result_bytes = next_control_result_bytes;
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::CONTROL_REPLY;
            header.session_id = submitted.header.session_id;
            header.worker_id = submitted.header.worker_id;
            header.sequence = sequence;
            return remote_l3::encode_frame(header, remote_l3::encode_control_reply(payload));
        }

        EXPECT_EQ(frame_type, remote_l3::FrameType::COMPLETION);
        auto task = remote_l3::decode_task_payload(submitted.payload.data(), submitted.payload.size());
        EXPECT_EQ(task.callable_digest[0], 0x5A);

        remote_l3::CompletionPayload payload;
        payload.sequence = sequence;
        payload.error_code = next_error_code;
        payload.error_message = next_error_message;
        payload.host_writeback = next_host_writeback;
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::COMPLETION;
        header.session_id = submitted.header.session_id;
        header.worker_id = submitted.header.worker_id;
        header.sequence = sequence;
        return remote_l3::encode_frame(header, remote_l3::encode_completion(payload));
    }
};

TaskSlot make_slot(Ring &ring, const TaskArgs &args) {
    AllocResult ar = ring.alloc(0, 0);
    if (ar.slot == INVALID_SLOT) throw std::runtime_error("alloc failed");
    TaskSlotState &s = *ring.slot_state(ar.slot);
    s.reset();
    s.callable.digest.fill(0x5A);
    s.worker_type = WorkerType::NEXT_LEVEL;
    s.task_args = args;
    s.is_group_ = false;
    s.state.store(TaskState::RUNNING);
    return ar.slot;
}

TaskArgs scalar_args() {
    TaskArgs args;
    args.add_scalar(7);
    return args;
}

TaskArgs bare_pointer_args() {
    TaskArgs args;
    Tensor ref{};
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    ref.buffer.nbytes = 1;  // a local backing without a remote sidecar -> rejected by the remote endpoint
    ref.buffer.identity.buffer_id = 0x1234;
    ref.ndims = 1;
    ref.shapes[0] = 1;
    ref.strides[0] = 1;
    ref.dtype = DataType::UINT8;
    args.add_tensor(ref, TensorArgType::INPUT);
    return args;
}

TaskArgs sidecar_free_placeholder_args() {
    TaskArgs args;
    Tensor ref{};
    ref.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    ref.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    ref.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
    ref.buffer.identity.buffer_id = 0x1234;
    ref.buffer.identity.generation = 1;
    ref.buffer.nbytes = 1;
    ref.ndims = 1;
    ref.shapes[0] = 1;
    ref.strides[0] = 1;
    ref.dtype = DataType::UINT8;
    args.add_tensor(ref, TensorArgType::INPUT);
    return args;
}

TEST(MpiDirectTransport, DefersWithoutCreditAndReservesShutdown) {
    using remote_l3::FrameType;
    const size_t budget = remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES;
    auto hub = std::make_shared<MpiDirectTransportHub>(budget);
    hub->enable_scheduler_progress();
    hub->register_route(0, 1, 17, "sim");
    hub->register_route(1, 2, 17, "sim");
    hub->register_route(2, 3, 17, "sim");
    MpiDirectTransport first(hub, 0, 1.0, 1.0);
    RemoteL3Endpoint endpoint(1, 17, "sim", std::make_unique<MpiDirectTransport>(hub, 1, 1.0, 1.0, true));
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch;
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 7;
    WorkerEndpointProgress progress;
    MpiDirectTransport closing(hub, 2, 1.0, 1.0);
    const auto large =
        remote_l3::encode_frame({FrameType::TASK, 17, 0, 1}, std::vector<uint8_t>(remote_l3::MAX_FRAME_PAYLOAD_BYTES));
    const auto shutdown = remote_l3::encode_frame({FrameType::SHUTDOWN, 17, 2, 1}, {});

    ASSERT_TRUE(first.try_submit_progress_frame(large));
    const auto first_send = hub->poll_outbound(0.0);
    ASSERT_TRUE(first_send);
    endpoint.submit_progress(&ring, dispatch);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    EXPECT_FALSE(hub->poll_outbound(0.0));

    closing.submit_frame(shutdown);
    const auto lifecycle = hub->poll_outbound(0.0);
    ASSERT_TRUE(lifecycle);
    EXPECT_EQ(lifecycle->tag, MpiDirectTag::LIFECYCLE);
    EXPECT_EQ(lifecycle->frame, shutdown);

    hub->complete_outbound(first_send->ticket);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    const auto second_send = hub->poll_outbound(0.0);
    ASSERT_TRUE(second_send);
    const auto task = remote_l3::decode_frame(second_send->frame);
    EXPECT_EQ(task.header.frame_type, FrameType::TASK);
    EXPECT_EQ(task.header.sequence, 1u);
    const auto payload = remote_l3::decode_task_payload(task.payload.data(), task.payload.size());
    EXPECT_EQ(payload.args.scalars, std::vector<uint64_t>{7});
    EXPECT_FALSE(hub->poll_outbound(0.0));
    hub->complete_outbound(lifecycle->ticket);
    hub->complete_outbound(second_send->ticket);
    EXPECT_EQ(hub->pending_frame_bytes(), 0);
    const auto completion = remote_l3::encode_completion({task.header.sequence, 0, {}});
    hub->deliver(
        2, MpiDirectTag::COMMAND_REPLY,
        remote_l3::encode_frame({FrameType::COMPLETION, 17, 1, task.header.sequence}, completion)
    );
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.dispatch.dispatch_id, 7u);
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    ring.shutdown();
}

}  // namespace

TEST(RemoteEndpoint, TaskDispatchUsesProgressSubmissionAndPolling) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    dispatch.dispatch_id = 7;
    endpoint.submit_progress(&ring, dispatch);

    WorkerEndpointProgress progress;
    EXPECT_FALSE(endpoint.poll_progress(progress));
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.kind, WorkerProgressKind::COMPLETED);
    EXPECT_EQ(progress.dispatch.dispatch_id, 7u);
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_FALSE(transport->last_frame.empty());
    ring.shutdown();
}

Tensor staged_tensor(std::vector<uint8_t> &storage) {
    Tensor ref{};
    ref.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    ref.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    ref.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM);
    ref.buffer.identity.owner_instance_id[0] = 1;
    ref.buffer.identity.buffer_id = 23;
    ref.buffer.identity.generation = 1;
    ref.buffer.nbytes = storage.size();
    ref.buffer.body_len = BACKEND_ADDRESS_BODY_BYTES;
    const uint64_t base = reinterpret_cast<uintptr_t>(storage.data());
    std::memcpy(ref.buffer.body, &base, sizeof(base));
    ref.ndims = 1;
    ref.shapes[0] = static_cast<uint32_t>(storage.size() - 2);
    ref.strides[0] = 1;
    ref.byte_offset = 1;
    ref.dtype = DataType::UINT8;
    return ref;
}

TEST(RemoteEndpoint, MixedGroupUsesOneInlineLimitForExternalHostViews) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerManager manager;
    for (int id : {0, 1}) {
        auto transport = std::make_unique<FakeRemoteTransport>();
        transport->deferred = true;
        manager.add_next_level_endpoint(
            std::make_unique<RemoteL3Endpoint>(
                id, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2, false, false,
                /*local_host=*/id == 1
            )
        );
    }
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    std::vector<uint8_t> storage(1024 * 1024 + 3);
    auto reserved = [&](uint32_t bytes) {
        auto ref = staged_tensor(storage);
        ref.shapes[0] = bytes;
        TaskArgs input;
        input.add_tensor(ref, TensorArgType::INPUT, TensorTransfer::H2D);
        RemoteTaskArgsSidecar sidecar;
        sidecar.tensors.resize(1);
        sidecar.host_directions = {ArgDirection::IN};
        // Both members have the same eligible list, but only the second target is local.
        auto result =
            orch.submit_next_level_group({}, {input, input}, {}, {0, 1}, {{0, 1}, {0, 1}}, {sidecar, sidecar});
        return ring.slot_state(result.task_slot)->remote_sidecar_for(0).stage_bytes;
    };
    EXPECT_EQ(reserved(1024 * 1024), 0u);
    EXPECT_EQ(reserved(1024 * 1024 + 1), 2 * (1024 * 1024 + 1u));
    manager.stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, PeerPreparationFailureLeavesUnpublishedLaneUsable) {
    Ring ring;
    ring.init(1ULL << 20);
    auto slot = make_slot(ring, scalar_args());
    auto &s = *ring.slot_state(slot);
    s.is_group_ = true;
    s.task_args_list = {scalar_args(), scalar_args()};
    s.remote_sidecars.resize(2);
    s.remote_sidecars[0].prepare_host = true;
    s.pending_host_prepares = 2;
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2
    );
    WorkerEndpointProgress progress;
    endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
    ASSERT_FALSE(endpoint.poll_progress(progress));
    s.group_failed = true;
    ASSERT_FALSE(endpoint.poll_progress(progress));
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_TRUE(transport->last_frame.empty());

    endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    ring.shutdown();
}

TEST(RemoteEndpoint, RejectsNonDeferredGroupPeerBeforePostingStagedTask) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerManager manager;
    auto *l2 = new FakeRemoteTransport();
    auto *l3 = new FakeRemoteTransport();
    l2->deferred = true;
    manager.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            0, 99, "fake", std::unique_ptr<RemoteL3Transport>(l2), WorkerEndpointKind::REMOTE_L2
        )
    );
    manager.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            1, 99, "fake", std::unique_ptr<RemoteL3Transport>(l3), WorkerEndpointKind::REMOTE_L3, true
        )
    );
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
    TaskArgs input;
    input.add_tensor(staged_tensor(storage), TensorArgType::INPUT, TensorTransfer::H2D);
    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    sidecar.host_directions = {ArgDirection::IN};
    try {
        (void)orch.submit_next_level_group({}, {input, scalar_args()}, {}, {0, 1}, {{0}, {1}}, {sidecar, {}});
        ADD_FAILURE() << "expected group admission to reject the non-deferred L3";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("deferred Direct MPI"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(l2->last_frame.empty() && l3->last_frame.empty());
    manager.stop();
    ring.shutdown();
}

#if defined(__linux__)
TEST(RemoteEndpoint, FirstFdReceiptGatesStagingPromotionAndCancellation) {
    using Type = remote_l3::FrameType;
    using Ack = remote_l3::StageAck;
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        int32_t ack{0};
        std::vector<Type> sent;
        bool
        try_submit_staging_import(const std::vector<uint8_t> &frame, const std::function<void()> &send_fd) override {
            send_fd();
            return try_submit_staging_frame(frame);
        }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            auto decoded = remote_l3::decode_frame(frame);
            EXPECT_EQ(decoded.header.sequence, 7U);
            sent.push_back(decoded.header.frame_type);
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            EXPECT_EQ(token, 7U);
            return std::exchange(ack, 0);
        }
    };
    enum class Scenario { PREPARE, CANCEL, REJECT };
    for (const auto scenario : {Scenario::PREPARE, Scenario::CANCEL, Scenario::REJECT}) {
        const bool cancel = scenario == Scenario::CANCEL;
        const bool reject = scenario == Scenario::REJECT;
        int sockets[2];
        ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
        Ring ring;
        ring.init(1ULL << 20);
        auto transport = std::make_unique<Transport>();
        auto *raw = transport.get();
        raw->deferred = true;
        raw->progress_polls_before_ready = cancel ? 0 : 2;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2, false, false, true
        );
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0, 6});
        std::vector<uint8_t> storage(8);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 40;
        auto &sidecar = ring.slot_state(slot)->remote_sidecar;
        sidecar.host_directions = {ArgDirection::INOUT};
        sidecar.host_socket = sockets[0];
        sidecar.host_fds = {sockets[0]};
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0, 7, true});
        WorkerEndpointProgress event;
        EXPECT_EQ(endpoint.poll_progress(event), cancel);  // The predecessor may finish first.
        ASSERT_EQ(raw->sent, (std::vector<Type>{Type::TASK_IMPORT_FD}));
        EXPECT_FALSE(endpoint.activate_progress(40));
        if (cancel) endpoint.cancel_staged_progress(40);
        EXPECT_FALSE(endpoint.poll_progress(event));
        raw->ack = static_cast<int32_t>(reject ? Ack::IMPORT_REJECTED : Ack::IMPORTED);
        if (cancel || reject) {
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(event.dispatch.dispatch_id, 7U);
            EXPECT_EQ(raw->sent.size(), 1U);
        } else {
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(raw->sent, (std::vector<Type>{Type::TASK_IMPORT_FD, Type::TASK_STAGE}));
            raw->ack = static_cast<int32_t>(Ack::PREPARED);
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
        }
        std::array<char, 20> key{};
        EXPECT_EQ(recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT), 20);
        EXPECT_EQ(recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT), -1);
        if (cancel) {
            endpoint.control_remote_domain(
                remote_l3::ControlName::RELEASE_HOST_FD, std::vector<uint8_t>(key.begin(), key.end())
            );
            EXPECT_EQ(raw->last_control_name, remote_l3::ControlName::RELEASE_HOST_FD);
        }
        close(sockets[0]);
        close(sockets[1]);
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, HostFdImportRequiresAckAndReusesTheAcceptedIdentity) {
    int sockets[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(8);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
    const auto slot = make_slot(ring, args);
    auto &sidecar = ring.slot_state(slot)->remote_sidecar;
    sidecar.host_directions = {ArgDirection::INOUT};
    sidecar.host_socket = sockets[0];
    sidecar.host_fds = {sockets[0]};  // Stand-in descriptor. The fake peer discards ancillary data.
    class PipelineTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            EXPECT_EQ(remote_l3::decode_frame(frame).header.frame_type, remote_l3::FrameType::TASK_STAGE);
            ++attempts;
            return false;  // Keep the frame local until activation.
        }
        int attempts{0};
    };
    auto *transport = new PipelineTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2, false, false, true
    );
    for (int attempt = 0; attempt < 3; ++attempt) {
        EXPECT_EQ(endpoint.group_host_ready(args, sidecar), attempt == 2);
        transport->next_error_code = attempt == 0 ? 1 : 0;
        WorkerDispatch dispatch{slot, 0};
        dispatch.prepare_only = attempt != 0;
        dispatch.dispatch_id = attempt + 1;
        ring.slot_state(slot)->run_id = 40 + attempt;
        endpoint.submit_progress(&ring, dispatch);
        WorkerEndpointProgress progress;
        if (dispatch.prepare_only) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            // Only the third submission can reuse an acknowledged FD before activation.
            EXPECT_EQ(transport->attempts, attempt == 2 ? 1 : 0);
            ASSERT_TRUE(endpoint.activate_progress(40 + attempt));
        }
        ASSERT_FALSE(endpoint.poll_progress(progress));
        std::array<char, 20> key{};
        auto received = recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT);
        if (attempt < 2) {
            EXPECT_EQ(received, 20);
            EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::IMPORT_HOST_FD);
        } else {
            EXPECT_EQ(received, -1);
            EXPECT_EQ(errno, EAGAIN);
        }
        if (!attempt) {
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(remote_l3::decode_frame(transport->last_frame).header.frame_type, remote_l3::FrameType::CONTROL);
            continue;
        }
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        auto frame = remote_l3::decode_frame(transport->last_frame);
        auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        EXPECT_TRUE(task.args.inline_payload.empty());
        EXPECT_TRUE(task.args.remote_desc[0].desc.flags & remote_l3::HOST_FD);
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    }
    close(sockets[0]);
    close(sockets[1]);
    ring.shutdown();
}
#endif

TEST(RemoteEndpoint, HbgAllowsAnInputSnapshotBeforeAnOverlappingHostWrite) {
    std::vector<uint8_t> storage(18);
    const auto view = staged_tensor(storage);
    for (bool reverse : {false, true}) {
        TaskArgs args;
        const auto input = reverse ? 1 : 0;
        args.add_tensor(
            view, reverse ? TensorArgType::OUTPUT_EXISTING : TensorArgType::INPUT,
            reverse ? TensorTransfer::NONE : TensorTransfer::H2D
        );
        args.add_tensor(
            view, reverse ? TensorArgType::INPUT : TensorArgType::OUTPUT_EXISTING,
            reverse ? TensorTransfer::H2D : TensorTransfer::NONE
        );
        ASSERT_NO_THROW(validate_write_overlaps({args}));
        RemoteTaskArgsSidecar sidecar;
        sidecar.host_directions = {ArgDirection::IN, ArgDirection::OUT};
        if (reverse) std::swap(sidecar.host_directions[0], sidecar.host_directions[1]);
        EXPECT_EQ(remote_l3::plan_host_staging(args, sidecar, false, true, true).size(), 2u);
        EXPECT_THROW(remote_l3::plan_host_staging(args, sidecar, false, false, true), std::invalid_argument);
        args.tag(input) = TensorArgType::OUTPUT_EXISTING;
        EXPECT_THROW(validate_write_overlaps({args}), std::invalid_argument);
        sidecar.host_directions = {ArgDirection::OUT, ArgDirection::OUT};
        EXPECT_THROW(remote_l3::plan_host_staging(args, sidecar, false, true, true), std::invalid_argument);
    }
}

TEST(RemoteEndpoint, RefusedOpenRetiresOnlyAdoptedTokens) {
    using Name = remote_l3::ControlName;
    for (int status : {remote_l3::OPEN_NOT_ADOPTED, remote_l3::OPEN_ADOPTED, 1}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::INPUT, TensorTransfer::H2D);
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->remote_sidecar.host_directions = {ArgDirection::IN};
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        transport->next_error_code = status;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        if (status == 1) {
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, storage.size() - 2);
            EXPECT_EQ(transport->shutdown_calls, 1);
        } else {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            transport->next_error_code = 0;
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(
                transport->last_control_name,
                status == remote_l3::OPEN_ADOPTED ? Name::CLOSE_HOST_STAGE : Name::OPEN_HOST_STAGE
            );
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, 0u);
            EXPECT_EQ(transport->shutdown_calls, 0);
            endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        }
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, StridedHostControlCopiesOnlyElementsAcrossChunkBoundary) {
    using Name = remote_l3::ControlName;
    for (const size_t bytes : {size_t{7}, remote_l3::STAGE_CHUNK_BYTES + 3}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(bytes + 2, 21);
        auto tensor = staged_tensor(storage);
        tensor.shapes[0] = (bytes + 1) / 2;
        tensor.strides[0] = 2;
        TaskArgs args;
        args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->remote_sidecar.host_directions = {ArgDirection::INOUT};
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2, false, true
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        if (bytes > remote_l3::STAGE_CHUNK_BYTES) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            for (auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{3}}) {
                ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                const auto frame = remote_l3::decode_frame(transport->last_frame);
                auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
                ASSERT_EQ(upload.command_bytes.size(), 24 + n);
                EXPECT_EQ(upload.command_bytes[24], 21);
                EXPECT_EQ(upload.command_bytes[25], 0);
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_FALSE(endpoint.poll_progress(progress));
            for (auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{3}}) {
                transport->next_control_result_bytes.assign(n, 42);
                ASSERT_FALSE(endpoint.poll_progress(progress));
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));
            transport->next_control_result_bytes.clear();
        } else {
            auto frame = remote_l3::decode_frame(transport->last_frame);
            auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
            EXPECT_EQ(task.args.inline_payload, (std::vector<uint8_t>{21, 0, 21, 0, 21, 0, 21}));
            transport->next_host_writeback.assign(bytes, 42);
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        auto expected = std::vector<uint8_t>(bytes + 2, 21);
        for (size_t i = 1; i <= bytes; i += 2)
            expected.at(i) = 42;
        EXPECT_EQ(storage, expected);
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, RetainedOrCancelledHostStageDiscardsOutput) {
    for (bool cancel : {false, true}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::OUTPUT_EXISTING, TensorTransfer::H2D);
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        ring.slot_state(slot)->remote_sidecar.host_directions = {ArgDirection::OUT};
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
        ASSERT_FALSE(endpoint.poll_progress(progress));  // output only
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
        transport->next_control_result_bytes.assign(storage.size() - 2, 9);
        ASSERT_FALSE(endpoint.poll_progress(progress));  // READ
        ASSERT_FALSE(endpoint.poll_progress(progress));  // end download
        if (cancel) {
            endpoint.request_peer_cancel(42);
            transport->next_control_result_bytes.clear();
        } else {
            transport->next_control_result_bytes = {1};
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::CLOSE_HOST_STAGE);
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
        EXPECT_EQ(progress.completion.retained_stage_bytes, cancel ? 0U : storage.size() - 2);
        EXPECT_EQ(storage[1], 0);
        ring.shutdown();
    }
}

std::unique_ptr<RemoteL3Transport> chip_transport(const std::shared_ptr<MpiDirectTransportHub> &hub, uint32_t limit) {
    using namespace remote_l3;
    hub->register_route(0, 1, 17, "sim", limit);
    HelloPayload hello;
    hello.session_id = 17;
    hello.worker_id = 0;
    hello.protocol_version = PROTOCOL_VERSION;
    hello.feature_flags = HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (4ULL << HELLO_PIPELINE_DEPTH_SHIFT);
    hello.comm_profile = "sim";
    hello.ready_state = ReadyState::READY;
    hub->deliver(1, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 0, 0}, encode_hello(hello)));
    auto transport = std::make_unique<MpiDirectTransport>(hub, 0, 1.0, 3.0, true);
    transport->expect_hello_ready(true);
    return transport;
}

TEST(RemoteEndpoint, SingleSlotAcceptsLaunchProgressAndSerialWriteback) {
    using namespace remote_l3;
    auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
    RemoteL3Endpoint endpoint(0, 17, "mpi-direct", chip_transport(hub, 1), WorkerEndpointKind::REMOTE_L2);
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(4);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
    for (uint64_t seq : {1, 2}) {
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->remote_sidecar.host_directions = {ArgDirection::INOUT};
        endpoint.submit_progress(&ring, {slot, 0, seq});
        EXPECT_THROW(endpoint.submit_progress(&ring, {slot, 0, seq + 1, true}), std::runtime_error);
        const auto task = hub->poll_outbound(0.0);
        ASSERT_TRUE(task);
        hub->complete_outbound(task->ticket);
        EXPECT_EQ(decode_frame(task->frame).header.sequence, seq);
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({FrameType::TASK_PROGRESS, 17, 0, seq}, {}));
        WorkerEndpointProgress event;
        ASSERT_TRUE(endpoint.poll_progress(event));
        ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);
        EXPECT_EQ(storage[1], seq - 1);
        auto result = encode_completion({seq, 0, "", {4, 0, 0, 0, static_cast<uint8_t>(seq), 7}});
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({FrameType::COMPLETION, 17, 0, seq}, result));
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
        EXPECT_EQ(event.completion.admissible_run_resource_sets, 1U);
        EXPECT_EQ(storage[1], seq);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, OnlyCancelledHeadCanReportLatePreparationOnce) {
    using namespace remote_l3;
    for (uint64_t token : {0, 2, 3, 99}) {
        SCOPED_TRACE(token);
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        RemoteL3Endpoint endpoint(0, 17, "mpi-direct", chip_transport(hub, 3), WorkerEndpointKind::REMOTE_L2);
        Ring ring;
        ring.init(1ULL << 20);
        WorkerEndpointProgress event;
        auto reply = [&](FrameType type, uint64_t seq, const std::vector<uint8_t> &payload) {
            hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, 0, seq}, payload));
        };
        for (uint64_t id : {1, 2, 3}) {
            auto slot = make_slot(ring, scalar_args());
            ring.slot_state(slot)->run_id = id;
            endpoint.submit_progress(&ring, {slot, 0, id, id != 1});
        }
        EXPECT_FALSE(endpoint.poll_progress(event));
        reply(FrameType::TASK_STAGE_ACK, 2, {1});
        reply(FrameType::TASK_STAGE_ACK, 3, {4});
        ASSERT_TRUE(endpoint.poll_progress(event));
        std::vector<uint8_t> payload;
        append_u64(payload, token);
        if (token == 2) {
            endpoint.request_peer_cancel(2);
            EXPECT_FALSE(endpoint.poll_progress(event));
            reply(FrameType::TASK_PROGRESS, 1, payload);
            reply(FrameType::TASK_STAGE_ACK, 2, {3});
            EXPECT_FALSE(endpoint.poll_progress(event));
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
        }
        reply(FrameType::TASK_PROGRESS, 1, payload);
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_TRUE(event.completion.execution_unconfirmed);
        ring.shutdown();
    }
}

class StagedMpiRoute : public testing::Test {
protected:
    std::shared_ptr<MpiDirectTransportHub> hub =
        std::make_shared<MpiDirectTransportHub>(remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES);
    RemoteL3Endpoint endpoint{0, 17, "mpi-direct", chip_transport(hub, 3), WorkerEndpointKind::REMOTE_L2};
    Ring ring;
    WorkerEndpointProgress event;
    void SetUp() override { ring.init(1ULL << 20); }
    void TearDown() override { ring.shutdown(); }
    void submit(uint64_t id) {
        auto slot = make_slot(ring, scalar_args());
        ring.slot_state(slot)->run_id = id;
        endpoint.submit_progress(&ring, {slot, 0, id, id != 1});
    }
    void sent(remote_l3::FrameType type, uint64_t seq) {
        auto frame = hub->poll_outbound(0.0);
        ASSERT_TRUE(frame);
        auto header = remote_l3::decode_frame(frame->frame).header;
        EXPECT_EQ(header.frame_type, type);
        EXPECT_EQ(header.sequence, seq);
        hub->complete_outbound(frame->ticket);
    }
    void reply(remote_l3::FrameType type, uint64_t seq, const std::vector<uint8_t> &payload) {
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, remote_l3::encode_frame({type, 17, 0, seq}, payload));
    }
};

TEST_F(StagedMpiRoute, OversizedGroupMemberDoesNotInterruptInFlightTask) {
    using namespace remote_l3;
    submit(1);
    sent(FrameType::TASK, 1);
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);

    const auto slot = make_slot(ring, scalar_args());
    auto &group = *ring.slot_state(slot);
    group.run_id = 2;
    group.is_group_ = true;
    group.task_args_list = {scalar_args(), TaskArgs{}};
    group.remote_sidecars.resize(2);
    for (uint32_t i = 0; i <= MAX_SCALARS; ++i)
        group.task_args_list[1].add_scalar(i);
    const auto credits = endpoint.available_staging_transport();
    ASSERT_GT(credits, 0U);
    EXPECT_THROW(endpoint.submit_progress(&ring, {slot, 1, 2, true}), TaskPublicationRefused);
    EXPECT_EQ(endpoint.available_staging_transport(), credits);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(hub->poll_outbound(0.0));

    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 1U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);

    // The refused member never consumed a command sequence or closed the route.
    const auto next = make_slot(ring, scalar_args());
    ring.slot_state(next)->run_id = 3;
    endpoint.submit_progress(&ring, {next, 0, 3});
    sent(FrameType::TASK, 2);
    reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
}

TEST_F(StagedMpiRoute, RejectsPromotionArrivingAfterCancellationReceipt) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {3});
    std::vector<uint8_t> payload;
    append_u64(payload, 2);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

TEST_F(StagedMpiRoute, RejectsPromotionArrivingBeforeValidation) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    std::vector<uint8_t> payload;
    append_u64(payload, 2);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

TEST_F(StagedMpiRoute, ActiveCancellationGetsFirstReturnedSendCredit) {
    using namespace remote_l3;
    submit(1);
    const auto slot = make_slot(ring, scalar_args());
    ring.slot_state(slot)->run_id = 1;
    endpoint.submit_progress(&ring, {slot, 0, 2, true});
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::PREPARED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_FALSE(endpoint.activate_dispatch(1, 2));
    sent(FrameType::TASK_LAUNCH, 2);

    hub->register_route(1, 2, 17, "sim");
    MpiDirectTransport other(hub, 1, 1.0, 3.0);
    other.submit_frame(encode_frame({FrameType::TASK, 17, 1, 1}, std::vector<uint8_t>(MAX_FRAME_PAYLOAD_BYTES)));
    const auto blocked = hub->poll_outbound(0.0);
    ASSERT_TRUE(blocked);
    endpoint.request_peer_cancel(1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(hub->poll_outbound(0.0));
    hub->complete_outbound(blocked->ticket);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::PEER_CANCEL, 1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 2);
    reply(FrameType::COMPLETION, 1, encode_completion({1, 108, "cancelled", {}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 1U);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::CANCELLED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 2U);
    EXPECT_FALSE(hub->poll_outbound(0.0));
}

TEST_F(StagedMpiRoute, RetiresCancelledHeadBeforeStagingNextSuccessor) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(2);
    submit(3);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 2);
    ASSERT_FALSE(hub->poll_outbound(0.0));
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);
    ASSERT_FALSE(hub->poll_outbound(0.0));
    reply(FrameType::TASK_STAGE_ACK, 2, {3});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 2U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_STAGE, 3);
    reply(FrameType::TASK_STAGE_ACK, 3, {1});
    std::vector<uint8_t> payload;
    append_u64(payload, 3);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.preparation_disposition, MailboxPreparationDisposition::VALIDATED_ONLY);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.preparation_disposition, MailboxPreparationDisposition::NATIVE_PREPARED);
    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
    ASSERT_TRUE(endpoint.activate_progress(3));
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_ACTIVATE, 2);
    reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
}

TEST_F(StagedMpiRoute, UnpostedActivationCannotOwnALatePromotion) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    submit(3);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    sent(FrameType::TASK_STAGE, 3);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    reply(FrameType::TASK_STAGE_ACK, 3, {1});
    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);

    // Another route owns the entire send budget when ACTIVATE gets its sequence.
    hub->register_route(1, 2, 17, "sim");
    MpiDirectTransport other(hub, 1, 1.0, 3.0);
    ASSERT_TRUE(other.try_submit_progress_frame(
        encode_frame({FrameType::TASK, 17, 1, 1}, std::vector<uint8_t>(MAX_FRAME_PAYLOAD_BYTES))
    ));
    ASSERT_TRUE(endpoint.activate_progress(2));
    EXPECT_FALSE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(3);
    sent(FrameType::TASK, 1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 3);
    sent(FrameType::TASK_ACTIVATE, 2);
    std::vector<uint8_t> payload;
    append_u64(payload, 3);
    reply(FrameType::TASK_PROGRESS, 2, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

TEST(RemoteEndpoint, ConcurrentEndpointsKeepIndependentCalendarBuckets) {
    Ring ring;
    ring.init(1ULL << 20);
    const std::array<uint64_t, 2> buckets{0, UINT64_MAX};
    std::array<std::unique_ptr<RemoteL3Endpoint>, 2> endpoints;
    std::array<FakeRemoteTransport *, 2> transports{};
    CallConfig config;
    for (size_t i = 0; i < endpoints.size(); ++i) {
        auto transport = std::make_unique<FakeRemoteTransport>();
        transports[i] = transport.get();
        endpoints[i] = std::make_unique<RemoteL3Endpoint>(i, 99, "fake", std::move(transport));
        WorkerDispatch dispatch;
        dispatch.task_slot = make_slot(ring, scalar_args());
        dispatch.dispatch_id = i + 1;
        config.set_outer_calendar_hash(buckets[i]);
        ring.slot_state(dispatch.task_slot)->config = config;
        endpoints[i]->submit_progress(&ring, dispatch);
    }
    config.clear_outer_calendar_hash();
    for (size_t i : {1, 0}) {
        const auto frame = remote_l3::decode_frame(transports[i]->last_frame);
        const auto payload = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        EXPECT_TRUE(payload.config.outer_calendar_hash_set());
        EXPECT_EQ(payload.config.outer_calendar_hash, buckets[i]);
        WorkerEndpointProgress progress;
        ASSERT_TRUE(endpoints[i]->poll_progress(progress));
        EXPECT_EQ(progress.dispatch.dispatch_id, i + 1);
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    }
    ring.shutdown();
}

class MpiHostStaging : public testing::TestWithParam<WorkerEndpointKind> {};

TEST_P(MpiHostStaging, StagesHostInputAndValidatesWritebackBeforeCompletion) {
    const auto kind = GetParam();
    for (const bool staged : {false, true}) {
        for (const bool valid_reply : {true, false}) {
            Ring ring;
            ring.init(1ULL << 20);
            const uint32_t bytes = staged ? remote_l3::STAGE_CHUNK_BYTES + 4 : remote_l3::MAX_INLINE_PAYLOAD_BYTES;
            std::vector<uint8_t> storage(bytes + 2, 0);
            auto ref = staged_tensor(storage);
            TaskArgs args;
            const bool is_l3 = kind == WorkerEndpointKind::REMOTE_L3;
            args.add_tensor(ref, TensorArgType::INOUT, is_l3 ? TensorTransfer::NONE : TensorTransfer::H2D);
            TaskSlot slot = make_slot(ring, args);
            if (kind == WorkerEndpointKind::REMOTE_L2) {
                ring.slot_state(slot)->remote_sidecar.host_directions = {ArgDirection::INOUT};
            }

            auto *transport = new FakeRemoteTransport();
            transport->progress_polls_before_ready = 1;
            transport->deferred = staged;
            if (!staged) transport->next_host_writeback.assign(valid_reply ? bytes : bytes - 1, 9);
            RemoteL3Endpoint endpoint(
                3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), kind,
                kind == WorkerEndpointKind::REMOTE_L3
            );
            storage[1] = 4;
            storage[bytes] = 7;
            const auto original = storage;
            WorkerDispatch dispatch;
            dispatch.task_slot = slot;
            endpoint.submit_progress(&ring, dispatch);

            WorkerEndpointProgress progress;
            if (staged) {
                using Name = remote_l3::ControlName;
                ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN in flight
                ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
                for (const auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{4}}) {
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                    const auto frame = remote_l3::decode_frame(transport->last_frame);
                    const auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
                    ASSERT_EQ(upload.command_bytes.size(), 24 + n);
                    EXPECT_EQ(upload.command_bytes[n == 4 ? 27 : 24], n == 4 ? 7 : 4);
                }
                ASSERT_FALSE(endpoint.poll_progress(progress));  // all inputs staged
                ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
                const auto frame = remote_l3::decode_frame(transport->last_frame);
                const auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
                EXPECT_TRUE(task.args.inline_payload.empty());
                EXPECT_TRUE(task.args.remote_desc[0].desc.flags & remote_l3::HOST_STAGED);
                for (const auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{4}}) {
                    transport->next_control_result_bytes.assign(n == 4 && !valid_reply ? 3 : n, 9);
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::READ_HOST_STAGE);
                    EXPECT_EQ(storage, original);
                }
                transport->next_control_result_bytes.clear();
                if (valid_reply) ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_TRUE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
                EXPECT_EQ(
                    progress.completion.outcome, valid_reply ? EndpointOutcome::SUCCESS : EndpointOutcome::TASK_FAILURE
                );
                auto expected = original;
                if (valid_reply) std::fill(expected.begin() + 1, expected.end() - 1, 9);
                EXPECT_EQ(storage, expected);
                ring.shutdown();
                continue;
            }
            auto frame = remote_l3::decode_frame(transport->last_frame);
            auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
            EXPECT_EQ(task.args.inline_payload, (std::vector<uint8_t>(original.begin() + 1, original.end() - 1)));
            EXPECT_EQ(task.args.tensors[0].buffer.backend_kind, static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR));
            const uint64_t expected_flags = is_l3 ? (1u | (1u << 1) | (2u << 4)) : 1u;
            EXPECT_EQ(task.args.remote_desc[0].desc.flags, expected_flags);
            EXPECT_EQ(task.args.tensors[0].byte_offset, 0u);

            EXPECT_FALSE(endpoint.poll_progress(progress));
            EXPECT_EQ(storage, original);
            ASSERT_TRUE(endpoint.poll_progress(progress));
            if (valid_reply) {
                EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
                auto expected = original;
                std::fill(expected.begin() + 1, expected.end() - 1, 9);
                EXPECT_EQ(storage, expected);
            } else {
                EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
                EXPECT_EQ(storage, original);
            }
            ring.shutdown();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    DirectMpi, MpiHostStaging, testing::Values(WorkerEndpointKind::REMOTE_L2, WorkerEndpointKind::REMOTE_L3)
);

TEST(RemoteEndpoint, CancelAddressesOnlyItsOutstandingTaskAndDoesNotCompleteIt) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    endpoint.submit_progress(&ring, dispatch);
    auto task = remote_l3::decode_frame(transport->last_frame);
    endpoint.request_peer_cancel(39);
    EXPECT_TRUE(transport->cancellations.empty());
    endpoint.request_peer_cancel(40);
    endpoint.request_peer_cancel(40);
    ASSERT_EQ(transport->cancellations.size(), 1u);
    auto cancel = transport->cancellations.front();
    EXPECT_EQ(cancel.frame_type, remote_l3::FrameType::CANCEL_TASK);
    EXPECT_EQ(cancel.sequence, task.header.sequence);
    EXPECT_EQ(cancel.session_id, 99u);
    EXPECT_EQ(cancel.worker_id, 3);
    WorkerEndpointProgress progress;
    EXPECT_FALSE(endpoint.poll_progress(progress));
    EXPECT_TRUE(endpoint.poll_progress(progress));
    endpoint.request_peer_cancel(40);
    EXPECT_EQ(transport->cancellations.size(), 1u);
    ring.shutdown();
}

TEST(RemoteEndpoint, StagingCapacityPrecedesWritebackAndRequiresAValidCompletion) {
    uint32_t sets = 0;
    auto payload = remote_l3::encode_completion({7, 0, "", {3, 0, 0, 0, 42}});
    const auto reply = remote_l3::decode_completion(payload.data(), payload.size(), 7, 1, &sets);
    EXPECT_EQ(sets, 3U);
    EXPECT_EQ(reply.host_writeback, std::vector<uint8_t>({42}));
    EXPECT_THROW(remote_l3::decode_completion(payload.data(), payload.size(), 8, 1, &sets), std::runtime_error);
    payload.pop_back();
    EXPECT_THROW(remote_l3::decode_completion(payload.data(), payload.size(), 7, 1, &sets), std::runtime_error);
    EXPECT_EQ(sets, 3U);
}

TEST(RemoteEndpoint, PerCardCapacityAndLaunchFlowThroughWorker) {
    using namespace remote_l3;
    // The third run loses the route after early launch, before either completion.
    for (const int first : {0, 1, -1}) {
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        Worker worker(3, 1ULL << 20);
        worker.configure_pipeline_depth(8);
        for (int id : {0, 1}) {
            hub->register_route(id, id + 1, 17, "sim", 8);
            HelloPayload hello;
            hello.session_id = 17;
            hello.worker_id = id;
            hello.protocol_version = PROTOCOL_VERSION;
            hello.feature_flags =
                HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (8ULL << HELLO_PIPELINE_DEPTH_SHIFT);
            hello.comm_profile = "sim";
            hello.ready_state = ReadyState::READY;
            hub->deliver(
                id + 1, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, id, 0}, encode_hello(hello))
            );
            worker.add_remote_l3_mpi(id, 17, "sim", hub, 1.0, 3.0, 2);
        }
        worker.init();
        auto &orch = worker.get_orchestrator();
        CallableIdentity callable;
        callable.digest.fill(53);
        auto receive = [&] {
            auto request = hub->poll_outbound(2.0);
            if (!request) throw std::runtime_error("missing MPI dispatch");
            hub->complete_outbound(request->ticket);
            return decode_frame(request->frame).header;
        };
        auto reply = [&](int id, FrameType type, uint64_t sequence, std::vector<uint8_t> payload) {
            hub->deliver(id + 1, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, id, sequence}, payload));
        };
        const auto a = orch.begin_run();
        for (int id : {0, 1})
            orch.submit_next_level(callable, scalar_args(), {}, id);
        orch.close_run_submission(a);
        for (int i = 0; i < 2; ++i) {
            auto header = receive();
            ASSERT_EQ(header.frame_type, FrameType::TASK);
            reply(header.worker_id, FrameType::TASK_PROGRESS, header.sequence, {});
        }
        const auto b = orch.begin_run();
        orch.submit_next_level(callable, scalar_args(), {}, 0);
        orch.close_run_submission(b);
        const auto staged = receive();
        ASSERT_EQ(staged.frame_type, FrameType::TASK_STAGE);
        reply(0, FrameType::TASK_STAGE_ACK, staged.sequence, {1});
        std::vector<uint8_t> token(8);
        for (size_t i = 0; i < 8; ++i)
            token[i] = static_cast<uint8_t>(staged.sequence >> (8 * i));
        reply(0, FrameType::TASK_PROGRESS, 1, token);
        auto launch = receive();
        ASSERT_EQ(launch.frame_type, FrameType::TASK_LAUNCH);
        EXPECT_EQ(launch.sequence, staged.sequence);
        if (first < 0) {
            hub->fail("route lost after launch");
            for (auto run : {a, b}) {
                EXPECT_THROW(orch.wait_run_for(run, 2.0), ParentCancelCleanupFailed);
                EXPECT_FALSE(orch.run_done(run));
                EXPECT_THROW(orch.release_run(run), std::logic_error);
            }
            worker.close();
            continue;
        }
        for (int id : {first, 1 - first}) {
            reply(
                id, FrameType::COMPLETION, 1, encode_completion({1, 0, "", {static_cast<uint8_t>(id ? 3 : 1), 0, 0, 0}})
            );
        }
        ASSERT_TRUE(orch.wait_run_for(a, 2.0));
        EXPECT_EQ(orch.admissible_depth(), 1U);
        EXPECT_FALSE(orch.run_done(b));
        auto activate = receive();
        ASSERT_EQ(activate.frame_type, FrameType::TASK_ACTIVATE);
        reply(0, FrameType::COMPLETION, activate.sequence, encode_completion({activate.sequence, 0, "", {6, 0, 0, 0}}));
        ASSERT_TRUE(orch.wait_run_for(b, 2.0));
        EXPECT_EQ(orch.admissible_depth(), 3U);
        orch.release_run(a);
        orch.release_run(b);
        worker.close();
    }
}

TEST(RemoteEndpoint, CancelHeldRunRetainsStagingCreditUntilRemoteAcknowledgement) {
    using Type = remote_l3::FrameType;
    using Ack = remote_l3::StageAck;
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        std::vector<Type> sent;
        int32_t ack{0};
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            sent.push_back(remote_l3::decode_frame(frame).header.frame_type);
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            EXPECT_EQ(token, 1U);
            return std::exchange(ack, 0);
        }
    };
    Ring ring;
    ring.init(1ULL << 20);
    auto transport = std::make_unique<Transport>();
    auto *raw = transport.get();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 1;
    dispatch.prepare_only = true;
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    endpoint.submit_progress(&ring, dispatch);
    WorkerEndpointProgress event;
    EXPECT_FALSE(endpoint.poll_progress(event));
    raw->ack = static_cast<int32_t>(Ack::PREPARED);
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
    endpoint.cancel_staged_progress(40);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(endpoint.activate_progress(40));
    EXPECT_EQ(endpoint.available_staging_transport(), 0U);
    EXPECT_EQ(raw->sent, (std::vector<Type>{Type::TASK_STAGE, Type::TASK_CANCEL}));
    raw->ack = static_cast<int32_t>(Ack::CANCELLED);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.kind, WorkerProgressKind::COMPLETED);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_FALSE(event.completion.execution_unconfirmed);
    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    ring.shutdown();
}

TEST(RemoteEndpoint, NestedRunStagesByDispatchAndDrainsInOrder) {
    using namespace remote_l3;
    struct Parent final : SchedulerTransportProgress {
        bool has_parent_route() const noexcept override { return true; }
        void scheduler_started() noexcept override {}
        void scheduler_stopped() noexcept override {}
        void poll() noexcept override {}
        void post() noexcept override {}
    };
    enum class Outcome { SUCCESS, CANCEL_BEFORE_LAUNCH, DISCONNECT, PARENT_CANCEL, PEER_FAILURE };
    for (auto outcome :
         {Outcome::SUCCESS, Outcome::CANCEL_BEFORE_LAUNCH, Outcome::DISCONNECT, Outcome::PARENT_CANCEL,
          Outcome::PEER_FAILURE}) {
        SCOPED_TRACE(static_cast<int>(outcome));
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        Worker worker(3, 1ULL << 20);
        worker.set_transport_progress(std::make_shared<Parent>());
        worker.configure_pipeline_depth(3);
        hub->register_route(0, 2, 17, "sim", 3);
        HelloPayload hello;
        hello.session_id = 17;
        hello.worker_id = 0;
        hello.protocol_version = PROTOCOL_VERSION;
        hello.feature_flags =
            HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (3ULL << HELLO_PIPELINE_DEPTH_SHIFT);
        hello.comm_profile = "sim";
        hello.ready_state = ReadyState::READY;
        hub->deliver(2, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 0, 0}, encode_hello(hello)));
        worker.add_remote_l3_mpi(0, 17, "sim", hub, 1.0, 3.0, 2);
        auto peer = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        if (outcome == Outcome::PEER_FAILURE) {
            peer->register_route(1, 3, 17, "sim", 3);
            hello.worker_id = 1;
            peer->deliver(3, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 1, 0}, encode_hello(hello)));
            worker.add_remote_l3_mpi(1, 17, "sim", peer, 1.0, 3.0, 2);
        }
        worker.init();
        auto &orch = worker.get_orchestrator();
        CallableIdentity callable;
        callable.digest.fill(53);
        auto receive = [&](FrameType type, uint64_t sequence) {
            auto request = hub->poll_outbound(2.0);
            if (!request)
                throw std::runtime_error(
                    "missing MPI frame " + std::to_string(static_cast<int>(type)) + " token " + std::to_string(sequence)
                );
            hub->complete_outbound(request->ticket);
            const auto frame = decode_frame(request->frame);
            EXPECT_EQ(frame.header.frame_type, type);
            EXPECT_EQ(frame.header.sequence, sequence);
            if (type == FrameType::TASK_ACTIVATE) {
                ASSERT_EQ(frame.payload.size(), 8U);
                EXPECT_EQ(frame.payload.front(), sequence);
            }
        };
        auto reply = [&](FrameType type, uint64_t sequence, std::vector<uint8_t> payload) {
            hub->deliver(2, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, 0, sequence}, payload));
        };
        const auto run = orch.begin_run();
        const bool cancelling = outcome != Outcome::SUCCESS && outcome != Outcome::DISCONNECT;
        std::shared_ptr<TaskCompletion> tasks[4];
        std::vector<uint8_t> output(4, 7);
        for (int i = 0; i < 4; ++i) {
            tasks[i] = std::make_shared<TaskCompletion>();
            if (i == 0 && cancelling) {
                TaskArgs args;
                args.add_tensor(staged_tensor(output), TensorArgType::OUTPUT_EXISTING, TensorTransfer::H2D);
                RemoteTaskArgsSidecar sidecar;
                sidecar.tensors.resize(1);
                sidecar.host_directions = {ArgDirection::OUT};
                orch.submit_next_level(callable, args, {}, 0, {0}, sidecar, tasks[i]);
            } else {
                const int worker_id = i == 3 && outcome == Outcome::PEER_FAILURE ? 1 : 0;
                orch.submit_next_level(callable, scalar_args(), {}, worker_id, {}, {}, tasks[i]);
            }
        }
        orch.close_run_submission(run);
        receive(FrameType::TASK, 1);
        receive(FrameType::TASK_STAGE, 2);
        receive(FrameType::TASK_STAGE, 3);
        reply(FrameType::TASK_STAGE_ACK, 3, {4});
        reply(FrameType::TASK_STAGE_ACK, 2, {2});
        if (outcome != Outcome::CANCEL_BEFORE_LAUNCH) {
            reply(FrameType::TASK_PROGRESS, 1, {});
            receive(FrameType::TASK_LAUNCH, 2);
        }
        if (cancelling) {
            if (outcome != Outcome::PEER_FAILURE) {
                orch.request_parent_cancel(run);
            } else {
                const auto other = peer->poll_outbound(2.0);
                ASSERT_TRUE(other);
                ASSERT_EQ(decode_frame(other->frame).header.frame_type, FrameType::TASK);
                peer->complete_outbound(other->ticket);
                peer->deliver(
                    3, MpiDirectTag::COMMAND_REPLY,
                    encode_frame({FrameType::COMPLETION, 17, 1, 1}, encode_completion({1, 1, "failed", {}}))
                );
            }
            // The launched successor waits on the active task's device event.
            receive(FrameType::PEER_CANCEL, 1);
            receive(FrameType::TASK_CANCEL, 2);
            receive(FrameType::TASK_CANCEL, 3);
            reply(FrameType::TASK_STAGE_ACK, 3, {static_cast<uint8_t>(StageAck::CANCELLED)});
            reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0, 42, 42}}));
            EXPECT_THROW(tasks[0]->wait(2.0), std::runtime_error);
            EXPECT_THROW(tasks[2]->wait(2.0), std::runtime_error);
            EXPECT_EQ(output, std::vector<uint8_t>(4, 7));
            EXPECT_FALSE(tasks[1]->done());
            EXPECT_FALSE(orch.run_done(run));
            reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::CANCELLED)});
            EXPECT_THROW(tasks[1]->wait(2.0), std::runtime_error);
            EXPECT_THROW(orch.wait_run_for(run, 2.0), std::runtime_error);
            orch.release_run(run);
            const auto next = orch.begin_run();
            orch.submit_next_level(callable, scalar_args(), {}, 0);
            orch.close_run_submission(next);
            receive(FrameType::TASK, 2);
            reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
            ASSERT_TRUE(orch.wait_run_for(next, 2.0));
            orch.release_run(next);
        } else if (outcome == Outcome::DISCONNECT) {
            hub->fail("lost after early launch");
            EXPECT_THROW(orch.wait_run_for(run, 2.0), ParentCancelCleanupFailed);
            EXPECT_THROW(orch.release_run(run), std::logic_error);
        } else {
            // Token 4 reuses the low lane before token 3 is activated.
            for (uint64_t seq = 1; seq <= 3; ++seq) {
                reply(FrameType::COMPLETION, seq, encode_completion({seq, 0, "", {3, 0, 0, 0}}));
                receive(FrameType::TASK_ACTIVATE, seq + 1);
                if (seq == 3) break;
                receive(FrameType::TASK_PREPARE, seq + 2);
                if (seq == 1) {
                    receive(FrameType::TASK_STAGE, 4);
                    reply(FrameType::TASK_STAGE_ACK, 4, {4});
                }
                reply(FrameType::TASK_PROGRESS, seq + 1, {});
                reply(FrameType::TASK_STAGE_ACK, seq + 2, {2});
                receive(FrameType::TASK_LAUNCH, seq + 2);
            }
            reply(FrameType::COMPLETION, 4, encode_completion({4, 0, "", {3, 0, 0, 0}}));
            ASSERT_TRUE(orch.wait_run_for(run, 2.0));
            orch.release_run(run);
        }
        worker.close();
    }
}

TEST(RemoteEndpoint, StagingCreditIsReturnedAfterActivationHandoff) {
    class StagingTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
    };

    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 1;
    dispatch.prepare_only = true;
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<StagingTransport>(), WorkerEndpointKind::REMOTE_L2);

    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    endpoint.submit_progress(&ring, dispatch);
    EXPECT_EQ(endpoint.available_staging_transport(), 0U);
    EXPECT_GT(endpoint.available_request_transport(), 0U);
    EXPECT_TRUE(endpoint.activate_progress(40));
    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    ring.shutdown();
}

TEST(RemoteEndpoint, FailedProgressTerminatesStagedDispatchWithOriginalError) {
    class FailedTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override {
            throw std::runtime_error("front route failed");
        }
    };
    Ring ring;
    ring.init(1ULL << 20);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<FailedTransport>(), WorkerEndpointKind::REMOTE_L2);
    WorkerDispatch dispatch{};
    for (uint64_t id : {1, 2}) {
        dispatch.task_slot = make_slot(ring, scalar_args());
        dispatch.dispatch_id = id;
        dispatch.prepare_only = id == 2;
        ring.slot_state(dispatch.task_slot)->run_id = id;
        endpoint.submit_progress(&ring, dispatch);
    }
    for (uint64_t id : {1, 2}) {
        WorkerEndpointProgress progress;
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.dispatch.dispatch_id, id);
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_NE(progress.completion.error_message.find("front route failed"), std::string::npos);
        EXPECT_EQ(progress.completion.execution_unconfirmed, id == 1);  // The second task never left the host.
        EXPECT_FALSE(endpoint.activate_progress(2));
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, SingleSlotRouteLossProtectsOnlyDispatchedTasks) {
    class Transport final : public FakeRemoteTransport {
    public:
        bool sent{false};
        bool supports_deferred_progress() const override { return true; }
        bool try_submit_progress_frame(const std::vector<uint8_t> &) override { return sent; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override {
            throw std::runtime_error("completion lost");
        }
    };
    for (bool stop : {false, true}) {
        for (bool sent : {false, true}) {
            Ring ring;
            ring.init(1ULL << 20);
            auto transport = std::make_unique<Transport>();
            transport->sent = sent;
            RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
            WorkerDispatch dispatch{};
            dispatch.task_slot = make_slot(ring, scalar_args());
            endpoint.submit_progress(&ring, dispatch);
            WorkerEndpointProgress event;
            if (!stop && !sent) EXPECT_FALSE(endpoint.poll_progress(event));
            if (stop || !sent) endpoint.request_progress_stop();
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
            EXPECT_EQ(event.completion.execution_unconfirmed, sent);
            EXPECT_FALSE(endpoint.poll_progress(event));
            ring.shutdown();
        }
    }
}

TEST(RemoteEndpoint, NestedWritableHostViewsMustBeDisjoint) {
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
    };
    Ring ring;
    ring.init(1ULL << 20);
    WorkerThread lane;
    lane.start(
        &ring, [](WorkerCompletion) {}, [](WorkerDispatch) {},
        std::make_unique<RemoteL3Endpoint>(3, 99, "fake", std::make_unique<Transport>(), WorkerEndpointKind::REMOTE_L2)
    );
    std::vector<uint8_t> storage(32);
    auto slot = [&](uint64_t offset, TensorArgType type) {
        auto ref = staged_tensor(storage);
        ref.byte_offset = offset;
        ref.shapes[0] = 8;
        TaskArgs args;
        args.add_tensor(ref, type, TensorTransfer::H2D);
        const auto id = make_slot(ring, args);
        ring.slot_state(id)->run_id = 40;
        ring.slot_state(id)->remote_sidecar.host_directions = {
            type == TensorArgType::INPUT ? ArgDirection::IN : ArgDirection::OUT
        };
        return id;
    };
    lane.dispatch({slot(0, TensorArgType::OUTPUT_EXISTING)});
    EXPECT_FALSE(lane.can_stage_in_run(*ring.slot_state(slot(7, TensorArgType::INPUT)), 2));
    EXPECT_TRUE(lane.can_stage_in_run(*ring.slot_state(slot(8, TensorArgType::INPUT)), 2));
    lane.stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, NestedPreparationRequiresPredecessorLaunch) {
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            EXPECT_EQ(remote_l3::decode_frame(frame).header.frame_type, remote_l3::FrameType::TASK_STAGE);
            return true;
        }
        int32_t poll_staging_reply(uint64_t) override { return 2; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override { return false; }
    };
    Ring ring;
    ring.init(1ULL << 20);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<Transport>(), WorkerEndpointKind::REMOTE_L2);
    for (uint64_t id : {1, 2}) {
        WorkerDispatch dispatch{};
        dispatch.task_slot = make_slot(ring, scalar_args());
        dispatch.dispatch_id = id;
        dispatch.prepare_only = id == 2;
        ring.slot_state(dispatch.task_slot)->run_id = 40;
        endpoint.submit_progress(&ring, dispatch);
    }
    WorkerEndpointProgress event;
    EXPECT_FALSE(endpoint.poll_progress(event));
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
    EXPECT_FALSE(endpoint.activate_dispatch(40, 2));
    endpoint.request_progress_stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, RouteLossNeverConfirmsEarlyLaunchedSuccessor) {
    using Type = remote_l3::FrameType;
    class Transport final : public FakeRemoteTransport {
    public:
        bool launched{false};
        uint32_t task_pipeline_depth() const override { return 3; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            if (remote_l3::decode_frame(frame).header.frame_type == Type::TASK_LAUNCH) launched = true;
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            if (token == 2) return 2;
            if (launched) throw std::runtime_error("staging receipt timed out");
            return 0;
        }
        bool poll_progress_reply(Type, uint64_t, std::vector<uint8_t> &) override { return false; }
    };
    for (const auto failure : {"receipt", "stop", "submission"}) {
        Ring ring;
        ring.init(1ULL << 20);
        auto transport = std::make_unique<Transport>();
        auto *raw = transport.get();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
        WorkerDispatch dispatch{};
        for (uint64_t id : {1, 2, 3}) {
            dispatch.task_slot = make_slot(ring, scalar_args());
            dispatch.dispatch_id = id;
            dispatch.prepare_only = id > 1;
            ring.slot_state(dispatch.task_slot)->run_id = id;
            endpoint.submit_progress(&ring, dispatch);
        }
        WorkerEndpointProgress event;
        EXPECT_FALSE(endpoint.poll_progress(event));
        ASSERT_TRUE(endpoint.poll_progress(event));
        ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
        EXPECT_FALSE(endpoint.activate_progress(2));
        ASSERT_TRUE(raw->launched);
        if (std::string(failure) == "stop") endpoint.request_progress_stop();
        if (std::string(failure) == "submission") EXPECT_TRUE(endpoint.report_submission_error(dispatch, "failed"));
        for (int i = 0; i < 3; ++i) {
            WorkerEndpointProgress lost;
            ASSERT_TRUE(endpoint.poll_progress(lost));
            EXPECT_TRUE(lost.completion.execution_unconfirmed);
            EXPECT_EQ(lost.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        }
        EXPECT_FALSE(endpoint.poll_progress(event));
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, CancelAfterProgressStopIsIgnored) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    endpoint.submit_progress(&ring, dispatch);
    endpoint.request_progress_stop();
    endpoint.request_peer_cancel(40);
    EXPECT_TRUE(transport->cancellations.empty());
    ring.shutdown();
}

TEST(RemoteEndpoint, ProgressStopReleasesWaitingControl) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    endpoint.submit_progress(&ring, dispatch);

    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    auto control = std::async(std::launch::async, [&] {
        endpoint.control_prepare(digest.data());
    });
    EXPECT_EQ(control.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    endpoint.request_progress_stop();
    ASSERT_EQ(control.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
    EXPECT_THROW(control.get(), std::runtime_error);
    ring.shutdown();
}

TEST(RemoteEndpoint, IdleProgressStopDefersTransportShutdownUntilLifecycleFrame) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    endpoint.request_progress_stop();
    EXPECT_EQ(transport->shutdown_calls, 0);

    endpoint.shutdown_child();
    ASSERT_FALSE(transport->last_frame.empty());
    EXPECT_EQ(remote_l3::decode_frame(transport->last_frame).header.frame_type, remote_l3::FrameType::SHUTDOWN);
    EXPECT_EQ(transport->shutdown_calls, 1);
}

TEST(RemoteEndpoint, RemoteTaskErrorMapsToTaskFailure) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    transport->next_error_code = 1;
    transport->next_error_message = "remote orch failed";
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    endpoint.submit_progress(&ring, dispatch);

    WorkerEndpointProgress progress;
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_EQ(progress.completion.error_message, "remote orch failed");
    ring.shutdown();
}

TEST(RemoteEndpoint, ControlPrepareUsesTypedPrepareCallableFrame) {
    for (const auto kind : {WorkerEndpointKind::REMOTE_L3, WorkerEndpointKind::REMOTE_L2}) {
        auto *transport = new FakeRemoteTransport();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), kind);
        std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
        digest.fill(0x7B);

        endpoint.control_prepare(digest.data());

        EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::PREPARE_CALLABLE);
        EXPECT_EQ(
            transport->last_target_registry, kind == WorkerEndpointKind::REMOTE_L2 ?
                                                 remote_l3::RemoteRegistryTarget::REMOTE_CHIP_WORKER :
                                                 remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER
        );
        EXPECT_EQ(
            transport->last_callable_kind,
            kind == WorkerEndpointKind::REMOTE_L2 ? CallableKind::CHIP_CALLABLE : CallableKind::PYTHON_IMPORT
        );
    }
}

TEST(RemoteEndpoint, RemoteRegisterPrepareCarriesRequestedRegistryTarget) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    digest.fill(0x7B);
    std::vector<uint8_t> payload{'x'};

    endpoint.control_remote_prepare_register(
        remote_l3::RemoteRegistryTarget::INNER_L3_WORKER, CallableKind::CHIP_CALLABLE, digest.data(), payload.data(),
        payload.size()
    );

    EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::PREPARE_REGISTER_CALLABLE);
    EXPECT_EQ(transport->last_target_registry, remote_l3::RemoteRegistryTarget::INNER_L3_WORKER);
    EXPECT_EQ(transport->last_callable_kind, CallableKind::CHIP_CALLABLE);
}

TEST(RemoteEndpoint, RemoteMallocAcceptsValidOwnerHandle) {
    auto *transport = new FakeRemoteTransport();
    transport->next_control_result_bytes =
        malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    RemoteBufferHandle handle = endpoint.control_remote_malloc(64);

    EXPECT_EQ(handle.worker_id, 3);
    EXPECT_EQ(handle.owner_worker_id, 3);
    EXPECT_EQ(handle.buffer_id, 9u);
    EXPECT_EQ(handle.generation, 2u);
    EXPECT_EQ(handle.import_id, 0u);
    EXPECT_EQ(handle.address_space, RemoteAddressSpace::REMOTE_DEVICE);
    EXPECT_EQ(handle.nbytes, 64u);
}

TEST(RemoteEndpoint, RemoteMallocRejectsInvalidOwnerHandle) {
    auto expect_reject = [](std::vector<uint8_t> result_bytes, size_t requested_size) {
        auto *transport = new FakeRemoteTransport();
        transport->next_control_result_bytes = std::move(result_bytes);
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
        EXPECT_THROW((void)endpoint.control_remote_malloc(requested_size), std::runtime_error);
    };

    EXPECT_THROW(
        {
            auto *transport = new FakeRemoteTransport();
            RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
            (void)endpoint.control_remote_malloc(0);
        },
        std::invalid_argument
    );
    expect_reject(malloc_result(3, 0, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64), 64);
    expect_reject(malloc_result(3, 9, 0, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::HOST_INLINE), 64), 64);
    expect_reject(malloc_result(3, 9, 2, 99, 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 32), 64);
}

TEST(RemoteEndpoint, RemoteBufferControlsRejectOutOfRangeSlices) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    RemoteBufferHandle handle;
    handle.worker_id = 3;
    handle.owner_worker_id = 3;
    handle.buffer_id = 9;
    handle.generation = 2;
    handle.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    handle.nbytes = 64;
    handle.offset = 0;
    std::array<uint8_t, 8> bytes{};

    EXPECT_THROW(endpoint.control_remote_copy_to(handle, 64, bytes.data(), 1), std::out_of_range);
    EXPECT_THROW(endpoint.control_remote_copy_from(bytes.data(), handle, 63, 2), std::out_of_range);
    EXPECT_THROW(
        endpoint.control_remote_export(handle, 64, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "tcp"), std::out_of_range
    );

    handle.offset = 16;
    EXPECT_THROW(
        endpoint.control_remote_export(handle, 48, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "tcp"), std::out_of_range
    );

    handle.offset = 0;
    handle.nbytes = 0;
    EXPECT_THROW(endpoint.control_remote_copy_to(handle, 0, bytes.data(), 1), std::invalid_argument);
}

TEST(RemoteSocketTransport, CancelIsSentWhileHeartbeatHeaderIsIncomplete) {
    uint16_t cmd_port = 0, health_port = 0;
    int listener = make_loopback_listener(cmd_port);
    int health_listener = make_loopback_listener(health_port);
    RemoteL3SocketTransport transport("127.0.0.1", cmd_port, "127.0.0.1", health_port, 3.0, 5.0);
    ::close(listener);
    transport.accepts_cancel_ = true;
    transport.start_health_monitor(99, 3);
    int peer = ::accept(health_listener, nullptr, nullptr);
    ::close(health_listener);
    ASSERT_GE(peer, 0);
    timeval timeout{2, 0};
    ASSERT_EQ(::setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
    ASSERT_EQ(::send(peer, "S", 1, 0), 1);
    transport.request_task_cancel({remote_l3::FrameType::CANCEL_TASK, 99, 3, 17});
    std::vector<uint8_t> bytes(remote_l3::FRAME_HEADER_BYTES);
    const auto received = ::recv(peer, bytes.data(), bytes.size(), MSG_WAITALL);
    ::close(peer);
    ASSERT_EQ(received, static_cast<ssize_t>(bytes.size()));
    const auto frame = remote_l3::decode_frame(bytes);
    EXPECT_EQ(frame.header.frame_type, remote_l3::FrameType::CANCEL_TASK);
    EXPECT_EQ(frame.header.sequence, 17u);
    EXPECT_EQ(frame.header.worker_id, 3);
    EXPECT_EQ(frame.header.session_id, 99u);
}

TEST(RemoteSocketTransport, CancelAfterStopHealthMonitorDoesNotFailHealth) {
    uint16_t cmd_port = 0, health_port = 0;
    int listener = make_loopback_listener(cmd_port);
    int health_listener = make_loopback_listener(health_port);
    RemoteL3SocketTransport transport("127.0.0.1", cmd_port, "127.0.0.1", health_port, 3.0, 5.0);
    ::close(listener);
    transport.accepts_cancel_ = true;
    transport.start_health_monitor(99, 3);
    int peer = ::accept(health_listener, nullptr, nullptr);
    ::close(health_listener);
    ASSERT_GE(peer, 0);
    transport.stop_health_monitor();
    ::close(peer);
    transport.request_task_cancel({remote_l3::FrameType::CANCEL_TASK, 99, 3, 17});
    EXPECT_NO_THROW(transport.check_health());
}

TEST(RemoteSocketTransport, ClosedPeerWriteDoesNotRaiseSigpipe) {
    std::atomic<bool> accepted{false};
    std::atomic<bool> close_now{false};
    ScopedServerThread server;
    uint16_t port = start_closing_server(server.thread(), server.stop_flag(), accepted, close_now);
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, 1.0, 1.0);
    ASSERT_TRUE(wait_until_server_accepted(accepted));
    close_now.store(true, std::memory_order_release);
    server.stop_and_join();

    // Linux loopback delivers the SO_LINGER RST from close() synchronously, so
    // joining the server puts the peer error on the client socket before this
    // write.
    ScopedSigpipeCounter sigpipe_counter;
    std::vector<uint8_t> frame(4096, 0x5A);
    bool saw_error = false;
    for (int i = 0; i < 3; ++i) {
        try {
            transport.submit_frame(frame);
        } catch (const std::runtime_error &) {
            saw_error = true;
            break;
        }
    }

    EXPECT_TRUE(saw_error) << "peer RST did not land before the write";
    EXPECT_EQ(g_sigpipe_count, 0);
    transport.shutdown();
}

TEST(RemoteEndpoint, IdleSocketProgressStopPreservesLifecycleShutdown) {
    uint16_t port = 0;
    int listener = make_loopback_listener(port);
    ScopedServerThread server;
    std::vector<uint8_t> received(remote_l3::FRAME_HEADER_BYTES);
    size_t received_bytes = 0;
    server.thread() = std::thread([&] {
        int fd = accept_until_stop(listener, server.stop_flag());
        if (fd >= 0) {
            timeval timeout{2, 0};
            (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            while (received_bytes < received.size()) {
                ssize_t n = ::recv(fd, received.data() + received_bytes, received.size() - received_bytes, 0);
                if (n <= 0) break;
                received_bytes += static_cast<size_t>(n);
            }
            ::close(fd);
        }
        ::close(listener);
    });
    auto transport = std::make_unique<RemoteL3SocketTransport>("127.0.0.1", port, "127.0.0.1", 1, 1.0, 1.0);
    RemoteL3Endpoint endpoint(0, 1, "socket", std::move(transport));
    endpoint.request_progress_stop();
    endpoint.shutdown_child();
    server.stop_and_join();
    ASSERT_EQ(received_bytes, remote_l3::FRAME_HEADER_BYTES);
    auto frame = remote_l3::decode_frame(received);
    EXPECT_EQ(frame.header.frame_type, remote_l3::FrameType::SHUTDOWN);
    EXPECT_EQ(frame.header.worker_id, 0);
    EXPECT_EQ(frame.header.session_id, 1U);
}

// Every socket test below starts a server thread and then constructs a
// RemoteL3SocketTransport, whose constructor throws on a connect or HELLO
// timeout — routine on a loaded box. With a bare `std::thread` local the unwind
// destroyed it while still joinable, and std::terminate aborted the whole
// binary mid-suite. Reaching the end of this test at all is the assertion: a
// regression turns it into an abort, not a failure.
//
// The server here never sees a client, so it also pins that a thread parked in
// accept() is still reapable — the join must not hang.
TEST(RemoteSocketTransport, ServerThreadIsJoinedWhenTestBodyUnwinds) {
    bool caught = false;
    std::atomic<bool> join_observed{false};
    try {
        ScopedServerThread server(&join_observed);
        (void)start_stalling_server(server.thread(), server.stop_flag());
        throw std::runtime_error("stands in for a transport constructor timeout");
    } catch (const std::runtime_error &) {
        caught = true;
    }
    EXPECT_TRUE(caught);
    EXPECT_TRUE(join_observed.load(std::memory_order_acquire));
}

TEST(RemoteSocketTransport, CtorRejectsNonPositiveTimeouts) {
    // Validation runs before connect_socket(), so no server is needed.
    EXPECT_THROW(RemoteL3SocketTransport("127.0.0.1", 1, "127.0.0.1", 1, 0.0, 5.0), std::invalid_argument);
    EXPECT_THROW(RemoteL3SocketTransport("127.0.0.1", 1, "127.0.0.1", 1, -1.0, 5.0), std::invalid_argument);
    EXPECT_THROW(RemoteL3SocketTransport("127.0.0.1", 1, "127.0.0.1", 1, 5.0, 0.0), std::invalid_argument);
    EXPECT_THROW(RemoteL3SocketTransport("127.0.0.1", 1, "127.0.0.1", 1, 5.0, -1.0), std::invalid_argument);
}

TEST(RemoteSocketTransport, HelloReadBoundedByAttachTimeout) {
    // Server accepts the command connection but never sends HELLO, so the read
    // can only end by timing out. A small attach budget (0.2s) and a large
    // runtime budget (5.0s) tell the two apart: bounding the HELLO read by the
    // runtime timeout would take ~5s.
    ScopedServerThread server;
    uint16_t port = start_stalling_server(server.thread(), server.stop_flag());
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 0.2, /*runtime*/ 5.0);

    EXPECT_THROW(transport.expect_hello_ready(1, 0, "sim"), std::runtime_error);
    EXPECT_TRUE(transport.last_read_used_attach_deadline_for_test());

    transport.shutdown();
    server.stop_and_join();
}

TEST(RemoteSocketTransport, RuntimeReadSurvivesElapsedAttachDeadline) {
    // The reply arrives after the attach deadline (0.3s) has elapsed. A runtime
    // read that (wrongly) reused the attach deadline would throw immediately; a
    // fresh runtime budget (2.0s) receives it. This proves the value split, not
    // just the path.
    ScopedServerThread server;
    uint16_t port = start_delayed_reply_server(server.thread(), server.stop_flag(), /*delay_ms=*/500, /*sequence=*/1);
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 0.3, /*runtime*/ 2.0);

    std::vector<uint8_t> probe(16, 0x11);
    transport.submit_frame(probe);
    EXPECT_NO_THROW({
        auto reply = transport.wait_for_reply(remote_l3::FrameType::COMPLETION, 1);
        EXPECT_FALSE(reply.empty());
    });

    transport.shutdown();
    server.stop_and_join();
}

TEST(RemoteSocketTransport, ProgressPollDoesNotWaitForDelayedReply) {
    std::atomic<bool> request_received{false};
    std::atomic<bool> send_reply{false};
    ScopedServerThread server;
    uint16_t port =
        start_gated_reply_server(server.thread(), server.stop_flag(), request_received, send_reply, /*sequence=*/1);
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 1.0, /*runtime*/ 2.0);

    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::TASK;
    header.session_id = 1;
    header.worker_id = 0;
    header.sequence = 1;
    transport.submit_progress_frame(remote_l3::encode_frame(header, {}));

    std::vector<uint8_t> reply;
    EXPECT_FALSE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply));
    for (int i = 0; i < 30000 && !request_received.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(request_received.load(std::memory_order_acquire));
    // The server has consumed the request and is held behind send_reply, so
    // no response exists yet. This is an event/state assertion, independent
    // of how quickly either thread was scheduled.
    EXPECT_FALSE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply));

    send_reply.store(true, std::memory_order_release);
    bool complete = false;
    for (int i = 0; i < 30000 && !complete; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        complete = transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply);
    }
    EXPECT_TRUE(complete);
    EXPECT_FALSE(reply.empty());
    transport.shutdown();
    server.stop_and_join();
}

TEST(RemoteSocketTransport, ProgressPollResumesAfterPartialHeader) {
    std::atomic<bool> prefix_sent{false};
    std::atomic<bool> send_suffix{false};
    ScopedServerThread server;
    uint16_t port =
        start_split_header_reply_server(server.thread(), server.stop_flag(), prefix_sent, send_suffix, /*sequence=*/1);
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 1.0, /*runtime*/ 2.0);

    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::TASK;
    header.session_id = 1;
    header.worker_id = 0;
    header.sequence = 1;
    transport.submit_progress_frame(remote_l3::encode_frame(header, {}));

    for (int i = 0; i < 100 && !prefix_sent.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(prefix_sent.load(std::memory_order_acquire));
    std::vector<uint8_t> reply;
    EXPECT_FALSE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply));

    send_suffix.store(true, std::memory_order_release);
    bool complete = false;
    for (int i = 0; i < 100 && !complete; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        complete = transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply);
    }
    EXPECT_TRUE(complete);
    EXPECT_EQ(reply.size(), remote_l3::FRAME_HEADER_BYTES);
    transport.shutdown();
    server.stop_and_join();
}

TEST(RemoteSocketTransport, ProgressErrorClearsActiveCommand) {
    std::atomic<bool> accepted{false};
    std::atomic<bool> close_now{false};
    ScopedServerThread server;
    uint16_t port = start_closing_server(server.thread(), server.stop_flag(), accepted, close_now);
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 1.0, /*runtime*/ 1.0);
    ASSERT_TRUE(wait_until_server_accepted(accepted));
    close_now.store(true, std::memory_order_release);
    server.stop_and_join();

    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::TASK;
    header.session_id = 1;
    header.worker_id = 0;
    header.sequence = 1;
    std::vector<uint8_t> frame = remote_l3::encode_frame(header, {});
    transport.submit_progress_frame(frame);

    std::vector<uint8_t> reply;
    bool saw_error = false;
    std::string error_message;
    for (int i = 0; i < 2000 && !saw_error; ++i) {
        try {
            if (transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } catch (const std::runtime_error &error) {
            saw_error = true;
            error_message = error.what();
        }
    }
    ASSERT_TRUE(saw_error) << "peer RST did not produce a progress I/O error";
    EXPECT_EQ(error_message.find("timed out"), std::string::npos);
    EXPECT_NO_THROW(transport.submit_progress_frame(frame));
    transport.shutdown();
}

TEST(RemoteSocketTransport, RuntimeWriteToStalledReaderTimesOut) {
    // The peer accepts but never reads; a large frame overruns the socket buffers
    // so a single blocking send() would hang past the runtime deadline. The fd is
    // persistently O_NONBLOCK, so the write re-polls under the deadline and throws.
    ScopedServerThread server;
    uint16_t port = start_stalling_server(server.thread(), server.stop_flag());
    RemoteL3SocketTransport transport("127.0.0.1", port, "127.0.0.1", 1, /*attach*/ 1.0, /*runtime*/ 0.5);

    std::vector<uint8_t> big(16 * 1024 * 1024, 0x7E);
    EXPECT_THROW(
        {
            try {
                transport.submit_frame(big);
            } catch (const std::runtime_error &error) {
                EXPECT_NE(std::string(error.what()).find("timed out writing frame"), std::string::npos);
                throw;
            }
        },
        std::runtime_error
    );

    transport.shutdown();
    server.stop_and_join();
}

TEST(RemoteEndpoint, BareHostPointerWithoutSidecarIsRejectedAtSubmission) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, bare_pointer_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    // Encoding happens while publishing, so an unsidecar'd local backing is
    // rejected at submission rather than reported as a completion. Match the
    // message: submit_progress has several other runtime_error paths, and a
    // bare EXPECT_THROW would pass on any of them.
    try {
        endpoint.submit_progress(&ring, dispatch);
        ADD_FAILURE() << "expected the local backing to be rejected";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("local backing"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(transport->last_frame.empty());
    ring.shutdown();
}

TEST(RemoteEndpoint, SidecarFreePlaceholderIsRejectedAtSubmission) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, sidecar_free_placeholder_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    // A REMOTE_SIDECAR placeholder names its backing only through its sidecar, so one submitted
    // without a sidecar names nothing the runner could resolve. Match the message: submit_progress
    // has several other runtime_error paths.
    try {
        endpoint.submit_progress(&ring, dispatch);
        ADD_FAILURE() << "expected the sidecar-free placeholder to be rejected";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("without remote sidecar"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(transport->last_frame.empty());
    ring.shutdown();
}

namespace {

std::vector<uint8_t> ready_mpi_mailbox(int32_t world_size) {
    using namespace mpi_group_mailbox;
    std::vector<uint8_t> mailbox(MAILBOX_BYTES, 0);
    std::memcpy(mailbox.data() + OFF_MAGIC, MAGIC, sizeof(MAGIC));
    const uint32_t header_bytes = HEADER_BYTES;
    const uint64_t mailbox_bytes = MAILBOX_BYTES;
    const uint32_t size = static_cast<uint32_t>(world_size);
    const int32_t ready = static_cast<int32_t>(GroupState::READY);
    const int32_t idle = static_cast<int32_t>(RequestState::IDLE);
    std::memcpy(mailbox.data() + OFF_HEADER_BYTES, &header_bytes, sizeof(header_bytes));
    std::memcpy(mailbox.data() + OFF_MAILBOX_BYTES, &mailbox_bytes, sizeof(mailbox_bytes));
    std::memcpy(mailbox.data() + OFF_WORLD_SIZE, &size, sizeof(size));
    std::memcpy(mailbox.data() + OFF_GROUP_STATE, &ready, sizeof(ready));
    std::memcpy(mailbox.data() + OFF_REQUEST_STATE, &idle, sizeof(idle));
    return mailbox;
}

int32_t mailbox_state(const std::vector<uint8_t> &mailbox, size_t offset) {
    int32_t value = 0;
    __atomic_load(reinterpret_cast<const int32_t *>(mailbox.data() + offset), &value, __ATOMIC_ACQUIRE);
    return value;
}

void set_mailbox_state(std::vector<uint8_t> &mailbox, size_t offset, int32_t value) {
    __atomic_store(reinterpret_cast<int32_t *>(mailbox.data() + offset), &value, __ATOMIC_RELEASE);
}

void respond_with_payloads(std::vector<uint8_t> &mailbox, const std::vector<std::vector<uint8_t>> &payloads) {
    using namespace mpi_group_mailbox;
    while (mailbox_state(mailbox, OFF_REQUEST_STATE) != static_cast<int32_t>(RequestState::REQUEST_READY)) {}
    const uint32_t count = static_cast<uint32_t>(payloads.size());
    std::memcpy(mailbox.data() + RESPONSE_OFFSET, &count, sizeof(count));
    size_t offset = RESPONSE_OFFSET + 4;
    size_t response_bytes = 4 + 4 * payloads.size();
    for (const auto &payload : payloads) {
        const uint32_t size = static_cast<uint32_t>(payload.size());
        std::memcpy(mailbox.data() + offset, &size, sizeof(size));
        offset += 4;
        response_bytes += payload.size();
    }
    for (const auto &payload : payloads) {
        if (!payload.empty()) std::memcpy(mailbox.data() + offset, payload.data(), payload.size());
        offset += payload.size();
    }
    std::memcpy(mailbox.data() + OFF_RESPONSE_COUNT, &count, sizeof(count));
    const uint32_t encoded_bytes = static_cast<uint32_t>(response_bytes);
    std::memcpy(mailbox.data() + OFF_RESPONSE_BYTES, &encoded_bytes, sizeof(encoded_bytes));
    set_mailbox_state(mailbox, OFF_REQUEST_STATE, static_cast<int32_t>(mpi_group_mailbox::RequestState::TASK_DONE));
}

}  // namespace

static std::vector<uint8_t> task_frame(int32_t worker_id, uint64_t sequence) {
    return remote_l3::encode_frame({remote_l3::FrameType::TASK, 77, worker_id, sequence}, {0x11});
}

TEST(MpiGroupMailboxChannel, FullGroupTaskUsesOnePerRankEnvelope) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(2);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 2, -1, 2.0);
    std::vector<uint8_t> reply0;
    std::vector<uint8_t> reply1;
    std::thread rank0([&]() {
        reply0 = channel.exchange_group_task(task_frame(0, 0x10), 0, 7, 2);
    });
    std::thread rank1([&]() {
        reply1 = channel.exchange_group_task(task_frame(1, 0x20), 1, 7, 2);
    });

    while (mailbox_state(mailbox, OFF_REQUEST_STATE) != static_cast<int32_t>(RequestState::REQUEST_READY)) {}
    uint32_t target = 0;
    uint32_t request_count = 0;
    std::memcpy(&target, mailbox.data() + OFF_TARGET, sizeof(target));
    std::memcpy(&request_count, mailbox.data() + OFF_REQUEST_COUNT, sizeof(request_count));
    EXPECT_EQ(target, static_cast<uint32_t>(Target::PER_RANK));
    EXPECT_EQ(request_count, 2U);
    auto *cancel = reinterpret_cast<uint64_t *>(mailbox.data() + OFF_CANCEL_SEQUENCE);
    channel.request_task_cancel(1, 0x10);
    EXPECT_EQ(__atomic_load_n(cancel, __ATOMIC_ACQUIRE), 0u);
    channel.request_task_cancel(1, 0x20);
    EXPECT_EQ(__atomic_load_n(cancel, __ATOMIC_ACQUIRE), channel.read_u64(OFF_SEQUENCE_ID));
    respond_with_payloads(mailbox, {{0xA0}, {0xA1}});

    rank0.join();
    rank1.join();
    EXPECT_EQ(reply0, std::vector<uint8_t>({0xA0}));
    EXPECT_EQ(reply1, std::vector<uint8_t>({0xA1}));
    EXPECT_EQ(mailbox_state(mailbox, OFF_REQUEST_STATE), static_cast<int32_t>(RequestState::IDLE));
}

TEST(MpiGroupMailboxChannel, LauncherExitReadsThePublishedRankDiagnostic) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(2);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 2, -1, 2.0);
    std::string origin = "rank 0 original 106";
    std::memcpy(mailbox.data() + RESPONSE_OFFSET, origin.data(), origin.size());
    channel.store_i32(OFF_FIRST_ERROR_BYTES, static_cast<int32_t>(origin.size()));
    channel.store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::TASK_ACCEPTED));
    channel.store_i32(OFF_LAUNCHER_EXIT_STATUS, 7);
    channel.store_i32(OFF_LAUNCHER_EXITED, 1);
    EXPECT_EQ(channel.terminal_reason(), origin + "; mpirun exited unexpectedly with status 7");

    std::string gathered = origin + "; rank 1 reply lost";
    std::memcpy(mailbox.data() + ERROR_OFFSET, gathered.data(), gathered.size());
    channel.write_u32(OFF_ERROR_BYTES, static_cast<uint32_t>(gathered.size()));
    channel.store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::TASK_FAILED));
    EXPECT_EQ(channel.terminal_reason(), gathered + "; mpirun exited unexpectedly with status 7");
}

TEST(MpiGroupMailboxChannel, RejectsNonZeroReservedHeaderBytes) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(1);
    mailbox[RESERVED_OFFSET + 8] = 1;
    EXPECT_THROW(MpiGroupMailboxChannel(mailbox.data(), mailbox.size(), 1, -1, 1.0), std::invalid_argument);
}

TEST(MpiGroupMailboxChannel, TimeoutMakesGroupTerminal) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(1);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 1, -1, 0.01);
    EXPECT_THROW(channel.exchange_group_task(task_frame(0, 0x10), 0, 9, 1), std::runtime_error);
    EXPECT_TRUE(channel.terminal());
    EXPECT_EQ(mailbox_state(mailbox, OFF_GROUP_STATE), static_cast<int32_t>(GroupState::TERMINAL));
}

TEST(MpiGroupMailboxChannel, GroupArrivalTimeoutFailsTaskWithoutKillingGroup) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(2);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 2, -1, 0.05);
    EXPECT_THROW(channel.exchange_group_task(task_frame(0, 0x10), 0, 9, 2), std::runtime_error);
    EXPECT_FALSE(channel.terminal());
    EXPECT_EQ(mailbox_state(mailbox, OFF_GROUP_STATE), static_cast<int32_t>(GroupState::READY));
    // The withdrawn arrival leaves a clean slate: a later full batch succeeds.
    std::vector<uint8_t> reply0;
    std::vector<uint8_t> reply1;
    std::thread rank0([&]() {
        reply0 = channel.exchange_group_task(task_frame(0, 0x11), 0, 10, 2);
    });
    std::thread rank1([&]() {
        reply1 = channel.exchange_group_task(task_frame(1, 0x21), 1, 10, 2);
    });
    respond_with_payloads(mailbox, {{0xB0}, {0xB1}});
    rank0.join();
    rank1.join();
    EXPECT_EQ(reply0, std::vector<uint8_t>({0xB0}));
    EXPECT_EQ(reply1, std::vector<uint8_t>({0xB1}));
}

TEST(MpiGroupMailboxChannel, CompletedReplyWinsAfterTimedWaitReacquiresMutex) {
    using namespace mpi_group_mailbox;
    using namespace std::chrono_literals;
    auto mailbox = ready_mpi_mailbox(2);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 2, -1, 0.5);
    auto reply = std::async(std::launch::async, [&] {
        return channel.exchange_group_task(task_frame(0, 0x10), 0, 9, 2);
    });
    const auto ready_deadline = std::chrono::steady_clock::now() + 2s;
    while (true) {
        std::lock_guard<std::mutex> lock(channel.group_mu_);
        if (channel.group_arrived_ == 1) break;
        ASSERT_LT(std::chrono::steady_clock::now(), ready_deadline);
    }
    ASSERT_EQ(reply.wait_for(5ms), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(channel.group_mu_);
        // A completed leader has moved the frames and departed before its peer reacquires this mutex.
        auto dispatched_frames = std::move(channel.group_frames_);
        EXPECT_EQ(dispatched_frames.size(), 2u);
        channel.group_frames_.clear();
        channel.group_replies_ = {{0xB0}, {0xB1}};
        channel.group_done_ = true;
        channel.group_leader_running_ = false;
        channel.group_departed_ = 1;
        std::this_thread::sleep_for(600ms);
    }
    EXPECT_EQ(reply.get(), std::vector<uint8_t>({0xB0}));
    EXPECT_FALSE(channel.group_active_);
    EXPECT_FALSE(channel.terminal());
}

TEST(MpiGroupMailboxChannel, RetiredPriorBatchWinsAfterTimedWaitReacquiresMutex) {
    using namespace mpi_group_mailbox;
    using namespace std::chrono_literals;
    auto mailbox = ready_mpi_mailbox(1);
    MpiGroupMailboxChannel channel(mailbox.data(), mailbox.size(), 1, -1, 0.5);
    channel.group_active_ = true;
    channel.group_task_slot_ = 9;
    auto reply = std::async(std::launch::async, [&] {
        return channel.exchange_group_task(task_frame(0, 0x10), 0, 10, 1);
    });
    ASSERT_EQ(reply.wait_for(5ms), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(channel.group_mu_);
        channel.group_active_ = false;
        std::this_thread::sleep_for(600ms);
    }
    const auto request_deadline = std::chrono::steady_clock::now() + 2s;
    while (mailbox_state(mailbox, OFF_REQUEST_STATE) != static_cast<int32_t>(RequestState::REQUEST_READY) &&
           reply.wait_for(0ms) != std::future_status::ready && std::chrono::steady_clock::now() < request_deadline) {}
    if (mailbox_state(mailbox, OFF_REQUEST_STATE) == static_cast<int32_t>(RequestState::REQUEST_READY))
        respond_with_payloads(mailbox, {{0xB0}});
    EXPECT_EQ(reply.get(), std::vector<uint8_t>({0xB0}));
    EXPECT_FALSE(channel.terminal());
}

TEST(MpiGroupMailboxTransport, GroupProgressSubmitAndPollRoundTrip) {
    using namespace mpi_group_mailbox;
    auto mailbox = ready_mpi_mailbox(2);
    auto channel = std::make_shared<MpiGroupMailboxChannel>(mailbox.data(), mailbox.size(), 2, -1, 2.0);
    MpiGroupMailboxTransport rank0(channel, 0);
    MpiGroupMailboxTransport rank1(channel, 1);

    auto completion_frame = [](int32_t worker_id, uint64_t sequence, uint8_t marker) {
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::COMPLETION;
        header.session_id = 77;
        header.worker_id = worker_id;
        header.sequence = sequence;
        return remote_l3::encode_frame(header, {marker});
    };

    rank0.submit_group_progress_frame(task_frame(10, 21), 7, 0, 2);
    std::vector<uint8_t> reply;
    EXPECT_FALSE(rank0.poll_progress_reply(remote_l3::FrameType::COMPLETION, 21, reply));
    rank1.submit_group_progress_frame(task_frame(11, 22), 7, 1, 2);

    respond_with_payloads(mailbox, {completion_frame(10, 21, 0xA0), completion_frame(11, 22, 0xA1)});

    while (!rank0.poll_progress_reply(remote_l3::FrameType::COMPLETION, 21, reply)) {}
    EXPECT_EQ(remote_l3::decode_frame(reply).payload, std::vector<uint8_t>({0xA0}));
    while (!rank1.poll_progress_reply(remote_l3::FrameType::COMPLETION, 22, reply)) {}
    EXPECT_EQ(remote_l3::decode_frame(reply).payload, std::vector<uint8_t>({0xA1}));
    EXPECT_EQ(mailbox_state(mailbox, OFF_REQUEST_STATE), static_cast<int32_t>(RequestState::IDLE));
}

TEST(RemoteEndpoint, ValidatesTensorTransferBeforeSendingAFrame) {
    for (TensorTransfer transfer : {TensorTransfer::NONE, TensorTransfer::H2D}) {
        SCOPED_TRACE(static_cast<int>(transfer));
        Ring ring;
        ring.init(1ULL << 20);
        TaskArgs args;
        args.add_tensor(sidecar_free_placeholder_args().tensor(0), TensorArgType::INPUT, transfer);
        TaskSlot slot = make_slot(ring, args);
        auto &sidecar = ring.slot_state(slot)->remote_sidecar;
        RemoteTensorSidecar tensor_sidecar;
        tensor_sidecar.present = true;
        tensor_sidecar.desc.address_space = RemoteAddressSpace::HOST_INLINE;
        tensor_sidecar.desc.owner_worker_id = 0;
        tensor_sidecar.desc.nbytes = 1;
        tensor_sidecar.desc.inline_payload_len = 1;
        sidecar.tensors.push_back(tensor_sidecar);
        sidecar.inline_payload.push_back(7);

        auto *transport = new FakeRemoteTransport();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
        WorkerDispatch dispatch;
        dispatch.task_slot = slot;
        if (transfer == TensorTransfer::NONE) {
            try {
                endpoint.submit_progress(&ring, dispatch);
                ADD_FAILURE() << "remote encoding must not erase an explicit HOST/NONE request";
            } catch (const std::runtime_error &error) {
                EXPECT_NE(
                    std::string(error.what()).find("protocol version " + std::to_string(remote_l3::PROTOCOL_VERSION)),
                    std::string::npos
                );
            }
            EXPECT_TRUE(transport->last_frame.empty());
        } else {
            EXPECT_NO_THROW(endpoint.submit_progress(&ring, dispatch));
            EXPECT_FALSE(transport->last_frame.empty());
            WorkerEndpointProgress progress;
            EXPECT_TRUE(endpoint.poll_progress(progress));
        }
        ring.shutdown();
    }
}
