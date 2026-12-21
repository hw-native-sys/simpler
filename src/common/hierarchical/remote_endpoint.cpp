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

#include "remote_endpoint.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "ring.h"

namespace {

using Deadline = std::chrono::steady_clock::time_point;

struct TcpAddress {
    int family{AF_UNSPEC};
    int socktype{SOCK_STREAM};
    int protocol{0};
    sockaddr_storage addr{};
    socklen_t addrlen{0};
};

struct ResolveTcpResult {
    int error_code{0};
    std::string error_message;
    std::vector<TcpAddress> addresses;
};

// Only reachable element offsets participate in the copy. A sliding
// window along each stride bounds sparse traversal by the staged extent.
std::vector<bool> host_view_copy_mask(const Tensor &view) {
    std::array<uint32_t, MAX_WIRE_TENSOR_DIMS> dims{};
    size_t dimension_count = 0;
    for (uint32_t dim = 0; dim < view.ndims; ++dim) {
        if (view.shapes[dim] > 1 && view.strides[dim] > 0) dims[dimension_count++] = dim;
    }
    std::sort(dims.begin(), dims.begin() + dimension_count, [&](uint32_t a, uint32_t b) {
        return view.strides[a] < view.strides[b];
    });
    size_t contiguous = 1;
    size_t first_sparse = 0;
    for (; first_sparse < dimension_count; ++first_sparse) {
        const auto dim = dims[first_sparse];
        if (view.strides[dim] > contiguous) break;
        contiguous += (view.shapes[dim] - 1) * view.strides[dim];
    }
    if (first_sparse == dimension_count) return {};

    const auto elements = tensor_extent_bytes(view) / get_element_size(view.dtype);
    std::vector<bool> reachable(elements, 0);
    std::vector<bool> next(elements, 0);
    std::fill_n(reachable.begin(), contiguous, 1);
    size_t prefix = contiguous;
    for (size_t index = first_sparse; index < dimension_count; ++index) {
        const auto dim = dims[index];
        const size_t stride = view.strides[dim];
        const size_t count = view.shapes[dim];
        const size_t span = count * stride;
        const size_t limit = prefix + span - stride;
        for (size_t residue = 0; residue < stride; ++residue) {
            size_t active = 0;
            for (size_t i = residue; i < limit; i += stride) {
                active += reachable[i];
                if (i >= span) active -= reachable[i - span];
                next[i] = active != 0;
            }
        }
        reachable.swap(next);
        prefix = limit;
    }
    return reachable;
}

void copy_host_view(
    uint8_t *dst, const uint8_t *src, size_t size, size_t element_size, const std::vector<bool> &reachable,
    size_t offset = 0
) {
    if (reachable.empty()) {
        std::memcpy(dst, src, size);
        return;
    }
    const size_t first = offset / element_size;
    const size_t count = size / element_size;
    size_t begin = 0;
    while (begin < count) {
        while (begin < count && !reachable[first + begin])
            ++begin;
        auto end = begin;
        while (end < count && reachable[first + end])
            ++end;
        if (end != begin)
            std::memcpy(dst + begin * element_size, src + begin * element_size, (end - begin) * element_size);
        begin = end;
    }
}

uint32_t read_le_u32(const uint8_t *data) {
    return static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8) |
           (static_cast<uint32_t>(data[2]) << 16) | (static_cast<uint32_t>(data[3]) << 24);
}

std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest_array(const uint8_t *digest) {
    if (digest == nullptr) throw std::invalid_argument("RemoteL3Endpoint: null callable digest");
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> out{};
    std::memcpy(out.data(), digest, out.size());
    return out;
}

void put_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

void put_i32(std::vector<uint8_t> &out, int32_t v) { put_u32(out, static_cast<uint32_t>(v)); }

void put_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

std::string host_import_key(const CanonicalIdentity &id) {
    std::vector<uint8_t> key(std::begin(id.owner_instance_id), std::end(id.owner_instance_id));
    put_u64(key, id.buffer_id);
    put_u32(key, id.generation);
    return std::string(key.begin(), key.end());
}

uint64_t get_u64(const std::vector<uint8_t> &data, size_t &offset) {
    if (offset > data.size() || data.size() - offset < 8) {
        throw std::runtime_error("RemoteL3Endpoint: truncated uint64 result");
    }
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<uint64_t>(data[offset++]) << (8 * i);
    return v;
}

bool can_retire_timed_out_control_reply(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
) {
    // RELEASE can retire an exact lease token even if its RETAIN reply never arrives.
    if (control_name == remote_l3::ControlName::LEASE_L2_DEVICE_BUFFER) return true;
    // The delegated-region request starts with magic/version, request size and operation.
    // RELEASE transactions retain their result at the provider for replay.
    constexpr uint64_t REGION_MAGIC_VERSION = 0x4452435400020000ULL;
    constexpr uint32_t REGION_RELEASE = 2;
    constexpr size_t OPERATION_OFFSET = sizeof(uint64_t) + sizeof(uint32_t);
    if (control_name != remote_l3::ControlName::DELEGATED_REGION ||
        command_bytes.size() < OPERATION_OFFSET + sizeof(uint32_t))
        return false;
    size_t offset = 0;
    return get_u64(command_bytes, offset) == REGION_MAGIC_VERSION &&
           read_le_u32(command_bytes.data() + OPERATION_OFFSET) == REGION_RELEASE;
}

int32_t get_i32(const std::vector<uint8_t> &data, size_t &offset) {
    if (offset > data.size() || data.size() - offset < 4) {
        throw std::runtime_error("RemoteL3Endpoint: truncated int32 result");
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(data[offset++]) << (8 * i);
    return static_cast<int32_t>(v);
}

double remaining_seconds(Deadline deadline, const std::string &message) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) throw std::runtime_error(message);
    return std::chrono::duration<double>(deadline - now).count();
}

int timeout_to_poll_ms(double timeout_s) {
    if (timeout_s <= 0.0) throw std::invalid_argument("RemoteL3SocketTransport: timeout must be positive");
    int timeout_ms = static_cast<int>(timeout_s * 1000.0);
    return timeout_ms > 0 ? timeout_ms : 1;
}

ResolveTcpResult resolve_tcp_addresses(const std::string &host, const std::string &port_s) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *results = nullptr;

    ResolveTcpResult result;
    int rc = getaddrinfo(host.c_str(), port_s.c_str(), &hints, &results);
    if (rc != 0) {
        result.error_code = rc;
        result.error_message = gai_strerror(rc);
        return result;
    }
    for (addrinfo *ai = results; ai != nullptr; ai = ai->ai_next) {
        if (ai->ai_addrlen > sizeof(sockaddr_storage)) continue;
        TcpAddress addr;
        addr.family = ai->ai_family;
        addr.socktype = ai->ai_socktype;
        addr.protocol = ai->ai_protocol;
        addr.addrlen = static_cast<socklen_t>(ai->ai_addrlen);
        std::memcpy(&addr.addr, ai->ai_addr, ai->ai_addrlen);
        result.addresses.push_back(addr);
    }
    freeaddrinfo(results);
    return result;
}

std::vector<TcpAddress> resolve_tcp_addresses_with_timeout(
    const std::string &host, const std::string &port_s, const std::string &label, Deadline deadline
) {
    auto promise = std::make_shared<std::promise<ResolveTcpResult>>();
    std::future<ResolveTcpResult> future = promise->get_future();
    std::thread([promise, host, port_s]() {
        try {
            promise->set_value(resolve_tcp_addresses(host, port_s));
        } catch (...) {
            promise->set_exception(std::current_exception());
        }
    }).detach();

    double remaining = remaining_seconds(deadline, label + ": timed out resolving address");
    if (future.wait_for(std::chrono::duration<double>(remaining)) != std::future_status::ready) {
        throw std::runtime_error(label + ": timed out resolving address");
    }
    ResolveTcpResult result = future.get();
    if (result.error_code != 0) {
        throw std::runtime_error(
            label + ": getaddrinfo failed for " + host + ":" + port_s + ": " + result.error_message
        );
    }
    if (result.addresses.empty()) {
        throw std::runtime_error(label + ": no TCP address found for " + host + ":" + port_s);
    }
    return result.addresses;
}

void configure_socket_no_sigpipe(int fd, const std::string &label) {
#if defined(SO_NOSIGPIPE)
    int one = 1;
    if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) {
        throw std::runtime_error(label + ": setsockopt(SO_NOSIGPIPE) failed: " + std::strerror(errno));
    }
#else
    (void)fd;
    (void)label;
#endif
}

ssize_t send_no_sigpipe(int fd, const uint8_t *data, size_t size) {
    // The fd is O_NONBLOCK, so a send never blocks: it writes what fits and
    // returns EAGAIN when the buffer is full, letting write_all re-poll under the
    // deadline. MSG_NOSIGNAL only suppresses SIGPIPE on a closed peer.
#if defined(MSG_NOSIGNAL)
    return ::send(fd, data, size, MSG_NOSIGNAL);
#else
    return ::send(fd, data, size, 0);
#endif
}

short poll_socket(
    int fd, short events, Deadline deadline, const std::string &timeout_message, const std::string &poll_error_context
) {
    while (true) {
        double remaining = remaining_seconds(deadline, timeout_message);
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = events;
        int rc = ::poll(&pfd, 1, timeout_to_poll_ms(std::min(0.2, remaining)));
        if (rc == 0) continue;
        if (rc < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(poll_error_context + ": " + std::strerror(errno));
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            throw std::runtime_error(poll_error_context + ": invalid file descriptor");
        }
        if ((pfd.revents & (events | POLLERR | POLLHUP)) != 0) {
            return pfd.revents;
        }
    }
}

int wait_for_connect(int fd, Deadline deadline, const std::string &label) {
    while (true) {
        short revents =
            poll_socket(fd, POLLOUT, deadline, label + ": connect timed out", label + ": poll(connect) failed");
        int socket_error = 0;
        socklen_t len = sizeof(socket_error);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &socket_error, &len) != 0) {
            return errno;
        }
        if (socket_error == 0 && (revents & (POLLERR | POLLHUP)) != 0) {
            return ECONNRESET;
        }
        return socket_error;
    }
}

void validate_remote_buffer_relative_range(
    const char *op_name, const RemoteBufferHandle &handle, uint64_t offset, uint64_t size
) {
    if (handle.nbytes == 0) {
        throw std::invalid_argument(std::string(op_name) + ": handle size must be non-zero");
    }
    if (offset > handle.nbytes || size > handle.nbytes - offset) {
        throw std::out_of_range(std::string(op_name) + ": range exceeds remote buffer");
    }
}

void validate_remote_buffer_export_range(
    const char *op_name, const RemoteBufferHandle &handle, uint64_t offset, uint64_t size
) {
    if (handle.nbytes == 0) {
        throw std::invalid_argument(std::string(op_name) + ": handle size must be non-zero");
    }
    if (handle.offset > handle.nbytes) {
        throw std::invalid_argument(std::string(op_name) + ": handle offset exceeds size");
    }
    uint64_t available = handle.nbytes - handle.offset;
    if (offset > available || size > available - offset) {
        throw std::out_of_range(std::string(op_name) + ": range exceeds remote buffer");
    }
}

std::chrono::steady_clock::time_point deadline_from_now(double timeout_s) {
    return std::chrono::steady_clock::now() +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(timeout_s));
}

int connect_tcp_socket(const std::string &host, uint16_t port, const std::string &label, Deadline deadline) {
    // The caller's absolute deadline is used verbatim for resolution and every
    // per-address connect — never re-derived as now()+remaining, which would
    // extend the hard wall if this thread is descheduled before entry.
    std::string port_s = std::to_string(port);
    std::vector<TcpAddress> addresses = resolve_tcp_addresses_with_timeout(host, port_s, label, deadline);
    int fd = -1;
    int last_errno = 0;
    for (const TcpAddress &addr : addresses) {
        (void)remaining_seconds(deadline, label + ": connect timed out");
        int candidate = ::socket(addr.family, addr.socktype, addr.protocol);
        if (candidate < 0) {
            last_errno = errno;
            continue;
        }
        try {
            configure_socket_no_sigpipe(candidate, label);
            int flags = ::fcntl(candidate, F_GETFL, 0);
            if (flags < 0) {
                last_errno = errno;
                ::close(candidate);
                continue;
            }
            if (::fcntl(candidate, F_SETFL, flags | O_NONBLOCK) != 0) {
                last_errno = errno;
                ::close(candidate);
                continue;
            }
            int rc = ::connect(candidate, reinterpret_cast<const sockaddr *>(&addr.addr), addr.addrlen);
            if (rc == 0) {
                // Keep the fd O_NONBLOCK for its whole life: all frame I/O polls
                // for readiness under a deadline, so recv/send never block (a
                // blocking send of a large frame to a stalled reader would
                // outlast the deadline, and MSG_DONTWAIT is not portable).
                fd = candidate;
                break;
            }
            if (errno != EINPROGRESS) {
                last_errno = errno;
                ::close(candidate);
                continue;
            }
            int connect_error = wait_for_connect(candidate, deadline, label);
            if (connect_error == 0) {
                fd = candidate;
                break;
            }
            last_errno = connect_error;
            ::close(candidate);
        } catch (...) {
            ::close(candidate);
            throw;
        }
    }
    if (fd < 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error(label + ": connect timed out to " + host + ":" + port_s);
        }
        throw std::runtime_error(
            label + ": connect failed to " + host + ":" + port_s + ": " + std::strerror(last_errno)
        );
    }
    return fd;
}

RemoteAddressSpace decode_remote_address_space(int32_t raw, const char *field_name) {
    switch (static_cast<RemoteAddressSpace>(raw)) {
    case RemoteAddressSpace::HOST_INLINE:
    case RemoteAddressSpace::REMOTE_DEVICE:
    case RemoteAddressSpace::REMOTE_WINDOW:
    case RemoteAddressSpace::UB_LDST:
        return static_cast<RemoteAddressSpace>(raw);
    default:
        throw std::runtime_error(std::string("RemoteL3Endpoint: unknown ") + field_name);
    }
}

void validate_owner_buffer_handle(const RemoteBufferHandle &handle, size_t requested_size) {
    if (handle.buffer_id == 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: buffer_id must be non-zero");
    }
    if (handle.generation == 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: generation must be non-zero");
    }
    if (handle.import_id != 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: import_id must be zero");
    }
    if (handle.address_space != RemoteAddressSpace::REMOTE_DEVICE) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: owner allocation must be REMOTE_DEVICE");
    }
    if (handle.nbytes == 0 || handle.nbytes != static_cast<uint64_t>(requested_size)) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: result size mismatch");
    }
    if (handle.offset != 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: owner allocation offset must be zero");
    }
}

}  // namespace

void RemoteL3Transport::submit_group_progress_frame(const std::vector<uint8_t> &frame, uint64_t, int32_t, int32_t) {
    submit_progress_frame(frame);
}

RemoteL3SocketTransport::RemoteL3SocketTransport(
    std::string host, uint16_t port, std::string health_host, uint16_t health_port, double attach_timeout_s,
    double runtime_timeout_s
) :
    host_(std::move(host)),
    port_(port),
    health_host_(std::move(health_host)),
    health_port_(health_port),
    attach_timeout_s_(attach_timeout_s),
    runtime_timeout_s_(runtime_timeout_s) {
    if (host_.empty()) throw std::invalid_argument("RemoteL3SocketTransport: host must be non-empty");
    if (port_ == 0) throw std::invalid_argument("RemoteL3SocketTransport: port must be non-zero");
    if (health_host_.empty()) throw std::invalid_argument("RemoteL3SocketTransport: health host must be non-empty");
    if (health_port_ == 0) throw std::invalid_argument("RemoteL3SocketTransport: health port must be non-zero");
    if (attach_timeout_s_ <= 0.0)
        throw std::invalid_argument("RemoteL3SocketTransport: attach timeout must be positive");
    if (runtime_timeout_s_ <= 0.0)
        throw std::invalid_argument("RemoteL3SocketTransport: runtime timeout must be positive");
    // One absolute deadline for the whole attach phase; command-connect, the
    // HELLO read, and health-connect all derive their remaining from it so the
    // attach cannot exceed the caller's startup-budget slice.
    attach_deadline_ =
        std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                               std::chrono::duration<double>(attach_timeout_s_)
                                           );
    connect_socket();
}

RemoteL3SocketTransport::~RemoteL3SocketTransport() { close_socket(); }

void RemoteL3SocketTransport::connect_socket() {
    fd_ = connect_tcp_socket(host_, port_, "RemoteL3SocketTransport(command)", attach_deadline_);
}

void RemoteL3SocketTransport::close_socket() {
    stop_health_monitor();
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
}

void RemoteL3SocketTransport::mark_health_failed(const std::string &message) {
    std::lock_guard<std::mutex> lk(health_mu_);
    if (health_failed_.load(std::memory_order_acquire)) return;
    health_error_ = message;
    health_failed_.store(true, std::memory_order_release);
}

void RemoteL3SocketTransport::check_health() {
    if (!health_failed_.load(std::memory_order_acquire)) return;
    std::string message;
    {
        std::lock_guard<std::mutex> lk(health_mu_);
        message = health_error_;
    }
    throw std::runtime_error("RemoteL3SocketTransport: health lane failed: " + message);
}

void RemoteL3SocketTransport::request_task_cancel(const remote_l3::FrameHeader &header) {
    if (!accepts_cancel_ || health_stop_.load(std::memory_order_acquire) || cancel_wake_[1] < 0) return;
    cancel_sequence_.store(header.sequence, std::memory_order_release);
    // Only the health thread writes wire frames. A queued wake also covers a
    // newer sequence, so the scheduler never waits for socket capacity.
    const char wake = 1;
    ssize_t rc;
    do {
        rc = ::send(cancel_wake_[1], &wake, 1, MSG_DONTWAIT);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0 && errno != EAGAIN && errno != EWOULDBLOCK) mark_health_failed("cancel wake send failed");
}

void RemoteL3SocketTransport::start_health_monitor(uint64_t session_id, int32_t worker_id) {
    if (health_thread_.joinable()) return;
    // Health-connect is the last attach-phase op, so it shares attach_deadline_.
    health_fd_ = connect_tcp_socket(health_host_, health_port_, "RemoteL3SocketTransport(health)", attach_deadline_);
    if (accepts_cancel_) {
        if (::socketpair(AF_UNIX, SOCK_DGRAM, 0, cancel_wake_) != 0)
            throw std::runtime_error("cancel socketpair failed");
        for (int wake : cancel_wake_) {
            if (::fcntl(wake, F_SETFD, FD_CLOEXEC) < 0) throw std::runtime_error("cancel wake close-on-exec failed");
        }
    }
    health_stop_.store(false, std::memory_order_release);
    health_failed_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(health_mu_);
        health_error_.clear();
    }
    int fd = health_fd_;
    // The health-monitor loop is a runtime lane; its per-frame read uses the
    // runtime timeout, not the (spent) attach budget.
    double timeout_s = runtime_timeout_s_;
    health_thread_ = std::thread([this, fd, session_id, worker_id, timeout_s]() {
        auto flush_cancel = [&]() {
            uint64_t sequence = cancel_sequence_.exchange(0, std::memory_order_acq_rel);
            if (sequence != 0) {
                auto cancel =
                    remote_l3::encode_frame({remote_l3::FrameType::CANCEL_TASK, session_id, worker_id, sequence}, {});
                auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                           std::chrono::duration<double>(timeout_s)
                                                       );
                for (size_t off = 0; off < cancel.size();) {
                    (void)poll_socket(fd, POLLOUT, deadline, "timed out sending CANCEL_TASK", "poll failed");
                    ssize_t n = send_no_sigpipe(fd, cancel.data() + off, cancel.size() - off);
                    if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
                    if (n <= 0) throw std::runtime_error("CANCEL_TASK send failed");
                    off += static_cast<size_t>(n);
                }
            }
        };
        auto read_exact = [&](uint8_t *data, size_t size) -> bool {
            size_t off = 0;
            auto deadline =
                std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                       std::chrono::duration<double>(timeout_s)
                                                   );
            while (off < size) {
                if (health_stop_.load(std::memory_order_acquire)) return false;
                auto now = std::chrono::steady_clock::now();
                if (now >= deadline) throw std::runtime_error("timed out waiting for HEALTH frame");
                pollfd inputs[] = {{fd, POLLIN, 0}, {cancel_wake_[0], POLLIN, 0}};
                const int rc = ::poll(
                    inputs, 2, timeout_to_poll_ms(remaining_seconds(deadline, "timed out waiting for HEALTH frame"))
                );
                if (rc < 0 && errno == EINTR) continue;
                if (rc < 0) throw std::runtime_error(std::string("health poll failed: ") + std::strerror(errno));
                if (health_stop_.load(std::memory_order_acquire)) return false;
                if (inputs[1].revents & POLLIN) {
                    char wake;
                    if (::recv(cancel_wake_[0], &wake, 1, 0) < 0) {
                        if (errno == EINTR) continue;
                        throw std::runtime_error("cancel wake receive failed");
                    }
                    flush_cancel();
                }
                if (!inputs[0].revents) continue;
                ssize_t n = ::recv(fd, data + off, size - off, 0);
                if (n < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    throw std::runtime_error(std::string("recv failed: ") + std::strerror(errno));
                }
                if (n == 0) throw std::runtime_error("health socket closed");
                off += static_cast<size_t>(n);
            }
            return true;
        };

        try {
            while (!health_stop_.load(std::memory_order_acquire)) {
                std::vector<uint8_t> frame(remote_l3::FRAME_HEADER_BYTES);
                if (!read_exact(frame.data(), remote_l3::FRAME_HEADER_BYTES)) return;
                uint32_t payload_bytes = read_le_u32(frame.data() + 32);
                if (payload_bytes > remote_l3::MAX_FRAME_PAYLOAD_BYTES) {
                    throw std::runtime_error("HEALTH payload exceeds maximum");
                }
                frame.resize(remote_l3::FRAME_HEADER_BYTES + payload_bytes);
                if (payload_bytes != 0 && !read_exact(frame.data() + remote_l3::FRAME_HEADER_BYTES, payload_bytes))
                    return;
                auto decoded = remote_l3::decode_frame(frame);
                if (decoded.header.frame_type != remote_l3::FrameType::HEALTH) {
                    throw std::runtime_error("non-HEALTH frame on health lane");
                }
                if (decoded.header.session_id != session_id || decoded.header.worker_id != worker_id) {
                    throw std::runtime_error("HEALTH session or worker mismatch");
                }
            }
        } catch (const std::exception &e) {
            if (!health_stop_.load(std::memory_order_acquire)) mark_health_failed(e.what());
        }
    });
}

void RemoteL3SocketTransport::stop_health_monitor() {
    health_stop_.store(true, std::memory_order_release);
    if (cancel_wake_[1] >= 0) {
        const char wake = 1;
        ssize_t rc;
        do {
            rc = ::send(cancel_wake_[1], &wake, 1, MSG_DONTWAIT);
        } while (rc < 0 && errno == EINTR);
    }
    if (health_fd_ >= 0) {
        ::shutdown(health_fd_, SHUT_RDWR);
    }
    if (health_thread_.joinable()) {
        health_thread_.join();
    }
    if (health_fd_ >= 0) {
        ::close(health_fd_);
        health_fd_ = -1;
    }
    for (int &wake : cancel_wake_) {
        if (wake >= 0) ::close(wake);
        wake = -1;
    }
}

void RemoteL3SocketTransport::wait_readable(std::chrono::steady_clock::time_point deadline) {
    while (true) {
        check_health();
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) throw std::runtime_error("RemoteL3SocketTransport: timed out waiting for frame");
        (void)poll_socket(
            fd_, POLLIN, deadline, "RemoteL3SocketTransport: timed out waiting for frame",
            "RemoteL3SocketTransport: poll(read) failed"
        );
        return;
    }
}

void RemoteL3SocketTransport::wait_writable(std::chrono::steady_clock::time_point deadline) {
    while (true) {
        check_health();
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) throw std::runtime_error("RemoteL3SocketTransport: timed out writing frame");
        (void)poll_socket(
            fd_, POLLOUT, deadline, "RemoteL3SocketTransport: timed out writing frame",
            "RemoteL3SocketTransport: poll(write) failed"
        );
        return;
    }
}

void RemoteL3SocketTransport::write_all(
    const uint8_t *data, size_t size, std::chrono::steady_clock::time_point deadline
) {
    size_t off = 0;
    while (off < size) {
        wait_writable(deadline);
        ssize_t n = send_no_sigpipe(fd_, data + off, size - off);
        if (n < 0) {
            // EAGAIN/EWOULDBLOCK: the buffer filled (peer not draining) — re-poll
            // under the deadline, which throws if the write outlasts it.
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            throw std::runtime_error(std::string("RemoteL3SocketTransport: send failed: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("RemoteL3SocketTransport: socket closed while writing");
        off += static_cast<size_t>(n);
    }
}

std::vector<uint8_t> RemoteL3SocketTransport::read_frame(std::chrono::steady_clock::time_point deadline) {
    last_read_deadline_ = deadline;
    std::vector<uint8_t> frame(remote_l3::FRAME_HEADER_BYTES);
    size_t off = 0;
    while (off < remote_l3::FRAME_HEADER_BYTES) {
        wait_readable(deadline);
        ssize_t n = ::recv(fd_, frame.data() + off, remote_l3::FRAME_HEADER_BYTES - off, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            throw std::runtime_error(
                std::string("RemoteL3SocketTransport: recv header failed: ") + std::strerror(errno)
            );
        }
        if (n == 0) throw std::runtime_error("RemoteL3SocketTransport: socket closed while reading header");
        off += static_cast<size_t>(n);
    }
    uint32_t payload_bytes = read_le_u32(frame.data() + 32);
    if (payload_bytes > remote_l3::MAX_FRAME_PAYLOAD_BYTES) {
        throw std::runtime_error("RemoteL3SocketTransport: frame payload exceeds maximum");
    }
    frame.resize(remote_l3::FRAME_HEADER_BYTES + payload_bytes);
    off = remote_l3::FRAME_HEADER_BYTES;
    while (off < frame.size()) {
        wait_readable(deadline);
        ssize_t n = ::recv(fd_, frame.data() + off, frame.size() - off, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            throw std::runtime_error(
                std::string("RemoteL3SocketTransport: recv payload failed: ") + std::strerror(errno)
            );
        }
        if (n == 0) throw std::runtime_error("RemoteL3SocketTransport: socket closed while reading payload");
        off += static_cast<size_t>(n);
    }
    return frame;
}

void RemoteL3SocketTransport::expect_hello_ready(
    uint64_t session_id, int32_t worker_id, const std::string &comm_profile
) {
    // The HELLO read is an attach-phase op: it shares attach_deadline_ so the
    // whole (possibly multi-recv) read cannot outlast the startup-budget slice.
    auto frame = remote_l3::decode_frame(read_frame(attach_deadline_));
    if (frame.header.frame_type != remote_l3::FrameType::HELLO) {
        throw std::runtime_error("RemoteL3SocketTransport: expected HELLO frame");
    }
    auto hello = remote_l3::decode_hello(frame.payload.data(), frame.payload.size());
    if (hello.session_id != session_id || hello.worker_id != worker_id) {
        throw std::runtime_error("RemoteL3SocketTransport: HELLO session or worker mismatch");
    }
    if (hello.ready_state != remote_l3::ReadyState::READY) {
        throw std::runtime_error("RemoteL3SocketTransport: HELLO did not report READY");
    }
    if (hello.comm_profile != comm_profile) {
        throw std::runtime_error("RemoteL3SocketTransport: HELLO comm profile mismatch");
    }
    accepts_cancel_ = (hello.feature_flags & remote_l3::FEATURE_TASK_CANCEL) != 0;
    start_health_monitor(session_id, worker_id);
}

void RemoteL3SocketTransport::submit_frame(const std::vector<uint8_t> &frame) {
    if (fd_ < 0) throw std::runtime_error("RemoteL3SocketTransport: socket is closed");
    if (progress_command_active_) {
        throw std::logic_error("RemoteL3SocketTransport: progress command is active");
    }
    // Each runtime command gets a fresh runtime-timeout budget, independent of
    // the (already-spent) attach deadline.
    write_all(frame.data(), frame.size(), deadline_from_now(runtime_timeout_s_));
}

std::vector<uint8_t>
RemoteL3SocketTransport::wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s) {
    if (progress_command_active_) {
        throw std::logic_error("RemoteL3SocketTransport: progress command is active");
    }
    auto frame_bytes = read_frame(deadline_from_now(timeout_s < 0.0 ? runtime_timeout_s_ : timeout_s));
    auto frame = remote_l3::decode_frame(frame_bytes);
    if (frame.header.frame_type != frame_type || frame.header.sequence != sequence) {
        throw std::runtime_error("RemoteL3SocketTransport: reply frame type or sequence mismatch");
    }
    return frame_bytes;
}

void RemoteL3SocketTransport::submit_progress_frame(const std::vector<uint8_t> &frame) {
    if (fd_ < 0) throw std::runtime_error("RemoteL3SocketTransport: socket is closed");
    if (progress_command_active_) {
        throw std::logic_error("RemoteL3SocketTransport: progress command is already active");
    }
    progress_write_ = frame;
    progress_write_offset_ = 0;
    progress_read_.assign(remote_l3::FRAME_HEADER_BYTES, 0);
    progress_read_offset_ = 0;
    progress_read_size_ = remote_l3::FRAME_HEADER_BYTES;
    progress_deadline_ = deadline_from_now(runtime_timeout_s_);
    progress_command_active_ = true;
}

bool RemoteL3SocketTransport::poll_progress_reply(
    remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply
) {
    if (!progress_command_active_) {
        throw std::logic_error("RemoteL3SocketTransport: no progress command is active");
    }
    try {
        check_health();
        if (std::chrono::steady_clock::now() >= progress_deadline_) {
            throw std::runtime_error("RemoteL3SocketTransport: progress command timed out");
        }

        while (progress_write_offset_ < progress_write_.size()) {
            ssize_t n = send_no_sigpipe(
                fd_, progress_write_.data() + progress_write_offset_, progress_write_.size() - progress_write_offset_
            );
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return false;
                throw std::runtime_error(
                    std::string("RemoteL3SocketTransport: progress send failed: ") + std::strerror(errno)
                );
            }
            if (n == 0) throw std::runtime_error("RemoteL3SocketTransport: socket closed while writing progress frame");
            progress_write_offset_ += static_cast<size_t>(n);
        }

        while (progress_read_offset_ < progress_read_size_) {
            ssize_t n = ::recv(
                fd_, progress_read_.data() + progress_read_offset_, progress_read_size_ - progress_read_offset_, 0
            );
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return false;
                throw std::runtime_error(
                    std::string("RemoteL3SocketTransport: progress recv failed: ") + std::strerror(errno)
                );
            }
            if (n == 0) throw std::runtime_error("RemoteL3SocketTransport: socket closed while reading progress frame");
            progress_read_offset_ += static_cast<size_t>(n);
            if (progress_read_offset_ == remote_l3::FRAME_HEADER_BYTES &&
                progress_read_size_ == remote_l3::FRAME_HEADER_BYTES) {
                uint32_t payload_bytes = read_le_u32(progress_read_.data() + 32);
                if (payload_bytes > remote_l3::MAX_FRAME_PAYLOAD_BYTES) {
                    throw std::runtime_error("RemoteL3SocketTransport: progress frame payload exceeds maximum");
                }
                progress_read_size_ += payload_bytes;
                progress_read_.resize(progress_read_size_);
            }
        }

        auto decoded = remote_l3::decode_frame(progress_read_);
        if (decoded.header.frame_type != frame_type || decoded.header.sequence != sequence) {
            throw std::runtime_error("RemoteL3SocketTransport: progress reply frame type or sequence mismatch");
        }
        reply = std::move(progress_read_);
        reset_progress_command();
        return true;
    } catch (...) {
        reset_progress_command();
        throw;
    }
}

void RemoteL3SocketTransport::reset_progress_command() noexcept {
    progress_write_.clear();
    progress_write_offset_ = 0;
    progress_read_.clear();
    progress_read_offset_ = 0;
    progress_read_size_ = remote_l3::FRAME_HEADER_BYTES;
    progress_command_active_ = false;
}

void RemoteL3SocketTransport::shutdown() { close_socket(); }

MpiGroupMailboxChannel::MpiGroupMailboxChannel(
    void *mailbox, size_t mailbox_bytes, int32_t world_size, int mpirun_pid, double runtime_timeout_s
) :
    mailbox_(static_cast<uint8_t *>(mailbox)),
    mailbox_bytes_(mailbox_bytes),
    world_size_(world_size),
    mpirun_pid_(mpirun_pid),
    runtime_timeout_s_(runtime_timeout_s) {
    using namespace mpi_group_mailbox;
    if (mailbox_ == nullptr) throw std::invalid_argument("MpiGroupMailboxChannel: null mailbox");
    if (mailbox_bytes_ < MAILBOX_BYTES) throw std::invalid_argument("MpiGroupMailboxChannel: mailbox is too small");
    if (world_size_ <= 0) throw std::invalid_argument("MpiGroupMailboxChannel: world_size must be positive");
    rank_commands_.resize(world_size_);
    if (!(runtime_timeout_s_ > 0.0)) {
        throw std::invalid_argument("MpiGroupMailboxChannel: runtime_timeout_s must be positive");
    }
    if (std::memcmp(mailbox_ + OFF_MAGIC, MAGIC, sizeof(MAGIC)) != 0) {
        throw std::invalid_argument("MpiGroupMailboxChannel: mailbox magic mismatch");
    }
    if (read_u32(OFF_HEADER_BYTES) != HEADER_BYTES) {
        throw std::invalid_argument("MpiGroupMailboxChannel: mailbox protocol mismatch");
    }
    if (read_u64(OFF_MAILBOX_BYTES) != MAILBOX_BYTES ||
        read_u32(OFF_WORLD_SIZE) != static_cast<uint32_t>(world_size_)) {
        throw std::invalid_argument("MpiGroupMailboxChannel: mailbox layout or world size mismatch");
    }
    for (size_t offset = RESERVED_OFFSET; offset < HEADER_BYTES; ++offset) {
        if (mailbox_[offset] != 0) {
            throw std::invalid_argument("MpiGroupMailboxChannel: reserved header bytes must be zero");
        }
    }
}

int32_t MpiGroupMailboxChannel::load_i32(size_t offset) const {
    int32_t value = 0;
    __atomic_load(reinterpret_cast<const int32_t *>(mailbox_ + offset), &value, __ATOMIC_ACQUIRE);
    return value;
}

void MpiGroupMailboxChannel::store_i32(size_t offset, int32_t value) {
    __atomic_store(reinterpret_cast<int32_t *>(mailbox_ + offset), &value, __ATOMIC_RELEASE);
}

void MpiGroupMailboxChannel::wake_request_waiter() {
    mpi_group_mailbox::wake_word(reinterpret_cast<int32_t *>(mailbox_ + mpi_group_mailbox::OFF_REQUEST_STATE));
}

uint32_t MpiGroupMailboxChannel::read_u32(size_t offset) const {
    uint32_t value = 0;
    std::memcpy(&value, mailbox_ + offset, sizeof(value));
    return value;
}

uint64_t MpiGroupMailboxChannel::read_u64(size_t offset) const {
    uint64_t value = 0;
    std::memcpy(&value, mailbox_ + offset, sizeof(value));
    return value;
}

void MpiGroupMailboxChannel::write_u32(size_t offset, uint32_t value) {
    std::memcpy(mailbox_ + offset, &value, sizeof(value));
}

void MpiGroupMailboxChannel::write_u64(size_t offset, uint64_t value) {
    std::memcpy(mailbox_ + offset, &value, sizeof(value));
}

std::string MpiGroupMailboxChannel::terminal_reason() const {
    using namespace mpi_group_mailbox;
    const bool exited = load_i32(OFF_LAUNCHER_EXITED) != 0;
    const auto state = static_cast<RequestState>(load_i32(OFF_REQUEST_STATE));
    std::string reason;
    if (!exited || state == RequestState::TASK_FAILED) {
        const size_t size = std::min(static_cast<size_t>(read_u32(OFF_ERROR_BYTES)), ERROR_BYTES);
        reason.assign(reinterpret_cast<const char *>(mailbox_ + ERROR_OFFSET), size);
    } else if (state == RequestState::TASK_ACCEPTED) {
        const int32_t size = load_i32(OFF_FIRST_ERROR_BYTES);
        if (size > 0 && static_cast<size_t>(size) <= ERROR_BYTES) {
            reason.assign(reinterpret_cast<const char *>(mailbox_ + RESPONSE_OFFSET), size);
        }
    }
    if (exited) {
        if (!reason.empty()) reason += "; ";
        reason += "mpirun exited unexpectedly with status " + std::to_string(load_i32(OFF_LAUNCHER_EXIT_STATUS));
    }
    return reason;
}

void MpiGroupMailboxChannel::mark_terminal(const std::string &reason) {
    using namespace mpi_group_mailbox;
    const size_t size = std::min(reason.size(), ERROR_BYTES);
    if (size > 0) std::memcpy(mailbox_ + ERROR_OFFSET, reason.data(), size);
    write_u32(OFF_ERROR_BYTES, static_cast<uint32_t>(size));
    store_i32(OFF_GROUP_STATE, static_cast<int32_t>(GroupState::TERMINAL));
    store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::TASK_FAILED));
    wake_request_waiter();
}

void MpiGroupMailboxChannel::kill_mpirun_group() const {
    if (mpirun_pid_ <= 0) return;
    (void)::kill(-mpirun_pid_, SIGKILL);
    (void)::kill(mpirun_pid_, SIGKILL);
}

bool MpiGroupMailboxChannel::terminal() const {
    return load_i32(mpi_group_mailbox::OFF_GROUP_STATE) ==
           static_cast<int32_t>(mpi_group_mailbox::GroupState::TERMINAL);
}

void MpiGroupMailboxChannel::request_task_cancel(int32_t rank, uint64_t command_sequence) {
    std::lock_guard<std::mutex> lock(cancel_mu_);
    auto &command = rank_commands_.at(rank);
    command.cancelled = command_sequence;
    if (command.active == command_sequence)
        __atomic_store_n(
            reinterpret_cast<uint64_t *>(mailbox_ + mpi_group_mailbox::OFF_CANCEL_SEQUENCE), active_task_sequence_,
            __ATOMIC_RELEASE
        );
}

std::vector<std::vector<uint8_t>> MpiGroupMailboxChannel::run_exchange(
    const std::vector<std::vector<uint8_t>> &frames, mpi_group_mailbox::Opcode opcode, mpi_group_mailbox::Target target,
    int32_t target_rank
) {
    using namespace mpi_group_mailbox;
    if (frames.empty()) throw std::invalid_argument("MpiGroupMailboxChannel: request requires a payload");
    if (target == Target::PER_RANK && frames.size() != static_cast<size_t>(world_size_)) {
        throw std::invalid_argument("MpiGroupMailboxChannel: per-rank request must include every rank");
    }
    if (target != Target::PER_RANK && frames.size() != 1) {
        throw std::invalid_argument("MpiGroupMailboxChannel: rank/group request requires one payload");
    }
    size_t encoded_request_bytes = 4 + 4 * frames.size();
    for (const auto &frame : frames) {
        if (frame.size() > UINT32_MAX || frame.size() > PAYLOAD_BYTES ||
            encoded_request_bytes > PAYLOAD_BYTES - frame.size()) {
            throw std::invalid_argument("MpiGroupMailboxChannel: request frame vector exceeds mailbox capacity");
        }
        encoded_request_bytes += frame.size();
    }
    if (target == Target::RANK && (target_rank < 0 || target_rank >= world_size_)) {
        throw std::invalid_argument("MpiGroupMailboxChannel: target rank is outside the group");
    }
    const auto group_state = static_cast<GroupState>(load_i32(OFF_GROUP_STATE));
    if (group_state == GroupState::TERMINAL) {
        throw std::runtime_error("MpiGroupMailboxChannel: group is terminal: " + terminal_reason());
    }
    if (group_state != GroupState::READY) {
        throw std::runtime_error("MpiGroupMailboxChannel: group is not ready");
    }
    if (static_cast<RequestState>(load_i32(OFF_REQUEST_STATE)) != RequestState::IDLE) {
        throw std::runtime_error("MpiGroupMailboxChannel: request lane is not idle");
    }

    const uint64_t sequence = next_sequence_++;
    if (opcode == Opcode::TASK) {
        // Translate each endpoint's ordered command number to the shared
        // request number, including requests cancelled during group assembly.
        std::lock_guard<std::mutex> lock(cancel_mu_);
        active_task_sequence_ = sequence;
        for (auto &command : rank_commands_)
            command.active = 0;
        uint64_t cancelled_sequence = 0;
        for (size_t i = 0; i < frames.size(); ++i) {
            auto &command = rank_commands_.at(target == Target::PER_RANK ? i : static_cast<size_t>(target_rank));
            command.active = remote_l3::decode_frame_header(frames[i].data(), frames[i].size()).sequence;
            if (command.active == command.cancelled) cancelled_sequence = sequence;
        }
        __atomic_store_n(
            reinterpret_cast<uint64_t *>(mailbox_ + OFF_CANCEL_SEQUENCE), cancelled_sequence, __ATOMIC_RELEASE
        );
    }
    const uint32_t count = static_cast<uint32_t>(frames.size());
    std::memcpy(mailbox_ + REQUEST_OFFSET, &count, sizeof(count));
    size_t request_offset = REQUEST_OFFSET + 4;
    for (const auto &frame : frames) {
        const uint32_t frame_size = static_cast<uint32_t>(frame.size());
        std::memcpy(mailbox_ + request_offset, &frame_size, sizeof(frame_size));
        request_offset += 4;
    }
    for (const auto &frame : frames) {
        if (!frame.empty()) std::memcpy(mailbox_ + request_offset, frame.data(), frame.size());
        request_offset += frame.size();
    }
    write_u64(OFF_SEQUENCE_ID, sequence);
    write_u32(OFF_OPCODE, static_cast<uint32_t>(opcode));
    write_u32(OFF_TARGET, static_cast<uint32_t>(target));
    std::memcpy(mailbox_ + OFF_TARGET_RANK, &target_rank, sizeof(target_rank));
    write_u32(OFF_REQUEST_COUNT, count);
    write_u32(OFF_REQUEST_BYTES, static_cast<uint32_t>(encoded_request_bytes));
    write_u32(OFF_RESPONSE_COUNT, 0);
    write_u32(OFF_RESPONSE_BYTES, 0);
    store_i32(OFF_FIRST_ERROR_BYTES, 0);
    write_u32(OFF_ERROR_BYTES, 0);
    const RequestState ready_state =
        opcode == Opcode::SHUTDOWN ? RequestState::SHUTDOWN_READY : RequestState::REQUEST_READY;
    store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(ready_state));
    wake_request_waiter();

    const Deadline deadline = deadline_from_now(runtime_timeout_s_);
    while (true) {
        const auto state = static_cast<RequestState>(load_i32(OFF_REQUEST_STATE));
        if (state == RequestState::TASK_DONE && !terminal()) {
            const uint32_t response_count = read_u32(OFF_RESPONSE_COUNT);
            const size_t response_bytes = read_u32(OFF_RESPONSE_BYTES);
            const uint32_t expected_count = target == Target::PER_RANK ? static_cast<uint32_t>(world_size_) : 1U;
            const size_t prefix_bytes = 4 + 4 * static_cast<size_t>(response_count);
            if (response_count != expected_count || response_bytes < prefix_bytes || response_bytes > PAYLOAD_BYTES) {
                mark_terminal("MPI group mailbox returned an invalid response vector");
                kill_mpirun_group();
                throw std::runtime_error("MpiGroupMailboxChannel: invalid response vector");
            }
            uint32_t encoded_count = 0;
            std::memcpy(&encoded_count, mailbox_ + RESPONSE_OFFSET, sizeof(encoded_count));
            if (encoded_count != response_count) {
                mark_terminal("MPI group mailbox response vector length mismatch");
                kill_mpirun_group();
                throw std::runtime_error("MpiGroupMailboxChannel: response vector length mismatch");
            }
            std::vector<uint32_t> payload_sizes(response_count);
            size_t total_payload_bytes = 0;
            for (uint32_t i = 0; i < response_count; ++i) {
                std::memcpy(
                    &payload_sizes[i], mailbox_ + RESPONSE_OFFSET + 4 + 4 * static_cast<size_t>(i),
                    sizeof(payload_sizes[i])
                );
                total_payload_bytes += payload_sizes[i];
            }
            if (prefix_bytes + total_payload_bytes != response_bytes) {
                mark_terminal("MPI group mailbox response vector length mismatch");
                kill_mpirun_group();
                throw std::runtime_error("MpiGroupMailboxChannel: response vector length mismatch");
            }
            std::vector<std::vector<uint8_t>> responses;
            responses.reserve(response_count);
            size_t response_offset = RESPONSE_OFFSET + prefix_bytes;
            for (uint32_t payload_size : payload_sizes) {
                std::vector<uint8_t> response(payload_size);
                if (payload_size > 0) {
                    std::memcpy(response.data(), mailbox_ + response_offset, payload_size);
                }
                response_offset += payload_size;
                responses.push_back(std::move(response));
            }
            store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::IDLE));
            return responses;
        }
        if (state == RequestState::SHUTDOWN_DONE && !terminal()) {
            store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::IDLE));
            return {{}};
        }
        if (state == RequestState::TASK_FAILED || terminal()) {
            const std::string reason = terminal_reason();
            if (!terminal()) store_i32(OFF_REQUEST_STATE, static_cast<int32_t>(RequestState::IDLE));
            throw std::runtime_error(
                "MpiGroupMailboxChannel: MPI group request failed" + (reason.empty() ? std::string() : ": " + reason)
            );
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::string reason = "MPI group mailbox request timed out at sequence " + std::to_string(sequence);
            const int32_t bytes = load_i32(OFF_FIRST_ERROR_BYTES);
            if (bytes > 0 && static_cast<size_t>(bytes) <= ERROR_BYTES) {
                reason = std::string(reinterpret_cast<const char *>(mailbox_ + RESPONSE_OFFSET), bytes) + "; " + reason;
            }
            mark_terminal(reason);
            kill_mpirun_group();
            throw std::runtime_error("MpiGroupMailboxChannel: " + reason);
        }
    }
}

std::vector<uint8_t> MpiGroupMailboxChannel::exchange(const std::vector<uint8_t> &frame, int32_t target_rank) {
    std::lock_guard<std::mutex> lock(lane_mu_);
    const auto decoded = remote_l3::decode_frame(frame);
    mpi_group_mailbox::Opcode opcode = mpi_group_mailbox::Opcode::CONTROL;
    mpi_group_mailbox::Target target = mpi_group_mailbox::Target::RANK;
    if (decoded.header.frame_type == remote_l3::FrameType::TASK) {
        opcode = mpi_group_mailbox::Opcode::TASK;
    } else if (decoded.header.frame_type == remote_l3::FrameType::HEALTH) {
        opcode = mpi_group_mailbox::Opcode::PING;
        target = mpi_group_mailbox::Target::GROUP;
        target_rank = -1;
    } else if (decoded.header.frame_type == remote_l3::FrameType::CONTROL) {
        if ((decoded.header.flags & remote_l3::FRAME_FLAG_GROUP_TARGET) != 0) {
            target = mpi_group_mailbox::Target::GROUP;
            target_rank = -1;
        }
    } else {
        throw std::runtime_error("MpiGroupMailboxChannel: unsupported request frame type");
    }
    auto responses = run_exchange({frame}, opcode, target, target_rank);
    return std::move(responses.front());
}

std::vector<uint8_t> MpiGroupMailboxChannel::exchange_group_task(
    const std::vector<uint8_t> &frame, int32_t target_rank, uint64_t task_slot, int32_t group_size
) {
    if (group_size != world_size_) {
        // Existing submit_next_level_group permits subsets. Keep that behavior
        // as ordered rank-targeted requests; only a full MPI group is batched
        // into one PER_RANK mailbox envelope.
        return exchange(frame, target_rank);
    }
    if (target_rank < 0 || target_rank >= world_size_) {
        throw std::invalid_argument("MpiGroupMailboxChannel: group task target rank is outside the group");
    }

    // Rendezvous timeouts fail only the waiting task: an incomplete arrival
    // means the L4 dispatched an inconsistent group, not that a rank is
    // wedged. Killing the mpirun process group is reserved for the mailbox
    // round trip itself (run_exchange), which runs under lane_mu_.
    const Deadline deadline = deadline_from_now(runtime_timeout_s_);
    bool leader = false;
    std::vector<std::vector<uint8_t>> frames;
    {
        std::unique_lock<std::mutex> lock(group_mu_);
        while (group_active_ && group_task_slot_ != task_slot) {
            if (group_cv_.wait_until(lock, deadline) == std::cv_status::timeout && group_active_ &&
                group_task_slot_ != task_slot) {
                throw std::runtime_error("MpiGroupMailboxChannel: timed out waiting for the prior group task batch");
            }
        }
        if (!group_active_) {
            group_active_ = true;
            group_done_ = false;
            group_leader_running_ = false;
            group_task_slot_ = task_slot;
            group_arrived_ = 0;
            group_departed_ = 0;
            group_frames_.assign(static_cast<size_t>(world_size_), {});
            group_replies_.clear();
            group_error_ = nullptr;
        }
        if (group_frames_.size() != static_cast<size_t>(world_size_)) {
            throw std::runtime_error("MpiGroupMailboxChannel: group task batch already dispatched for this slot");
        }
        auto &rank_frame = group_frames_[static_cast<size_t>(target_rank)];
        if (!rank_frame.empty()) {
            throw std::runtime_error("MpiGroupMailboxChannel: duplicate rank in one MPI group task");
        }
        rank_frame = frame;
        ++group_arrived_;
        if (group_arrived_ == world_size_) {
            leader = true;
            group_leader_running_ = true;
            frames = std::move(group_frames_);
            group_frames_.clear();
        }
    }

    if (leader) {
        try {
            std::lock_guard<std::mutex> lane_lock(lane_mu_);
            auto replies =
                run_exchange(frames, mpi_group_mailbox::Opcode::TASK, mpi_group_mailbox::Target::PER_RANK, -1);
            std::lock_guard<std::mutex> group_lock(group_mu_);
            group_replies_ = std::move(replies);
            group_done_ = true;
            group_leader_running_ = false;
        } catch (...) {
            std::lock_guard<std::mutex> group_lock(group_mu_);
            group_error_ = std::current_exception();
            group_done_ = true;
            group_leader_running_ = false;
        }
        group_cv_.notify_all();
    }

    std::unique_lock<std::mutex> lock(group_mu_);
    while (!group_done_) {
        // A timed wait may reacquire the mutex after the leader has completed.
        if (group_cv_.wait_until(lock, deadline) == std::cv_status::timeout && !group_done_) {
            if (group_leader_running_) {
                // All ranks arrived. Share the leader's bounded mailbox result,
                // including any rank diagnostic published before a timeout. The
                // leader's runtime timeout starts at the last arrival, so an early
                // follower may wait nearly two runtime timeouts in total.
                group_cv_.wait(lock, [this] {
                    return group_done_;
                });
                break;
            }
            // No leader formed: withdraw this rank's frame for the next batch.
            group_frames_[static_cast<size_t>(target_rank)].clear();
            --group_arrived_;
            if (group_arrived_ == 0) {
                group_active_ = false;
                group_replies_.clear();
                group_error_ = nullptr;
            }
            lock.unlock();
            group_cv_.notify_all();
            throw std::runtime_error("MpiGroupMailboxChannel: group task batching timed out waiting for all ranks");
        }
    }
    std::exception_ptr error = group_error_;
    std::vector<uint8_t> reply;
    if (error == nullptr) {
        if (group_replies_.size() != static_cast<size_t>(world_size_)) {
            error = std::make_exception_ptr(
                std::runtime_error("MpiGroupMailboxChannel: MPI group task reply count mismatch")
            );
        } else {
            reply = std::move(group_replies_[static_cast<size_t>(target_rank)]);
        }
    }
    ++group_departed_;
    if (group_departed_ == world_size_) {
        group_active_ = false;
        group_done_ = false;
        group_frames_.clear();
        group_replies_.clear();
        group_error_ = nullptr;
        group_cv_.notify_all();
    }
    lock.unlock();
    if (error != nullptr) std::rethrow_exception(error);
    return reply;
}

void MpiGroupMailboxChannel::shutdown(const std::vector<uint8_t> &frame) {
    std::lock_guard<std::mutex> lock(lane_mu_);
    if (shutdown_sent_ || terminal()) return;
    shutdown_sent_ = true;
    (void)run_exchange({frame}, mpi_group_mailbox::Opcode::SHUTDOWN, mpi_group_mailbox::Target::GROUP, -1);
}

MpiGroupMailboxTransport::MpiGroupMailboxTransport(
    std::shared_ptr<MpiGroupMailboxChannel> channel, int32_t target_rank
) :
    channel_(std::move(channel)),
    target_rank_(target_rank) {
    if (!channel_) throw std::invalid_argument("MpiGroupMailboxTransport: null channel");
    if (target_rank_ < 0) throw std::invalid_argument("MpiGroupMailboxTransport: target rank must be non-negative");
}

MpiGroupMailboxTransport::~MpiGroupMailboxTransport() {
    {
        std::lock_guard<std::mutex> lock(progress_mu_);
        progress_stop_ = true;
    }
    progress_cv_.notify_all();
    if (progress_thread_.joinable()) progress_thread_.join();
}

void MpiGroupMailboxTransport::submit_frame(const std::vector<uint8_t> &frame) {
    if (pending_) throw std::runtime_error("MpiGroupMailboxTransport: a request is already pending");
    pending_frame_ = frame;
    pending_ = true;
}

std::vector<uint8_t>
MpiGroupMailboxTransport::wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double) {
    if (!pending_) throw std::runtime_error("MpiGroupMailboxTransport: no request is pending");
    auto frame = std::move(pending_frame_);
    pending_frame_.clear();
    pending_ = false;
    auto reply = channel_->exchange(frame, target_rank_);
    auto decoded = remote_l3::decode_frame(reply);
    if (decoded.header.frame_type != frame_type || decoded.header.sequence != sequence) {
        throw std::runtime_error("MpiGroupMailboxTransport: reply frame type or sequence mismatch");
    }
    return reply;
}

void MpiGroupMailboxTransport::start_progress(ProgressRequest request) {
    std::lock_guard<std::mutex> lock(progress_mu_);
    if (progress_stop_) throw std::runtime_error("MpiGroupMailboxTransport: transport is shut down");
    if (progress_active_) throw std::logic_error("MpiGroupMailboxTransport: progress command is already active");
    if (!progress_thread_.joinable()) {
        progress_thread_ = std::thread([this]() {
            progress_worker();
        });
    }
    progress_request_ = std::move(request);
    progress_reply_.clear();
    progress_error_ = nullptr;
    progress_done_ = false;
    progress_active_ = true;
    progress_cv_.notify_all();
}

void MpiGroupMailboxTransport::progress_worker() {
    for (;;) {
        ProgressRequest request;
        {
            std::unique_lock<std::mutex> lock(progress_mu_);
            progress_cv_.wait(lock, [this]() {
                return progress_stop_ || (progress_active_ && !progress_done_);
            });
            if (progress_stop_) return;
            request = progress_request_;
        }
        std::vector<uint8_t> reply;
        std::exception_ptr error;
        try {
            reply =
                request.group ?
                    channel_->exchange_group_task(request.frame, target_rank_, request.task_slot, request.group_size) :
                    channel_->exchange(request.frame, target_rank_);
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(progress_mu_);
            progress_reply_ = std::move(reply);
            progress_error_ = error;
            progress_done_ = true;
        }
        progress_cv_.notify_all();
    }
}

void MpiGroupMailboxTransport::submit_progress_frame(const std::vector<uint8_t> &frame) {
    ProgressRequest request;
    request.frame = frame;
    start_progress(std::move(request));
}

void MpiGroupMailboxTransport::submit_group_progress_frame(
    const std::vector<uint8_t> &frame, uint64_t task_slot, int32_t, int32_t group_size
) {
    ProgressRequest request;
    request.frame = frame;
    request.group = true;
    request.task_slot = task_slot;
    request.group_size = group_size;
    start_progress(std::move(request));
}

bool MpiGroupMailboxTransport::poll_progress_reply(
    remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply
) {
    std::exception_ptr error;
    {
        std::lock_guard<std::mutex> lock(progress_mu_);
        if (!progress_active_) throw std::logic_error("MpiGroupMailboxTransport: no progress command is active");
        if (!progress_done_) return false;
        progress_active_ = false;
        progress_done_ = false;
        error = progress_error_;
        progress_error_ = nullptr;
        reply = std::move(progress_reply_);
        progress_reply_.clear();
    }
    if (error != nullptr) std::rethrow_exception(error);
    const auto decoded = remote_l3::decode_frame(reply);
    if (decoded.header.frame_type != frame_type || decoded.header.sequence != sequence) {
        throw std::runtime_error("MpiGroupMailboxTransport: reply frame type or sequence mismatch");
    }
    return true;
}

void MpiGroupMailboxTransport::shutdown() {
    {
        std::lock_guard<std::mutex> lock(progress_mu_);
        progress_stop_ = true;
    }
    progress_cv_.notify_all();
    if (!pending_) return;
    auto frame = std::move(pending_frame_);
    pending_frame_.clear();
    pending_ = false;
    channel_->shutdown(frame);
}

RemoteL3Endpoint::RemoteL3Endpoint(
    int32_t worker_id, uint64_t session_id, std::string transport_name, std::unique_ptr<RemoteL3Transport> transport,
    WorkerEndpointKind endpoint_kind, bool stage_l3_host_buffers, bool stage_l2_host_none, bool local_host
) :
    session_id_(session_id),
    transport_(std::move(transport)) {
    if (worker_id < 0) throw std::invalid_argument("RemoteL3Endpoint: worker_id must be non-negative");
    if (session_id == 0) throw std::invalid_argument("RemoteL3Endpoint: session_id must be non-zero");
    if (!transport_) throw std::invalid_argument("RemoteL3Endpoint: null transport");
    caps_.kind = endpoint_kind;
    caps_.worker_id = worker_id;
    caps_.remote = true;
    caps_.supports_task_dispatch = true;
    caps_.supports_control = true;
    caps_.supports_host_staging = endpoint_kind == WorkerEndpointKind::REMOTE_L2 || stage_l3_host_buffers;
    caps_.supports_host_stage_barrier = caps_.supports_host_staging && transport_->supports_deferred_progress();
    caps_.local_host = local_host;
    caps_.supports_host_none = stage_l3_host_buffers || stage_l2_host_none;
    caps_.transport = std::move(transport_name);
    if (endpoint_kind == WorkerEndpointKind::REMOTE_L2) {
        caps_.max_inflight_tasks = transport_->task_pipeline_depth();
        caps_.supports_frame_staging = caps_.max_inflight_tasks > 1;
    }
}

MpiGroupMailboxEndpoint::MpiGroupMailboxEndpoint(
    int32_t worker_id, uint64_t session_id, int32_t rank, std::shared_ptr<MpiGroupMailboxChannel> channel
) :
    RemoteL3Endpoint(
        worker_id, session_id, "mpi-group-mailbox",
        std::make_unique<MpiGroupMailboxTransport>(std::move(channel), rank), WorkerEndpointKind::MPI_GROUP_MAILBOX
    ) {}

bool RemoteL3Endpoint::group_host_ready(const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar) const {
    // Imported descriptors stay pinned to the run until its last use. A missing
    // import keeps the entire group on the normal Host preparation barrier.
    std::lock_guard<std::mutex> lock(command_mu_);
    for (size_t i = 0; i < sidecar.host_fds.size(); ++i) {
        if (sidecar.host_fds[i] < 0) continue;
        if (i >= static_cast<size_t>(args.tensor_count()) ||
            !host_imports_.count(host_import_key(args.tensor(static_cast<int32_t>(i)).buffer.identity)))
            return false;
    }
    return true;
}

remote_l3::TaskPayloadWire RemoteL3Endpoint::build_task_payload(
    const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks, HostStage &stage
) {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest = slot.callable.digest;
    payload.config = slot.config;

    const TaskArgs &a = slot.args(group_index);
    if (!a.ccu_bindings().empty())
        throw std::invalid_argument("CCU bindings are local L3-to-CHIP metadata, not remote L3 arguments");
    const RemoteTaskArgsSidecar &sidecar = slot.remote_sidecar_for(group_index);
    if (!sidecar.tensors.empty() && sidecar.tensors.size() != static_cast<size_t>(a.tensor_count())) {
        throw std::runtime_error(
            "RemoteL3Endpoint::build_task_payload: remote sidecar tensor count does not match TaskArgs"
        );
    }
    payload.args.inline_payload = sidecar.inline_payload;
    payload.args.domain_contexts = sidecar.domain_contexts;
    payload.args.tensors.reserve(static_cast<size_t>(a.tensor_count()));
    payload.args.remote_desc.reserve(static_cast<size_t>(a.tensor_count()));

    const auto host_staging = caps_.supports_host_staging ? remote_l3::plan_host_staging(
                                                                a, sidecar, caps_.kind == WorkerEndpointKind::REMOTE_L3,
                                                                caps_.supports_host_none, caps_.local_host
                                                            ) :
                                                            std::vector<remote_l3::HostStagingRange>{};
    for (int32_t i = 0; i < a.tensor_count(); ++i) {
        const Tensor &ref = a.tensor(i);
        RemoteTensorSidecar tensor_sidecar{};
        if (!sidecar.tensors.empty()) tensor_sidecar = sidecar.tensors[static_cast<size_t>(i)];
        if (!host_staging.empty() && host_staging[static_cast<size_t>(i)].size != 0) {
            const auto &staging = host_staging[static_cast<size_t>(i)];
            const auto size = staging.size;
            auto &inline_bytes = payload.args.inline_payload;
            auto *address = reinterpret_cast<uint8_t *>(staging.address);
            tensor_sidecar.present = true;
            auto &desc = tensor_sidecar.desc;
            desc.address_space = RemoteAddressSpace::HOST_INLINE;
            desc.owner_worker_id = 0;
            desc.nbytes = size;
            desc.inline_payload_offset = inline_bytes.size();
            desc.inline_payload_len = size;
            if (staging.fd >= 0) {
                stage.imports.push_back(
                    {sidecar.host_socket, staging.fd, host_import_key(ref.buffer.identity), ref.buffer.nbytes,
                     ref.buffer.access}
                );
                desc.flags |= remote_l3::HOST_FD;
                desc.inline_payload_offset = desc.inline_payload_len = 0;
            } else {
                // Copy only logical elements. Never send or overwrite holes in a strided Host view.
                auto mask = host_view_copy_mask(ref);
                const auto element_size = static_cast<size_t>(get_element_size(ref.dtype));
                if (staging.staged) {
                    if (!stage.token) {
                        if (!transport_->supports_deferred_progress())
                            throw std::invalid_argument("large Host arguments require Direct MPI progress");
                        stage.token = next_stage_++;
                        stage.phase = StagePhase::OPEN;
                    }
                    stage.views.push_back({static_cast<uint32_t>(i), staging, element_size, std::move(mask)});
                    if (staging.writes) stage.views.back().result.resize(size);
                    desc.flags |= remote_l3::HOST_STAGED;
                    desc.generation = stage.token;
                    desc.inline_payload_offset = desc.inline_payload_len = 0;
                } else {
                    const auto offset = inline_bytes.size();
                    inline_bytes.resize(offset + size);
                    if (staging.reads) copy_host_view(inline_bytes.data() + offset, address, size, element_size, mask);
                    if (staging.writes) host_writebacks.push_back({address, size, element_size, std::move(mask)});
                }
            }
            if (staging.writes) desc.flags |= remote_l3::HOST_INLINE_WRITEBACK;
            if (caps_.kind == WorkerEndpointKind::REMOTE_L3) {
                desc.flags |= remote_l3::host_inline_l3_args_flags(a.tag(i), a.transfer(i));
            } else if (staging.fd >= 0 || a.transfer(i) == TensorTransfer::NONE) {
                // CHIP signature directions, rather than the parent DAG tags, govern writeback.
                const auto tag = !staging.writes ? TensorArgType::INPUT :
                                 staging.reads   ? TensorArgType::INOUT :
                                                   TensorArgType::OUTPUT_EXISTING;
                desc.flags |= remote_l3::host_inline_l3_args_flags(tag, a.transfer(i));
            }

            Tensor wire_tensor = ref;
            wire_tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
            if (staging.fd < 0) wire_tensor.buffer.nbytes = size;
            wire_tensor.buffer.body_len = 0;
            std::memset(wire_tensor.buffer.body, 0, sizeof(wire_tensor.buffer.body));
            if (staging.fd < 0) wire_tensor.byte_offset = 0;
            payload.args.tensors.push_back(wire_tensor);
            payload.args.transfers.push_back(a.transfer(i));
            payload.args.remote_desc.push_back(tensor_sidecar);
            continue;
        }
        // The sidecar is the sole authority for a remote argument's backing, so the sender's own
        // backing never crosses: an arg bound for a remote worker is a REMOTE_SIDECAR placeholder
        // whose identity names the remote buffer. Orchestrator::validate_remote_sidecars rejects a
        // local backing alongside a sidecar at submit; this is the encoder's own guard.
        if (ref.buffer.backend_kind != static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR)) {
            throw std::runtime_error(
                "RemoteL3Endpoint::build_task_payload: a remote task arg must carry no local backing"
            );
        }
        // Every argument's backing is named by its own sidecar, so an absent one leaves the
        // placeholder naming nothing the runner could resolve.
        if (!tensor_sidecar.present) {
            throw std::runtime_error("RemoteL3Endpoint::build_task_payload: tensor submitted without remote sidecar");
        }
        payload.args.tensors.push_back(ref);
        payload.args.transfers.push_back(a.transfer(i));
        payload.args.remote_desc.push_back(tensor_sidecar);
    }
    payload.args.scalars.reserve(static_cast<size_t>(a.scalar_count()));
    for (int32_t i = 0; i < a.scalar_count(); ++i)
        payload.args.scalars.push_back(a.scalar(i));
    return payload;
}

void RemoteL3Endpoint::finish_progress_command(uint64_t sequence) {
    if (sequence != 0 && command_lane_.in_flight()) command_lane_.finish_reply(sequence);
    pending_task_ = {};
    command_cv_.notify_all();
}

remote_l3::TaskPayloadWire RemoteL3Endpoint::build_sub_task_payload(
    const Ring &ring, const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks
) {
    struct Backing {
        BufferDescriptor descriptor;
        size_t size;
        size_t inline_offset{0};
        uint8_t *base{nullptr};
    };
    const TaskArgs &args = slot.args(group_index);
    if (!args.ccu_bindings().empty()) throw std::invalid_argument("MPI SubWorker requires Host arguments");
    std::vector<Backing> backings;
    std::vector<size_t> backing_indices;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto &tensor = args.tensor(i);
        const auto &desc = tensor.buffer;
        const auto transfer = args.transfer(i);
        if (desc.address_space != static_cast<uint8_t>(AddressSpace::HOST) ||
            (transfer != TensorTransfer::NONE && transfer != TensorTransfer::H2D)) {
            throw std::invalid_argument("MPI SubWorker requires Host tensor arguments with NONE or H2D transfer");
        }
        const auto extent = tensor_extent_bytes(tensor);
        if (extent == 0 || tensor.byte_offset > desc.nbytes || extent > desc.nbytes - tensor.byte_offset) {
            throw std::invalid_argument("MPI SubWorker tensor view exceeds its backing");
        }
        const auto end = tensor.byte_offset + extent;
        if (end > remote_l3::MAX_INLINE_PAYLOAD_BYTES) {
            throw std::invalid_argument("MPI SubWorker Host tensor staging exceeds the inline byte limit");
        }
        const auto found = std::find_if(backings.begin(), backings.end(), [&](const auto &backing) {
            return backing.descriptor.identity == desc.identity;
        });
        backing_indices.push_back(static_cast<size_t>(found - backings.begin()));
        if (found == backings.end()) {
            backings.push_back({desc, static_cast<size_t>(end)});
        } else {
            if (!(found->descriptor == desc))
                throw std::invalid_argument("MPI SubWorker arguments disagree about their shared Host backing");
            found->size = std::max(found->size, static_cast<size_t>(end));
        }
    }

    remote_l3::TaskPayloadWire payload;
    payload.callable_digest = slot.callable.digest;
    payload.config = slot.config;
    auto &wire = payload.args;
    for (auto &backing : backings) {
        if (backing.size > remote_l3::MAX_INLINE_PAYLOAD_BYTES - wire.inline_payload.size())
            throw std::invalid_argument("MPI SubWorker Host tensor staging exceeds the inline byte limit");
        backing.inline_offset = wire.inline_payload.size();
        wire.inline_payload.resize(backing.inline_offset + backing.size);
        const auto &desc = backing.descriptor;
        if (is_fork_host_buffer(desc)) {
            uint64_t base = 0;
            std::memcpy(&base, desc.body, sizeof(base));
            if (base == 0 || base > std::numeric_limits<uintptr_t>::max() - backing.size)
                throw std::invalid_argument("MPI SubWorker Host tensor address range overflows");
            backing.base = reinterpret_cast<uint8_t *>(base);
        } else {
            backing.base = ring.resolve_local_heap(desc);
        }
    }

    size_t writeback_size = 0;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        Tensor tensor = args.tensor(i);
        const auto &backing = backings[backing_indices[static_cast<size_t>(i)]];
        const auto access = static_cast<AccessMode>(tensor.buffer.access);
        auto tag = args.tag(i);
        if (tag == TensorArgType::NO_DEP) {
            // The scheduler has consumed NO_DEP. SUB carries only the copy direction.
            if (access == AccessMode::READ) tag = TensorArgType::INPUT;
            if (access == AccessMode::WRITE) tag = TensorArgType::OUTPUT_EXISTING;
        }
        const bool reads = tag != TensorArgType::OUTPUT && tag != TensorArgType::OUTPUT_EXISTING;
        const bool writes = tag != TensorArgType::INPUT;
        if ((reads && access == AccessMode::WRITE) || (writes && access == AccessMode::READ))
            throw std::invalid_argument("MPI SubWorker Host tensor access does not cover the task argument direction");

        auto *address = backing.base + tensor.byte_offset;
        const auto extent = static_cast<size_t>(tensor_extent_bytes(tensor));
        const auto element_size = get_element_size(tensor.dtype);
        auto copy_mask = host_view_copy_mask(tensor);
        if (reads)
            copy_host_view(
                wire.inline_payload.data() + backing.inline_offset + tensor.byte_offset, address, extent, element_size,
                copy_mask
            );
        if (writes) {
            if (extent > remote_l3::MAX_INLINE_PAYLOAD_BYTES - writeback_size)
                throw std::invalid_argument("MPI SubWorker Host tensor writeback exceeds the inline byte limit");
            writeback_size += extent;
            host_writebacks.push_back({address, extent, element_size, std::move(copy_mask)});
        }

        RemoteTensorSidecar sidecar{};
        sidecar.present = true;
        auto &desc = sidecar.desc;
        desc.address_space = RemoteAddressSpace::HOST_INLINE;
        desc.owner_worker_id = 0;
        desc.nbytes = backing.size;
        desc.inline_payload_offset = backing.inline_offset;
        desc.inline_payload_len = backing.size;
        desc.flags = remote_l3::host_inline_l3_args_flags(tag, args.transfer(i));
        if (writes) desc.flags |= remote_l3::HOST_INLINE_WRITEBACK;
        tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
        tensor.buffer.nbytes = backing.size;
        tensor.buffer.body_len = 0;
        std::memset(tensor.buffer.body, 0, sizeof(tensor.buffer.body));
        wire.tensors.push_back(tensor);
        wire.transfers.push_back(args.transfer(i));
        wire.remote_desc.push_back(sidecar);
    }
    for (int32_t i = 0; i < args.scalar_count(); ++i)
        wire.scalars.push_back(args.scalar(i));
    return payload;
}

// Progress one command at a time on the same ordered lane as TASK. A blocked
// send keeps its sequence and frame; the scheduler can still serve other ranks.
bool RemoteL3Endpoint::stage_command(
    remote_l3::ControlName name, std::vector<uint8_t> bytes, std::vector<uint8_t> &result
) {
    auto &p = pending_task_;
    if (!p.sequence) {
        p.sequence = command_lane_.begin_command();
        p.frame = remote_l3::encode_frame(
            {remote_l3::FrameType::CONTROL, session_id_, caps_.worker_id, p.sequence},
            remote_l3::encode_control({name, 1, std::move(bytes)})
        );
    }
    if (!p.frame.empty()) {
        if (!transport_->try_submit_progress_frame(p.frame)) return false;
        p.frame = {};
    }
    std::vector<uint8_t> raw;
    if (!transport_->poll_progress_reply(remote_l3::FrameType::CONTROL_REPLY, p.sequence, raw)) return false;
    const auto seq = p.sequence;
    command_lane_.finish_reply(seq);
    p.sequence = 0;
    auto reply = remote_l3::decode_frame(raw);
    if (reply.header.session_id != session_id_ || reply.header.worker_id != caps_.worker_id ||
        reply.header.sequence != seq || reply.header.frame_type != remote_l3::FrameType::CONTROL_REPLY)
        throw std::runtime_error("Host stage reply identity mismatch");
    auto ack = remote_l3::decode_control_reply(reply.payload.data(), reply.payload.size(), seq, name, 1);
    if (name == remote_l3::ControlName::OPEN_HOST_STAGE) {
        if (ack.error_code == remote_l3::OPEN_NOT_ADOPTED) {
            p.stage.ownership = StageOwnership::NONE;
            p.stage.error = "Host stage refused: " + ack.error_message;
            p.stage.phase = StagePhase::FINISHED;
            return false;
        }
        if (!ack.error_code || ack.error_code == remote_l3::OPEN_ADOPTED) p.stage.ownership = StageOwnership::ADOPTED;
    }
    if (ack.error_code && name == remote_l3::ControlName::IMPORT_HOST_FD) {
        // A rejected mapping consumed the FD packet, but no TASK was admitted.
        p.stage.error = "Host FD import failed: " + ack.error_message;
        p.stage.phase = StagePhase::FINISHED;
        return false;
    }
    if (ack.error_code) throw std::runtime_error("Host stage control failed: " + ack.error_message);
    result = std::move(ack.result_bytes);
    return true;
}

bool RemoteL3Endpoint::group_prepared() {
    auto &p = pending_task_;
    if (!p.group) return true;
    std::lock_guard<std::mutex> lock(p.group->group_mu);
    if (p.group->group_failed) {
        // This member has not published a TASK. A peer's rejection does not poison its command lane.
        p.stage.error = "peer failed during Host preparation";
        p.stage.phase = p.stage.ownership == StageOwnership::ADOPTED ? StagePhase::RELEASE : StagePhase::FINISHED;
        return false;
    }
    if (!p.arrived && p.group->pending_host_prepares > 0) {
        --p.group->pending_host_prepares;
        p.arrived = true;
    }
    return p.group->pending_host_prepares == 0;
}

namespace {
// Only the FD travels out of band. Match its packet to the ordered MPI command
// and wait for the importer acknowledgement before admitting the TASK.
void send_host_fd(int socket, int fd, const std::string &key) {
    alignas(cmsghdr) unsigned char ancillary[CMSG_SPACE(sizeof(int))]{};
    iovec vec{const_cast<char *>(key.data()), key.size()};
    msghdr msg{};
    msg.msg_iov = &vec;
    msg.msg_iovlen = 1;
    msg.msg_control = ancillary;
    msg.msg_controllen = sizeof(ancillary);
    auto *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));
    ssize_t sent;
    do {
        sent = sendmsg(socket, &msg, MSG_DONTWAIT | MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent != static_cast<ssize_t>(key.size())) throw std::runtime_error("cannot send Host FD to local MPI child");
}
}  // namespace

std::vector<uint8_t> RemoteL3Endpoint::HostImport::metadata() const {
    std::vector<uint8_t> bytes(key.begin(), key.end());
    put_u64(bytes, size);
    bytes.push_back(access);
    return bytes;
}

bool RemoteL3Endpoint::advance_stage() {
    using Name = remote_l3::ControlName;
    auto &p = pending_task_;
    auto &s = p.stage;
    if (control_active_ || pending_lease_reply_) return false;
    std::vector<uint8_t> bytes, result;
    if (s.phase == StagePhase::IMPORT) {
        while (!s.imports.empty()) {
            auto &v = s.imports.back();
            if (!host_imports_.count(v.key)) {
                if (!p.sequence) {
                    bytes = v.metadata();
                    send_host_fd(v.socket, v.fd, v.key);
                }
                if (!stage_command(Name::IMPORT_HOST_FD, std::move(bytes), result)) return false;
                if (!result.empty()) throw std::runtime_error("unexpected Host FD import reply");
                host_imports_.insert(v.key);
            }
            s.imports.pop_back();
        }
        s.phase = s.token ? StagePhase::OPEN : StagePhase::TASK;
        if (!s.token) return false;
    }
    if (!p.sequence) put_u64(bytes, s.token);
    if (s.phase == StagePhase::OPEN) {
        if (!p.sequence) {
            put_u32(bytes, static_cast<uint32_t>(s.views.size()));
            for (const auto &v : s.views) {
                put_u32(bytes, v.index);
                put_u64(bytes, v.range.size);
                put_u32(bytes, (v.range.reads ? 1u : 0u) | (v.range.writes ? 2u : 0u));
            }
        }
        s.ownership = StageOwnership::UNCONFIRMED;
        if (!stage_command(Name::OPEN_HOST_STAGE, std::move(bytes), result)) return false;
        if (!result.empty()) throw std::runtime_error("unexpected Host stage response");
        s.phase = StagePhase::UPLOAD;
        return false;
    }
    if (s.phase == StagePhase::UPLOAD || s.phase == StagePhase::DOWNLOAD) {
        const bool upload = s.phase == StagePhase::UPLOAD;
        while (s.index < s.views.size()) {
            auto &v = s.views[s.index];
            if (upload ? !v.range.reads : !v.range.writes) {
                ++s.index;
                continue;
            }
            const auto n = std::min(remote_l3::STAGE_CHUNK_BYTES, v.range.size - s.cursor);
            auto *ptr = (upload ? reinterpret_cast<uint8_t *>(v.range.address) : v.result.data()) + s.cursor;
            if (!p.sequence) {
                put_u32(bytes, v.index);
                put_u64(bytes, s.cursor);
                put_u32(bytes, static_cast<uint32_t>(n));
                if (upload) {
                    const auto start = bytes.size();
                    bytes.resize(start + n);
                    copy_host_view(bytes.data() + start, ptr, n, v.element_size, v.mask, s.cursor);
                }
            }
            if (!stage_command(upload ? Name::WRITE_HOST_STAGE : Name::READ_HOST_STAGE, std::move(bytes), result))
                return false;
            if (result.size() != (upload ? 0 : n)) throw std::runtime_error("Host stage chunk size mismatch");
            if (!upload) std::memcpy(ptr, result.data(), n);
            s.cursor += n;
            if (s.cursor == v.range.size) {
                s.cursor = 0;
                ++s.index;
            }
            return false;
        }
        s.index = 0;
        s.phase = upload ? StagePhase::TASK : StagePhase::RELEASE;
        return false;
    }
    if (s.phase == StagePhase::RELEASE) {
        if (!stage_command(Name::CLOSE_HOST_STAGE, std::move(bytes), result)) return false;
        if (result.empty()) {
            s.ownership = StageOwnership::NONE;
        } else if (result.size() == 1 && result[0] == 1) {
            s.succeeded = false;
            if (s.error.empty()) s.error = "Host stage retained until teardown";
        } else {
            throw std::runtime_error("unexpected Host stage release payload");
        }
        s.phase = StagePhase::FINISHED;
    }
    return s.phase == StagePhase::FINISHED;
}

bool RemoteL3Endpoint::try_post_pending_task() {
    if (control_active_ || pending_lease_reply_) return false;
    if (pending_task_.sequence == 0) {
        pending_task_.sequence = command_lane_.begin_command();
        const remote_l3::FrameHeader header{
            pending_task_.frame_type, session_id_, caps_.worker_id, pending_task_.sequence
        };
        pending_task_.frame = remote_l3::encode_frame(header, pending_task_.payload);
        pending_task_.payload = std::vector<uint8_t>{};
    }
    if (pending_task_.frame.empty()) return true;
    if (!transport_->try_submit_progress_frame(pending_task_.frame)) return false;
    pending_task_.remote_owns_task = true;
    pending_task_.frame = std::vector<uint8_t>{};
    return true;
}

const char *RemoteL3Endpoint::task_publication_blocker() {
    std::lock_guard<std::mutex> command_lk(command_mu_);
    return pending_lease_reply_ ? kPendingLeaseTaskError : nullptr;
}

void RemoteL3Endpoint::submit_progress(Ring *ring, const WorkerDispatch &dispatch) {
    if (ring == nullptr) throw std::invalid_argument("RemoteL3Endpoint::submit_progress: null ring");
    TaskSlotState *slot = ring->slot_state(dispatch.task_slot);
    if (slot == nullptr) throw std::out_of_range("RemoteL3Endpoint::submit_progress: invalid task slot");
    std::vector<HostWriteback> host_writebacks;
    HostStage stage;
    std::vector<uint8_t> payload;
    try {
        payload = remote_l3::encode_task_payload(
            caps_.kind == WorkerEndpointKind::MPI_SUB ?
                build_sub_task_payload(*ring, *slot, dispatch.group_index, host_writebacks) :
                build_task_payload(*slot, dispatch.group_index, host_writebacks, stage)
        );
    } catch (const std::exception &e) {
        // No staged frame or sequence exists yet. A malformed successor must
        // leave the route open for the preceding run's terminal reply.
        if (dispatch.prepare_only) throw TaskPublicationRefused(e.what());
        throw;
    }

    std::lock_guard<std::mutex> command_lk(command_mu_);
    if (pending_lease_reply_) {
        throw TaskPublicationRefused(kPendingLeaseTaskError);
    }
    if (dispatch.prepare_only) {
        if (!caps_.supports_frame_staging || staged_tasks_.size() >= caps_.max_inflight_tasks - 1) {
            throw std::runtime_error("RemoteL3Endpoint: prepared lane is occupied or unavailable");
        }
        staged_tasks_.push_back(
            StagedTask{dispatch, slot->run_id, std::move(payload), std::move(host_writebacks), std::move(stage.imports)}
        );
        return;
    }
    if (transport_->supports_deferred_progress()) {
        if (pending_task_.occupied) throw std::runtime_error("RemoteL3Endpoint: task lane is occupied");
        pending_task_.occupied = true;
        pending_task_.dispatch = dispatch;
        pending_task_.run_id = slot->run_id;
        pending_task_.payload = std::move(payload);
        pending_task_.host_writebacks = std::move(host_writebacks);
        if (!stage.imports.empty()) stage.phase = StagePhase::IMPORT;
        pending_task_.stage = std::move(stage);
        if (slot->is_group() && slot->remote_sidecar_for(0).prepare_host) pending_task_.group = slot;
        if (!pending_task_.group && pending_task_.stage.phase == StagePhase::TASK) (void)try_post_pending_task();
        return;
    }
    if (pending_task_.occupied || command_lane_.in_flight()) {
        throw std::runtime_error("RemoteL3Endpoint::submit_progress: command lane is occupied");
    }
    uint64_t sequence = command_lane_.begin_command();
    try {
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::TASK;
        header.session_id = session_id_;
        header.worker_id = caps_.worker_id;
        header.sequence = sequence;
        auto frame = remote_l3::encode_frame(header, payload);
        if (slot->is_group() && transport_->supports_group_batch()) {
            transport_->submit_group_progress_frame(
                frame, static_cast<uint64_t>(dispatch.task_slot), dispatch.group_index, slot->group_size()
            );
        } else {
            transport_->submit_progress_frame(frame);
        }
        pending_task_.occupied = true;
        pending_task_.dispatch = dispatch;
        pending_task_.sequence = sequence;
        pending_task_.remote_owns_task = true;
        pending_task_.host_writebacks = std::move(host_writebacks);
        pending_task_.run_id = slot->run_id;
    } catch (...) {
        try {
            command_lane_.finish_reply(sequence);
        } catch (...) {}
        throw;
    }
}

size_t RemoteL3Endpoint::available_staging_transport() {
    std::lock_guard<std::mutex> lock(command_mu_);
    if (caps_.supports_frame_staging) {
        // Scheduler promotion does not free a slot until the endpoint hands off activation.
        return caps_.max_inflight_tasks - 1 - staged_tasks_.size();
    }
    return WorkerEndpoint::available_request_transport();
}

bool RemoteL3Endpoint::activate_dispatch(RunId run_id, uint64_t dispatch_id) {
    std::lock_guard<std::mutex> lock(command_mu_);
    if (progress_stop_requested_) return false;
    if (staged_tasks_.empty() || staged_tasks_.front().run_id != run_id || control_active_ || pending_lease_reply_ ||
        staged_tasks_.front().phase == StagedTask::Phase::IMPORTING)
        return false;
    auto &front = staged_tasks_.front();
    using Phase = StagedTask::Phase;
    if (dispatch_id && dispatch_id != front.dispatch.dispatch_id) return false;
    if (front.cancelled || front.phase == Phase::AWAITING_ACK || front.phase == Phase::QUEUED) return false;
    if (pending_task_.occupied) {
        // A Run-wide acceptance fence would include our own successors.
        // Use this endpoint's actual predecessor launch receipt instead.
        if (pending_task_.run_id == run_id && !pending_task_.launch_reported) return false;
        auto &staged = front;
        if (staged.phase == Phase::PREPARED) {
            const remote_l3::FrameHeader header{
                remote_l3::FrameType::TASK_LAUNCH, session_id_, caps_.worker_id, staged.dispatch.dispatch_id
            };
            if (transport_->try_submit_staging_frame(remote_l3::encode_frame(header, {})))
                staged.phase = Phase::LAUNCH_SENT;
        }
        // Keep the activation requested until the ordered completion lane is free.
        return false;
    }
    auto staged = std::move(front);
    staged_tasks_.pop_front();
    pending_task_.occupied = true;
    pending_task_.dispatch = staged.dispatch;
    pending_task_.run_id = staged.run_id;
    pending_task_.host_writebacks = std::move(staged.host_writebacks);
    if (staged.phase != Phase::LOCAL) {
        // The executor can already own a native run before ACTIVATE is posted.
        pending_task_.remote_owns_task = true;
        pending_task_.frame_type = remote_l3::FrameType::TASK_ACTIVATE;
        // The activation has its own ordered command sequence. Its payload
        // identifies the staging frame even if a control ran in between.
        const auto token = staged.dispatch.dispatch_id;
        pending_task_.payload.resize(sizeof(uint64_t));
        for (size_t i = 0; i < sizeof(uint64_t); ++i) {
            pending_task_.payload[i] = static_cast<uint8_t>(token >> (i * 8));
        }
    } else {
        pending_task_.payload = std::move(staged.payload);
        if (!staged.imports.empty()) {
            pending_task_.stage.imports = std::move(staged.imports);
            pending_task_.stage.phase = StagePhase::IMPORT;
        }
    }
    return true;
}

void RemoteL3Endpoint::try_stage_imports(StagedTask &staged) {
    // Bound socket traffic and executor work per scheduler turn. Each batch
    // owns one receipt. Repeated views use the first accepted mapping.
    constexpr size_t max_batch = 8;
    std::vector<uint8_t> payload;
    const auto end = staged.imports.end();
    auto first = end;
    while (first != staged.imports.begin() && static_cast<size_t>(end - first) < max_batch) {
        const auto &v = *(first - 1);
        if (host_imports_.count(v.key) || std::any_of(first, end, [&](const HostImport &other) {
                return v.key == other.key;
            }))
            break;
        --first;
        const auto bytes = v.metadata();
        payload.insert(payload.end(), bytes.begin(), bytes.end());
    }
    const remote_l3::FrameHeader header{
        remote_l3::FrameType::TASK_IMPORT_FD, session_id_, caps_.worker_id, staged.dispatch.dispatch_id
    };
    if (transport_->try_submit_staging_import(remote_l3::encode_frame(header, payload), [&] {
            for (auto it = end; it != first;) {
                const auto &v = *--it;
                send_host_fd(v.socket, v.fd, v.key);
            }
        })) {
        staged.importing = end - first;
        staged.phase = StagedTask::Phase::IMPORTING;
    }
}

bool RemoteL3Endpoint::progress_staged_task(WorkerEndpointProgress &progress) {
    using Phase = StagedTask::Phase;
    using Ack = remote_l3::StageAck;
    bool awaiting_retirement = false;
    for (auto it = staged_tasks_.begin(); it != staged_tasks_.end(); ++it) {
        auto &staged = *it;
        std::string error;
        try {
            // Even if the predecessor finished or the successor was cancelled, settle
            // the FD receipt before reusing the token, promoting, or releasing its pins.
            if (!progress_stop_requested_ && staged.phase == Phase::IMPORTING) {
                const auto ack = transport_->poll_staging_reply(staged.dispatch.dispatch_id);
                if (!ack) break;
                if (static_cast<Ack>(ack) == Ack::IMPORTED) {
                    for (size_t i = 0; i < staged.importing; ++i) {
                        host_imports_.insert(staged.imports.back().key);
                        staged.imports.pop_back();
                    }
                } else if (static_cast<Ack>(ack) == Ack::IMPORT_REJECTED) {
                    error = "MPI staged Host FD import rejected";
                } else {
                    throw std::runtime_error("invalid MPI Host FD import receipt");
                }
                staged.phase = Phase::LOCAL;
            }
            const bool awaiting_ack = staged.phase == Phase::AWAITING_ACK;
            if (!progress_stop_requested_ && awaiting_ack) {
                const auto disposition = transport_->poll_staging_reply(staged.dispatch.dispatch_id);
                if (!disposition) continue;
                switch (static_cast<Ack>(disposition)) {
                case Ack::VALIDATED:
                    staged.phase = Phase::VALIDATED;
                    break;
                case Ack::PREPARED:
                    staged.phase = Phase::PREPARED;
                    break;
                case Ack::QUEUED:
                    staged.phase = Phase::QUEUED;
                    break;
                default:
                    throw std::runtime_error("invalid MPI preparation receipt");
                }
            }
            if (progress_stop_requested_) {
                error = progress_stop_reason_;
            } else if (staged.cancelled) {
                const remote_l3::FrameHeader header{
                    remote_l3::FrameType::TASK_CANCEL, session_id_, caps_.worker_id, staged.dispatch.dispatch_id
                };
                if (staged.phase != Phase::LOCAL) {
                    if (staged.phase != Phase::CANCEL_SENT) {
                        // A launched successor may wait on its predecessor's device event.
                        // Keep its retirement behind PEER_CANCEL even when send credit runs out.
                        if (pending_task_.run_id == staged.run_id && pending_task_.peer_cancel_requested &&
                            !pending_task_.peer_cancel_sent)
                            continue;
                        if (!transport_->try_submit_staging_frame(remote_l3::encode_frame(header, {}))) continue;
                        if (pending_task_.posted() && it == staged_tasks_.begin() && staged.phase == Phase::VALIDATED)
                            pending_task_.cancelling_promotion = staged.dispatch.dispatch_id;
                        staged.phase = Phase::CANCEL_SENT;
                    }
                    const auto ack = transport_->poll_staging_reply(staged.dispatch.dispatch_id);
                    // Existing receipts still need polling while publication is suspended.
                    if (!ack) {
                        awaiting_retirement = true;
                        continue;
                    }
                    if (static_cast<Ack>(ack) != Ack::CANCELLED) throw std::runtime_error("invalid MPI cancel receipt");
                    if (pending_task_.cancelling_promotion == staged.dispatch.dispatch_id)
                        pending_task_.cancelling_promotion = 0;
                }
                error = "MPI prepared task cancelled";
            } else if (awaiting_ack || staged.phase == Phase::QUEUED) {
                if (staged.phase == Phase::QUEUED) {
                    // The preceding ACTIVATE must be on the same ordered MPI lane first.
                    // Consume the staging receipt before requesting a second one for this token.
                    if (it != staged_tasks_.begin() || control_active_ || pending_lease_reply_ ||
                        (pending_task_.occupied && !pending_task_.posted()))
                        continue;
                    const remote_l3::FrameHeader header{
                        remote_l3::FrameType::TASK_PREPARE, session_id_, caps_.worker_id, staged.dispatch.dispatch_id
                    };
                    if (transport_->try_submit_staging_frame(remote_l3::encode_frame(header, {}))) {
                        staged.phase = Phase::AWAITING_ACK;
                    }
                    continue;
                }
                progress.kind = WorkerProgressKind::FRAME_STAGED;
                progress.dispatch = staged.dispatch;
                progress.preparation_disposition = staged.phase == Phase::PREPARED ?
                                                       MailboxPreparationDisposition::NATIVE_PREPARED :
                                                       MailboxPreparationDisposition::VALIDATED_ONLY;
                return true;
            } else if (error.empty() && staged.phase == Phase::LOCAL && !awaiting_retirement && !control_active_ &&
                       !pending_lease_reply_ && (!pending_task_.occupied || pending_task_.posted())) {
                if (pending_task_.stage.token || pending_task_.stage.phase != StagePhase::TASK) break;
                auto &imports = staged.imports;
                const auto cold = std::find_if(imports.rbegin(), imports.rend(), [&](const HostImport &v) {
                    return !host_imports_.count(v.key);
                });
                if (cold != imports.rend()) {
                    // Only the head can borrow its staging receipt for an import. Once the
                    // ordered lane is free, activation can import remaining FDs as usual.
                    if (it != staged_tasks_.begin() || !pending_task_.occupied) break;
                    imports.erase(cold.base(), imports.end());
                    try_stage_imports(staged);
                    break;
                }
                const remote_l3::FrameHeader header{
                    remote_l3::FrameType::TASK_STAGE, session_id_, caps_.worker_id, staged.dispatch.dispatch_id
                };
                if (!transport_->try_submit_staging_frame(remote_l3::encode_frame(header, staged.payload))) break;
                staged.phase = Phase::AWAITING_ACK;
                staged.payload = {};
            }
        } catch (const std::exception &exc) {
            error = exc.what();
            progress_stop_requested_ = true;
            progress_stop_reason_ = error;
            transport_->shutdown();
        }
        if (error.empty()) continue;
        progress.kind = WorkerProgressKind::COMPLETED;
        progress.dispatch = staged.dispatch;
        progress.completion.worker_id = caps_.worker_id;
        progress.completion.task_slot = staged.dispatch.task_slot;
        progress.completion.group_index = staged.dispatch.group_index;
        progress.completion.outcome =
            progress_stop_requested_ ? EndpointOutcome::ENDPOINT_FAILURE : EndpointOutcome::TASK_FAILURE;
        progress.completion.error_message = std::move(error);
        progress.completion.execution_unconfirmed = progress_stop_requested_ && staged.phase != Phase::LOCAL;
        staged_tasks_.erase(it);
        return true;
    }
    return false;
}

bool RemoteL3Endpoint::poll_progress(WorkerEndpointProgress &progress) {
    std::lock_guard<std::mutex> command_lk(command_mu_);
    if (progress_staged_task(progress)) return true;
    if (!pending_task_.occupied) return false;

    const WorkerDispatch dispatch = pending_task_.dispatch;
    progress.kind = WorkerProgressKind::COMPLETED;
    progress.dispatch = dispatch;
    progress.completion.worker_id = caps_.worker_id;
    progress.completion.task_slot = dispatch.task_slot;
    progress.completion.group_index = dispatch.group_index;
    auto &stage = pending_task_.stage;
    const bool cancelled = caps_.kind == WorkerEndpointKind::REMOTE_L2 && pending_task_.peer_cancel_requested;
    const auto finish = [&] {
        // Retained views and an unconfirmed CLOSE both keep their reservation.
        if (stage.ownership != StageOwnership::NONE) {
            for (const auto &v : stage.views)
                progress.completion.retained_stage_bytes += v.range.size;
        }
        finish_progress_command(pending_task_.sequence);
    };
    if (progress_stop_requested_) {
        progress.completion.outcome = EndpointOutcome::ENDPOINT_FAILURE;
        progress.completion.execution_unconfirmed =
            caps_.kind == WorkerEndpointKind::REMOTE_L2 && pending_task_.remote_owns_task;
        progress.completion.error_message =
            progress_stop_reason_.empty() ? "RemoteL3Endpoint progress stopped" : progress_stop_reason_;
        finish();
        return true;
    }

    try {
        if (!pending_task_.sequence && pending_task_.peer_cancel_requested &&
            (stage.token || stage.phase == StagePhase::IMPORT) && stage.phase != StagePhase::RELEASE &&
            stage.phase != StagePhase::FINISHED) {
            stage.error = "cancelled staged Host task";
            stage.phase = stage.ownership == StageOwnership::ADOPTED ? StagePhase::RELEASE : StagePhase::FINISHED;
        }
        if (stage.phase != StagePhase::TASK) {
            if (!advance_stage()) return false;
            if (stage.succeeded && stage.error.empty() && !cancelled) {
                for (const auto &v : stage.views)
                    if (v.range.writes)
                        copy_host_view(
                            reinterpret_cast<uint8_t *>(v.range.address), v.result.data(), v.range.size, v.element_size,
                            v.mask
                        );
                progress.completion.admissible_run_resource_sets = stage.capacity;
                progress.completion.outcome = EndpointOutcome::SUCCESS;
            } else {
                progress.completion.outcome = EndpointOutcome::TASK_FAILURE;
                progress.completion.error_message =
                    cancelled && stage.error.empty() ? "cancelled staged Host task" : stage.error;
            }
            finish();
            return true;
        }
        if (transport_->supports_deferred_progress()) {
            if (!pending_task_.sequence && !group_prepared()) return false;
            if (!try_post_pending_task()) return false;
        }
        const uint64_t sequence = pending_task_.sequence;
        if (pending_task_.peer_cancel_requested && !pending_task_.peer_cancel_sent) {
            if (caps_.kind == WorkerEndpointKind::REMOTE_L2) {
                const remote_l3::FrameHeader cancel{
                    remote_l3::FrameType::PEER_CANCEL, session_id_, caps_.worker_id, sequence
                };
                pending_task_.peer_cancel_sent =
                    transport_->try_submit_peer_cancel(remote_l3::encode_frame(cancel, {}));
            } else {
                try {
                    transport_->request_task_cancel(
                        {remote_l3::FrameType::CANCEL_TASK, session_id_, caps_.worker_id, sequence}
                    );
                    pending_task_.peer_cancel_sent = true;
                } catch (const std::exception &e) {
                    std::fprintf(
                        stderr, "RemoteL3Endpoint cancel(worker_id=%d) failed: %s\n", caps_.worker_id, e.what()
                    );
                }
            }
        }
        std::vector<uint8_t> reply_bytes;
        if (!transport_->poll_progress_reply(remote_l3::FrameType::COMPLETION, sequence, reply_bytes)) return false;
        auto reply = remote_l3::decode_frame(reply_bytes);
        if (reply.header.session_id != session_id_ || reply.header.worker_id != caps_.worker_id || reply.header.flags ||
            reply.header.sequence != sequence) {
            throw std::runtime_error("completion route or sequence mismatch");
        }
        if (reply.header.frame_type == remote_l3::FrameType::TASK_PROGRESS) {
            if (reply.payload.empty() && transport_->reports_task_capacity() && !pending_task_.launch_reported) {
                pending_task_.launch_reported = true;
                progress.kind = WorkerProgressKind::ACCEPTED;
                return true;
            }
            if (!caps_.supports_frame_staging || reply.payload.size() != sizeof(uint64_t))
                throw std::runtime_error("invalid MPI task progress");
            uint64_t token = 0;
            for (size_t i = 0; i < sizeof(token); ++i)
                token |= uint64_t{reply.payload[i]} << (8 * i);
            if (!token || staged_tasks_.empty() || staged_tasks_.front().dispatch.dispatch_id != token)
                throw std::runtime_error("invalid MPI preparation token");
            auto &front = staged_tasks_.front();
            if (pending_task_.cancelling_promotion == token) {
                pending_task_.cancelling_promotion = 0;
                return false;
            }
            if (front.phase != StagedTask::Phase::VALIDATED)
                throw std::runtime_error("unexpected MPI preparation promotion");
            front.phase = StagedTask::Phase::PREPARED;
            if (front.cancelled) return false;
            progress.dispatch = front.dispatch;
            progress.kind = WorkerProgressKind::FRAME_STAGED;
            progress.preparation_disposition = MailboxPreparationDisposition::NATIVE_PREPARED;
            return true;
        }
        if (reply.header.frame_type != remote_l3::FrameType::COMPLETION)
            throw std::runtime_error("unexpected MPI completion frame");
        size_t writeback_size = 0;
        for (const auto &writeback : pending_task_.host_writebacks)
            writeback_size += writeback.size;
        uint32_t capacity = 0;
        auto decoded = remote_l3::decode_completion(
            reply.payload.data(), reply.payload.size(), sequence, writeback_size,
            transport_->reports_task_capacity() ? &capacity : nullptr
        );
        // A late success proves retirement but cannot commit a cancelled L2's Host output.
        if (stage.token) {
            command_lane_.finish_reply(sequence);
            pending_task_.sequence = 0;
            stage.capacity = std::min(capacity, caps_.max_inflight_tasks);
            stage.succeeded = decoded.error_code == 0 && !cancelled;
            stage.error = decoded.error_message;
            stage.phase = stage.succeeded ? StagePhase::DOWNLOAD : StagePhase::RELEASE;
            return false;
        }
        if (cancelled && decoded.error_code == 0) {
            progress.completion.outcome = EndpointOutcome::TASK_FAILURE;
            progress.completion.error_message = "cancelled MPI L2 task";
        } else if (decoded.error_code == 0) {
            size_t offset = 0;
            for (const auto &writeback : pending_task_.host_writebacks) {
                const auto *source = decoded.host_writeback.data() + offset;
                copy_host_view(writeback.destination, source, writeback.size, writeback.element_size, writeback.mask);
                offset += writeback.size;
            }
            progress.completion.admissible_run_resource_sets = std::min(capacity, caps_.max_inflight_tasks);
            progress.completion.outcome = EndpointOutcome::SUCCESS;
        } else {
            progress.completion.outcome = EndpointOutcome::TASK_FAILURE;
            progress.completion.error_message = decoded.error_message;
        }
    } catch (const std::exception &e) {
        // A replied command leaves the lane usable. Never retry on an unresolved transport timeout.
        if (stage.ownership == StageOwnership::ADOPTED && !pending_task_.sequence && stage.release_attempts++ < 2) {
            if (stage.phase != StagePhase::RELEASE) stage.error = e.what();
            stage.phase = StagePhase::RELEASE;
            return false;
        }
        progress.completion.outcome = EndpointOutcome::ENDPOINT_FAILURE;
        progress.completion.error_message =
            std::string("RemoteL3Endpoint progress(worker_id=") + std::to_string(caps_.worker_id) + "): " + e.what();
        if (caps_.kind == WorkerEndpointKind::REMOTE_L2) {
            progress.completion.execution_unconfirmed = pending_task_.remote_owns_task;
            progress_stop_requested_ = true;
            progress_stop_reason_ = progress.completion.error_message;
            command_cv_.notify_all();
            transport_->shutdown();
        }
    }
    finish();
    return true;
}

void RemoteL3Endpoint::request_peer_cancel(RunId run_id) {
    if (caps_.kind == WorkerEndpointKind::MPI_SUB) return;
    std::lock_guard<std::mutex> lock(command_mu_);
    for (auto &staged : staged_tasks_) {
        if (staged.run_id == run_id) staged.cancelled = true;
    }
    if (!pending_task_.occupied || pending_task_.run_id != run_id || pending_task_.peer_cancel_sent ||
        progress_stop_requested_) {
        return;
    }
    if (pending_task_.stage.phase != StagePhase::TASK || caps_.kind == WorkerEndpointKind::REMOTE_L2 ||
        pending_task_.sequence == 0) {
        pending_task_.peer_cancel_requested = true;
        return;
    }
    try {
        transport_->request_task_cancel(
            {remote_l3::FrameType::CANCEL_TASK, session_id_, caps_.worker_id, pending_task_.sequence}
        );
        pending_task_.peer_cancel_sent = true;
    } catch (const std::exception &e) {
        // Keep the outstanding command and its resources until its own completion
        // or the transport's existing failure/teardown path reports the outcome.
        std::fprintf(stderr, "RemoteL3Endpoint cancel(worker_id=%d) failed: %s\n", caps_.worker_id, e.what());
    }
}

void RemoteL3Endpoint::request_progress_stop() noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint progress stopped";
        command_cv_.notify_all();
        // Worker::close() stops Scheduler progress before WorkerManager owns
        // child shutdown. Keep an idle transport alive across that handoff so
        // shutdown_child() can still submit the lifecycle SHUTDOWN frame. An
        // in-flight task cannot be drained by normal shutdown and still needs
        // transport cancellation to terminalize its progress lane.
        if (pending_task_.occupied || !staged_tasks_.empty() || control_active_ || pending_lease_reply_)
            transport_->shutdown();
    } catch (...) {}
}

void RemoteL3Endpoint::report_progress_error(const std::string &reason) noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint progress driver failed: " + reason;
        command_cv_.notify_all();
        transport_->shutdown();
    } catch (...) {}
}

bool RemoteL3Endpoint::report_submission_error(const WorkerDispatch &dispatch, const std::string &reason) noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        const bool endpoint_owned =
            (pending_task_.occupied && pending_task_.dispatch.dispatch_id == dispatch.dispatch_id) ||
            std::any_of(staged_tasks_.begin(), staged_tasks_.end(), [&](const StagedTask &task) {
                return task.dispatch.dispatch_id == dispatch.dispatch_id;
            });
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint submission failed: " + reason;
        command_cv_.notify_all();
        transport_->shutdown();
        return endpoint_owned;
    } catch (...) {
        return false;
    }
}

remote_l3::ControlReplyPayload RemoteL3Endpoint::run_control(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, bool group_target, double timeout_s
) {
    const auto sub_deadline =
        caps_.kind == WorkerEndpointKind::MPI_SUB ?
            std::optional(deadline_from_now(timeout_s > 0.0 ? timeout_s : transport_->command_timeout_s())) :
            std::nullopt;
    std::unique_lock<std::mutex> command_lk(command_mu_);
    auto ready = [this] {
        return (!pending_task_.occupied && !control_active_) || progress_stop_requested_;
    };
    if (sub_deadline) {
        if (!command_cv_.wait_until(command_lk, *sub_deadline, ready))
            throw std::runtime_error("MPI SubWorker control timed out waiting for the command lane");
        (void)remaining_seconds(*sub_deadline, "MPI SubWorker control timed out before publication");
    } else {
        command_cv_.wait(command_lk, ready);
    }
    if (progress_stop_requested_) {
        throw std::runtime_error(
            progress_stop_reason_.empty() ? "RemoteL3Endpoint progress stopped" : progress_stop_reason_
        );
    }
    const bool lease = !group_target && control_name == remote_l3::ControlName::RETIRE_L3_DEVICE_EXPORT;
    const bool send_command = !pending_lease_reply_;
    if (!send_command && (!lease || pending_lease_reply_->command_name != control_name ||
                          pending_lease_reply_->command_bytes != command_bytes)) {
        if (lease) throw DeviceLeaseControlNotSent("RemoteL3Endpoint: another device lease reply is outstanding");
        throw std::runtime_error("RemoteL3Endpoint: reconcile the outstanding device lease reply first");
    }
    uint64_t sequence = 0;
    bool wait_again = false;
    try {
        std::vector<uint8_t> request;
        if (send_command) {
            sequence = command_lane_.begin_command();
            if (lease) pending_lease_reply_ = PendingLeaseReply{sequence, control_name, command_bytes};
            remote_l3::ControlPayload control;
            control.control_name = control_name;
            control.control_version = 1;
            control.command_bytes = command_bytes;
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::CONTROL;
            header.session_id = session_id_;
            header.worker_id = caps_.worker_id;
            header.sequence = sequence;
            if (group_target) header.flags |= remote_l3::FRAME_FLAG_GROUP_TARGET;
            request = remote_l3::encode_frame(header, remote_l3::encode_control(control));
        } else {
            sequence = pending_lease_reply_->sequence;
        }
        if (transport_->supports_deferred_progress()) {
            control_active_ = true;
            command_lk.unlock();
        }
        if (send_command) {
            if (lease) {
                if (!transport_->try_submit_lease_frame(request)) {
                    throw DeviceLeaseControlNotSent("RemoteL3Endpoint: no send capacity for device lease control");
                }
            } else {
                transport_->submit_frame(request);
            }
        }
        std::optional<std::vector<uint8_t>> reply_bytes =
            lease ? transport_->wait_for_lease_reply(sequence, timeout_s) :
            can_retire_timed_out_control_reply(control_name, command_bytes) ?
                    transport_->wait_for_recoverable_control_reply(sequence, timeout_s) :
                    transport_->wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, sequence, timeout_s);
        if (!reply_bytes) {
            wait_again = true;
            throw DeviceLeaseReplyPending("RemoteL3Endpoint: device lease reply is still pending");
        }
        if (!command_lk.owns_lock()) command_lk.lock();
        pending_lease_reply_.reset();
        auto reply = remote_l3::decode_frame(*reply_bytes);
        if (reply.header.session_id != session_id_ || reply.header.worker_id != caps_.worker_id) {
            throw std::runtime_error("RemoteL3Endpoint::control: reply session or worker mismatch");
        }
        auto decoded =
            remote_l3::decode_control_reply(reply.payload.data(), reply.payload.size(), sequence, control_name, 1);
        command_lane_.finish_reply(sequence);
        sequence = 0;
        control_active_ = false;
        command_cv_.notify_all();
        if (control_name == remote_l3::ControlName::RETIRE_L3_DEVICE_EXPORT) {
            // This L3 reply is complete. A new L4 command lets L3 finish its outstanding L2 lease.
            if (decoded.error_code == remote_l3::DEVICE_LEASE_RETRY) {
                throw DeviceLeaseReplyPending(decoded.error_message);
            }
        }
        if (decoded.error_code != 0) {
            if (lease) throw DeviceLeaseRejected(decoded.error_message);
            throw std::runtime_error(decoded.error_message);
        }
        return decoded;
    } catch (...) {
        if (!command_lk.owns_lock()) command_lk.lock();
        control_active_ = false;
        command_cv_.notify_all();
        if (!wait_again) pending_lease_reply_.reset();
        if (!wait_again && sequence != 0 && command_lane_.in_flight()) {
            try {
                command_lane_.finish_reply(sequence);
            } catch (...) {}
        }
        throw;
    }
}

uint64_t RemoteL3Endpoint::control_committed_device_memory() {
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) return WorkerEndpoint::control_committed_device_memory();
    const auto result = run_control(remote_l3::ControlName::COMMITTED_DEVICE_MEMORY, {}).result_bytes;
    size_t offset = 0;
    const auto committed_bytes = get_u64(result, offset);
    if (offset != result.size()) throw std::runtime_error("committed_device_memory: unexpected reply size");
    return committed_bytes;
}

DeviceMemoryInfo RemoteL3Endpoint::control_device_memory_info() {
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) return WorkerEndpoint::control_device_memory_info();
    auto result = run_control(remote_l3::ControlName::DEVICE_MEMORY_INFO, {}).result_bytes;
    size_t offset = 0;
    const auto free_bytes = get_u64(result, offset);
    const auto total_bytes = get_u64(result, offset);
    if (offset != result.size()) throw std::runtime_error("device_memory_info: unexpected reply size");
    return {free_bytes, total_bytes};
}

DfxFlushReport RemoteL3Endpoint::control_dfx_flush(double timeout_s) {
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) return WorkerEndpoint::control_dfx_flush(timeout_s);
    if (std::isnan(timeout_s)) throw std::runtime_error("control_dfx_flush: timeout is not a number");
    const double transport_timeout = transport_->command_timeout_s();
    const double reply_timeout = timeout_s < 0.0 ? transport_timeout : std::min(timeout_s, transport_timeout);
    const double reply_ms = reply_timeout * 1000.0;
    if (reply_ms < 1.0) throw std::runtime_error("control_dfx_flush: no remaining budget to flush in");
    // Leave time for the child's error report to travel back before the parent times out.
    constexpr double reply_margin_ms = 250.0;
    const double budget_ms = std::clamp(reply_ms - reply_margin_ms, 1.0, double(std::numeric_limits<int>::max()));
    std::vector<uint8_t> payload;
    put_u64(payload, static_cast<uint64_t>(budget_ms));
    run_control(remote_l3::ControlName::FLUSH_DIAGNOSTICS, payload, false, reply_timeout);
    return {};
}

void RemoteL3Endpoint::control_remote_prepare_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
    const void *payload, size_t payload_size
) {
    if (payload == nullptr && payload_size != 0) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_prepare_register: null payload");
    }
    std::vector<uint8_t> bytes;
    const auto *payload_bytes = static_cast<const uint8_t *>(payload);
    if (payload_size > 0) bytes.assign(payload_bytes, payload_bytes + payload_size);
    run_control(
        remote_l3::ControlName::PREPARE_REGISTER_CALLABLE,
        remote_l3::encode_register_callable_command(target_registry, callable_kind, digest_array(digest), 1, bytes)
    );
}

void RemoteL3Endpoint::control_generic(
    uint64_t sub_cmd, const char *shm_name, size_t payload_size, double timeout_s, const uint8_t *digest
) {
    if (caps_.kind != WorkerEndpointKind::MPI_SUB) {
        return WorkerEndpoint::control_generic(sub_cmd, shm_name, payload_size, timeout_s, digest);
    }
    std::vector<uint8_t> command;
    put_u64(command, sub_cmd);
    const auto identity = digest_array(digest);
    command.insert(command.end(), identity.begin(), identity.end());
    if (payload_size != 0) {
        if (shm_name == nullptr || payload_size > remote_l3::MAX_FRAME_PAYLOAD_BYTES - command.size() - 256) {
            throw std::invalid_argument("MPI SubWorker: invalid control payload size");
        }
        const size_t prefix = command.size();
        command.resize(prefix + payload_size);
        const int fd = shm_open(shm_name, O_RDONLY, 0);
        if (fd < 0) throw std::runtime_error("MPI SubWorker: cannot open registration payload");
        size_t done = 0;
        while (done < payload_size) {
            const ssize_t count = read(fd, command.data() + prefix + done, payload_size - done);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) {
                close(fd);
                throw std::runtime_error("MPI SubWorker: incomplete registration payload");
            }
            done += static_cast<size_t>(count);
        }
        close(fd);
    }
    run_control(remote_l3::ControlName::MPI_SUB_CONTROL, command, false, timeout_s);
}

void RemoteL3Endpoint::control_prepare(const uint8_t *digest) {
    const bool remote_chip = caps_.kind == WorkerEndpointKind::REMOTE_L2;
    run_control(
        remote_l3::ControlName::PREPARE_CALLABLE,
        remote_l3::encode_digest_callable_command(
            remote_chip ? remote_l3::RemoteRegistryTarget::REMOTE_CHIP_WORKER :
                          remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER,
            remote_chip ? CallableKind::CHIP_CALLABLE : CallableKind::PYTHON_IMPORT, digest_array(digest)
        )
    );
}

void RemoteL3Endpoint::control_remote_commit_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::COMMIT_REGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

void RemoteL3Endpoint::control_remote_abort_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::ABORT_REGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

void RemoteL3Endpoint::control_remote_unregister(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::UNREGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

RemoteBufferHandle RemoteL3Endpoint::control_remote_malloc(size_t size) {
    if (size == 0) throw std::invalid_argument("RemoteL3Endpoint::control_remote_malloc: size must be non-zero");
    std::vector<uint8_t> command;
    put_u64(command, static_cast<uint64_t>(size));
    auto reply = run_control(remote_l3::ControlName::ALLOC_REMOTE_BUFFER, command);
    size_t offset = 0;
    RemoteBufferHandle handle;
    handle.worker_id = get_i32(reply.result_bytes, offset);
    handle.owner_worker_id = handle.worker_id;
    handle.buffer_id = get_u64(reply.result_bytes, offset);
    handle.generation = get_u64(reply.result_bytes, offset);
    handle.import_id = 0;
    handle.address_space =
        decode_remote_address_space(get_i32(reply.result_bytes, offset), "ALLOC_REMOTE_BUFFER address_space");
    handle.nbytes = get_u64(reply.result_bytes, offset);
    handle.offset = 0;
    handle.remote_addr = get_u64(reply.result_bytes, offset);
    handle.rkey_or_token = get_u64(reply.result_bytes, offset);
    handle.ub_ldst_va = get_u64(reply.result_bytes, offset);
    handle.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ_WRITE;
    if (handle.worker_id != caps_.worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: worker mismatch in result");
    }
    if (offset != reply.result_bytes.size()) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: trailing bytes in result");
    }
    validate_owner_buffer_handle(handle, size);
    return handle;
}

void RemoteL3Endpoint::control_remote_free(const RemoteBufferHandle &handle) {
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    run_control(remote_l3::ControlName::FREE_REMOTE_BUFFER, command);
}

void RemoteL3Endpoint::control_remote_copy_to(
    const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size
) {
    if (src == nullptr && size != 0) throw std::invalid_argument("control_remote_copy_to: null src");
    validate_remote_buffer_relative_range("control_remote_copy_to", handle, offset, static_cast<uint64_t>(size));
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    put_u64(command, offset);
    put_u64(command, static_cast<uint64_t>(size));
    const auto *bytes = static_cast<const uint8_t *>(src);
    if (size > 0) command.insert(command.end(), bytes, bytes + size);
    run_control(remote_l3::ControlName::COPY_TO_REMOTE, command);
}

void RemoteL3Endpoint::control_remote_copy_from(
    void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size
) {
    if (dst == nullptr && size != 0) throw std::invalid_argument("control_remote_copy_from: null dst");
    validate_remote_buffer_relative_range("control_remote_copy_from", handle, offset, static_cast<uint64_t>(size));
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    put_u64(command, offset);
    put_u64(command, static_cast<uint64_t>(size));
    auto reply = run_control(remote_l3::ControlName::COPY_FROM_REMOTE, command);
    if (reply.result_bytes.size() != size) {
        throw std::runtime_error("control_remote_copy_from: result size mismatch");
    }
    if (size > 0) std::memcpy(dst, reply.result_bytes.data(), size);
}

RemoteBufferExport RemoteL3Endpoint::control_remote_export(
    const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
    const std::string &transport_profile
) {
    validate_remote_buffer_export_range("RemoteL3Endpoint::control_remote_export", handle, offset, size);
    const int32_t owner_worker_id = handle.owner_worker_id >= 0 ? handle.owner_worker_id : handle.worker_id;
    if (owner_worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_export: worker is not the owner");
    }
    remote_l3::ExportBufferRequest request;
    request.owner_worker_id = owner_worker_id;
    request.buffer_id = handle.buffer_id;
    request.generation = handle.generation;
    request.offset = handle.offset + offset;
    request.nbytes = size;
    request.access_flags = access_flags;
    request.transport_profile = transport_profile;
    auto reply = run_control(remote_l3::ControlName::EXPORT_BUFFER, remote_l3::encode_export_buffer_request(request));
    auto result = remote_l3::decode_export_buffer_result(reply.result_bytes.data(), reply.result_bytes.size());
    if (result.owner_worker_id != owner_worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_export: owner worker mismatch in result");
    }
    return result;
}

RemoteBufferHandle RemoteL3Endpoint::control_remote_import(
    int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
) {
    if (importer_worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_import: worker is not the importer");
    }
    remote_l3::ImportBufferRequest request;
    request.importer_worker_id = importer_worker_id;
    request.requested_access_flags = requested_access_flags;
    request.export_desc = export_desc;
    auto reply = run_control(remote_l3::ControlName::IMPORT_BUFFER, remote_l3::encode_import_buffer_request(request));
    auto handle = remote_l3::decode_import_buffer_result(reply.result_bytes.data(), reply.result_bytes.size());
    if (handle.worker_id != importer_worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_import: importer worker mismatch in result");
    }
    return handle;
}

void RemoteL3Endpoint::control_remote_release_import(const RemoteBufferHandle &handle) {
    if (handle.worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_release_import: worker is not the importer");
    }
    remote_l3::ReleaseImportRequest request;
    request.importer_worker_id = handle.worker_id;
    request.owner_worker_id = handle.owner_worker_id;
    request.buffer_id = handle.buffer_id;
    request.generation = handle.generation;
    request.import_id = handle.import_id;
    run_control(remote_l3::ControlName::RELEASE_IMPORT, remote_l3::encode_release_import_request(request));
}

std::vector<uint8_t> RemoteL3Endpoint::control_remote_domain(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, bool group_target
) {
    if (control_name == remote_l3::ControlName::RELEASE_HOST_FD) {
        const std::string key(command_bytes.begin(), command_bytes.end());
        {
            std::lock_guard<std::mutex> lock(command_mu_);
            if (!host_imports_.count(key)) return {};
        }
        run_control(control_name, command_bytes, false);
        std::lock_guard<std::mutex> lock(command_mu_);
        host_imports_.erase(key);
        return {};
    }
    return run_control(control_name, command_bytes, group_target).result_bytes;
}

void RemoteL3Endpoint::shutdown_child() {
    if (!transport_) return;
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        if (pending_task_.occupied) {
            progress_stop_requested_ = true;
            progress_stop_reason_ = "RemoteL3Endpoint shut down with a task in flight";
            command_cv_.notify_all();
            transport_->shutdown();
            return;
        }
        uint64_t sequence = command_lane_.begin_command();
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::SHUTDOWN;
        header.session_id = session_id_;
        header.worker_id = caps_.worker_id;
        header.sequence = sequence;
        transport_->submit_frame(remote_l3::encode_frame(header, {}));
        command_lane_.finish_reply(sequence);
        transport_->shutdown();
    } catch (...) {}
}
