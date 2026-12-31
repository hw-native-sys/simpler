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

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "ring.h"

namespace {

using Deadline = std::chrono::steady_clock::time_point;

// Collapse continuous dimensions before deciding whether a view needs a mask.
struct HostViewRuns {
    std::array<uint32_t, MAX_WIRE_TENSOR_DIMS> dims{};
    size_t dimension_count = 0;
    size_t contiguous = 1;
    size_t first_sparse = 0;
    explicit HostViewRuns(const Tensor &view) {
        for (uint32_t dim = 0; dim < view.ndims; ++dim) {
            if (view.shapes[dim] > 1 && view.strides[dim] > 0) dims[dimension_count++] = dim;
        }
        std::sort(dims.begin(), dims.begin() + dimension_count, [&](uint32_t a, uint32_t b) {
            return view.strides[a] < view.strides[b];
        });
        for (; first_sparse < dimension_count; ++first_sparse) {
            const auto dim = dims[first_sparse];
            if (view.strides[dim] > contiguous) break;
            contiguous += (view.shapes[dim] - 1) * view.strides[dim];
        }
    }

    bool dense() const { return first_sparse == dimension_count; }

    // Bound both planning and wire fragmentation independently of the byte span.
    size_t count(const Tensor &view, size_t budget) const {
        size_t n = 1;
        for (size_t i = first_sparse; i < dimension_count; ++i) {
            if (view.shapes[dims[i]] > budget / n) return 0;
            n *= view.shapes[dims[i]];
        }
        return n;
    }

    size_t offset(const Tensor &view, size_t run) const {
        size_t elements = 0;
        for (size_t i = first_sparse; i < dimension_count; ++i) {
            const auto dim = dims[i];
            elements += (run % view.shapes[dim]) * view.strides[dim];
            run /= view.shapes[dim];
        }
        return elements;
    }
};

// Only reachable element offsets participate in the copy. A sliding
// window along each stride bounds highly fragmented traversal by the extent.
std::vector<bool> host_view_copy_mask(const Tensor &view) {
    const auto [dims, dimension_count, contiguous, first_sparse] = HostViewRuns(view);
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
    uint8_t *dst, const uint8_t *src, size_t size, size_t element_size, const std::vector<bool> &reachable
) {
    if (reachable.empty()) {
        std::memcpy(dst, src, size);
        return;
    }
    const size_t count = size / element_size;
    size_t begin = 0;
    while (begin < count) {
        while (begin < count && !reachable[begin])
            ++begin;
        auto end = begin;
        while (end < count && reachable[end])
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
    // Only the three idempotent barriers can be replayed with a new
    // sequence. Registration can create a native owner and must fail closed.
    if (control_name == remote_l3::ControlName::CHIP_CCU) {
        // _CCU_DOMAIN_REQUEST: <QQI32si>, all fields except operation are zero.
        constexpr size_t OP = 2 * sizeof(uint64_t);
        constexpr size_t END_OP = OP + sizeof(uint32_t);
        constexpr size_t HEADER = END_OP + 32 + sizeof(int32_t);
        if (command_bytes.size() != HEADER) return false;
        const auto operation = read_le_u32(command_bytes.data() + OP);
        const auto zero = [](uint8_t b) {
            return b == 0;
        };
        return (operation == 11 || operation == 12 || operation == 13) &&
               std::all_of(command_bytes.begin(), command_bytes.begin() + OP, zero) &&
               std::all_of(command_bytes.begin() + END_OP, command_bytes.end(), zero);
    }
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
    if (endpoint_kind == WorkerEndpointKind::REMOTE_L2 ||
        (endpoint_kind == WorkerEndpointKind::REMOTE_L3 && stage_l3_host_buffers)) {
        caps_.max_inflight_tasks = transport_->task_pipeline_depth();
        caps_.supports_frame_staging = caps_.max_inflight_tasks > 1;
    }
}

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
    const Ring &ring, const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks,
    HostStage &stage
) {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest = slot.callable.digest;
    payload.config = slot.config;

    const TaskArgs &a = slot.args(group_index);
    if (!a.ccu_bindings().empty()) {
        if (caps_.kind != WorkerEndpointKind::REMOTE_L2 || !caps_.local_host)
            throw std::invalid_argument("CCU bindings require a co-located MPI L2");
        payload.args.ccu_bindings = a.ccu_bindings();
    }
    if (!a.callable_refs().empty() && caps_.kind != WorkerEndpointKind::REMOTE_L3)
        throw std::invalid_argument("chip arguments cannot carry callable references");
    const RemoteTaskArgsSidecar &sidecar = slot.remote_sidecar_for(group_index);
    if (!sidecar.tensors.empty() && sidecar.tensors.size() != static_cast<size_t>(a.tensor_count())) {
        throw std::runtime_error(
            "RemoteL3Endpoint::build_task_payload: remote sidecar tensor count does not match TaskArgs"
        );
    }
    payload.args.inline_payload = sidecar.inline_payload;
    payload.args.domain_contexts = sidecar.domain_contexts;
    payload.args.callable_refs = a.callable_refs();
    payload.args.tensors.reserve(static_cast<size_t>(a.tensor_count()));
    payload.args.remote_desc.reserve(static_cast<size_t>(a.tensor_count()));

    const bool sub = caps_.kind == WorkerEndpointKind::MPI_SUB;
    using remote_l3::HostViewLayout;
    auto layout = sub || caps_.supports_host_staging ?
                      remote_l3::plan_host_staging(
                          a, sidecar, caps_.kind == WorkerEndpointKind::REMOTE_L3, caps_.supports_host_none,
                          sub ? supports_sub_host_fd() : caps_.local_host,
                          sub ? HostViewLayout::PRESERVE_OFFSETS : HostViewLayout::COMPACT
                      ) :
                      remote_l3::HostCopyLayout{};
    const auto &host_staging = layout.ranges;
    const bool dense = layout.stage_bytes && a.tensor_count() == 1 && HostViewRuns(a.tensor(0)).dense();
    size_t remaining_runs = remote_l3::MAX_TENSORS - a.tensor_count();
    prepare_copy_regions(ring, layout, dense, stage);
    if (!layout.stage_bytes) {
        for (auto &backing : layout.backings)
            backing.inline_offset += sidecar.inline_payload.size();
        payload.args.inline_payload.resize(sidecar.inline_payload.size() + layout.arena_size);
    }
    for (int32_t i = 0; i < a.tensor_count(); ++i) {
        const Tensor &ref = a.tensor(i);
        RemoteTensorSidecar tensor_sidecar{};
        if (!sidecar.tensors.empty()) tensor_sidecar = sidecar.tensors[static_cast<size_t>(i)];
        if (!host_staging.empty() && host_staging[static_cast<size_t>(i)].size != 0) {
            const auto &staging = host_staging[static_cast<size_t>(i)];
            if (staging.fd < 0) {
                append_host_view(a, i, layout, staging, dense, remaining_runs, payload.args, host_writebacks, stage);
                continue;
            }
            tensor_sidecar.present = true;
            auto &desc = tensor_sidecar.desc;
            desc.address_space = RemoteAddressSpace::HOST_INLINE;
            desc.owner_worker_id = 0;
            desc.nbytes = staging.size;
            stage.shares_host = true;
            stage.imports.push_back(
                {sub ? sub_host_socket_.load() : sidecar.host_socket, staging.fd, host_import_key(ref.buffer.identity),
                 ref.buffer.nbytes, ref.buffer.access}
            );
            desc.flags |= remote_l3::HOST_FD;
            if (staging.writes) desc.flags |= remote_l3::HOST_INLINE_WRITEBACK;
            desc.flags |= remote_l3::tensor_arg_flags(a.tag(i), a.transfer(i));

            Tensor wire_tensor = ref;
            wire_tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
            wire_tensor.buffer.body_len = 0;
            std::memset(wire_tensor.buffer.body, 0, sizeof(wire_tensor.buffer.body));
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
        tensor_sidecar.desc.flags = remote_l3::tensor_arg_flags(a.tag(i), a.transfer(i));
        payload.args.tensors.push_back(ref);
        payload.args.transfers.push_back(a.transfer(i));
        payload.args.remote_desc.push_back(tensor_sidecar);
    }
    if (!dense) {
        for (auto &view : stage.views)
            view.plan_intervals();
    }
    payload.args.scalars.reserve(static_cast<size_t>(a.scalar_count()));
    for (int32_t i = 0; i < a.scalar_count(); ++i)
        payload.args.scalars.push_back(a.scalar(i));
    return payload;
}

RemoteL3Endpoint::StageMapping::~StageMapping() {
    if (io.valid()) {
        // Drain any pending readback before releasing the private mapping.
        finish_io(false);
        io.wait();
    }
    if (address) munmap(address, capacity);
    if (fd >= 0) close(fd);
}

bool RemoteL3Endpoint::StageMapping::acquire(size_t size) {
    // The common endpoint also builds on hosts without the Linux memfd API.
    // Resolve it once, only when a large SUB image needs private storage.
    using CreateMemfd = int (*)(const char *, unsigned int);
    static const auto create = reinterpret_cast<CreateMemfd>(dlsym(RTLD_DEFAULT, "memfd_create"));
    if (!create) return false;
    constexpr unsigned int close_on_exec = 0x0001U;  // Linux UAPI MFD_CLOEXEC
    if (fd < 0) fd = create("simpler-sub-scratch", close_on_exec);
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(size)) != 0) return false;
    discarded.reset();
    closing = false;
    bytes = 0;
    if (size <= capacity) return true;
    void *storage = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (storage == MAP_FAILED) return false;
    // This mapping is densely populated on each transfer. Huge pages are optional.
    constexpr int huge_page = 14;  // Linux UAPI MADV_HUGEPAGE on arm64 and x86_64
    huge_pages = madvise(storage, size, huge_page) == 0;
    if (address) munmap(address, capacity);
    address = static_cast<uint8_t *>(storage);
    capacity = size;
    return true;
}

void RemoteL3Endpoint::StageMapping::populate(size_t begin, size_t size) {
    if (!huge_pages) return;
    // Fault only the fresh, zero-filled range about to be written. Under memory
    // pressure an explicit THP hint can force synchronous compaction on every fault,
    // blocking the scheduler and all its MPI lanes. Stop requesting it on this mapping
    // if even one 2 MiB fault takes 10 ms (normally well under 1 ms).
    constexpr size_t stride = 2u << 20;
    for (size_t offset = begin; offset < begin + size; offset += stride) {
        const auto before = std::chrono::steady_clock::now();
        address[offset] = 0;
        if (std::chrono::steady_clock::now() - before < std::chrono::milliseconds(10)) continue;
        constexpr int no_huge_page = 15;  // Linux UAPI MADV_NOHUGEPAGE on arm64 and x86_64
        if (madvise(address, capacity, no_huge_page) == 0) huge_pages = false;
        break;
    }
}

void RemoteL3Endpoint::StageMapping::write_chunk() {
    populate(offset, bytes);
    std::memcpy(address + offset, source, bytes);
}

void RemoteL3Endpoint::StageMapping::copy_loop() {
    std::unique_lock lock(io_mu);
    for (;;) {
        wake.wait(lock, [this] {
            return closing || bytes;
        });
        if (closing) break;
        lock.unlock();
        write_chunk();
        lock.lock();
        source = nullptr;
        bytes = 0;
    }
    lock.unlock();
    if (discard_on_close) discarded = ftruncate(fd, 0) == 0;
}

void RemoteL3Endpoint::StageMapping::finish_io(bool discard) {
    {
        std::lock_guard lock(io_mu);
        if (closing) return;
        discard_on_close = discard;
        closing = true;
    }
    wake.notify_one();
}

void RemoteL3Endpoint::StageMapping::copy_chunk(std::vector<uint8_t> frame, size_t start, size_t size) {
    // The previous slot was reclaimed by poll_io. Avoid invalidating a thread
    // stack on every chunk, which can accumulate MPI registration cache events.
    chunk = std::move(frame);
    if (!io.valid()) {
        try {
            io = std::async(std::launch::async, &StageMapping::copy_loop, this);
        } catch (const std::system_error &) {
        } catch (const std::bad_alloc &) {}
    }
    {
        std::lock_guard lock(io_mu);
        source = chunk.data() + chunk.size() - size;
        offset = start;
        bytes = size;
    }
    if (io.valid()) {
        wake.notify_one();
    } else {
        write_chunk();
        source = nullptr;
        bytes = 0;
    }
}

bool RemoteL3Endpoint::StageMapping::poll_io(RemoteL3Transport &transport) {
    if (io.valid()) {
        if (closing) {
            if (io.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            io.get();
        } else {
            std::lock_guard lock(io_mu);
            if (bytes) return false;
        }
    }
    if (!chunk.empty()) transport.recycle_stage_reply(std::move(chunk));
    return true;
}

bool RemoteL3Endpoint::StageMapping::poll_discard(RemoteL3Transport &transport) {
    if (!poll_io(transport)) return false;
    if (io.valid()) {
        finish_io(!discarded.has_value());
        return false;
    }
    if (!discarded.has_value()) discarded = ftruncate(fd, 0) == 0;
    return true;
}

void RemoteL3Endpoint::finish_progress_command(uint64_t sequence) {
    if (sequence != 0 && command_lane_.in_flight()) command_lane_.finish_reply(sequence);
    auto &views = pending_task_.stage.views;
    if (views.size() == 1) {
        auto &view = views.front();
        if (view.mapping) {
            if (view.mapping->discarded.value()) stage_mapping_ = std::move(view.mapping);
        } else if (pending_task_.stage.single_inout) {
            transport_->recycle_stage_reply(std::move(view.result));
        } else if (view.result.capacity() <= remote_l3::STAGE_CHUNK_BYTES) {
            stage_image_ = std::move(view.result);
            stage_image_.clear();
        }
    }
    pending_task_ = {};
    command_cv_.notify_all();
}

size_t
RemoteL3Endpoint::sub_host_staging_bytes(const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar, bool local_host) {
    return remote_l3::plan_host_staging(
               args, sidecar, false, true, local_host, remote_l3::HostViewLayout::PRESERVE_OFFSETS
    )
        .stage_bytes;
}

void RemoteL3Endpoint::set_sub_host_socket(int fd) {
    int empty = -1;
    if (!caps_.local_host || caps_.kind != WorkerEndpointKind::MPI_SUB || fd < 0 ||
        !sub_host_socket_.compare_exchange_strong(empty, fd))
        throw std::invalid_argument("invalid local MPI SubWorker socket");
}

void RemoteL3Endpoint::begin_host_stage(HostStage &stage) {
    if (!transport_->supports_deferred_progress())
        throw std::invalid_argument("large Host arguments require Direct MPI progress");
    stage.token = next_stage_++;
    stage.phase = StagePhase::OPEN;
}

void RemoteL3Endpoint::prepare_copy_regions(
    const Ring &ring, remote_l3::HostCopyLayout &layout, bool dense, HostStage &stage
) {
    if (layout.stage_bytes) {
        begin_host_stage(stage);
        stage.reserved_bytes = layout.stage_bytes;
    }

    if (stage.token) {
        for (const auto &region : layout.regions) {
            auto &view = stage.views.emplace_back(StageView{region.first, {}});
            view.range.size = region.end - region.begin;
            if (dense && layout.ranges.front().writes) {
                std::lock_guard<std::mutex> lock(command_mu_);
                if (view.range.size > remote_l3::STAGE_CHUNK_BYTES) {
                    view.mapping = std::move(stage_mapping_);
                    if (!view.mapping) view.mapping = std::make_unique<StageMapping>();
                } else if (stage_image_.capacity() >= view.range.size) {
                    view.result.swap(stage_image_);
                }
            }
            if (view.mapping && !view.mapping->acquire(view.range.size)) view.mapping.reset();
        }
    }
    if (layout.view_layout == remote_l3::HostViewLayout::COMPACT) return;
    for (auto &backing : layout.backings) {
        const auto &desc = backing.descriptor;
        if (is_host_va_buffer(desc)) {
            uint64_t base = 0;
            std::memcpy(&base, desc.body, sizeof(base));
            if (base == 0 || base > std::numeric_limits<uintptr_t>::max() - backing.size)
                throw std::invalid_argument("MPI SubWorker Host tensor address range overflows");
            backing.base = reinterpret_cast<uint8_t *>(base);
        } else {
            backing.base = ring.resolve_local_heap(desc);
        }
    }
}

void RemoteL3Endpoint::append_host_view(
    const TaskArgs &args, int32_t i, const remote_l3::HostCopyLayout &layout,
    const remote_l3::HostStagingRange &staging, bool dense, size_t &remaining_runs, remote_l3::RemoteTaskArgsWire &wire,
    std::vector<HostWriteback> &host_writebacks, HostStage &stage
) {
    Tensor tensor = args.tensor(i);
    const auto &backing = layout.backings[layout.mapping[i]];

    const bool compact = layout.view_layout == remote_l3::HostViewLayout::COMPACT;
    auto *address = compact ? reinterpret_cast<uint8_t *>(staging.address) : backing.base + tensor.byte_offset;
    tensor.byte_offset = staging.offset;
    const auto element_size = get_element_size(tensor.dtype);
    const auto extent = staging.size;
    const bool reads = staging.reads;
    const bool writes = staging.writes;
    RemoteTensorSidecar sidecar{};
    sidecar.present = true;
    auto &desc = sidecar.desc;
    desc.address_space = RemoteAddressSpace::HOST_INLINE;
    desc.owner_worker_id = 0;
    desc.inline_payload_offset = backing.inline_offset;
    desc.flags = remote_l3::tensor_arg_flags(args.tag(i), args.transfer(i));
    if (writes) desc.flags |= remote_l3::HOST_INLINE_WRITEBACK;
    if (stage.token) {
        auto &view = stage.views[backing.region];
        const auto &region = layout.regions[backing.region];
        const auto offset = backing.inline_offset + tensor.byte_offset - region.begin;
        view.range.reads |= reads;
        view.range.writes |= writes;
        if (dense) {
            stage.single_inout = reads && writes && extent <= remote_l3::STAGE_CHUNK_BYTES;
            // The run pins the source through retirement. Encoding takes private
            // chunks before the group preparation barrier permits any TASK to run.
            view.stream_input = reads;
            if (view.mapping) {
                if (!view.stream_input) view.mapping->populate(0, view.range.size);
            } else if (!view.stream_input || (writes && !stage.single_inout)) {
                view.result.resize(view.range.size);
            }
            view.range.address = reinterpret_cast<uintptr_t>(view.stream_input ? address : view.data());
            if (writes) view.copies.push_back({{address, extent}, offset, reads, writes});
        } else {
            const HostViewRuns runs(tensor);
            const size_t count = runs.count(tensor, remaining_runs + 1);
            if (!count) {
                view.needs_mask = true;
                view.copies.push_back(
                    {{address, extent, element_size}, offset, reads, writes, std::make_unique<Tensor>(tensor)}
                );
            } else {
                remaining_runs -= count - 1;
                for (size_t run = 0; run < count; ++run) {
                    const auto start = runs.offset(tensor, run) * element_size;
                    view.copies.push_back(
                        {{address + start, runs.contiguous * element_size}, offset + start, reads, writes}
                    );
                }
            }
        }
        desc.flags |= remote_l3::HOST_STAGED;
        desc.generation = stage.token;
        desc.nbytes = extent;
    } else {
        auto copy_mask = host_view_copy_mask(tensor);
        if (reads)
            copy_host_view(
                wire.inline_payload.data() + backing.inline_offset + tensor.byte_offset, address, extent, element_size,
                copy_mask
            );
        if (writes) host_writebacks.push_back({address, extent, element_size, std::move(copy_mask)});
        desc.inline_payload_len = desc.nbytes = backing.size;
    }
    tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
    tensor.buffer.nbytes = backing.size;
    tensor.buffer.body_len = 0;
    std::memset(tensor.buffer.body, 0, sizeof(tensor.buffer.body));
    wire.tensors.push_back(tensor);
    wire.transfers.push_back(args.transfer(i));
    wire.remote_desc.push_back(sidecar);
}

void RemoteL3Endpoint::StageView::prepare_fragmented() {
    result.resize(range.size);
    range.address = reinterpret_cast<uintptr_t>(result.data());
    for (auto &copy : copies) {
        auto &v = copy.view;
        if (copy.fragmented) v.mask = host_view_copy_mask(*copy.fragmented);
        if (copy.reads) copy_host_view(result.data() + copy.offset, v.destination, v.size, v.element_size, v.mask);
        // Only writable masks are covered by the aggregate writeback bound.
        if (!copy.writes) v.mask = std::vector<bool>{};
    }
}

void RemoteL3Endpoint::StageView::plan_intervals() {
    std::sort(copies.begin(), copies.end(), [](const auto &a, const auto &b) {
        return a.offset < b.offset;
    });
    // A region can contain unrelated input and output slices. Only INOUT
    // contributes to both directions. A fragmented view uses its masked span.
    const auto append = [](std::vector<StageInterval> &intervals, const StageCopy &copy) {
        const size_t end = copy.offset + copy.view.size;
        if (intervals.empty() || intervals.back().end < copy.offset) intervals.push_back({copy.offset, end});
        else intervals.back().end = std::max(intervals.back().end, end);
    };
    for (const auto &copy : copies) {
        if (copy.reads) append(uploads, copy);
        if (copy.writes) append(downloads, copy);
    }
    // Never zero the logical span on the progress thread. Only validated
    // readback intervals are committed, and only after successful CLOSE.
    if (range.writes && !needs_mask) sparse_result.reset(new uint8_t[range.size]);
}

void RemoteL3Endpoint::StageView::gather(uint8_t *destination, size_t offset, size_t bytes) const {
    // Encoding already zeroed this frame. Do not expose output-only bytes.
    size_t cursor = offset;
    for (const auto &copy : copies) {
        if (copy.offset >= offset + bytes) break;
        if (!copy.reads) continue;
        const auto begin = std::max(cursor, copy.offset);
        const auto end = std::min(offset + bytes, copy.offset + copy.view.size);
        if (begin >= end) continue;
        std::memcpy(destination + (begin - offset), copy.view.destination + (begin - copy.offset), end - begin);
        cursor = end;
    }
}

// Progress one command at a time on the same ordered lane as TASK. A blocked
// send keeps its sequence and frame; the scheduler can still serve other ranks.
bool RemoteL3Endpoint::stage_command(
    remote_l3::ControlName name, std::vector<uint8_t> bytes, std::vector<uint8_t> &result, size_t chunk_bytes
) {
    auto &p = pending_task_;
    using Name = remote_l3::ControlName;
    auto *view = chunk_bytes ? &p.stage.views[p.stage.index] : nullptr;
    const bool opening = name == Name::OPEN_HOST_STAGE || name == Name::OPEN_HOST_INOUT;
    if (!p.sequence) {
        const size_t upload_bytes = name == Name::WRITE_HOST_STAGE || name == Name::OPEN_HOST_INOUT ? chunk_bytes : 0;
        const bool gather = upload_bytes && !view->uploads.empty() && !view->needs_mask;
        const auto *src =
            upload_bytes && !gather ? reinterpret_cast<const uint8_t *>(view->range.address) + p.stage.cursor : nullptr;
        p.sequence = command_lane_.begin_command();
        p.frame = remote_l3::encode_control_frame(
            {remote_l3::FrameType::CONTROL, session_id_, caps_.worker_id, p.sequence}, {name, 1, std::move(bytes)},
            upload_bytes, src,
            upload_bytes > remote_l3::MAX_INLINE_PAYLOAD_BYTES ? transport_->take_stage_buffer() :
                                                                 std::vector<uint8_t>{}
        );
        if (gather) {
            view->gather(p.frame.data() + p.frame.size() - upload_bytes, p.stage.cursor, upload_bytes);
        }
    }
    if (!p.frame.empty()) {
        if (!transport_->try_submit_progress_frame(std::move(p.frame))) return false;
        p.frame = std::vector<uint8_t>{};
    }
    const bool take = name == Name::TAKE_HOST_CHUNK;
    if (take && !view->mapping->poll_io(*transport_)) return false;
    std::vector<uint8_t> raw;
    if (!transport_->poll_progress_reply(remote_l3::FrameType::CONTROL_REPLY, p.sequence, raw)) return false;
    const auto seq = p.sequence;
    command_lane_.finish_reply(seq);
    p.sequence = 0;
    const auto header = remote_l3::decode_frame_header(raw.data(), raw.size());
    if (header.session_id != session_id_ || header.worker_id != caps_.worker_id || header.sequence != seq ||
        header.frame_type != remote_l3::FrameType::CONTROL_REPLY)
        throw std::runtime_error("Host stage reply identity mismatch");
    const bool reading = take || name == Name::READ_HOST_STAGE || name == Name::CLOSE_HOST_INOUT;
    if (!take && reading && view->mapping && view->stream_input) view->mapping->populate(p.stage.cursor, chunk_bytes);
    auto *dest = name == Name::READ_HOST_STAGE ? view->data() + p.stage.cursor : nullptr;
    auto ack = remote_l3::decode_control_reply(
        raw.data() + remote_l3::FRAME_HEADER_BYTES, header.payload_bytes, seq, name, 1, dest, reading ? chunk_bytes : 0
    );
    if (name == Name::CLOSE_HOST_INOUT && !ack.error_code) {
        // The exact validated result is the tail of the private reply. Keep its
        // owner through the same cancellation and commit gate as a chunked result.
        view->copies.front().offset = raw.size() - chunk_bytes;
        view->result = std::move(raw);
    } else if (take && !ack.error_code) {
        view->mapping->copy_chunk(std::move(raw), p.stage.cursor, chunk_bytes);
    } else if (reading) {
        transport_->recycle_stage_reply(std::move(raw));
    }
    if (opening) {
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
    if (!p.preparation.attached()) return true;
    if (p.group_failed->load(std::memory_order_acquire)) {
        // This member has not published a TASK. A peer's rejection does not poison its command lane.
        p.stage.error = "peer failed during Host preparation";
        p.stage.phase = p.stage.ownership == StageOwnership::ADOPTED ? StagePhase::RELEASE : StagePhase::FINISHED;
        return false;
    }
    p.preparation.arrive();
    return !p.preparation.waiting();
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
        if (s.single_inout) {
            s.ownership = StageOwnership::UNCONFIRMED;
            if (!stage_command(Name::OPEN_HOST_INOUT, std::move(bytes), result, s.views.front().range.size))
                return false;
            if (!result.empty()) throw std::runtime_error("unexpected Host open response");
            s.phase = StagePhase::TASK;
            return false;
        }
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
        if (result.size() > 1 || (!result.empty() && (result[0] & ~remote_l3::STAGE_CAPS)))
            throw std::runtime_error("unexpected Host stage response");
        s.capabilities = result.empty() ? 0 : result.front();
        s.phase = StagePhase::UPLOAD;
        if (std::any_of(s.views.begin(), s.views.end(), [](const auto &v) {
                return v.needs_mask;
            })) {
            // Highly fragmented layouts would require unbounded per-run metadata.
            // Keep the mask fallback off the scheduler and retain every input pin
            // until poll_progress observes completion, including on cancellation.
            s.preparation = std::async(std::launch::async, [&s] {
                for (auto &v : s.views)
                    if (v.needs_mask) v.prepare_fragmented();
            });
        }
        return false;
    }
    if (s.single_inout && s.phase == StagePhase::DOWNLOAD) {
        // A successful reply certifies both exact readback and release. On failure
        // or cancellation before this command, use the ordinary abort-only CLOSE.
        if (!stage_command(Name::CLOSE_HOST_INOUT, std::move(bytes), result, s.views.front().range.size)) return false;
        s.ownership = StageOwnership::NONE;
        s.phase = StagePhase::FINISHED;
    }
    if (s.phase == StagePhase::UPLOAD || s.phase == StagePhase::DOWNLOAD) {
        const bool upload = s.phase == StagePhase::UPLOAD;
        while (s.index < s.views.size()) {
            auto &v = s.views[s.index];
            if (upload ? !v.range.reads : !v.range.writes) {
                ++s.index;
                continue;
            }
            size_t end = v.range.size;
            const auto &intervals = upload ? v.uploads : v.downloads;
            // A reused Worker buffer can contain old data. Without a zero
            // guarantee gather fills every hole in bounded upload frames.
            if (!intervals.empty() && (!upload || (s.capabilities & remote_l3::STAGE_ZEROED))) {
                const auto next = std::upper_bound(
                    intervals.begin(), intervals.end(), s.cursor, [](size_t cursor, const StageInterval &interval) {
                        return cursor < interval.end;
                    }
                );
                // The receiver requires a complete upload cursor even when
                // the last bytes belong solely to an output. Reads may skip.
                const auto begin = next == intervals.end() ? v.range.size : next->begin;
                const bool skip = upload && s.cursor < begin;
                if (skip) {
                    if (!p.sequence) {
                        put_u32(bytes, v.index);
                        put_u64(bytes, s.cursor);
                        put_u32(bytes, static_cast<uint32_t>(begin - s.cursor));
                    }
                    if (!stage_command(Name::ZERO_HOST_RANGE, std::move(bytes), result)) return false;
                    if (!result.empty()) throw std::runtime_error("unexpected Host zero range reply");
                }
                if (next == intervals.end()) {
                    s.cursor = 0;
                    ++s.index;
                    if (skip) return false;
                    continue;
                }
                s.cursor = std::max(s.cursor, begin);
                if (skip) return false;
                end = next->end;
            }
            const auto n = std::min(remote_l3::STAGE_CHUNK_BYTES, end - s.cursor);
            if (!p.sequence) {
                put_u32(bytes, v.index);
                put_u64(bytes, s.cursor);
                put_u32(bytes, static_cast<uint32_t>(n));
            }
            auto command = upload ? Name::WRITE_HOST_STAGE : Name::READ_HOST_STAGE;
            if (!upload && (s.capabilities & remote_l3::STAGE_RECLAIM) && v.mapping && v.stream_input &&
                v.range.size >= (128u << 20))
                command = Name::TAKE_HOST_CHUNK;
            if (!stage_command(command, std::move(bytes), result, n)) return false;
            if (!result.empty()) throw std::runtime_error("Host stage chunk size mismatch");
            s.cursor += n;
            if (s.cursor == v.range.size) {
                s.cursor = 0;
                ++s.index;
            }
            return false;
        }
        // Never commit or recycle storage while the last validated chunk is being copied.
        if (!upload && s.mapping() && !s.mapping()->poll_io(*transport_)) return false;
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
    if (!transport_->try_submit_progress_frame(std::move(pending_task_.frame))) return false;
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
            build_task_payload(*ring, *slot, dispatch.group_index, host_writebacks, stage)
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
    // Building the payload does not hold command_mu_. Check identities here,
    // before either the staged or the immediate lane owns the frame.
    for (const auto &mapping : stage.imports) {
        if (unconfirmed_imports_.count(mapping.key)) {
            throw TaskPublicationRefused("Host FD import unconfirmed; release the Buffer");
        }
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
        if (slot->is_group() && slot->remote_sidecar_for(0).prepare_host) {
            pending_task_.preparation.attach(slot->pending_host_prepares);
            pending_task_.group_failed = &slot->group_failed;
        } else if (pending_task_.stage.phase == StagePhase::TASK) {
            (void)try_post_pending_task();
        }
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
        transport_->submit_progress_frame(remote_l3::encode_frame(header, payload));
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
                    // The failed run must settle before its L3 can coordinate CCU reclamation.
                    // RETAINED proves no launch, but does not acknowledge resource release.
                    if (static_cast<Ack>(ack) == Ack::RETAINED && caps_.kind == WorkerEndpointKind::REMOTE_L2) {
                        error = "MPI prepared task retained for CCU terminal cleanup";
                    } else if (static_cast<Ack>(ack) != Ack::CANCELLED) {
                        throw std::runtime_error("invalid MPI cancel receipt");
                    }
                    if (pending_task_.cancelling_promotion == staged.dispatch.dispatch_id)
                        pending_task_.cancelling_promotion = 0;
                }
                if (error.empty()) error = "MPI prepared task cancelled";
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
                // A child graph can be accepted before any of its native tasks exist.
                const bool native = staged.phase == Phase::PREPARED && caps_.kind != WorkerEndpointKind::REMOTE_L3;
                progress.preparation_disposition = native ? MailboxPreparationDisposition::NATIVE_PREPARED :
                                                            MailboxPreparationDisposition::VALIDATED_ONLY;
                return true;
            } else if (error.empty() && staged.phase == Phase::LOCAL && !awaiting_retirement && !control_active_ &&
                       !pending_lease_reply_ && (!pending_task_.occupied || pending_task_.posted())) {
                if (pending_task_.stage.token || pending_task_.stage.phase != StagePhase::TASK) break;
                if (caps_.kind == WorkerEndpointKind::REMOTE_L3 && pending_task_.occupied &&
                    !pending_task_.launch_reported)
                    break;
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
    const bool sub = caps_.kind == WorkerEndpointKind::MPI_SUB;
    const bool cancelled = pending_task_.peer_cancel_requested;
    const auto finish = [&] {
        // The outcome is final, including any successful writeback. Hold its
        // reservation through the last private copy and truncation, even on abort.
        if (stage.mapping() && !stage.mapping()->poll_discard(*transport_)) {
            stage.deferred_completion = std::move(progress.completion);
            return false;
        }
        // Retained views and an unconfirmed CLOSE both keep their reservation.
        if (stage.ownership != StageOwnership::NONE) progress.completion.retained_stage_bytes = stage.reserved_bytes;
        progress.completion.l2_draining = pending_task_.l2_draining;
        finish_progress_command(pending_task_.sequence);
        return true;
    };
    if (stage.preparation.valid() && stage.preparation.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return false;
    if (stage.deferred_completion) {
        progress.completion = std::move(*stage.deferred_completion);
        return finish();
    }
    if (progress_stop_requested_) {
        progress.completion.outcome = EndpointOutcome::ENDPOINT_FAILURE;
        progress.completion.execution_unconfirmed =
            (caps_.kind == WorkerEndpointKind::REMOTE_L2 || (sub && stage.shares_host)) &&
            pending_task_.remote_owns_task;
        progress.completion.error_message =
            progress_stop_reason_.empty() ? "RemoteL3Endpoint progress stopped" : progress_stop_reason_;
        return finish();
    }

    try {
        if (stage.preparation.valid()) stage.preparation.get();
        // A successful import does not publish TASK. Even an encoded frame
        // still belongs to this endpoint until the transport accepts it.
        const bool unpublished = sub && stage.phase == StagePhase::TASK && !pending_task_.remote_owns_task;
        if (cancelled && unpublished && pending_task_.sequence) {
            transport_->cancel_credit_wait();
            command_lane_.finish_reply(pending_task_.sequence);
            pending_task_.sequence = 0;
            pending_task_.frame.clear();
        }
        if (!pending_task_.sequence && pending_task_.peer_cancel_requested &&
            (unpublished || stage.token || stage.phase == StagePhase::IMPORT) && stage.phase != StagePhase::RELEASE &&
            stage.phase != StagePhase::FINISHED) {
            stage.error = "cancelled staged Host task";
            stage.phase = stage.ownership == StageOwnership::ADOPTED ? StagePhase::RELEASE : StagePhase::FINISHED;
        }
        if (stage.phase != StagePhase::TASK) {
            if (!advance_stage()) return false;
            if (stage.succeeded && stage.error.empty() && !cancelled) {
                for (const auto &v : stage.views) {
                    for (const auto &wb : v.copies)
                        if (wb.writes)
                            copy_host_view(
                                wb.view.destination, v.data() + wb.offset, wb.view.size, wb.view.element_size,
                                wb.view.mask
                            );
                }
                progress.completion.admissible_run_resource_sets = stage.capacity;
                progress.completion.outcome = EndpointOutcome::SUCCESS;
            } else {
                progress.completion.outcome = EndpointOutcome::TASK_FAILURE;
                progress.completion.error_message =
                    cancelled && stage.error.empty() ? "cancelled staged Host task" : stage.error;
            }
            return finish();
        }
        if (transport_->supports_deferred_progress()) {
            if (!pending_task_.sequence && !group_prepared()) return false;
            if (!try_post_pending_task()) return false;
        }
        const uint64_t sequence = pending_task_.sequence;
        if (!sub && pending_task_.peer_cancel_requested && !pending_task_.peer_cancel_sent) {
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
        // L3 reports credit for this child only. It cannot shrink the
        // parent's directory for unrelated children.
        if (caps_.kind == WorkerEndpointKind::REMOTE_L3) capacity = 0;
        // Host staging can delay terminal publication until a later poll.
        pending_task_.l2_draining =
            (caps_.kind == WorkerEndpointKind::REMOTE_L2 && decoded.error_code == remote_l3::L2_DRAINING) ||
            (caps_.kind == WorkerEndpointKind::REMOTE_L3 && decoded.error_code == remote_l3::L3_CHILD_DRAINING);
        // A validated terminal reply fences direct accesses, even if readback
        // of a different (copied) argument subsequently fails.
        if (sub) pending_task_.remote_owns_task = false;
        // A late success proves retirement but cannot commit cancelled Host output.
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
            progress.completion.error_message = sub ? "cancelled MPI SubWorker task" : "cancelled MPI Worker task";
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
        if (caps_.kind == WorkerEndpointKind::REMOTE_L2 || (sub && stage.shares_host)) {
            progress.completion.execution_unconfirmed = pending_task_.remote_owns_task;
            progress_stop_requested_ = true;
            progress_stop_reason_ = progress.completion.error_message;
            command_cv_.notify_all();
            transport_->shutdown();
        }
    }
    return finish();
}

void RemoteL3Endpoint::request_peer_cancel(RunId run_id) {
    std::lock_guard<std::mutex> lock(command_mu_);
    for (auto &staged : staged_tasks_) {
        if (staged.run_id == run_id) staged.cancelled = true;
    }
    if (!pending_task_.occupied || pending_task_.run_id != run_id || pending_task_.peer_cancel_sent ||
        progress_stop_requested_) {
        return;
    }
    // Record cancellation independently of the remote notification. A late
    // TASK or CLOSE success can retire resources but must not publish copies.
    pending_task_.peer_cancel_requested = true;
    // CPU callbacks run synchronously. Drain their reply without sending a second command.
    if (pending_task_.stage.phase != StagePhase::TASK || caps_.kind == WorkerEndpointKind::REMOTE_L2 ||
        caps_.kind == WorkerEndpointKind::MPI_SUB || pending_task_.sequence == 0)
        return;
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

bool RemoteL3Endpoint::has_host_import_locked(const std::string &key) const {
    if (host_imports_.count(key)) return true;
    if (unconfirmed_imports_.count(key))
        throw std::runtime_error("unconfirmed Host FD import; release the Buffer first");
    return false;
}

bool RemoteL3Endpoint::control_import_host_fd(const HostCopySource &host) {
    if (!caps_.local_host || caps_.kind != WorkerEndpointKind::REMOTE_L2 || !caps_.supports_host_stage_barrier)
        throw std::invalid_argument("Host FD copy requires a local Direct MPI L2");
    HostImport mapping{host.socket, host.fd, host_import_key(host.identity), host.size, host.access};
    if (!host.allow_import) {
        // Only ordinary Buffers share the endpoint's TaskArgs import cache.
        std::lock_guard<std::mutex> lock(command_mu_);
        return has_host_import_locked(mapping.key);
    }
    run_control(remote_l3::ControlName::IMPORT_HOST_FD, mapping.metadata(), -1.0, &mapping);
    return true;
}

remote_l3::ControlReplyPayload RemoteL3Endpoint::run_control(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, double timeout_s,
    const HostImport *host_import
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
    const bool cache_import = control_name == remote_l3::ControlName::IMPORT_HOST_FD;
    const bool domain_import = cache_import && !host_import;
    HostImport domain{};
    if (domain_import) {
        // Only the local domain adapter prefixes the wire metadata with its descriptor pair.
        constexpr size_t key_size = 20;
        int32_t local_fds[2]{};
        if (!caps_.local_host || command_bytes.size() != sizeof(local_fds) + key_size + 9)
            throw std::invalid_argument("invalid local Host FD control");
        std::memcpy(local_fds, command_bytes.data(), sizeof(local_fds));
        domain.socket = local_fds[0];
        domain.fd = local_fds[1];
        domain.key.assign(
            command_bytes.begin() + sizeof(local_fds), command_bytes.begin() + sizeof(local_fds) + key_size
        );
        host_import = &domain;
    }
    if (cache_import && has_host_import_locked(host_import->key)) {
        if (domain_import) throw std::invalid_argument("duplicate Host domain import");
        return {};
    }
    const bool lease = control_name == remote_l3::ControlName::RETIRE_L3_DEVICE_EXPORT;
    const bool send_command = !pending_lease_reply_;
    if (!send_command && (!lease || pending_lease_reply_->command_name != control_name ||
                          pending_lease_reply_->command_bytes != command_bytes)) {
        if (lease) throw DeviceLeaseControlNotSent("RemoteL3Endpoint: another device lease reply is outstanding");
        throw std::runtime_error("RemoteL3Endpoint: reconcile the outstanding device lease reply first");
    }
    uint64_t sequence = 0;
    bool wait_again = false;
    bool published = false;
    bool copy_outstanding = false;
    // Reserve ownership before sending the FD. A failure after publication must
    // not allocate in the exception handler or displace another pending key.
    if (cache_import) unconfirmed_imports_.insert(host_import->key);
    try {
        std::vector<uint8_t> request;
        if (send_command) {
            sequence = command_lane_.begin_command();
            if (lease) pending_lease_reply_ = PendingLeaseReply{sequence, control_name, command_bytes};
            remote_l3::ControlPayload control;
            control.control_name = control_name;
            control.control_version = 1;
            control.command_bytes.assign(
                command_bytes.begin() + (domain_import ? 2 * sizeof(int32_t) : 0), command_bytes.end()
            );
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::CONTROL;
            header.session_id = session_id_;
            header.worker_id = caps_.worker_id;
            header.sequence = sequence;
            request = remote_l3::encode_frame(header, remote_l3::encode_control(control));
        } else {
            sequence = pending_lease_reply_->sequence;
        }
        if (transport_->supports_deferred_progress()) {
            control_active_ = true;
            command_lk.unlock();
        }
        if (send_command) {
            if (host_import) {
                // The hub invokes this callback only after reserving command credit.
                transport_->submit_control_import(request, [&] {
                    send_host_fd(host_import->socket, host_import->fd, host_import->key);
                    published = true;
                });
            } else if (lease) {
                if (!transport_->try_submit_lease_frame(request)) {
                    throw DeviceLeaseControlNotSent("RemoteL3Endpoint: no send capacity for device lease control");
                }
            } else {
                transport_->submit_frame(request);
                copy_outstanding = control_name == remote_l3::ControlName::COPY_HOST_FD;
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
        // A validated error reply also means the receiver has stopped accessing the span.
        copy_outstanding = false;
        if (host_import) {
            if (!decoded.error_code) {
                if (!decoded.result_bytes.empty()) throw std::runtime_error("unexpected Host FD import reply");
                if (cache_import) host_imports_.insert(host_import->key);
            }
            if (cache_import) unconfirmed_imports_.erase(host_import->key);
            published = false;
        }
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
        if (cache_import && !published) unconfirmed_imports_.erase(host_import->key);
        if (!wait_again) pending_lease_reply_.reset();
        if (!wait_again && sequence != 0 && command_lane_.in_flight()) {
            try {
                command_lane_.finish_reply(sequence);
            } catch (...) {}
        }
        if (copy_outstanding) {
            throw HostCopyUnconfirmed("Host copy completion unconfirmed; do not reuse storage before Worker teardown");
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
    run_control(remote_l3::ControlName::FLUSH_DIAGNOSTICS, payload, reply_timeout);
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
    run_control(remote_l3::ControlName::MPI_SUB_CONTROL, command, timeout_s);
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
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
) {
    if (control_name == remote_l3::ControlName::RELEASE_HOST_FD) {
        const std::string key(command_bytes.begin(), command_bytes.end());
        {
            std::lock_guard<std::mutex> lock(command_mu_);
            if (!host_imports_.count(key) && !unconfirmed_imports_.count(key)) return {};
        }
        run_control(control_name, command_bytes);
        std::lock_guard<std::mutex> lock(command_mu_);
        host_imports_.erase(key);
        unconfirmed_imports_.erase(key);
        return {};
    }
    return run_control(control_name, command_bytes).result_bytes;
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
