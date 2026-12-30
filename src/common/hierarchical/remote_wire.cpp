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

#include "remote_wire.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace remote_l3 {
namespace {

static constexpr uint8_t MAGIC[4] = {'S', 'L', 'R', '3'};

void ensure(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void ensure_available(size_t size, size_t offset, size_t n, const char *what) {
    if (offset > size || n > size - offset) {
        throw std::runtime_error(std::string("remote_wire: truncated ") + what);
    }
}

void put_u8(std::vector<uint8_t> &out, uint8_t v) { out.push_back(v); }

void put_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

void put_i32(std::vector<uint8_t> &out, int32_t v) { put_u32(out, static_cast<uint32_t>(v)); }

void put_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

uint8_t get_u8(const uint8_t *data, size_t size, size_t &offset) {
    ensure_available(size, offset, 1, "uint8");
    return data[offset++];
}

uint32_t get_u32(const uint8_t *data, size_t size, size_t &offset) {
    ensure_available(size, offset, 4, "uint32");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(data[offset++]) << (8 * i);
    return v;
}

int32_t get_i32(const uint8_t *data, size_t size, size_t &offset) {
    return static_cast<int32_t>(get_u32(data, size, offset));
}

uint64_t get_u64(const uint8_t *data, size_t size, size_t &offset) {
    ensure_available(size, offset, 8, "uint64");
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<uint64_t>(data[offset++]) << (8 * i);
    return v;
}

void put_bytes(std::vector<uint8_t> &out, const uint8_t *data, size_t n) {
    if (n == 0) return;
    out.insert(out.end(), data, data + n);
}

void put_string(std::vector<uint8_t> &out, const std::string &value, uint32_t max_bytes, const char *field_name) {
    ensure(value.size() <= max_bytes, std::string("remote_wire: ") + field_name + " exceeds max length");
    put_u32(out, static_cast<uint32_t>(value.size()));
    put_bytes(out, reinterpret_cast<const uint8_t *>(value.data()), value.size());
}

void put_blob(
    std::vector<uint8_t> &out, const std::vector<uint8_t> &value, uint32_t max_bytes, const char *field_name
) {
    ensure(value.size() <= max_bytes, std::string("remote_wire: ") + field_name + " exceeds max length");
    put_u32(out, static_cast<uint32_t>(value.size()));
    put_bytes(out, value.data(), value.size());
}

std::string get_string(const uint8_t *data, size_t size, size_t &offset, uint32_t max_bytes, const char *field_name) {
    uint32_t n = get_u32(data, size, offset);
    ensure(n <= max_bytes, std::string("remote_wire: ") + field_name + " exceeds max length");
    ensure_available(size, offset, n, field_name);
    std::string out(reinterpret_cast<const char *>(data + offset), n);
    offset += n;
    return out;
}

std::vector<uint8_t>
get_blob(const uint8_t *data, size_t size, size_t &offset, uint32_t max_bytes, const char *field_name) {
    uint32_t n = get_u32(data, size, offset);
    ensure(n <= max_bytes, std::string("remote_wire: ") + field_name + " exceeds max length");
    ensure_available(size, offset, n, field_name);
    std::vector<uint8_t> out(data + offset, data + offset + n);
    offset += n;
    return out;
}

void validate_access_flags(uint32_t flags, const char *field_name) {
    ensure(flags != 0, std::string("remote_wire: ") + field_name + " must be non-zero");
    ensure(
        (flags & ~REMOTE_BUFFER_ACCESS_READ_WRITE) == 0,
        std::string("remote_wire: ") + field_name + " contains unknown bits"
    );
}

bool valid_frame_type(uint32_t v) {
    switch (static_cast<FrameType>(v)) {
    case FrameType::HELLO:
    case FrameType::TASK:
    case FrameType::CONTROL:
    case FrameType::CONTROL_REPLY:
    case FrameType::COMPLETION:
    case FrameType::HEALTH:
    case FrameType::SHUTDOWN:
    case FrameType::CANCEL_TASK:
    case FrameType::PEER_CANCEL:
    case FrameType::TASK_STAGE:
    case FrameType::TASK_STAGE_ACK:
    case FrameType::TASK_PROGRESS:
    case FrameType::TASK_LAUNCH:
    case FrameType::TASK_PREPARE:
    case FrameType::TASK_IMPORT_FD:
    case FrameType::TASK_ACTIVATE:
    case FrameType::TASK_CANCEL:
        return true;
    }
    return false;
}

bool valid_control_name(uint32_t v) {
    switch (static_cast<ControlName>(v)) {
    case ControlName::UNREGISTER_CALLABLE:
    case ControlName::PREPARE_REGISTER_CALLABLE:
    case ControlName::COMMIT_REGISTER_CALLABLE:
    case ControlName::ABORT_REGISTER_CALLABLE:
    case ControlName::PREPARE_CALLABLE:
    case ControlName::ALLOC_REMOTE_BUFFER:
    case ControlName::FREE_REMOTE_BUFFER:
    case ControlName::COPY_TO_REMOTE:
    case ControlName::COPY_FROM_REMOTE:
    case ControlName::EXPORT_BUFFER:
    case ControlName::IMPORT_BUFFER:
    case ControlName::RELEASE_IMPORT:
    case ControlName::COMM_INIT:
    case ControlName::INIT_CHIP_COMM:
    case ControlName::ALLOC_CHIP_DOMAIN:
    case ControlName::RELEASE_CHIP_DOMAIN:
    case ControlName::CHIP_CCU:
    case ControlName::ALLOC_DOMAIN:
    case ControlName::RELEASE_DOMAIN:
    case ControlName::UNMAP_DOMAIN:
    case ControlName::DEVICE_MEMORY_INFO:
    case ControlName::MPI_SUB_CONTROL:
    case ControlName::FLUSH_DIAGNOSTICS:
    case ControlName::ALLOC_L2_DEVICE_BUFFER:
    case ControlName::ALLOC_SHARED_L2_DEVICE_BUFFER:
    case ControlName::LEASE_L2_DEVICE_BUFFER:
    case ControlName::CONNECT_HOST_FD:
    case ControlName::IMPORT_HOST_FD:
    case ControlName::RELEASE_HOST_FD:
    case ControlName::OPEN_HOST_STAGE:
    case ControlName::WRITE_HOST_STAGE:
    case ControlName::READ_HOST_STAGE:
    case ControlName::CLOSE_HOST_STAGE:
    case ControlName::OPEN_HOST_INOUT:
    case ControlName::CLOSE_HOST_INOUT:
    case ControlName::TAKE_HOST_CHUNK:
    case ControlName::ZERO_HOST_RANGE:
    case ControlName::BORROW_L3_DEVICE_EXPORT:
    case ControlName::SUB_DOMAIN:
    case ControlName::RETIRE_L3_DEVICE_EXPORT:
    case ControlName::COMMITTED_DEVICE_MEMORY:
    case ControlName::COPY_TO_DOMAIN:
    case ControlName::COPY_FROM_DOMAIN:
    case ControlName::DELEGATED_REGION:
        return true;
    }
    return false;
}

bool valid_ready_state(uint32_t v) {
    switch (static_cast<ReadyState>(v)) {
    case ReadyState::NOT_READY:
    case ReadyState::READY:
        return true;
    }
    return false;
}

bool valid_remote_registry_target(uint32_t v) {
    switch (static_cast<RemoteRegistryTarget>(v)) {
    case RemoteRegistryTarget::REMOTE_TASK_DISPATCHER:
    case RemoteRegistryTarget::REMOTE_CHIP_WORKER:
    case RemoteRegistryTarget::WORKER_SUBTREE:
        return true;
    }
    return false;
}

bool valid_callable_kind(uint32_t v) {
    switch (static_cast<CallableKind>(static_cast<int32_t>(v))) {
    case CallableKind::CHIP_CALLABLE:
    case CallableKind::PYTHON_SERIALIZED:
    case CallableKind::PYTHON_IMPORT:
        return true;
    }
    return false;
}

bool valid_address_space(uint32_t v) {
    switch (static_cast<RemoteAddressSpace>(v)) {
    case RemoteAddressSpace::HOST_INLINE:
    case RemoteAddressSpace::REMOTE_DEVICE:
    case RemoteAddressSpace::REMOTE_WINDOW:
    case RemoteAddressSpace::UB_LDST:
        return true;
    }
    return false;
}

bool valid_import_address_space(RemoteAddressSpace space) {
    return space == RemoteAddressSpace::REMOTE_WINDOW || space == RemoteAddressSpace::UB_LDST;
}

bool valid_dtype(uint32_t v) { return v < static_cast<uint32_t>(DataType::DATA_TYPE_NUM); }

std::string call_config_prefix(const CallConfig &config) {
    size_t n = 0;
    while (n < sizeof(config.output_prefix) && config.output_prefix[n] != '\0')
        ++n;
    return std::string(config.output_prefix, config.output_prefix + n);
}

constexpr uint64_t TENSOR_TRANSFER_MASK = 0x3;
constexpr uint64_t TENSOR_TAG_MASK = 0x7;

TensorTransfer tensor_arg_transfer(uint64_t flags) {
    return static_cast<TensorTransfer>((flags >> TENSOR_TRANSFER_SHIFT) & TENSOR_TRANSFER_MASK);
}

void validate_desc_against_inline_payload(
    const RemoteTensorDesc &desc, const Tensor &tensor, size_t inline_payload_len
) {
    const bool host_inline = desc.address_space == RemoteAddressSpace::HOST_INLINE;
    const bool host_fd = host_inline && (desc.flags & HOST_FD);
    ensure(desc.flags & TENSOR_ARG_PRESENT, "remote_wire: missing task argument metadata");
    const uint64_t valid_flags = TENSOR_ARG_PRESENT | (TENSOR_TRANSFER_MASK << TENSOR_TRANSFER_SHIFT) |
                                 (TENSOR_TAG_MASK << TENSOR_TAG_SHIFT) | (host_inline ? HOST_INLINE_WRITEBACK : 0);
    const auto tag = static_cast<TensorArgType>((desc.flags >> TENSOR_TAG_SHIFT) & TENSOR_TAG_MASK);
    const auto transfer = tensor_arg_transfer(desc.flags);
    ensure(tensor_arg_direction(tag) != ArgDirection::SCALAR, "remote_wire: invalid task argument tag");
    ensure(access_permits(tensor.buffer, tag), "remote_wire: tensor direction exceeds access grant");
    const auto space = static_cast<AddressSpace>(tensor.buffer.address_space);
    ensure(!tensor_transfer_error(space, transfer), "remote_wire: invalid task argument transfer");
    if (host_inline) {
        ensure(space == AddressSpace::HOST, "remote_wire: HOST_INLINE metadata requires a HOST tensor");
        ensure(transfer != TensorTransfer::MAP || host_fd, "remote_wire: invalid HOST_INLINE transfer");
        ensure(
            tag_writes(tag) == ((desc.flags & HOST_INLINE_WRITEBACK) != 0),
            "remote_wire: HOST_INLINE argument tag disagrees with writeback"
        );
    } else {
        ensure(transfer != TensorTransfer::MAP, "remote_wire: MAP requires a shared Host descriptor");
    }
    if (host_fd) {
        ensure(
            !desc.owner_worker_id && !desc.buffer_id && !desc.generation && !desc.remote_addr && !desc.rkey_or_token &&
                !desc.offset && !desc.inline_payload_len && !desc.inline_payload_offset &&
                desc.nbytes == tensor_extent_bytes(tensor) && !(desc.flags & ~(valid_flags | HOST_FD)),
            "remote_wire: invalid shared Host descriptor"
        );
        return;
    }
    if (host_inline && (desc.flags & HOST_STAGED)) {
        ensure(
            tensor.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST) && desc.generation != 0 &&
                desc.offset == 0 && desc.nbytes == tensor_extent_bytes(tensor) && desc.nbytes > 0 &&
                desc.nbytes <= MAX_STAGE_BYTES && desc.inline_payload_len == 0 &&
                desc.inline_payload_offset <= MAX_STAGE_BYTES - desc.nbytes && desc.owner_worker_id == 0 &&
                !desc.buffer_id && !desc.remote_addr && !desc.rkey_or_token &&
                !(desc.flags & ~(valid_flags | HOST_STAGED)),
            "remote_wire: invalid staged Host descriptor"
        );
        return;
    }
    ensure((desc.flags & ~valid_flags) == 0, "remote_wire: invalid RemoteTensorDesc flags");
    ensure(
        desc.nbytes <= std::numeric_limits<uint64_t>::max() - desc.offset,
        "remote_wire: RemoteTensorDesc offset+nbytes overflows"
    );
    if (desc.address_space == RemoteAddressSpace::HOST_INLINE) {
        ensure(desc.owner_worker_id == 0, "remote_wire: HOST_INLINE owner_worker_id must be zero");
        ensure(desc.buffer_id == 0, "remote_wire: HOST_INLINE buffer_id must be zero");
        ensure(desc.remote_addr == 0, "remote_wire: HOST_INLINE remote_addr must be zero");
        ensure(desc.rkey_or_token == 0, "remote_wire: HOST_INLINE rkey_or_token must be zero");
        ensure(desc.generation == 0, "remote_wire: HOST_INLINE generation must be zero");
        ensure(desc.inline_payload_len == desc.nbytes, "remote_wire: HOST_INLINE inline length must equal nbytes");
        ensure(
            desc.inline_payload_offset <= static_cast<uint64_t>(inline_payload_len) &&
                desc.inline_payload_len <= static_cast<uint64_t>(inline_payload_len) - desc.inline_payload_offset,
            "remote_wire: HOST_INLINE payload range exceeds inline arena"
        );
    } else {
        ensure(desc.inline_payload_offset == 0, "remote_wire: non-HOST_INLINE inline offset must be zero");
        ensure(desc.inline_payload_len == 0, "remote_wire: non-HOST_INLINE inline length must be zero");
        ensure(desc.owner_worker_id >= 0, "remote_wire: remote descriptor owner worker must be non-negative");
        ensure(desc.buffer_id != 0, "remote_wire: remote descriptor buffer_id must be non-zero");
        ensure(desc.generation != 0, "remote_wire: remote descriptor generation must be non-zero");
    }
}

// An alias without an eligible FD forces its storage onto one copy route.
void select_host_imports(const TaskArgs &args, std::vector<HostStagingRange> &ranges) {
    if (ranges.size() < 2) return;
    std::unordered_set<CanonicalIdentity, CanonicalIdentityHash> copy;
    const auto storage = [&](int32_t i) -> const CanonicalIdentity & {
        const auto *ref = args.storage_reference(i);
        return ref ? ref->identity : args.tensor(i).buffer.identity;
    };
    for (int32_t i = 0; i < args.tensor_count(); ++i)
        if (ranges[i].fd < 0) copy.insert(storage(i));
    for (int32_t i = 0; i < args.tensor_count(); ++i)
        if (copy.count(storage(i))) ranges[i].fd = -1;
}

void plan_host_copies(
    const TaskArgs &args, size_t inline_bytes, const std::vector<uint64_t> &snapshot_offsets, HostCopyLayout &layout
) {
    auto &ranges = layout.ranges;
    const bool preserve = layout.view_layout == HostViewLayout::PRESERVE_OFFSETS;
    constexpr auto limit = remote_l3::MAX_STAGE_BYTES;
    constexpr auto limit_error = "Direct MPI Host arguments exceed the 512 MiB staging or writeback limit";
    layout.mapping.resize(args.tensor_count());
    std::unordered_map<CanonicalIdentity, size_t, CanonicalIdentityHash> mappings;
    std::unordered_map<CanonicalIdentity, std::vector<size_t>, CanonicalIdentityHash> groups;
    decltype(groups) snapshots, heap;
    size_t writeback_size = 0;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto &tensor = args.tensor(i);
        const auto &desc = tensor.buffer;
        const auto &view = ranges[i];
        ranges[i].offset = preserve ? tensor.byte_offset : 0;
        const auto extent = view.size;
        if (!extent) continue;
        const auto *ref = args.storage_reference(i);
        const auto &storage = ref ? ref->identity : desc.identity;
        const auto window = host_window_origin(desc);
        const auto base = ref ? ref->byte_origin : 0;
        const auto capacity = ref ? ref->nbytes : UINT64_MAX;
        if (base > capacity || window > capacity - base || desc.nbytes > capacity - base - window)
            throw std::invalid_argument("Direct MPI Host window exceeds the original storage");
        const auto origin = window + base + (preserve ? 0 : tensor.byte_offset);
        if (view.fd >= 0) continue;
        const auto end = (preserve ? tensor.byte_offset : 0) + extent;
        if (end > limit) throw HostStageLimit(limit_error);
        if (view.writes) {
            if (extent > limit - writeback_size) throw HostStageLimit(limit_error);
            writeback_size += extent;
        }
        if (args.tensor_count() == 1) {
            // A single view has no aliases to merge or order.
            layout.backings.push_back({desc, storage, origin, static_cast<size_t>(end)});
            layout.regions.emplace_back();
            layout.arena_size = static_cast<size_t>(end);
            continue;
        }
        if (!preserve) {
            // HBG captures a read-only H2D snapshot before a NONE writer can
            // modify the same bytes. Keep those two images independent.
            const bool bound = !snapshot_offsets.empty() && snapshot_offsets[i] != UINT64_MAX;
            auto &group = bound ? heap : (view.snapshot ? snapshots : groups);
            layout.mapping[i] = layout.backings.size();
            group[storage].push_back(layout.mapping[i]);
            layout.backings.push_back({desc, storage, origin, static_cast<size_t>(end)});
            layout.backings.back().tensor_index = i;
            if (bound) layout.backings.back().origin = snapshot_offsets[i];
            continue;
        }
        const auto [it, inserted] = mappings.try_emplace(desc.identity, layout.backings.size());
        const size_t index = it->second;
        layout.mapping[i] = index;
        if (inserted) {
            layout.backings.push_back({desc, storage, origin, static_cast<size_t>(end)});
            groups[storage].push_back(index);
        } else {
            auto &backing = layout.backings[index];
            if (backing.descriptor != desc || backing.storage != storage || backing.origin != origin)
                throw std::invalid_argument("MPI SubWorker arguments disagree about their shared Host backing");
            backing.size = std::max(backing.size, static_cast<size_t>(end));
        }
    }

    // Each mapping exposes only its own prefix. Overlapping prefixes share arena bytes,
    // while gaps between windows of a large allocation consume no staging space.
    for (auto *partition : {&groups, &snapshots, &heap}) {
        for (auto &[storage, indices] : *partition) {
            std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
                return layout.backings[a].origin < layout.backings[b].origin;
            });
            for (size_t first = 0; first < indices.size();) {
                // Identify one connected component. Compact Worker views share
                // a read-only Buffer, with a minimal pad for mixed element widths.
                const auto start = layout.backings[indices[first]].origin;
                auto end = start;
                size_t alignment = 1;
                size_t last = first;
                do {
                    const auto &b = layout.backings[indices[last++]];
                    end = std::max(end, b.origin + b.size);
                    if (!preserve)
                        alignment = std::max(
                            alignment, static_cast<size_t>(get_element_size(args.tensor(b.tensor_index).dtype))
                        );
                } while (last < indices.size() && layout.backings[indices[last]].origin < end);
                const auto begin = start - start % alignment;
                if (end - begin > limit - layout.arena_size) throw HostStageLimit(limit_error);
                for (; first < last; ++first) {
                    auto &b = layout.backings[indices[first]];
                    b.region = layout.regions.size();
                    b.inline_offset = layout.arena_size;
                    if (preserve) {
                        b.inline_offset += b.origin - begin;
                    } else {
                        ranges[b.tensor_index].offset = b.origin - begin;
                        b.size = end - begin;
                    }
                }
                layout.regions.emplace_back();
                layout.arena_size += end - begin;
            }
        }
    }
    if (std::max(layout.arena_size + inline_bytes, writeback_size) > remote_l3::MAX_INLINE_PAYLOAD_BYTES) {
        layout.stage_bytes = layout.arena_size;
        // Upload only the span touched within each connected set of mapping prefixes.
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            auto &view = ranges[i];
            if (!view.size || view.fd >= 0) continue;
            const auto &backing = layout.backings[layout.mapping[i]];
            auto &region = layout.regions[backing.region];
            const size_t start = backing.inline_offset + view.offset;
            region.first = std::min(region.first, static_cast<uint32_t>(i));
            region.begin = std::min(region.begin, preserve ? start : backing.inline_offset);
            region.end = std::max(region.end, start + view.size);
        }
    }
}

}  // namespace

HostCopyLayout plan_host_staging(
    const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar, bool nested_orchestration, bool allow_host_none,
    bool local_host, HostViewLayout view_layout, const std::vector<uint64_t> &snapshot_offsets
) {
    HostCopyLayout layout;
    layout.view_layout = view_layout;
    auto &ranges = layout.ranges;
    const bool callback = view_layout == HostViewLayout::PRESERVE_OFFSETS;
    if (!snapshot_offsets.empty() && snapshot_offsets.size() != static_cast<size_t>(args.tensor_count()))
        throw std::invalid_argument("Direct MPI snapshot offset count mismatch");
    if (callback) {
        if (!args.callable_refs().empty())
            throw std::invalid_argument("SubWorker arguments cannot carry callable references");
        if (!args.ccu_bindings().empty()) throw std::invalid_argument("MPI SubWorker requires Host arguments");
        if (static_cast<uint32_t>(args.tensor_count()) > MAX_TENSORS || !sidecar.tensors.empty() ||
            !sidecar.inline_payload.empty())
            throw std::invalid_argument("invalid MPI SubWorker task metadata");
        if (static_cast<uint32_t>(args.scalar_count()) > MAX_SCALARS)
            throw std::invalid_argument("MPI SubWorker scalar count exceeds maximum");
        ranges.resize(args.tensor_count());
    }
    const bool has_storage_references = args.has_storage_references();
    if (!sidecar.tensors.empty() && sidecar.tensors.size() != static_cast<size_t>(args.tensor_count()))
        throw std::invalid_argument("Direct MPI tensor count mismatch");
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto index = static_cast<size_t>(i);
        const Tensor &ref = args.tensor(i);
        if (!sidecar.tensors.empty() && sidecar.tensors[index].present) continue;
        const auto transfer = args.transfer(i);
        const int fd = local_host && index < sidecar.host_fds.size() ? sidecar.host_fds[index] : -1;
        if (callback) {
            if (ref.buffer.address_space != static_cast<uint8_t>(AddressSpace::HOST) ||
                (transfer != TensorTransfer::NONE && transfer != TensorTransfer::H2D))
                throw std::invalid_argument("MPI SubWorker requires Host tensor arguments with NONE or H2D transfer");
        } else if (transfer == TensorTransfer::MAP) {
            if (nested_orchestration || fd < 0 ||
                ref.buffer.backend_kind != static_cast<uint8_t>(BackendKind::SHARED_FD_SLICE))
                throw std::invalid_argument("Direct MPI MAP requires a local chip and a shared Host Buffer");
        } else {
            if (!is_host_va_buffer(ref.buffer)) continue;
            if (transfer != TensorTransfer::H2D && !(allow_host_none && transfer == TensorTransfer::NONE))
                throw std::invalid_argument("Direct MPI Host tensors require H2D transfer");
        }
        const uint64_t size = tensor_extent_bytes(ref);
        const auto direction = args.direction(i);
        const bool reads = direction == ArgDirection::IN || direction == ArgDirection::INOUT;
        const bool writes = direction == ArgDirection::OUT || direction == ArgDirection::INOUT;
        const auto access = static_cast<AccessMode>(ref.buffer.access);
        if ((!reads && !writes) || (reads && access == AccessMode::WRITE) || (writes && access == AccessMode::READ)) {
            throw std::invalid_argument("Direct MPI Host tensor access does not cover the task argument direction");
        }
        if (size == 0 || ref.byte_offset > ref.buffer.nbytes || size > ref.buffer.nbytes - ref.byte_offset)
            throw std::invalid_argument("MPI SubWorker tensor view exceeds its backing");
        if (callback || fd >= 0) {
            if (!callback && sidecar.host_socket < 0)
                throw std::invalid_argument("Direct MPI Host FD link is unavailable");
            if (ranges.empty()) ranges.resize(static_cast<size_t>(args.tensor_count()));
            ranges[index] = {0, static_cast<size_t>(size), reads, writes, fd};
            continue;
        }
        uint64_t stride = 1;
        for (uint32_t k = ref.ndims; k != 0; --k) {
            const uint32_t dim = k - 1;
            if (transfer != TensorTransfer::NONE && ref.shapes[dim] > 1 && ref.strides[dim] != stride)
                throw std::invalid_argument("Direct MPI Host tensor staging requires a contiguous view");
            stride *= ref.shapes[dim];
        }
        uint64_t base = 0;
        std::memcpy(&base, ref.buffer.body, sizeof(base));
        constexpr auto max_address = std::numeric_limits<uintptr_t>::max();
        if (base > max_address || ref.byte_offset > max_address - base || size > max_address - base - ref.byte_offset) {
            throw std::invalid_argument("Direct MPI Host tensor address range overflows");
        }
        const auto address = static_cast<uintptr_t>(base + ref.byte_offset);
        if (ranges.empty()) ranges.resize(static_cast<size_t>(args.tensor_count()));
        ranges[index] = {address, static_cast<size_t>(size), reads, writes};
        for (size_t j = 0; j < index; ++j) {
            const auto &other = ranges[j];
            if (!other.size || other.fd >= 0 || !(writes || other.writes)) continue;
            // Separate mappings of one Host window can have disjoint virtual addresses.
            const bool overlap = (address < other.address + other.size && other.address < address + size) ||
                                 (has_storage_references &&
                                  tensors_overlap(args.storage_view(i), args.storage_view(static_cast<int32_t>(j))));
            if (!overlap) continue;
            // HBG snapshots H2D inputs before Host orchestration. A NONE writer may
            // update the same storage without affecting that device snapshot.
            const auto prev = args.transfer(static_cast<int32_t>(j));
            if (allow_host_none && !nested_orchestration &&
                ((transfer == TensorTransfer::H2D && !writes && prev == TensorTransfer::NONE) ||
                 (prev == TensorTransfer::H2D && !other.writes && transfer == TensorTransfer::NONE))) {
                ranges[transfer == TensorTransfer::H2D ? index : j].snapshot = true;
                continue;
            }
            throw std::invalid_argument("Direct MPI Host tensor staging requires disjoint writable views");
        }
    }
    if (callback && local_host && !sidecar.host_fds.empty()) select_host_imports(args, ranges);
    if (!ranges.empty()) plan_host_copies(args, sidecar.inline_payload.size(), snapshot_offsets, layout);
    return layout;
}

static std::vector<uint8_t> frame_prefix(const FrameHeader &header, size_t length, std::vector<uint8_t> out = {}) {
    ensure(length <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: frame payload exceeds maximum");
    ensure((header.flags & ~FRAME_FLAGS_KNOWN) == 0, "remote_wire: unknown frame flags");
    out.clear();
    out.reserve(FRAME_HEADER_BYTES + length);
    put_bytes(out, MAGIC, sizeof(MAGIC));
    put_u32(out, static_cast<uint32_t>(header.frame_type));
    put_u64(out, header.session_id);
    put_i32(out, header.worker_id);
    put_u64(out, header.sequence);
    put_u32(out, static_cast<uint32_t>(length));
    put_u32(out, header.flags);
    return out;
}

std::vector<uint8_t> encode_frame(const FrameHeader &header, const std::vector<uint8_t> &payload) {
    auto out = frame_prefix(header, payload.size());
    put_bytes(out, payload.data(), payload.size());
    return out;
}

FrameHeader decode_frame_header(const uint8_t *data, size_t size) {
    ensure(size >= FRAME_HEADER_BYTES, "remote_wire: truncated frame header");
    ensure(std::memcmp(data, MAGIC, sizeof(MAGIC)) == 0, "remote_wire: bad frame magic");
    size_t offset = sizeof(MAGIC);
    uint32_t raw_type = get_u32(data, size, offset);
    ensure(valid_frame_type(raw_type), "remote_wire: unknown frame type");
    FrameHeader header;
    header.frame_type = static_cast<FrameType>(raw_type);
    header.session_id = get_u64(data, size, offset);
    header.worker_id = get_i32(data, size, offset);
    header.sequence = get_u64(data, size, offset);
    header.payload_bytes = get_u32(data, size, offset);
    header.flags = get_u32(data, size, offset);
    ensure((header.flags & ~FRAME_FLAGS_KNOWN) == 0, "remote_wire: unknown frame flags");
    ensure(header.payload_bytes <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: frame payload exceeds maximum");
    ensure(size - offset == header.payload_bytes, "remote_wire: frame payload length mismatch");
    return header;
}

DecodedFrame decode_frame(const uint8_t *data, size_t size) {
    return {decode_frame_header(data, size), std::vector<uint8_t>(data + FRAME_HEADER_BYTES, data + size)};
}

DecodedFrame decode_frame(const std::vector<uint8_t> &data) { return decode_frame(data.data(), data.size()); }

std::vector<uint8_t> encode_hello(const HelloPayload &payload) {
    ensure(payload.session_id != 0, "remote_wire: HELLO session_id must be non-zero");
    ensure(payload.worker_id >= 0, "remote_wire: HELLO worker_id must be non-negative");
    std::vector<uint8_t> out;
    put_u64(out, payload.session_id);
    put_i32(out, payload.worker_id);
    put_string(out, payload.comm_profile, MAX_STRING_BYTES, "HELLO.comm_profile");
    put_u64(out, payload.feature_flags);
    put_u32(out, static_cast<uint32_t>(payload.ready_state));
    return out;
}

HelloPayload decode_hello(const uint8_t *data, size_t size) {
    size_t offset = 0;
    HelloPayload payload;
    payload.session_id = get_u64(data, size, offset);
    ensure(payload.session_id != 0, "remote_wire: HELLO session_id must be non-zero");
    payload.worker_id = get_i32(data, size, offset);
    ensure(payload.worker_id >= 0, "remote_wire: HELLO worker_id must be non-negative");
    payload.comm_profile = get_string(data, size, offset, MAX_STRING_BYTES, "HELLO.comm_profile");
    payload.feature_flags = get_u64(data, size, offset);
    uint32_t ready = get_u32(data, size, offset);
    ensure(valid_ready_state(ready), "remote_wire: unknown HELLO ready_state");
    payload.ready_state = static_cast<ReadyState>(ready);
    ensure(offset == size, "remote_wire: trailing bytes after HELLO");
    return payload;
}

std::vector<uint8_t> encode_call_config(const CallConfig &config) {
    std::vector<uint8_t> out;
    put_i32(out, config.enable_chip_swimlane);
    put_i32(out, config.enable_core_swimlane);
    put_i32(out, config.enable_dump_args);
    put_i32(out, config.enable_pmu);
    put_i32(out, config.enable_dep_gen);
    put_i32(out, config.enable_scope_stats);
    put_i32(out, config.core_swimlane_ring_size_mib);
    put_i32(out, config.calendar_pgo_mode);
    put_string(out, call_config_prefix(config), MAX_STRING_BYTES, "CallConfig.output_prefix");
    return out;
}

CallConfig decode_call_config(const uint8_t *data, size_t size, size_t &offset) {
    CallConfig config{};
    config.enable_chip_swimlane = get_i32(data, size, offset);
    config.enable_core_swimlane = get_i32(data, size, offset);
    config.enable_dump_args = get_i32(data, size, offset);
    config.enable_pmu = get_i32(data, size, offset);
    config.enable_dep_gen = get_i32(data, size, offset);
    config.enable_scope_stats = get_i32(data, size, offset);
    config.core_swimlane_ring_size_mib = get_i32(data, size, offset);
    config.calendar_pgo_mode = get_i32(data, size, offset);
    std::string prefix = get_string(data, size, offset, MAX_STRING_BYTES, "CallConfig.output_prefix");
    ensure(prefix.size() < sizeof(config.output_prefix), "remote_wire: CallConfig.output_prefix is too long");
    std::memset(config.output_prefix, 0, sizeof(config.output_prefix));
    std::memcpy(config.output_prefix, prefix.data(), prefix.size());
    config.validate();
    return config;
}

// The record is the wire `Tensor` itself: the embedded BufferDescriptor (identity, backing
// properties, length-delimited backend body) followed by the strided view (byte_offset, ndims,
// shapes, strides, dtype). Shapes and strides travel as ndims-many entries, so the slots past
// `ndims` that validate_tensor requires zero are never on the wire and cannot arrive dirty.
//
// A remote TASK argument carries no local backing — the authoritative descriptor of its backing is
// the per-argument RemoteTensorDesc sidecar — so the only backend this wire accepts is
// REMOTE_SIDECAR, in both directions. For an imported window, descriptor.nbytes is the exclusive
// end of the window and byte_offset is the view origin, both measured from the owner's allocation.
// The session checks the decoded Tensor against the sidecar and the live mapping.
std::vector<uint8_t> encode_tensor(const Tensor &tensor) {
    const BufferDescriptor &desc = tensor.buffer;
    ensure(
        desc.backend_kind == static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR),
        "remote_wire: a remote TASK tensor must carry no local backing"
    );
    ensure(
        tensor.ndims > 0 && tensor.ndims <= static_cast<uint32_t>(MAX_WIRE_TENSOR_DIMS),
        "remote_wire: tensor ndims out of range"
    );
    ensure(desc.body_len <= DESC_MAX_BYTES, "remote_wire: buffer descriptor body exceeds maximum");
    std::vector<uint8_t> out;
    put_bytes(out, desc.identity.owner_instance_id, OWNER_INSTANCE_ID_BYTES);
    put_u64(out, desc.identity.buffer_id);
    put_u32(out, desc.identity.generation);
    put_u8(out, desc.address_space);
    put_u8(out, desc.access);
    put_u8(out, desc.backend_kind);
    put_u64(out, desc.nbytes);
    put_u32(out, desc.owner_worker_path_id);
    put_u32(out, desc.body_len);
    put_bytes(out, reinterpret_cast<const uint8_t *>(desc.body), desc.body_len);
    put_u64(out, tensor.byte_offset);
    put_u32(out, tensor.ndims);
    for (uint32_t i = 0; i < tensor.ndims; ++i)
        put_u32(out, tensor.shapes[i]);
    for (uint32_t i = 0; i < tensor.ndims; ++i)
        put_u32(out, tensor.strides[i]);
    put_u32(out, static_cast<uint32_t>(tensor.dtype));
    return out;
}

Tensor decode_tensor(const uint8_t *data, size_t size, size_t &offset) {
    Tensor tensor{};
    BufferDescriptor &desc = tensor.buffer;
    desc.magic = BUFFER_DESCRIPTOR_MAGIC;
    ensure_available(size, offset, OWNER_INSTANCE_ID_BYTES, "buffer identity nonce");
    std::memcpy(desc.identity.owner_instance_id, data + offset, OWNER_INSTANCE_ID_BYTES);
    offset += OWNER_INSTANCE_ID_BYTES;
    desc.identity.buffer_id = get_u64(data, size, offset);
    desc.identity.generation = get_u32(data, size, offset);
    desc.address_space = get_u8(data, size, offset);
    desc.access = get_u8(data, size, offset);
    desc.backend_kind = get_u8(data, size, offset);
    ensure(
        desc.backend_kind == static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR),
        "remote_wire: a remote TASK tensor must carry no local backing"
    );
    desc.nbytes = get_u64(data, size, offset);
    desc.owner_worker_path_id = get_u32(data, size, offset);
    uint32_t body_len = get_u32(data, size, offset);
    ensure(body_len <= DESC_MAX_BYTES, "remote_wire: buffer descriptor body exceeds maximum");
    ensure_available(size, offset, body_len, "buffer descriptor body");
    std::memcpy(desc.body, data + offset, body_len);
    offset += body_len;
    desc.body_len = static_cast<uint16_t>(body_len);

    tensor.byte_offset = get_u64(data, size, offset);
    uint32_t ndims = get_u32(data, size, offset);
    ensure(ndims > 0 && ndims <= static_cast<uint32_t>(MAX_WIRE_TENSOR_DIMS), "remote_wire: tensor ndims out of range");
    tensor.ndims = ndims;
    for (uint32_t i = 0; i < ndims; ++i)
        tensor.shapes[i] = get_u32(data, size, offset);
    for (uint32_t i = 0; i < ndims; ++i)
        tensor.strides[i] = get_u32(data, size, offset);
    uint32_t dtype = get_u32(data, size, offset);
    ensure(valid_dtype(dtype), "remote_wire: unknown tensor dtype");
    tensor.dtype = static_cast<DataType>(dtype);

    // validate_tensor is the single gate every Tensor trust boundary runs; it throws
    // std::invalid_argument, which this codec re-raises as its own std::runtime_error.
    try {
        validate_tensor(tensor);
    } catch (const std::invalid_argument &e) {
        throw std::runtime_error(std::string("remote_wire: ") + e.what());
    }
    return tensor;
}

std::vector<uint8_t> encode_remote_tensor_desc(const RemoteTensorDesc &desc) {
    std::vector<uint8_t> out;
    put_u32(out, static_cast<uint32_t>(desc.address_space));
    put_i32(out, desc.owner_worker_id);
    put_u64(out, desc.buffer_id);
    put_u64(out, desc.offset);
    put_u64(out, desc.nbytes);
    put_u64(out, desc.remote_addr);
    put_u64(out, desc.rkey_or_token);
    put_u64(out, desc.generation);
    put_u64(out, desc.inline_payload_offset);
    put_u64(out, desc.inline_payload_len);
    put_u64(out, desc.flags);
    return out;
}

RemoteTensorDesc decode_remote_tensor_desc(const uint8_t *data, size_t size, size_t &offset) {
    uint32_t raw_space = get_u32(data, size, offset);
    ensure(valid_address_space(raw_space), "remote_wire: unknown RemoteTensorDesc address_space");
    RemoteTensorDesc desc{};
    desc.address_space = static_cast<RemoteAddressSpace>(raw_space);
    desc.owner_worker_id = get_i32(data, size, offset);
    desc.buffer_id = get_u64(data, size, offset);
    desc.offset = get_u64(data, size, offset);
    desc.nbytes = get_u64(data, size, offset);
    desc.remote_addr = get_u64(data, size, offset);
    desc.rkey_or_token = get_u64(data, size, offset);
    desc.generation = get_u64(data, size, offset);
    desc.inline_payload_offset = get_u64(data, size, offset);
    desc.inline_payload_len = get_u64(data, size, offset);
    desc.flags = get_u64(data, size, offset);
    return desc;
}

// L3 callbacks take callable references, L2 tasks take registration references.
// The high bit discriminates these mutually exclusive lists without growing ordinary frames.
static constexpr uint32_t CCU_REFERENCES = 1U << 31;

static void validate_ccu_reference(const CcuTaskBinding &entry) {
    ensure(
        entry.allocation_id && entry.registration_id && entry.ccu_id != UINT32_MAX && entry.reserved == 0,
        "remote_wire: invalid CCU reference"
    );
}

static void validate_domain_contexts(const RemoteTaskArgsWire &args) {
    ensure(args.domain_contexts.size() <= args.scalars.size(), "remote_wire: too many domain contexts");
    std::vector<bool> seen(args.scalars.size(), false);
    for (const auto &binding : args.domain_contexts) {
        ensure(binding.domain_id != 0 && binding.generation != 0, "remote_wire: invalid domain identity");
        ensure(
            std::any_of(
                binding.owner_instance_id.begin(), binding.owner_instance_id.end(),
                [](uint8_t byte) {
                    return byte != 0;
                }
            ),
            "remote_wire: invalid domain owner"
        );
        ensure(binding.domain_rank < 64, "remote_wire: invalid domain rank");
        ensure(binding.scalar_index < args.scalars.size(), "remote_wire: invalid domain scalar index");
        ensure(!seen[binding.scalar_index], "remote_wire: duplicate domain scalar index");
        ensure(args.scalars[binding.scalar_index] == 0, "remote_wire: domain scalar must be an unbound placeholder");
        seen[binding.scalar_index] = true;
    }
}

std::vector<uint8_t> encode_remote_task_args(const RemoteTaskArgsWire &args) {
    ensure(args.tensors.size() <= MAX_TENSORS, "remote_wire: tensor count exceeds maximum");
    ensure(args.scalars.size() <= MAX_SCALARS, "remote_wire: scalar count exceeds maximum");
    ensure(args.callable_refs.size() <= MAX_CALLABLE_REFERENCES, "remote_wire: too many callable references");
    validate_domain_contexts(args);
    ensure(args.inline_payload.size() <= MAX_INLINE_PAYLOAD_BYTES, "remote_wire: inline payload exceeds maximum");
    ensure(
        args.remote_desc.empty() || args.remote_desc.size() == args.tensors.size(),
        "remote_wire: remote descriptor count must match tensor count"
    );
    ensure(
        args.transfers.empty() || args.transfers.size() == args.tensors.size(),
        "remote_wire: transfer count must match tensor count"
    );
    for (size_t i = 0; i < args.transfers.size(); ++i) {
        const auto space = static_cast<AddressSpace>(args.tensors[i].buffer.address_space);
        auto transfer = legacy_tensor_transfer(space);
        if (!args.remote_desc.empty() && args.remote_desc[i].present) {
            const auto &desc = args.remote_desc[i].desc;
            transfer = tensor_arg_transfer(desc.flags);
        }
        if (args.transfers[i] != transfer) {
            throw std::runtime_error("remote_wire: tensor transfer cannot be represented by SLR3");
        }
    }
    std::vector<uint8_t> out;
    put_u32(out, static_cast<uint32_t>(args.tensors.size()));
    put_u32(out, static_cast<uint32_t>(args.scalars.size()));
    for (const auto &tensor : args.tensors) {
        auto encoded = encode_tensor(tensor);
        put_bytes(out, encoded.data(), encoded.size());
    }
    for (size_t i = 0; i < args.tensors.size(); ++i) {
        RemoteTensorSidecar sidecar{};
        if (!args.remote_desc.empty()) sidecar = args.remote_desc[i];
        put_u8(out, sidecar.present ? 1 : 0);
        if (sidecar.present) {
            validate_desc_against_inline_payload(sidecar.desc, args.tensors[i], args.inline_payload.size());
            auto encoded = encode_remote_tensor_desc(sidecar.desc);
            put_bytes(out, encoded.data(), encoded.size());
        }
    }
    for (uint64_t scalar : args.scalars)
        put_u64(out, scalar);
    put_u32(out, static_cast<uint32_t>(args.domain_contexts.size()));
    for (const auto &binding : args.domain_contexts) {
        put_bytes(out, binding.owner_instance_id.data(), binding.owner_instance_id.size());
        put_u64(out, binding.domain_id);
        put_u64(out, binding.generation);
        put_u32(out, binding.domain_rank);
        put_u32(out, binding.scalar_index);
    }
    if (args.ccu_bindings.empty()) {
        put_u32(out, static_cast<uint32_t>(args.callable_refs.size()));
        for (const auto &ref : args.callable_refs)
            put_bytes(out, ref.data(), ref.size());
    } else {
        ensure(
            args.callable_refs.empty() && args.ccu_bindings.size() <= MAX_CALLABLE_REFERENCES,
            "remote_wire: invalid CCU reference list"
        );
        put_u32(out, CCU_REFERENCES | static_cast<uint32_t>(args.ccu_bindings.size()));
        for (const auto &entry : args.ccu_bindings) {
            validate_ccu_reference(entry);
            put_u64(out, entry.allocation_id);
            put_u64(out, entry.registration_id);
            put_u32(out, entry.ccu_id);
        }
    }
    put_u32(out, static_cast<uint32_t>(args.inline_payload.size()));
    put_bytes(out, args.inline_payload.data(), args.inline_payload.size());
    return out;
}

RemoteTaskArgsWire decode_remote_task_args(const uint8_t *data, size_t size) {
    size_t offset = 0;
    uint32_t tensor_count = get_u32(data, size, offset);
    uint32_t scalar_count = get_u32(data, size, offset);
    ensure(tensor_count <= MAX_TENSORS, "remote_wire: tensor count exceeds maximum");
    ensure(scalar_count <= MAX_SCALARS, "remote_wire: scalar count exceeds maximum");

    RemoteTaskArgsWire args;
    args.tensors.reserve(tensor_count);
    for (uint32_t i = 0; i < tensor_count; ++i)
        args.tensors.push_back(decode_tensor(data, size, offset));

    args.remote_desc.reserve(tensor_count);
    for (uint32_t i = 0; i < tensor_count; ++i) {
        uint8_t present = get_u8(data, size, offset);
        ensure(present == 0 || present == 1, "remote_wire: remote descriptor presence must be 0 or 1");
        RemoteTensorSidecar sidecar{};
        sidecar.present = present != 0;
        if (sidecar.present) sidecar.desc = decode_remote_tensor_desc(data, size, offset);
        args.remote_desc.push_back(sidecar);
    }

    args.scalars.reserve(scalar_count);
    for (uint32_t i = 0; i < scalar_count; ++i)
        args.scalars.push_back(get_u64(data, size, offset));

    const uint32_t domain_count = get_u32(data, size, offset);
    ensure(domain_count <= scalar_count, "remote_wire: too many domain contexts");
    args.domain_contexts.reserve(domain_count);
    for (uint32_t i = 0; i < domain_count; ++i) {
        DomainContextBinding binding{};
        ensure_available(size, offset, binding.owner_instance_id.size(), "domain owner");
        std::memcpy(binding.owner_instance_id.data(), data + offset, binding.owner_instance_id.size());
        offset += binding.owner_instance_id.size();
        binding.domain_id = get_u64(data, size, offset);
        binding.generation = get_u64(data, size, offset);
        binding.domain_rank = get_u32(data, size, offset);
        binding.scalar_index = get_u32(data, size, offset);
        args.domain_contexts.push_back(binding);
    }
    validate_domain_contexts(args);

    const auto refs = get_u32(data, size, offset);
    const auto ref_count = refs & ~CCU_REFERENCES;
    ensure(ref_count <= MAX_CALLABLE_REFERENCES, "remote_wire: too many callable references");
    if (refs & CCU_REFERENCES) {
        ensure(ref_count != 0, "remote_wire: empty CCU reference list");
        args.ccu_bindings.resize(ref_count);
        for (auto &entry : args.ccu_bindings) {
            entry.allocation_id = get_u64(data, size, offset);
            entry.registration_id = get_u64(data, size, offset);
            entry.ccu_id = get_u32(data, size, offset);
            validate_ccu_reference(entry);
        }
    } else {
        const size_t ref_bytes = ref_count * sizeof(CallableReference);
        ensure_available(size, offset, ref_bytes, "callable references");
        args.callable_refs.resize(ref_count);
        if (ref_bytes) std::memcpy(args.callable_refs.data(), data + offset, ref_bytes);
        offset += ref_bytes;
    }
    uint32_t inline_len = get_u32(data, size, offset);
    ensure(inline_len <= MAX_INLINE_PAYLOAD_BYTES, "remote_wire: inline payload exceeds maximum");
    ensure_available(size, offset, inline_len, "inline payload");
    args.inline_payload.assign(data + offset, data + offset + inline_len);
    offset += inline_len;
    ensure(offset == size, "remote_wire: trailing bytes after RemoteTaskArgs");

    for (size_t i = 0; i < args.remote_desc.size(); ++i) {
        const auto &sidecar = args.remote_desc[i];
        if (sidecar.present)
            validate_desc_against_inline_payload(sidecar.desc, args.tensors[i], args.inline_payload.size());
    }
    return args;
}

std::vector<uint8_t> encode_task_payload(const TaskPayloadWire &payload) {
    std::vector<uint8_t> out;
    put_bytes(out, payload.callable_digest.data(), payload.callable_digest.size());
    auto config = encode_call_config(payload.config);
    put_bytes(out, config.data(), config.size());
    auto args = encode_remote_task_args(payload.args);
    put_bytes(out, args.data(), args.size());
    return out;
}

TaskPayloadWire decode_task_payload(const uint8_t *data, size_t size) {
    size_t offset = 0;
    ensure_available(size, offset, CALLABLE_HASH_DIGEST_SIZE, "callable digest");
    TaskPayloadWire payload;
    std::memcpy(payload.callable_digest.data(), data + offset, CALLABLE_HASH_DIGEST_SIZE);
    offset += CALLABLE_HASH_DIGEST_SIZE;
    payload.config = decode_call_config(data, size, offset);
    payload.args = decode_remote_task_args(data + offset, size - offset);
    return payload;
}

std::vector<uint8_t> encode_completion(const CompletionPayload &payload) {
    ensure(payload.error_message.size() <= MAX_ERROR_BYTES, "remote_wire: completion error message too long");
    ensure(
        payload.host_writeback.empty() ||
            (payload.error_code == 0 && payload.host_writeback.size() <= MAX_INLINE_PAYLOAD_BYTES),
        "remote_wire: invalid completion writeback"
    );
    std::vector<uint8_t> out;
    put_u64(out, payload.sequence);
    put_i32(out, payload.error_code);
    put_string(out, payload.error_message, MAX_ERROR_BYTES, "completion.error_message");
    put_bytes(out, payload.host_writeback.data(), payload.host_writeback.size());
    return out;
}

CompletionPayload decode_completion(
    const uint8_t *data, size_t size, uint64_t expected_sequence, size_t expected_host_writeback,
    uint32_t *admissible_sets
) {
    size_t offset = 0;
    CompletionPayload payload;
    payload.sequence = get_u64(data, size, offset);
    ensure(payload.sequence == expected_sequence, "remote_wire: completion sequence mismatch");
    payload.error_code = get_i32(data, size, offset);
    payload.error_message = get_string(data, size, offset, MAX_ERROR_BYTES, "completion.error_message");
    uint32_t sets = 0;
    if (admissible_sets && payload.error_code == 0) {
        sets = get_u32(data, size, offset);
        ensure(sets != 0, "remote_wire: missing MPI L2 capacity");
    }
    const size_t expected = payload.error_code == 0 ? expected_host_writeback : 0;
    ensure(expected <= MAX_INLINE_PAYLOAD_BYTES && size - offset == expected, "remote_wire: invalid completion size");
    payload.host_writeback.assign(data + offset, data + size);
    if (admissible_sets) *admissible_sets = sets;
    return payload;
}

static void append_control(std::vector<uint8_t> &out, const ControlPayload &payload, size_t trailing_bytes) {
    ensure(valid_control_name(static_cast<uint32_t>(payload.control_name)), "remote_wire: unknown control name");
    ensure(payload.control_version != 0, "remote_wire: control version must be non-zero");
    ensure(payload.command_bytes.size() <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: control payload too large");
    put_u32(out, static_cast<uint32_t>(payload.control_name));
    put_u32(out, payload.control_version);
    put_u32(out, static_cast<uint32_t>(payload.command_bytes.size() + trailing_bytes));
    put_bytes(out, payload.command_bytes.data(), payload.command_bytes.size());
}

std::vector<uint8_t> encode_control(const ControlPayload &payload) {
    std::vector<uint8_t> out;
    append_control(out, payload, 0);
    return out;
}

std::vector<uint8_t> encode_control_frame(
    const FrameHeader &header, const ControlPayload &payload, size_t trailing_bytes, const uint8_t *trailing_data,
    std::vector<uint8_t> storage
) {
    ensure(header.frame_type == FrameType::CONTROL, "remote_wire: expected control frame");
    ensure(
        payload.command_bytes.size() <= MAX_FRAME_PAYLOAD_BYTES && trailing_bytes <= MAX_FRAME_PAYLOAD_BYTES,
        "remote_wire: control payload too large"
    );
    auto out =
        frame_prefix(header, 3 * sizeof(uint32_t) + payload.command_bytes.size() + trailing_bytes, std::move(storage));
    append_control(out, payload, trailing_bytes);
    if (trailing_data) put_bytes(out, trailing_data, trailing_bytes);
    else out.resize(out.size() + trailing_bytes);
    return out;
}

ControlPayload decode_control(const uint8_t *data, size_t size) {
    size_t offset = 0;
    uint32_t raw_control = get_u32(data, size, offset);
    ensure(valid_control_name(raw_control), "remote_wire: unknown control name");
    ControlPayload payload;
    payload.control_name = static_cast<ControlName>(raw_control);
    payload.control_version = get_u32(data, size, offset);
    ensure(payload.control_version != 0, "remote_wire: control version must be non-zero");
    uint32_t command_len = get_u32(data, size, offset);
    ensure(command_len <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: control payload too large");
    ensure_available(size, offset, command_len, "control payload");
    payload.command_bytes.assign(data + offset, data + offset + command_len);
    offset += command_len;
    ensure(offset == size, "remote_wire: trailing bytes after control");
    return payload;
}

std::vector<uint8_t> encode_register_callable_command(
    RemoteRegistryTarget target_registry, CallableKind callable_kind,
    const std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> &digest, uint32_t payload_version,
    const std::vector<uint8_t> &payload
) {
    ensure(
        valid_remote_registry_target(static_cast<uint32_t>(target_registry)), "remote_wire: unknown registry target"
    );
    ensure(valid_callable_kind(static_cast<uint32_t>(callable_kind)), "remote_wire: unknown callable kind");
    ensure(payload_version != 0, "remote_wire: callable payload version must be non-zero");
    ensure(payload.size() <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: callable payload too large");
    std::vector<uint8_t> out;
    put_u32(out, static_cast<uint32_t>(target_registry));
    put_u32(out, static_cast<uint32_t>(callable_kind));
    put_bytes(out, digest.data(), digest.size());
    put_u32(out, payload_version);
    put_u32(out, static_cast<uint32_t>(payload.size()));
    put_bytes(out, payload.data(), payload.size());
    return out;
}

std::vector<uint8_t> encode_digest_callable_command(
    RemoteRegistryTarget target_registry, CallableKind callable_kind,
    const std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> &digest
) {
    ensure(
        valid_remote_registry_target(static_cast<uint32_t>(target_registry)), "remote_wire: unknown registry target"
    );
    ensure(valid_callable_kind(static_cast<uint32_t>(callable_kind)), "remote_wire: unknown callable kind");
    std::vector<uint8_t> out;
    put_u32(out, static_cast<uint32_t>(target_registry));
    put_u32(out, static_cast<uint32_t>(callable_kind));
    put_bytes(out, digest.data(), digest.size());
    return out;
}

std::vector<uint8_t> encode_export_buffer_request(const ExportBufferRequest &request) {
    ensure(request.owner_worker_id >= 0, "remote_wire: EXPORT_BUFFER owner worker must be non-negative");
    ensure(request.buffer_id != 0, "remote_wire: EXPORT_BUFFER buffer_id must be non-zero");
    ensure(request.generation != 0, "remote_wire: EXPORT_BUFFER generation must be non-zero");
    ensure(request.nbytes != 0, "remote_wire: EXPORT_BUFFER nbytes must be non-zero");
    ensure(
        request.nbytes <= std::numeric_limits<uint64_t>::max() - request.offset,
        "remote_wire: EXPORT_BUFFER offset+nbytes overflows"
    );
    validate_access_flags(request.access_flags, "EXPORT_BUFFER access_flags");
    std::vector<uint8_t> out;
    put_i32(out, request.owner_worker_id);
    put_u64(out, request.buffer_id);
    put_u64(out, request.generation);
    put_u64(out, request.offset);
    put_u64(out, request.nbytes);
    put_u32(out, request.access_flags);
    put_string(out, request.transport_profile, MAX_TRANSPORT_PROFILE_BYTES, "EXPORT_BUFFER.transport_profile");
    put_u32(out, 0);
    return out;
}

ExportBufferRequest decode_export_buffer_request(const uint8_t *data, size_t size) {
    size_t offset = 0;
    ExportBufferRequest request;
    request.owner_worker_id = get_i32(data, size, offset);
    request.buffer_id = get_u64(data, size, offset);
    request.generation = get_u64(data, size, offset);
    request.offset = get_u64(data, size, offset);
    request.nbytes = get_u64(data, size, offset);
    request.access_flags = get_u32(data, size, offset);
    request.transport_profile =
        get_string(data, size, offset, MAX_TRANSPORT_PROFILE_BYTES, "EXPORT_BUFFER.transport_profile");
    ensure(get_u32(data, size, offset) == 0, "remote_wire: EXPORT_BUFFER reserved field must be zero");
    ensure(offset == size, "remote_wire: trailing bytes after EXPORT_BUFFER");
    ensure(request.owner_worker_id >= 0, "remote_wire: EXPORT_BUFFER owner worker must be non-negative");
    ensure(request.buffer_id != 0, "remote_wire: EXPORT_BUFFER buffer_id must be non-zero");
    ensure(request.generation != 0, "remote_wire: EXPORT_BUFFER generation must be non-zero");
    ensure(request.nbytes != 0, "remote_wire: EXPORT_BUFFER nbytes must be non-zero");
    ensure(
        request.nbytes <= std::numeric_limits<uint64_t>::max() - request.offset,
        "remote_wire: EXPORT_BUFFER offset+nbytes overflows"
    );
    validate_access_flags(request.access_flags, "EXPORT_BUFFER access_flags");
    return request;
}

std::vector<uint8_t> encode_export_buffer_result(const RemoteBufferExport &result) {
    ensure(result.owner_worker_id >= 0, "remote_wire: export result owner worker must be non-negative");
    ensure(result.buffer_id != 0, "remote_wire: export result buffer_id must be non-zero");
    ensure(result.generation != 0, "remote_wire: export result generation must be non-zero");
    ensure(result.nbytes != 0, "remote_wire: export result nbytes must be non-zero");
    ensure(result.export_id != 0, "remote_wire: export result export_id must be non-zero");
    ensure(valid_import_address_space(result.address_space), "remote_wire: export result address_space is invalid");
    validate_access_flags(result.access_flags, "export result access_flags");
    std::vector<uint8_t> out;
    put_i32(out, result.owner_worker_id);
    put_u64(out, result.buffer_id);
    put_u64(out, result.generation);
    put_u32(out, static_cast<uint32_t>(result.address_space));
    put_u64(out, result.offset);
    put_u64(out, result.nbytes);
    put_u64(out, result.export_id);
    put_u64(out, result.remote_addr);
    put_u64(out, result.rkey_or_token);
    put_u64(out, result.ub_ldst_va);
    put_u32(out, result.access_flags);
    put_string(out, result.transport_profile, MAX_TRANSPORT_PROFILE_BYTES, "export result transport_profile");
    put_blob(out, result.transport_descriptor, MAX_TRANSPORT_DESCRIPTOR_BYTES, "export result transport_descriptor");
    put_u32(out, 0);
    return out;
}

RemoteBufferExport decode_export_buffer_result(const uint8_t *data, size_t size) {
    size_t offset = 0;
    RemoteBufferExport result;
    result.owner_worker_id = get_i32(data, size, offset);
    result.buffer_id = get_u64(data, size, offset);
    result.generation = get_u64(data, size, offset);
    uint32_t raw_space = get_u32(data, size, offset);
    ensure(valid_address_space(raw_space), "remote_wire: export result unknown address_space");
    result.address_space = static_cast<RemoteAddressSpace>(raw_space);
    result.offset = get_u64(data, size, offset);
    result.nbytes = get_u64(data, size, offset);
    result.export_id = get_u64(data, size, offset);
    result.remote_addr = get_u64(data, size, offset);
    result.rkey_or_token = get_u64(data, size, offset);
    result.ub_ldst_va = get_u64(data, size, offset);
    result.access_flags = get_u32(data, size, offset);
    result.transport_profile =
        get_string(data, size, offset, MAX_TRANSPORT_PROFILE_BYTES, "export result transport_profile");
    result.transport_descriptor =
        get_blob(data, size, offset, MAX_TRANSPORT_DESCRIPTOR_BYTES, "export result transport_descriptor");
    ensure(get_u32(data, size, offset) == 0, "remote_wire: export result reserved field must be zero");
    ensure(offset == size, "remote_wire: trailing bytes after export result");
    ensure(result.owner_worker_id >= 0, "remote_wire: export result owner worker must be non-negative");
    ensure(result.buffer_id != 0, "remote_wire: export result buffer_id must be non-zero");
    ensure(result.generation != 0, "remote_wire: export result generation must be non-zero");
    ensure(result.nbytes != 0, "remote_wire: export result nbytes must be non-zero");
    ensure(result.export_id != 0, "remote_wire: export result export_id must be non-zero");
    ensure(valid_import_address_space(result.address_space), "remote_wire: export result address_space is invalid");
    validate_access_flags(result.access_flags, "export result access_flags");
    return result;
}

std::vector<uint8_t> encode_import_buffer_request(const ImportBufferRequest &request) {
    ensure(request.importer_worker_id >= 0, "remote_wire: IMPORT_BUFFER importer worker must be non-negative");
    validate_access_flags(request.requested_access_flags, "IMPORT_BUFFER requested_access_flags");
    ensure(
        (request.requested_access_flags & ~request.export_desc.access_flags) == 0,
        "remote_wire: IMPORT_BUFFER requested access is not a subset of export access"
    );
    std::vector<uint8_t> out;
    put_i32(out, request.importer_worker_id);
    put_u32(out, request.requested_access_flags);
    auto encoded_export = encode_export_buffer_result(request.export_desc);
    put_bytes(out, encoded_export.data(), encoded_export.size());
    put_u32(out, 0);
    return out;
}

ImportBufferRequest decode_import_buffer_request(const uint8_t *data, size_t size) {
    size_t offset = 0;
    ImportBufferRequest request;
    request.importer_worker_id = get_i32(data, size, offset);
    request.requested_access_flags = get_u32(data, size, offset);
    ensure(size >= offset + 4, "remote_wire: IMPORT_BUFFER payload is truncated");
    request.export_desc = decode_export_buffer_result(data + offset, size - offset - 4);
    offset = size - 4;
    ensure(get_u32(data, size, offset) == 0, "remote_wire: IMPORT_BUFFER reserved field must be zero");
    ensure(offset == size, "remote_wire: trailing bytes after IMPORT_BUFFER");
    ensure(request.importer_worker_id >= 0, "remote_wire: IMPORT_BUFFER importer worker must be non-negative");
    validate_access_flags(request.requested_access_flags, "IMPORT_BUFFER requested_access_flags");
    ensure(
        (request.requested_access_flags & ~request.export_desc.access_flags) == 0,
        "remote_wire: IMPORT_BUFFER requested access is not a subset of export access"
    );
    return request;
}

std::vector<uint8_t> encode_import_buffer_result(const RemoteBufferHandle &result) {
    ensure(result.worker_id >= 0, "remote_wire: import result importer worker must be non-negative");
    ensure(result.owner_worker_id >= 0, "remote_wire: import result owner worker must be non-negative");
    ensure(result.buffer_id != 0, "remote_wire: import result buffer_id must be non-zero");
    ensure(result.generation != 0, "remote_wire: import result generation must be non-zero");
    ensure(result.import_id != 0, "remote_wire: import result import_id must be non-zero");
    ensure(valid_import_address_space(result.address_space), "remote_wire: import result address_space is invalid");
    validate_access_flags(result.access_flags, "import result access_flags");
    std::vector<uint8_t> out;
    put_i32(out, result.worker_id);
    put_i32(out, result.owner_worker_id);
    put_u64(out, result.buffer_id);
    put_u64(out, result.generation);
    put_u64(out, result.import_id);
    put_u32(out, static_cast<uint32_t>(result.address_space));
    put_u64(out, result.offset);
    put_u64(out, result.nbytes);
    put_u64(out, result.remote_addr);
    put_u64(out, result.rkey_or_token);
    put_u64(out, result.ub_ldst_va);
    put_u32(out, result.access_flags);
    put_string(out, "", MAX_TRANSPORT_PROFILE_BYTES, "import result transport_profile");
    std::vector<uint8_t> empty_descriptor;
    put_blob(out, empty_descriptor, MAX_TRANSPORT_DESCRIPTOR_BYTES, "import result import_descriptor");
    put_u32(out, 0);
    return out;
}

RemoteBufferHandle decode_import_buffer_result(const uint8_t *data, size_t size) {
    size_t offset = 0;
    RemoteBufferHandle result;
    result.worker_id = get_i32(data, size, offset);
    result.owner_worker_id = get_i32(data, size, offset);
    result.buffer_id = get_u64(data, size, offset);
    result.generation = get_u64(data, size, offset);
    result.import_id = get_u64(data, size, offset);
    uint32_t raw_space = get_u32(data, size, offset);
    ensure(valid_address_space(raw_space), "remote_wire: import result unknown address_space");
    result.address_space = static_cast<RemoteAddressSpace>(raw_space);
    result.offset = get_u64(data, size, offset);
    result.nbytes = get_u64(data, size, offset);
    result.remote_addr = get_u64(data, size, offset);
    result.rkey_or_token = get_u64(data, size, offset);
    result.ub_ldst_va = get_u64(data, size, offset);
    result.access_flags = get_u32(data, size, offset);
    (void)get_string(data, size, offset, MAX_TRANSPORT_PROFILE_BYTES, "import result transport_profile");
    (void)get_blob(data, size, offset, MAX_TRANSPORT_DESCRIPTOR_BYTES, "import result import_descriptor");
    ensure(get_u32(data, size, offset) == 0, "remote_wire: import result reserved field must be zero");
    ensure(offset == size, "remote_wire: trailing bytes after import result");
    ensure(result.worker_id >= 0, "remote_wire: import result importer worker must be non-negative");
    ensure(result.owner_worker_id >= 0, "remote_wire: import result owner worker must be non-negative");
    ensure(result.buffer_id != 0, "remote_wire: import result buffer_id must be non-zero");
    ensure(result.generation != 0, "remote_wire: import result generation must be non-zero");
    ensure(result.import_id != 0, "remote_wire: import result import_id must be non-zero");
    ensure(valid_import_address_space(result.address_space), "remote_wire: import result address_space is invalid");
    validate_access_flags(result.access_flags, "import result access_flags");
    return result;
}

std::vector<uint8_t> encode_release_import_request(const ReleaseImportRequest &request) {
    ensure(request.importer_worker_id >= 0, "remote_wire: RELEASE_IMPORT importer worker must be non-negative");
    ensure(request.owner_worker_id >= 0, "remote_wire: RELEASE_IMPORT owner worker must be non-negative");
    ensure(request.buffer_id != 0, "remote_wire: RELEASE_IMPORT buffer_id must be non-zero");
    ensure(request.generation != 0, "remote_wire: RELEASE_IMPORT generation must be non-zero");
    ensure(request.import_id != 0, "remote_wire: RELEASE_IMPORT import_id must be non-zero");
    std::vector<uint8_t> out;
    put_i32(out, request.importer_worker_id);
    put_i32(out, request.owner_worker_id);
    put_u64(out, request.buffer_id);
    put_u64(out, request.generation);
    put_u64(out, request.import_id);
    put_u32(out, 0);
    return out;
}

ReleaseImportRequest decode_release_import_request(const uint8_t *data, size_t size) {
    size_t offset = 0;
    ReleaseImportRequest request;
    request.importer_worker_id = get_i32(data, size, offset);
    request.owner_worker_id = get_i32(data, size, offset);
    request.buffer_id = get_u64(data, size, offset);
    request.generation = get_u64(data, size, offset);
    request.import_id = get_u64(data, size, offset);
    ensure(get_u32(data, size, offset) == 0, "remote_wire: RELEASE_IMPORT reserved field must be zero");
    ensure(offset == size, "remote_wire: trailing bytes after RELEASE_IMPORT");
    ensure(request.importer_worker_id >= 0, "remote_wire: RELEASE_IMPORT importer worker must be non-negative");
    ensure(request.owner_worker_id >= 0, "remote_wire: RELEASE_IMPORT owner worker must be non-negative");
    ensure(request.buffer_id != 0, "remote_wire: RELEASE_IMPORT buffer_id must be non-zero");
    ensure(request.generation != 0, "remote_wire: RELEASE_IMPORT generation must be non-zero");
    ensure(request.import_id != 0, "remote_wire: RELEASE_IMPORT import_id must be non-zero");
    return request;
}

std::vector<uint8_t> encode_control_reply(const ControlReplyPayload &payload) {
    ensure(payload.error_message.size() <= MAX_ERROR_BYTES, "remote_wire: control reply error message too long");
    ensure(payload.result_bytes.size() <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: control reply result too large");
    std::vector<uint8_t> out;
    put_u64(out, payload.sequence);
    put_u32(out, static_cast<uint32_t>(payload.control_name));
    put_u32(out, payload.control_version);
    put_i32(out, payload.error_code);
    put_string(out, payload.error_message, MAX_ERROR_BYTES, "control_reply.error_message");
    put_u32(out, static_cast<uint32_t>(payload.result_bytes.size()));
    put_bytes(out, payload.result_bytes.data(), payload.result_bytes.size());
    return out;
}

ControlReplyPayload decode_control_reply(
    const uint8_t *data, size_t size, uint64_t expected_sequence, ControlName expected_control_name,
    uint32_t expected_control_version, uint8_t *destination, size_t expected_bytes
) {
    size_t offset = 0;
    ControlReplyPayload payload;
    payload.sequence = get_u64(data, size, offset);
    ensure(payload.sequence == expected_sequence, "remote_wire: control reply sequence mismatch");
    uint32_t raw_control = get_u32(data, size, offset);
    ensure(valid_control_name(raw_control), "remote_wire: unknown control reply name");
    payload.control_name = static_cast<ControlName>(raw_control);
    ensure(payload.control_name == expected_control_name, "remote_wire: control reply name mismatch");
    payload.control_version = get_u32(data, size, offset);
    ensure(payload.control_version == expected_control_version, "remote_wire: control reply version mismatch");
    payload.error_code = get_i32(data, size, offset);
    payload.error_message = get_string(data, size, offset, MAX_ERROR_BYTES, "control_reply.error_message");
    uint32_t result_len = get_u32(data, size, offset);
    ensure(result_len <= MAX_FRAME_PAYLOAD_BYTES, "remote_wire: control reply result too large");
    ensure_available(size, offset, result_len, "control reply result");
    ensure(offset + result_len == size, "remote_wire: trailing bytes after control reply");
    if (!destination && !expected_bytes) {
        payload.result_bytes.assign(data + offset, data + offset + result_len);
    } else if (!payload.error_code) {
        ensure(result_len == expected_bytes, "Host stage chunk size mismatch");
        if (destination) std::memcpy(destination, data + offset, result_len);
    }
    return payload;
}

uint64_t OrderedCommandLane::begin_command() {
    ensure(!in_flight_, "remote_wire: ordered command lane already has an in-flight command");
    in_flight_ = true;
    in_flight_sequence_ = next_sequence_++;
    return in_flight_sequence_;
}

void OrderedCommandLane::finish_reply(uint64_t sequence) {
    ensure(in_flight_, "remote_wire: ordered command lane has no in-flight command");
    ensure(sequence == in_flight_sequence_, "remote_wire: ordered command lane reply sequence mismatch");
    in_flight_ = false;
    in_flight_sequence_ = 0;
}

}  // namespace remote_l3
