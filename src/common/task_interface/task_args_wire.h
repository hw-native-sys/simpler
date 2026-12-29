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
/**
 * The L3+ argument form and everything that speaks its wire format.
 *
 * The element here is the self-describing `Tensor` from buffer.h — a buffer
 * descriptor plus a strided view, carrying no materialized address. That is what
 * an L3+ submit builds and what crosses the L3->L2 boundary:
 *
 *   - TaskArgs             — the unified builder Orchestrator.submit_* takes:
 *                            vector-backed, TensorArgType-tagged, with host-graph
 *                            explicit dependency handles
 *   - TaskArgsView         — zero-copy view over a blob of tensor views, per-call
 *                            directions and transfers
 *   - write_blob/read_blob — length-prefixed serialization for PROCESS-mode mailbox
 *                            transport
 *   - validate_submit_access and validate_write_overlaps — submit-time checks
 *
 * Separate from task_args.h because that header is on the include path of every
 * kernel and orchestration translation unit, and none of them resolves a buffer
 * descriptor: they work in `ChipTensor` and their runtime's own `Tensor`. Reaching
 * buffer.h from there would also put a second `Tensor` — this one at global scope —
 * in their scope. Include this header only where the L3+ form is actually handled:
 * the host orchestrator under src/common/hierarchical/, the Python bindings, and the
 * host code that decodes argument blobs for the target runtime.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "buffer.h"  // Tensor wire type, AccessMode, validate_tensor, tensors_overlap
#include "task_args.h"

// ============================================================================
// TaskArgs — view values plus per-call request metadata
// ============================================================================

struct CcuTaskBinding {
    uint64_t allocation_id;
    uint64_t registration_id;
    uint32_t ccu_id;
    uint32_t reserved{0};
};
static_assert(sizeof(CcuTaskBinding) == 24 && std::is_trivially_copyable_v<CcuTaskBinding>);

// Submit-side storage origin, separate from the operand's authorization handle.
// It is consumed by local dependency inference and never enters the device wire.
struct TensorStorageReference {
    CanonicalIdentity identity;
    int32_t source_worker_id;
    uint64_t byte_origin;
    uint64_t nbytes;
};

inline bool needs_host_grant_check(const BufferDescriptor &buffer, TensorTransfer request) {
    return buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST) &&
           (request != TensorTransfer::H2D || is_host_window(buffer) ||
            buffer.access != static_cast<uint8_t>(AccessMode::READWRITE));
}

inline void validate_tensor_tag(TensorArgType tag) {
    if (tensor_arg_direction(tag) == ArgDirection::SCALAR)
        throw std::invalid_argument("TaskArgs requires INPUT, OUTPUT, OUTPUT_EXISTING or INOUT for every tensor");
}

inline bool host_access_permits(AccessMode access, ArgDirection direction) {
    switch (direction) {
    case ArgDirection::IN:
        return access == AccessMode::READ || access == AccessMode::READWRITE;
    case ArgDirection::OUT:
        return access == AccessMode::WRITE || access == AccessMode::READWRITE;
    case ArgDirection::INOUT:
        return access == AccessMode::READWRITE;
    default:
        return false;
    }
}

inline bool access_permits(const BufferDescriptor &buffer, TensorArgType tag) {
    return host_access_permits(static_cast<AccessMode>(buffer.access), tensor_arg_direction(tag));
}

// A scheduler resolves these opaque bytes in its own registration scope.
using CallableReference = std::array<uint8_t, 32>;
static_assert(
    sizeof(CallableReference) == 32 && std::is_trivially_copyable_v<CallableReference> &&
    std::is_standard_layout_v<CallableReference>
);
inline constexpr uint32_t MAX_CALLABLE_REFERENCES = 4096;

// Direction and transfer travel with the address-free view. The submitting
// scheduler alone consumes no_dep and explicit dependency handles.
class TaskArgs : private TaskArgsTpl<Tensor, uint64_t, 0, 0, TensorArgType> {
    using Base = TaskArgsTpl<Tensor, uint64_t, 0, 0, TensorArgType>;
    struct Request {
        TensorTransfer transfer;
        bool no_dep;
    };
    std::vector<Request> requests_;
    std::vector<CcuTaskBinding> ccu_bindings_;
    std::vector<CallableReference> callable_refs_;
    std::vector<std::optional<TensorStorageReference>> storage_references_;

public:
#ifdef NDEBUG
    static constexpr bool kFullValidation = false;
#else
    static constexpr bool kFullValidation = true;
#endif

    // Local dispatch facts only. Tags and scalar values cannot change these predicates.
    struct TensorUsage {
        bool map{false};
        bool host_control{false};
        bool device_allocation{false};
        bool device_reference{false};

        void include(const Tensor &t, TensorTransfer request) {
            const auto space = static_cast<AddressSpace>(t.buffer.address_space);
            const auto kind = static_cast<BackendKind>(t.buffer.backend_kind);
            map |= request == TensorTransfer::MAP;
            host_control |= needs_host_grant_check(t.buffer, request);
            device_allocation |= kind == BackendKind::DEVICE_MALLOC || kind == BackendKind::VMM_WINDOW;
            device_reference |= space == AddressSpace::DEVICE && kind == BackendKind::REMOTE_SIDECAR;
        }
    };

private:
    TensorUsage usage_;
    bool dynamic_views_{false};
    bool recheck_{false};

public:
    using Base::add_dep;
    using Base::add_dep_wait;
    using Base::add_scalar;
    using Base::explicit_dep;
    using Base::explicit_dep_count;
    using Base::explicit_dep_retain;
    using Base::scalar;
    using Base::scalar_count;
    using Base::scalar_data;
    using Base::tensor_count;
    using Base::tensor_data;

    const TensorArgType &tag(int32_t i) const { return Base::tag(i); }
    void set_tag(int32_t i, TensorArgType tag) {
        validate_tensor_tag(tag);
        tags_.at(static_cast<size_t>(i)) = tag;
        recheck_ = true;
    }
    ArgDirection direction(int32_t i) const { return tensor_arg_direction(tags_.at(static_cast<size_t>(i))); }
    bool no_dep(int32_t i) const { return requests_.at(static_cast<size_t>(i)).no_dep; }

    const Tensor &tensor(int32_t i) const { return Base::tensor(i); }
    Tensor &tensor(int32_t i) {
        // A caller can retain this reference and change the backend after any later query.
        dynamic_views_ = true;
        return Base::tensor(i);
    }

    TensorUsage tensor_usage() const {
        if (!dynamic_views_) return usage_;
        TensorUsage result;
        for (int32_t i = 0; i < tensor_count(); ++i)
            result.include(tensor(i), transfer(i));
        return result;
    }

    bool needs_submit_checks() const { return kFullValidation || dynamic_views_ || recheck_; }

    TaskArgs with_scalar_values(std::vector<uint64_t> values) const {
        if (values.size() != scalars_.size()) throw std::invalid_argument("TaskArgs scalar count must match");
        TaskArgs result = *this;
        result.scalars_ = std::move(values);
        return result;
    }

    void reserve(size_t tensors, size_t scalars) {
        tensors_.reserve(tensors);
        tags_.reserve(tensors);
        requests_.reserve(tensors);
        scalars_.reserve(scalars);
    }

    void add_tensor(const Tensor &t, TensorArgType tag = TensorArgType::INPUT, bool no_dep = false) {
        add_tensor(t, tag, legacy_tensor_transfer(static_cast<AddressSpace>(t.buffer.address_space)), no_dep);
    }

    void add_tensor(const Tensor &t, TensorArgType tag, TensorTransfer transfer, bool no_dep = false) {
        validate_tensor_tag(tag);
        if (const char *error = tensor_transfer_error(static_cast<AddressSpace>(t.buffer.address_space), transfer)) {
            throw std::invalid_argument(error);
        }
        if (!scalars_.empty()) throw std::logic_error("TaskArgs: cannot add tensor after scalar");
        const Tensor value = t;  // t may refer to an existing entry invalidated by reserve.
        // Every append below is non-allocating, so allocation failure cannot separate a view
        // from its tag or request. Growth remains geometric for large host argument lists.
        if (tensors_.size() == tensors_.capacity() || tensors_.size() == tags_.capacity() ||
            tensors_.size() == requests_.capacity()) {
            const size_t capacity = (tensors_.size() + 1) * 2;
            tensors_.reserve(capacity);
            tags_.reserve(capacity);
            requests_.reserve(capacity);
        }
        Base::add_tensor(value, tag);
        requests_.push_back({transfer, no_dep});
        usage_.include(value, transfer);
        recheck_ |= !access_permits(value.buffer, tag);
    }

    void set_tensor(size_t i, const Tensor &value) {
        const auto request = requests_.at(i).transfer;
        if (const char *error = tensor_transfer_error(static_cast<AddressSpace>(value.buffer.address_space), request)) {
            throw std::invalid_argument(error);
        }
        auto &old = tensors_.at(i);
        dynamic_views_ |= old.buffer.address_space != value.buffer.address_space ||
                          old.buffer.backend_kind != value.buffer.backend_kind ||
                          old.buffer.access != value.buffer.access;
        recheck_ = true;
        old = value;
        if (i < storage_references_.size()) storage_references_[i].reset();
    }

    void set_storage_reference(
        size_t index, const CanonicalIdentity &identity, int32_t source_worker_id, uint64_t byte_origin, uint64_t nbytes
    ) {
        const auto &value = tensors_.at(index);
        if (source_worker_id < 0 || byte_origin > nbytes || value.buffer.nbytes > nbytes - byte_origin)
            throw std::invalid_argument("storage reference does not cover the operand backing");
        storage_references_.resize(tensors_.size());
        storage_references_[index] = TensorStorageReference{identity, source_worker_id, byte_origin, nbytes};
    }

    const TensorStorageReference *storage_reference(size_t index) const {
        if (index >= tensors_.size()) throw std::out_of_range("TaskArgs tensor index");
        if (index >= storage_references_.size()) return nullptr;
        const auto &reference = storage_references_[index];
        return reference ? &*reference : nullptr;
    }

    // Overlap checks use the storage identity. tensor_footprint adds the Host window origin.
    Tensor storage_view(int32_t index) const {
        Tensor view = tensor(index);
        if (const auto *storage = storage_reference(static_cast<size_t>(index))) {
            view.buffer.identity = storage->identity;
            view.buffer.nbytes = storage->nbytes;
            view.byte_offset = tensor_add_sat(storage->byte_origin, view.byte_offset);
        }
        return view;
    }

    // Check the compact metadata columns without walking tensor descriptors.
    bool supports_local_device_order(int32_t worker_id) const {
        if (!ccu_bindings_.empty() || tensor_usage().map) return false;
        for (const auto &ref : storage_references_) {
            if (ref && ref->source_worker_id != worker_id) return false;
        }
        return true;
    }

    bool has_storage_references() const {
        for (const auto &entry : storage_references_)
            if (entry) return true;
        return false;
    }

    TensorTransfer transfer(int32_t i) const {
        const auto request = requests_.at(static_cast<size_t>(i)).transfer;
        if (const char *error =
                tensor_transfer_error(static_cast<AddressSpace>(tensor(i).buffer.address_space), request)) {
            throw std::invalid_argument(error);
        }
        return request;
    }

    const std::vector<CcuTaskBinding> &ccu_bindings() const { return ccu_bindings_; }
    void set_ccu_bindings(std::vector<CcuTaskBinding> bindings) {
        if (bindings.size() > UINT32_MAX) throw std::invalid_argument("too many CCU bindings");
        for (const auto &binding : bindings) {
            if (!binding.registration_id || binding.reserved)
                throw std::invalid_argument("invalid CCU binding identity");
        }
        ccu_bindings_ = std::move(bindings);
    }

    const std::vector<CallableReference> &callable_refs() const { return callable_refs_; }
    void set_callable_refs(std::vector<CallableReference> refs) {
        if (refs.size() > MAX_CALLABLE_REFERENCES) throw std::invalid_argument("too many callable references");
        callable_refs_ = std::move(refs);
    }

    void clear() {
        callable_refs_.clear();
        storage_references_.clear();
        ccu_bindings_.clear();
        Base::clear();
        requests_.clear();
        usage_ = {};
        dynamic_views_ = false;
        recheck_ = false;
    }
};

// The last three bytes of a Tensor slot hold the transfer, tag and one reserved byte.
inline constexpr size_t TASK_ARG_TRANSFER_OFFSET = offsetof(Tensor, _pad);
inline constexpr size_t TASK_ARG_TAG_OFFSET = TASK_ARG_TRANSFER_OFFSET + 1;
static_assert(TASK_ARG_TRANSFER_OFFSET == 197, "mailbox transfer offset is wire ABI");
static_assert(TASK_ARG_TAG_OFFSET == 198, "mailbox direction offset is wire ABI");

// ============================================================================
// TaskArgsView — zero-copy view over a wire blob
// ============================================================================
//
// View-only: refers to externally owned tensor + scalar arrays.

struct TaskArgsView {
    int32_t tensor_count;
    int32_t scalar_count;
    // Raw bytes of the tensor array, NOT a `const Tensor *`. The blob's tensor region starts at the
    // 8-byte header boundary, so a `Tensor *` formed onto it would carry an alignment the type does
    // not promise. Copy a tensor out with tensors(i).
    const uint8_t *tensor_bytes;
    const uint64_t *scalars;  // 8-byte aligned by blob construction; safe to address as uint64_t*

    uint32_t ccu_binding_count{0};
    const uint8_t *ccu_binding_bytes{nullptr};

    uint32_t callable_ref_count{0};
    const uint8_t *callable_ref_bytes{nullptr};

    CallableReference callable_ref(uint32_t index) const {
        if (index >= callable_ref_count) throw std::out_of_range("callable reference index");
        CallableReference ref;
        std::memcpy(ref.data(), callable_ref_bytes + index * sizeof(ref), sizeof(ref));
        return ref;
    }

    CcuTaskBinding ccu_binding(uint32_t index) const {
        if (index >= ccu_binding_count) throw std::out_of_range("CCU binding index");
        CcuTaskBinding result{};
        std::memcpy(&result, ccu_binding_bytes + index * sizeof(result), sizeof(result));
        if (!result.registration_id || result.reserved) throw std::runtime_error("invalid wire CCU binding");
        return result;
    }

    // Copy the i-th tensor into a properly-aligned local and gate it. Bounds-checked: a negative
    // index would otherwise wrap to a huge offset once cast to size_t. This is the ONLY validation
    // a blob element ever gets — nothing downstream re-checks magic, tag, body_len, the view's
    // containment in its backing, or the FORK_COW read-only rule.
    Tensor tensors(int32_t i, TensorTransfer *request = nullptr, TensorArgType *tag = nullptr) const {
        if (i < 0 || i >= tensor_count) {
            throw std::out_of_range("TaskArgsView::tensors: index out of range");
        }
        Tensor t;
        std::memcpy(&t, tensor_bytes + static_cast<size_t>(i) * sizeof(Tensor), sizeof(Tensor));
        const auto transfer = static_cast<TensorTransfer>(t._pad[0]);
        const auto direction_tag = static_cast<TensorArgType>(t._pad[1]);
        t._pad[0] = t._pad[1] = 0;
        validate_tensor(t);
        validate_tensor_tag(direction_tag);
        if (!access_permits(t.buffer, direction_tag))
            throw std::invalid_argument("wire tensor access not granted by the buffer");
        if (const char *error = tensor_transfer_error(static_cast<AddressSpace>(t.buffer.address_space), transfer))
            throw std::invalid_argument(error);
        if (request) *request = transfer;
        if (tag) *tag = direction_tag;
        return t;
    }

    TensorArgType tag(int32_t i) const {
        TensorArgType result;
        tensors(i, nullptr, &result);
        return result;
    }

    TensorTransfer transfer(int32_t i) const {
        TensorTransfer request;
        tensors(i, &request);
        return request;
    }
};

// ============================================================================
// Wire format — length-prefixed blob for PROCESS-mode mailbox transport
// ============================================================================
//
// Each header word is 32 bits. T and S are signed counts.
//   Ordinary: T, S
//   Extended: magic, version, T, S, CCU binding count B, callable reference count R
// Payload: Tensor[T], uint64_t[S], CcuTaskBinding[B], CallableReference[R].
// Ordinary submissions have B = R = 0.
//
// All platforms share this wire format. The chip child resolves each Tensor
// view to an address-bearing ChipTensor. It stores tensors and scalars in
// wse::ChipArgs on WSE and ChipStorageTaskArgs on A2/A3, A5 and A6.

inline constexpr size_t TASK_ARGS_BLOB_HEADER_SIZE = 8;

inline constexpr int32_t TASK_ARGS_EXTENDED_MAGIC = INT32_MIN;
inline constexpr uint32_t TASK_ARGS_EXTENDED_VERSION = 2;
inline constexpr size_t TASK_ARGS_EXTENDED_HEADER_SIZE = 24;

inline size_t task_args_header_size(const TaskArgs &a) {
    return a.ccu_bindings().empty() && a.callable_refs().empty() ? TASK_ARGS_BLOB_HEADER_SIZE :
                                                                   TASK_ARGS_EXTENDED_HEADER_SIZE;
}

inline size_t task_args_blob_size(const TaskArgs &a) {
    return task_args_header_size(a) + a.callable_refs().size() * sizeof(CallableReference) +
           static_cast<size_t>(a.tensor_count()) * sizeof(Tensor) +
           static_cast<size_t>(a.scalar_count()) * sizeof(uint64_t) + a.ccu_bindings().size() * sizeof(CcuTaskBinding);
}

// Serialize a TaskArgs into `dst`. Caller must ensure `dst` has room for
// task_args_blob_size(a) bytes.
inline void write_blob(uint8_t *dst, const TaskArgs &a) {
    const int32_t T = a.tensor_count();
    const int32_t S = a.scalar_count();
    const size_t header = task_args_header_size(a);
    if (header == TASK_ARGS_EXTENDED_HEADER_SIZE) {
        const uint32_t count = static_cast<uint32_t>(a.ccu_bindings().size());
        const uint32_t refs = static_cast<uint32_t>(a.callable_refs().size());
        std::memcpy(dst, &TASK_ARGS_EXTENDED_MAGIC, 4);
        std::memcpy(dst + 4, &TASK_ARGS_EXTENDED_VERSION, 4);
        std::memcpy(dst + 8, &T, 4);
        std::memcpy(dst + 12, &S, 4);
        std::memcpy(dst + 16, &count, 4);
        std::memcpy(dst + 20, &refs, 4);
    } else {
        std::memcpy(dst, &T, 4);
        std::memcpy(dst + 4, &S, 4);
    }
    if (T > 0) {
        std::memcpy(dst + header, a.tensor_data(), static_cast<size_t>(T) * sizeof(Tensor));
        for (int32_t i = 0; i < T; ++i) {
            auto *slot = dst + header + static_cast<size_t>(i) * sizeof(Tensor);
            validate_tensor_tag(a.tag(i));
            slot[TASK_ARG_TRANSFER_OFFSET] = static_cast<uint8_t>(a.transfer(i));
            slot[TASK_ARG_TAG_OFFSET] = static_cast<uint8_t>(a.tag(i));
        }
    }
    const size_t scalar_offset = header + static_cast<size_t>(T) * sizeof(Tensor);
    if (S > 0) std::memcpy(dst + scalar_offset, a.scalar_data(), static_cast<size_t>(S) * sizeof(uint64_t));
    const size_t binding_offset = scalar_offset + static_cast<size_t>(S) * sizeof(uint64_t);
    const size_t binding_bytes = a.ccu_bindings().size() * sizeof(CcuTaskBinding);
    if (binding_bytes) std::memcpy(dst + binding_offset, a.ccu_bindings().data(), binding_bytes);
    if (!a.callable_refs().empty())
        std::memcpy(
            dst + binding_offset + binding_bytes, a.callable_refs().data(),
            a.callable_refs().size() * sizeof(CallableReference)
        );
}

// Zero-copy view into a blob written by write_blob. The returned view is only
// valid as long as `src` stays alive in mapped/shm memory.
//
// `capacity` is the maximum number of bytes the reader is allowed to consume
// from `src` (e.g. MAILBOX_ARGS_CAPACITY when reading from the IPC mailbox).
// Throws std::runtime_error if the header reports counts that would walk past
// `capacity` — defends against shared-memory corruption or a writer-side bug
// that slipped past the writer's own bounds check. This bounds the envelope
// only; each element is gated by TaskArgsView::tensors.
inline TaskArgsView read_blob(const uint8_t *src, size_t capacity) {
    if (capacity < TASK_ARGS_BLOB_HEADER_SIZE) {
        throw std::runtime_error(
            "read_blob: capacity " + std::to_string(capacity) + " < header size " +
            std::to_string(TASK_ARGS_BLOB_HEADER_SIZE)
        );
    }
    int32_t T;
    int32_t S;
    std::memcpy(&T, src + 0, sizeof(T));
    std::memcpy(&S, src + 4, sizeof(S));
    size_t header = TASK_ARGS_BLOB_HEADER_SIZE;
    uint32_t bindings = 0;
    uint32_t refs = 0;
    if (T == TASK_ARGS_EXTENDED_MAGIC) {
        if (capacity < TASK_ARGS_EXTENDED_HEADER_SIZE || static_cast<uint32_t>(S) != TASK_ARGS_EXTENDED_VERSION)
            throw std::runtime_error("invalid extended argument envelope version or size");
        std::memcpy(&T, src + 8, 4);
        std::memcpy(&S, src + 12, 4);
        std::memcpy(&bindings, src + 16, 4);
        std::memcpy(&refs, src + 20, 4);
        if ((!bindings && !refs) || refs > MAX_CALLABLE_REFERENCES)
            throw std::runtime_error("invalid extended argument envelope");
        header = TASK_ARGS_EXTENDED_HEADER_SIZE;
    }
    if (T < 0 || S < 0) {
        throw std::runtime_error(
            "read_blob: negative counts — tensors=" + std::to_string(T) + ", scalars=" + std::to_string(S)
        );
    }
    const size_t scalar_offset = header + static_cast<size_t>(T) * sizeof(Tensor);
    const size_t binding_offset = scalar_offset + static_cast<size_t>(S) * sizeof(uint64_t);
    const size_t ref_offset = binding_offset + static_cast<size_t>(bindings) * sizeof(CcuTaskBinding);
    const size_t needed = ref_offset + static_cast<size_t>(refs) * sizeof(CallableReference);
    if (needed > capacity) {
        throw std::runtime_error(
            "read_blob: header reports " + std::to_string(needed) + " bytes (T=" + std::to_string(T) +
            ", S=" + std::to_string(S) + ") but capacity is " + std::to_string(capacity) +
            " — likely shm corruption or a writer-side bug"
        );
    }
    return TaskArgsView{
        T,
        S,
        src + header,
        reinterpret_cast<const uint64_t *>(src + scalar_offset),
        bindings,
        src + binding_offset,
        refs,
        src + ref_offset,
    };
}

// ============================================================================
// Submit-time argument validation
// ============================================================================

// Manual ordering does not change which arguments may write.
inline bool tag_writes(TensorArgType tag) {
    return tag == TensorArgType::OUTPUT || tag == TensorArgType::OUTPUT_EXISTING || tag == TensorArgType::INOUT;
}

// HBG registers the full strided extent of each HOST/NONE control. Preserve that
// rule before a snapshot can separate aliases or a group can publish any rank.
class HostControlViews {
    struct Region {
        CanonicalIdentity identity;
        TensorByteRange bytes;
        bool writes;
    };
    std::vector<Region> regions_;

public:
    void add(const Tensor &view, TensorArgType tag) {
        const auto bytes = tensor_footprint(view).range();
        const bool writes = tag_writes(tag);
        for (const auto &other : regions_) {
            if ((writes || other.writes) && other.identity == view.buffer.identity && bytes.overlaps(other.bytes))
                throw std::invalid_argument("overlapping HOST/NONE arguments with a writer");
        }
        regions_.push_back({view.buffer.identity, bytes, writes});
    }
};

// Mutable views and tags invalidate the append-time grants and transfer checks.
inline void validate_submit_access(const std::vector<TaskArgs> &args_list, bool chip_call = true) {
    for (const TaskArgs &args : args_list) {
        if (!args.needs_submit_checks() && !(chip_call && args.tensor_usage().host_control)) continue;
        HostControlViews controls;
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            const auto request = args.transfer(i);  // Mutable C++ views may have changed location since add_tensor.
            if (const auto *storage = args.storage_reference(static_cast<size_t>(i))) {
                if (storage->byte_origin > storage->nbytes ||
                    args.tensor(i).buffer.nbytes > storage->nbytes - storage->byte_origin)
                    throw std::invalid_argument("storage reference no longer covers the operand backing");
            }
            if (!access_permits(args.tensor(i).buffer, args.tag(i))) {
                throw std::invalid_argument(
                    "submit: an argument's TensorArgType requests access the backing does not grant"
                );
            }
            if (chip_call && request == TensorTransfer::NONE &&
                args.tensor(i).buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST))
                controls.add(args.storage_view(i), args.tag(i));
        }
    }
}

// Diagnose conflicting arguments within one task. Group members may share output tokens.
// Inter-task dependency inference uses the TensorMap independently of this diagnostic.
inline void validate_write_overlaps(const std::vector<TaskArgs> &args_list) {
    for (const TaskArgs &args : args_list) {
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            if (!tag_writes(args.tag(i))) continue;
            const Tensor writer = args.storage_view(i);
            for (int32_t j = i + 1; j < args.tensor_count(); ++j) {
                if (!tensors_overlap(writer, args.storage_view(j))) continue;
                // Host controls and H2D operands have independent input values.
                // Upload precedes Host orchestration and D2H follows it.
                if (args.tag(j) == TensorArgType::INPUT &&
                    writer.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST) &&
                    args.tensor(j).buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST) &&
                    ((args.transfer(i) == TensorTransfer::NONE && args.transfer(j) == TensorTransfer::H2D) ||
                     (args.transfer(i) == TensorTransfer::H2D && args.transfer(j) == TensorTransfer::NONE)))
                    continue;
                throw std::invalid_argument(
                    "submit: two arguments of one task write overlapping bytes of the same buffer; "
                    "give them disjoint ranges, or order them as separate tasks"
                );
            }
        }
    }
}
