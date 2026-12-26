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
 * TaskArgsTpl - tensor + scalar argument storage (template)
 *
 * Template: TaskArgsTpl<T, S, MaxT, MaxS, TensorTag=void>
 *   - Static:  MaxT>0, MaxS>0 — fixed-size arrays
 *   - Dynamic: MaxT==0, MaxS==0 — std::vector backed
 *
 * Enforces tensor-before-scalar ordering: once add_scalar() is called,
 * add_tensor() is no longer allowed.
 *
 * Optional TensorTag (e.g. TensorArgType for INPUT/OUTPUT/INOUT):
 *   - void (default): no per-tensor tag — pure transport/storage
 *   - real type: adds tags_ storage + tag(i) accessor
 *
 * Each layer instantiates the template over its own tensor representation.
 * ChipStorageTaskArgs is the default runtime snapshot. WSE uses wse::ChipArgs
 * with the same ChipTensor elements and a larger fixed array.
 *
 * The L3+ form — `TaskArgs`, whose element is the self-describing `Tensor` from
 * buffer.h — is in task_args_wire.h, together with the blob codec and the
 * submit-time checks. Nothing here reaches buffer.h, which is what keeps that
 * header's global `Tensor` out of every kernel and orchestration translation unit;
 * they see this one.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "arg_direction.h"
#include "data_type.h"  // from_u64, which scalar<T>() applies to a slot
#include "tensor.h"     // ChipTensor (device POD) + TensorArgType, the tag TaskArgs carries

// Opaque at the Python surface. The run id prevents a slot from being reused
// as a dependency after the parent-side Ring resets its monotonic slot ids.
struct TaskHandle {
    uint64_t run_id{0};
    int32_t task_slot{-1};
};

struct ExplicitTaskDependency {
    TaskHandle task;
    bool retain{false};
};

// ============================================================================
// TensorTagMixin — conditionally provides per-tensor tag storage
// ============================================================================

// Static array of tags (MaxT > 0, TensorTag != void)
template <typename TensorTag, size_t MaxT>
struct TensorTagMixin {
    TensorTag tags_[MaxT]{};

    const TensorTag &tag(int32_t i) const { return tags_[i]; }
    TensorTag &tag(int32_t i) { return tags_[i]; }
    const TensorTag *tag_data() const { return tags_; }
};

// Dynamic vector of tags (MaxT == 0, TensorTag != void)
template <typename TensorTag>
struct TensorTagMixin<TensorTag, 0> {
    std::vector<TensorTag> tags_;

    const TensorTag &tag(int32_t i) const { return tags_[static_cast<size_t>(i)]; }
    TensorTag &tag(int32_t i) { return tags_[static_cast<size_t>(i)]; }
    const TensorTag *tag_data() const { return tags_.data(); }
};

// Empty: TensorTag == void, static (zero overhead)
template <size_t MaxT>
struct TensorTagMixin<void, MaxT> {};

// Empty: TensorTag == void, dynamic (resolves ambiguity)
template <>
struct TensorTagMixin<void, 0> {};

// ============================================================================
// TaskArgsTpl — primary template (static / fixed-size)
// ============================================================================

template <typename T, typename S, size_t MaxT, size_t MaxS, typename TensorTag = void>
struct TaskArgsTpl : TensorTagMixin<TensorTag, MaxT> {
    T tensors_[MaxT];
    S scalars_[MaxS];
    int32_t tensor_count_{0};
    int32_t scalar_count_{0};

    // Only occupied slots are valid. Keep the default copy operations trivial for the runtime ABI.
    void copy_from(const TaskArgsTpl &src) {
        if constexpr (std::is_void_v<TensorTag>)
            copy_from(src.tensors_, src.tensor_count_, src.scalars_, src.scalar_count_);
        else copy_from(src.tensors_, src.tensor_count_, src.scalars_, src.scalar_count_, src.tags_);
    }

    void copy_from(const T *tensors, int32_t nt, const S *scalars, int32_t ns, const TensorTag *tags = nullptr) {
        if (static_cast<size_t>(nt) > MaxT || static_cast<size_t>(ns) > MaxS)
            throw std::invalid_argument("TaskArgs: argument count exceeds capacity");
        if constexpr (!std::is_void_v<TensorTag>) {
            if (nt && tags == nullptr) throw std::invalid_argument("TaskArgs: missing tensor tags");
            if (nt && tags != this->tags_) std::copy_n(tags, nt, this->tags_);
        }
        if (tensors != tensors_) std::copy_n(tensors, nt, tensors_);
        if (scalars != scalars_) std::copy_n(scalars, ns, scalars_);
        tensor_count_ = nt;
        scalar_count_ = ns;
    }

    void add_tensor(const T &t) {
        if (scalar_count_ > 0) throw std::logic_error("TaskArgs: cannot add tensor after scalar");
        if (static_cast<size_t>(tensor_count_) >= MaxT) throw std::out_of_range("TaskArgs: tensor capacity exceeded");
        tensors_[tensor_count_++] = t;
    }

    void add_scalar(S s) {
        if (static_cast<size_t>(scalar_count_) >= MaxS) throw std::out_of_range("TaskArgs: scalar capacity exceeded");
        scalars_[scalar_count_++] = s;
    }

    const T &tensor(int32_t i) const { return tensors_[i]; }
    T &tensor(int32_t i) { return tensors_[i]; }

    // ScalarT defaults to S (the slot's native type, uint64_t in every instantiation), which
    // keeps a bare scalar(i) unchanged. scalar<T>(i) for any other T reads the slot as T via
    // from_u64, not static_cast: a float slot holds a bit pattern, so static_cast<float> of
    // 1.0f's pattern yields 1065353216.0. The bound is sizeof(S) because what the read has
    // to fit in is this instantiation's slot, whatever S is.
    template <typename ScalarT = S>
    ScalarT scalar(int32_t i) const {
        if constexpr (std::is_same_v<ScalarT, S>) {
            return scalars_[i];
        } else {
            static_assert(sizeof(ScalarT) <= sizeof(S), "scalar<T>: type must fit in the slot");
            return from_u64<ScalarT>(scalars_[i]);
        }
    }

    const S *scalars() const { return scalars_; }

    const T *tensor_data() const { return tensors_; }
    const S *scalar_data() const { return scalars_; }

    int32_t tensor_count() const { return tensor_count_; }
    int32_t scalar_count() const { return scalar_count_; }

    void clear() {
        tensor_count_ = 0;
        scalar_count_ = 0;
    }
};

// ============================================================================
// TaskArgsTpl — partial specialization (dynamic / vector-backed, MaxT==0, MaxS==0)
// ============================================================================

template <typename T, typename S, typename TensorTag>
struct TaskArgsTpl<T, S, 0, 0, TensorTag> : TensorTagMixin<TensorTag, 0> {
    std::vector<T> tensors_;
    std::vector<S> scalars_;
    std::vector<ExplicitTaskDependency> explicit_deps_;

    void add_tensor(const T &t) {
        if (!scalars_.empty()) throw std::logic_error("TaskArgs: cannot add tensor after scalar");
        tensors_.push_back(t);
        if constexpr (!std::is_void_v<TensorTag>) {
            this->tags_.push_back(TensorTag{});
        }
    }

    // Tagged overload: only enabled when TensorTag != void.
    template <typename Tag = TensorTag, typename = std::enable_if_t<!std::is_void_v<Tag>>>
    void add_tensor(const T &t, Tag tag) {
        if (!scalars_.empty()) throw std::logic_error("TaskArgs: cannot add tensor after scalar");
        tensors_.push_back(t);
        this->tags_.push_back(tag);
    }

    void add_scalar(S s) { scalars_.push_back(s); }

    void add_dep(const TaskHandle &task) { explicit_deps_.push_back(ExplicitTaskDependency{task, true}); }
    void add_dep_wait(const TaskHandle &task) { explicit_deps_.push_back(ExplicitTaskDependency{task, false}); }

    const T &tensor(int32_t i) const { return tensors_[static_cast<size_t>(i)]; }
    T &tensor(int32_t i) { return tensors_[static_cast<size_t>(i)]; }

    template <typename ScalarT = S>
    ScalarT scalar(int32_t i) const {
        if constexpr (std::is_same_v<ScalarT, S>) {
            return scalars_[static_cast<size_t>(i)];
        } else {
            static_assert(sizeof(ScalarT) <= sizeof(S), "scalar<T>: type must fit in the slot");
            return from_u64<ScalarT>(scalars_[static_cast<size_t>(i)]);
        }
    }

    const T *tensor_data() const { return tensors_.data(); }
    const S *scalar_data() const { return scalars_.data(); }

    int32_t tensor_count() const { return static_cast<int32_t>(tensors_.size()); }
    int32_t scalar_count() const { return static_cast<int32_t>(scalars_.size()); }
    int32_t explicit_dep_count() const { return static_cast<int32_t>(explicit_deps_.size()); }
    const TaskHandle &explicit_dep(int32_t i) const { return explicit_deps_[static_cast<size_t>(i)].task; }
    bool explicit_dep_retain(int32_t i) const { return explicit_deps_[static_cast<size_t>(i)].retain; }

    void clear() {
        tensors_.clear();
        scalars_.clear();
        explicit_deps_.clear();
        if constexpr (!std::is_void_v<TensorTag>) {
            this->tags_.clear();
        }
    }
};

// ============================================================================
// Type aliases
// ============================================================================

// Default L2 runtime ABI. A platform can specialize the fixed capacities via
// PlatformChipArgs when materializing the address-free L3 argument blob.
using ChipStorageTaskArgs = TaskArgsTpl<ChipTensor, uint64_t, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS>;
static_assert(std::is_trivially_copyable_v<ChipStorageTaskArgs> && std::is_standard_layout_v<ChipStorageTaskArgs>);
