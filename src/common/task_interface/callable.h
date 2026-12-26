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
 * Callable - Binary artifact with typed argument signature (host→device serialization format)
 *
 * CoreCallable stores an inline kernel signature. ChipCallable stores one
 * platform-sized signature after the fixed header, followed by the orchestration
 * binary, aligned child kernels and optional CCU modules.
 *
 * CoreCallable includes resolved_addr_ — a platform-resolved dispatch address
 * (binary code addr on onboard, func_ptr on sim) used by AICPU dispatch.
 * Binary data is placed at CALLABLE_ALIGN boundary within storage_ for
 * device-optimal alignment; binary_data() accounts for this automatically.
 *
 * Factory functions assemble the complete image in a zero-filled buffer.
 * The returned vector<uint8_t> owns the memory; reinterpret_cast to access.
 *
 * Higher-level callables (L3 HostCallable) are Python-only objects that
 * reference ChipCallable(s) by pointer. At L3+ submit, callables are passed as
 * an opaque uint64 Callable handle (see docs/task-flow.md); they never cross
 * the host-device boundary.
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "arg_direction.h"
#include "callable_limits.h"
#include "ccu_module_package.h"
#include "core_input_cache_proof.h"

inline constexpr uint32_t CHIP_CALLABLE_WIRE_VERSION = 4U;
inline constexpr uint32_t CHIP_CALLABLE_DISABLE_CALENDAR_PGO = 1U << 16;

// signature contains sig_count validated entries.
inline int32_t count_scalar_args(const ArgDirection *signature, int32_t sig_count) {
    int32_t scalar_count = 0;
    for (int32_t i = 0; i < sig_count; ++i) {
        if (signature[i] == ArgDirection::SCALAR) ++scalar_count;
    }
    return scalar_count;
}

// ============================================================================
// Forward declaration
// ============================================================================

template <typename Child, int MaxSig, int MaxChildren>
struct Callable;

// ============================================================================
// Static leaf: Callable<void, MaxSig, 0> — FAM, no children
// ============================================================================

template <int MaxSig>
struct Callable<void, MaxSig, 0> {
    ArgDirection signature_[MaxSig];
    int32_t sig_count_;
    uint32_t binary_size_;
    uint64_t resolved_addr_;
    uint32_t binary_align_;
    alignas(8) char storage_[];

    ArgDirection sig(int32_t i) const {
        if (i < 0 || i >= sig_count_) throw std::out_of_range("Callable: sig index out of range");
        return signature_[i];
    }
    int32_t sig_count() const { return sig_count_; }
    uint32_t binary_size() const { return binary_size_; }
    uint64_t resolved_addr() const { return resolved_addr_; }
    void set_resolved_addr(uint64_t addr) { resolved_addr_ = addr; }
    uint32_t binary_align() const { return binary_align_; }
    CoreInputCacheProof input_cache_proof() const {
        CoreInputCacheProof proof{};
        if constexpr (MaxSig == CORE_MAX_TENSOR_ARGS) std::memcpy(&proof, storage_, sizeof(proof));
        return proof;
    }

    // Binary data is placed at the next CALLABLE_ALIGN boundary after the fixed fields.
    // storage_ sits between the fixed fields and the aligned binary; binary_data()
    // skips the padding automatically.
    const void *binary_data() const { return reinterpret_cast<const char *>(this) + binary_data_offset(); }

    static constexpr size_t binary_data_offset() {
        // sizeof(), not a manual member-size sum, so compiler padding can't overlap the binary.
        return (sizeof(Callable<void, MaxSig, 0>) + CALLABLE_ALIGN - 1) & ~(static_cast<size_t>(CALLABLE_ALIGN) - 1);
    }

private:
    Callable() = default;

    template <int MS>
    friend std::vector<uint8_t> make_callable(
        const ArgDirection *sig, int32_t sig_count, const void *binary, uint32_t binary_size, uint32_t binary_align
    );
};

// ============================================================================
// Parent: zero inline signature slots, platform-sized signature in storage_
// ============================================================================

static constexpr int CALLABLE_FUNC_NAME_MAX = 64;

template <typename Child, int MaxChildren>
struct Callable<Child, 0, MaxChildren> {
    static constexpr int MAX_CHILDREN = MaxChildren;

    uint32_t wire_version_and_flags_;
    int32_t signature_capacity_;
    int32_t sig_count_;
    uint32_t binary_size_;
    char func_name_[CALLABLE_FUNC_NAME_MAX];
    uint32_t func_name_len_;
    int32_t child_func_ids_[MaxChildren];
    uint32_t child_offsets_[MaxChildren];
    int32_t child_count_;
    char config_name_[CALLABLE_FUNC_NAME_MAX];
    uint32_t config_name_len_;
    uint32_t ccu_modules_offset_;
    uint32_t ccu_modules_size_;
    // Offsets for children and CCU modules are relative to the start of
    // storage_. The signature always occupies its full capacity here.
    alignas(CALLABLE_CHILD_ALIGN) char storage_[];

    const ArgDirection *signature() const { return reinterpret_cast<const ArgDirection *>(storage_); }
    ArgDirection sig(int32_t i) const {
        if (i < 0 || i >= sig_count_ || i >= signature_capacity_)
            throw std::out_of_range("Callable: sig index out of range");
        return signature()[i];
    }
    int32_t sig_count() const { return sig_count_; }
    int32_t signature_capacity() const { return signature_capacity_; }
    size_t signature_bytes() const { return static_cast<size_t>(signature_capacity_) * sizeof(ArgDirection); }
    // Device SO addresses use the whole image as their base. Child and CCU
    // offsets use storage_ as their base.
    size_t binary_data_offset() const { return offsetof(Callable, storage_) + signature_bytes(); }
    size_t binary_end_in_storage() const { return signature_bytes() + binary_size_; }
    const void *binary_data() const { return storage_ + signature_bytes(); }
    uint32_t binary_size() const { return binary_size_; }
    const char *func_name() const { return func_name_; }
    uint32_t func_name_len() const { return func_name_len_; }
    const char *config_name() const { return config_name_; }
    uint32_t config_name_len() const { return config_name_len_; }
    bool calendar_pgo_disabled() const { return (wire_version_and_flags_ & CHIP_CALLABLE_DISABLE_CALENDAR_PGO) != 0; }
    void disable_calendar_pgo() { wire_version_and_flags_ |= CHIP_CALLABLE_DISABLE_CALENDAR_PGO; }
    std::vector<std::vector<uint8_t>> ccu_modules() const {
        return unpack_ccu_modules(storage_ + ccu_modules_offset_, ccu_modules_size_);
    }
    uint32_t ccu_module_count() const { return ::ccu_module_count(storage_ + ccu_modules_offset_, ccu_modules_size_); }
    int32_t scalar_count() const {
        if (sig_count_ < 0 || sig_count_ > signature_capacity()) {
            throw std::invalid_argument(
                "Callable: signature count " + std::to_string(sig_count_) + " is outside the supported range [0, " +
                std::to_string(signature_capacity()) + "]"
            );
        }
        return count_scalar_args(signature(), sig_count_);
    }

    const Child &child(int32_t i) const {
        if (i < 0 || i >= child_count_) throw std::out_of_range("Callable: child index out of range");
        return *reinterpret_cast<const Child *>(storage_ + child_offsets_[i]);
    }
    int32_t child_func_id(int32_t i) const {
        if (i < 0 || i >= child_count_) throw std::out_of_range("Callable: child_func_id index out of range");
        return child_func_ids_[i];
    }
    int32_t child_count() const { return child_count_; }
    uint32_t child_offset(int32_t i) const {
        if (i < 0 || i >= child_count_) throw std::out_of_range("Callable: child_offset index out of range");
        return child_offsets_[i];
    }

private:
    Callable() = default;

    template <typename C, int MC>
    friend std::vector<uint8_t> make_callable(
        const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
        const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
        const char *config_name, int signature_capacity
    );
};

// ============================================================================
// Type aliases
// ============================================================================

using CoreCallable = Callable<void, CORE_MAX_TENSOR_ARGS, 0>;
using ChipCallable = Callable<CoreCallable, 0, CHIP_MAX_CHILDREN>;

// A declared signature constrains calls. It never supplies missing invocation data.
inline void validate_call_direction(const ChipCallable *chip, int32_t index, TensorArgType tag) {
    const auto actual = tensor_arg_direction(tag);
    if (actual == ArgDirection::SCALAR)
        throw std::invalid_argument("argument " + std::to_string(index) + " requires a tensor direction");
    if (!chip || index >= chip->sig_count()) return;
    const auto expected = chip->sig(index);
    if (actual != expected)
        throw std::invalid_argument(
            "argument " + std::to_string(index) + ": TaskArgs direction " + arg_direction_name(actual) +
            " conflicts with callable direction " + arg_direction_name(expected)
        );
}

// storage_ holds CoreCallable children at offsets padded so each child kernel
// binary's offset from ChipCallable's base (offsetof(storage_) + child_offset +
// CoreCallable::binary_data_offset()) is a multiple of its extracted alignment
// with a CALLABLE_CHILD_ALIGN floor. Untagged children only have the layout
// floor and cannot be uploaded onboard. Because offsetof(storage_) and
// CoreCallable::binary_data_offset() are multiples of CALLABLE_CHILD_ALIGN (16),
// every child_offset is also a multiple of CALLABLE_CHILD_ALIGN, covering
// child() reference binding (alignof(CoreCallable) = 8) and the 16-byte SIMT floor.
static_assert(
    CALLABLE_CHILD_ALIGN >= alignof(CoreCallable), "CALLABLE_CHILD_ALIGN must not under-align CoreCallable children"
);
static_assert(
    offsetof(ChipCallable, storage_) % CALLABLE_CHILD_ALIGN == 0,
    "ChipCallable.storage_ must be CALLABLE_CHILD_ALIGN-aligned for SIMT kernel binaries"
);

// Callable bytes are shipped through L3/L4 IPC and the on-disk kernel cache,
// so the header layout is wire ABI. These explicit size and offset assertions
// pin the layout independently of the capacity constants.
static_assert(
    std::is_trivially_copyable_v<ChipCallable> && std::is_standard_layout_v<ChipCallable>,
    "ChipCallable wire ABI: must stay memcpy-able POD"
);
static_assert(
    std::is_trivially_copyable_v<CoreCallable> && std::is_standard_layout_v<CoreCallable>,
    "CoreCallable wire ABI: must stay memcpy-able POD"
);
static_assert(
    offsetof(ChipCallable, wire_version_and_flags_) == 0, "ChipCallable wire ABI: wire_version_and_flags offset changed"
);
static_assert(
    offsetof(ChipCallable, signature_capacity_) == 4, "ChipCallable wire ABI: signature_capacity offset changed"
);
static_assert(offsetof(ChipCallable, sig_count_) == 8, "ChipCallable wire ABI: sig_count offset changed");
static_assert(offsetof(ChipCallable, binary_size_) == 12, "ChipCallable wire ABI: binary_size offset changed");
static_assert(offsetof(ChipCallable, func_name_) == 16, "ChipCallable wire ABI: func_name offset changed");
static_assert(offsetof(ChipCallable, func_name_len_) == 80, "ChipCallable wire ABI: func_name_len offset changed");
static_assert(offsetof(ChipCallable, child_func_ids_) == 84, "ChipCallable wire ABI: child_func_ids offset changed");
static_assert(offsetof(ChipCallable, child_offsets_) == 8276, "ChipCallable wire ABI: child_offsets offset changed");
static_assert(offsetof(ChipCallable, child_count_) == 16468, "ChipCallable wire ABI: child_count offset changed");
static_assert(offsetof(ChipCallable, config_name_) == 16472, "ChipCallable wire ABI: config_name offset changed");
static_assert(
    offsetof(ChipCallable, config_name_len_) == 16536, "ChipCallable wire ABI: config_name_len offset changed"
);
static_assert(
    offsetof(ChipCallable, ccu_modules_offset_) == 16540, "ChipCallable wire ABI: ccu_modules_offset offset changed"
);
static_assert(
    offsetof(ChipCallable, ccu_modules_size_) == 16544, "ChipCallable wire ABI: ccu_modules_size offset changed"
);
static_assert(offsetof(ChipCallable, storage_) == 16560, "ChipCallable wire ABI: storage offset changed");
static_assert(sizeof(ChipCallable) == 16560, "ChipCallable wire ABI: header size changed");
static_assert(offsetof(CoreCallable, signature_) == 0, "CoreCallable wire ABI: signature offset changed");
static_assert(offsetof(CoreCallable, sig_count_) == 128, "CoreCallable wire ABI: sig_count offset changed");
static_assert(offsetof(CoreCallable, binary_size_) == 132, "CoreCallable wire ABI: binary_size offset changed");
static_assert(offsetof(CoreCallable, resolved_addr_) == 136, "CoreCallable wire ABI: resolved_addr offset changed");
static_assert(offsetof(CoreCallable, binary_align_) == 144, "CoreCallable wire ABI: binary_align offset changed");
static_assert(offsetof(CoreCallable, storage_) == 152, "CoreCallable wire ABI: storage offset changed");
static_assert(sizeof(CoreCallable) == 152, "CoreCallable wire ABI: header size changed");
static_assert(CoreCallable::binary_data_offset() == 192, "CoreCallable wire ABI: binary data offset changed");
static_assert(offsetof(CoreCallable, storage_) + sizeof(CoreInputCacheProof) <= CoreCallable::binary_data_offset());

inline uint32_t resolve_callable_binary_align(uint32_t requested) {
    if (requested == CALLABLE_BINARY_ALIGN_UNKNOWN) return CALLABLE_BINARY_ALIGN_UNKNOWN;
    if (requested > CALLABLE_MAX_BINARY_ALIGN || (requested & (requested - 1)) != 0) {
        throw std::invalid_argument(
            "make_callable: binary_align " + std::to_string(requested) + " must be a power of two within [1, " +
            std::to_string(CALLABLE_MAX_BINARY_ALIGN) + "]"
        );
    }
    return requested < CALLABLE_CHILD_ALIGN ? CALLABLE_CHILD_ALIGN : requested;
}

inline bool try_compute_aligned_child_offset(
    size_t header_size, size_t storage_cursor, size_t child_binary_offset, uint32_t child_binary_align,
    size_t *out_child_offset
) {
    if (child_binary_align == CALLABLE_BINARY_ALIGN_UNKNOWN) child_binary_align = CALLABLE_CHILD_ALIGN;
    if (out_child_offset == nullptr || !is_valid_callable_binary_align(child_binary_align)) return false;
    const size_t align = static_cast<size_t>(child_binary_align);
    if (storage_cursor > std::numeric_limits<size_t>::max() - header_size) return false;
    const size_t min_child_abs = header_size + storage_cursor;
    if (min_child_abs > std::numeric_limits<size_t>::max() - child_binary_offset) return false;
    const size_t min_text_abs = min_child_abs + child_binary_offset;
    if (min_text_abs > std::numeric_limits<size_t>::max() - (align - 1)) return false;
    const size_t aligned_text_abs = (min_text_abs + (align - 1)) & ~(align - 1);
    *out_child_offset = aligned_text_abs - header_size - child_binary_offset;
    return true;
}

// ============================================================================
// Factory: make_callable for static leaf
// ============================================================================

template <int MaxSig>
std::vector<uint8_t> make_callable(
    const ArgDirection *sig, int32_t sig_count, const void *binary, uint32_t binary_size, uint32_t binary_align
) {
    if (sig_count < 0 || sig_count > MaxSig) {
        throw std::invalid_argument(
            "make_callable: requested tensor count " + std::to_string(sig_count) + " exceeds supported tensor count " +
            std::to_string(MaxSig)
        );
    }
    if (sig_count > 0 && sig == nullptr)
        throw std::invalid_argument("make_callable: sig is required when sig_count > 0");
    if (binary_size > 0 && binary == nullptr)
        throw std::invalid_argument("make_callable: binary is required when binary_size > 0");
    const uint32_t resolved_align = resolve_callable_binary_align(binary_align);

    CoreInputCacheProof proof{};
    if constexpr (MaxSig == CORE_MAX_TENSOR_ARGS) {
        if (binary != nullptr && binary_size > sizeof(proof)) {
            const uint32_t text_size = binary_size - sizeof(proof);
            std::memcpy(&proof, static_cast<const uint8_t *>(binary) + text_size, sizeof(proof));
            if (core_input_cache_proof_matches_text(proof, binary, text_size)) {
                binary_size = text_size;
            } else {
                proof = {};
            }
        }
    }
    using T = Callable<void, MaxSig, 0>;
    size_t aligned_header = T::binary_data_offset();
    size_t total_size = aligned_header + binary_size;
    std::vector<uint8_t> buf(total_size, 0);

    T *obj = reinterpret_cast<T *>(buf.data());
    for (int32_t i = 0; i < sig_count; ++i) {
        obj->signature_[i] = sig[i];
    }
    obj->sig_count_ = sig_count;
    obj->binary_size_ = binary_size;
    obj->resolved_addr_ = 0;
    obj->binary_align_ = resolved_align;
    if constexpr (MaxSig == CORE_MAX_TENSOR_ARGS) std::memcpy(obj->storage_, &proof, sizeof(proof));
    if (binary_size > 0) std::memcpy(buf.data() + aligned_header, binary, binary_size);

    return buf;
}

template <int MaxSig>
std::vector<uint8_t>
make_callable(const ArgDirection *sig, int32_t sig_count, const void *binary, uint32_t binary_size) {
    return make_callable<MaxSig>(sig, sig_count, binary, binary_size, CALLABLE_BINARY_ALIGN_UNKNOWN);
}

// ============================================================================
// Factory: make_callable for static parent
// ============================================================================

template <typename Child, int MaxChildren>
std::vector<uint8_t> make_callable(
    const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
    const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
    const char *config_name, int signature_capacity
) {
    if (signature_capacity <= 0 ||
        static_cast<size_t>(signature_capacity) > (UINT32_MAX - binary_size) / sizeof(ArgDirection))
        throw std::invalid_argument("invalid chip signature capacity");
    if (sig_count < 0 || sig_count > signature_capacity) {
        throw std::invalid_argument(
            "ChipCallable signature count " + std::to_string(sig_count) + " exceeds signature capacity " +
            std::to_string(signature_capacity)
        );
    }
    if (sig_count > 0 && sig == nullptr) throw std::invalid_argument("make_callable: signature is required");
    const size_t signature_bytes = static_cast<size_t>(signature_capacity) * sizeof(ArgDirection);
    if (child_count < 0 || child_count > MaxChildren)
        throw std::invalid_argument("make_callable: child_count exceeds MaxChildren");
    if (child_count > 0 && (child_func_ids == nullptr || child_buffers == nullptr))
        throw std::invalid_argument("make_callable: child arrays are required when child_count > 0");

    using T = Callable<Child, 0, MaxChildren>;
    size_t header_size = offsetof(T, storage_);

    size_t offset = signature_bytes + binary_size;
    std::vector<uint32_t> child_offsets(static_cast<size_t>(child_count), 0);
    for (int32_t i = 0; i < child_count; ++i) {
        const auto &child_buf = child_buffers[i];
        if (child_buf.size() < Child::binary_data_offset())
            throw std::invalid_argument("make_callable: child buffer is truncated");
        const auto *child_hdr = reinterpret_cast<const Child *>(child_buf.data());
        size_t aligned_offset = 0;
        if (!try_compute_aligned_child_offset(
                header_size, offset, Child::binary_data_offset(), child_hdr->binary_align(), &aligned_offset
            )) {
            throw std::invalid_argument("make_callable: invalid child binary alignment");
        }
        if (aligned_offset > std::numeric_limits<uint32_t>::max() ||
            child_buf.size() > std::numeric_limits<uint32_t>::max() - aligned_offset) {
            throw std::invalid_argument("make_callable: storage exceeds wire size limit");
        }
        child_offsets[static_cast<size_t>(i)] = static_cast<uint32_t>(aligned_offset);
        offset = aligned_offset + child_buf.size();
    }
    size_t total_size = header_size + offset;
    std::vector<uint8_t> buf(total_size, 0);

    T *obj = reinterpret_cast<T *>(buf.data());
    obj->wire_version_and_flags_ = CHIP_CALLABLE_WIRE_VERSION;
    obj->signature_capacity_ = signature_capacity;
    obj->sig_count_ = sig_count;
    obj->binary_size_ = binary_size;
    if (sig_count > 0) std::memcpy(obj->storage_, sig, sig_count * sizeof(ArgDirection));

    // Store func_name (null-terminated, truncated to CALLABLE_FUNC_NAME_MAX-1)
    std::memset(obj->func_name_, 0, CALLABLE_FUNC_NAME_MAX);
    if (func_name != nullptr) {
        size_t name_len = std::strlen(func_name);
        if (name_len >= CALLABLE_FUNC_NAME_MAX) name_len = CALLABLE_FUNC_NAME_MAX - 1;
        std::memcpy(obj->func_name_, func_name, name_len);
        obj->func_name_len_ = static_cast<uint32_t>(name_len);
    } else {
        obj->func_name_len_ = 0;
    }

    // Store config_name (null-terminated, truncated to CALLABLE_FUNC_NAME_MAX-1)
    std::memset(obj->config_name_, 0, CALLABLE_FUNC_NAME_MAX);
    if (config_name != nullptr) {
        size_t name_len = std::strlen(config_name);
        if (name_len >= CALLABLE_FUNC_NAME_MAX) name_len = CALLABLE_FUNC_NAME_MAX - 1;
        std::memcpy(obj->config_name_, config_name, name_len);
        obj->config_name_len_ = static_cast<uint32_t>(name_len);
    } else {
        obj->config_name_len_ = 0;
    }

    if (binary_size > 0) std::memcpy(obj->storage_ + signature_bytes, binary, binary_size);

    for (int32_t i = 0; i < child_count; ++i) {
        obj->child_func_ids_[i] = child_func_ids[i];
        obj->child_offsets_[i] = child_offsets[static_cast<size_t>(i)];
        if (!child_buffers[i].empty()) {
            std::memcpy(
                obj->storage_ + child_offsets[static_cast<size_t>(i)], child_buffers[i].data(), child_buffers[i].size()
            );
        }
    }
    obj->child_count_ = child_count;

    return buf;
}

inline void validate_chip_callable_buffer(const void *raw, size_t size, int max_signature = CHIP_MAX_SIGNATURE_ARGS);

inline std::vector<uint8_t> make_chip_callable(
    const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
    const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
    const char *config_name, const std::vector<std::vector<uint8_t>> &ccu_modules = {},
    int signature_capacity = CHIP_MAX_SIGNATURE_ARGS
) {
    auto buffer = make_callable<CoreCallable, ChipCallable::MAX_CHILDREN>(
        sig, sig_count, func_name, binary, binary_size, child_func_ids, child_buffers, child_count, config_name,
        signature_capacity
    );
    const auto package = pack_ccu_modules(ccu_modules);
    if (!package.empty()) {
        const size_t offset = buffer.size() - offsetof(ChipCallable, storage_);
        if (offset > std::numeric_limits<uint32_t>::max() ||
            package.size() > std::numeric_limits<uint32_t>::max() - offset)
            throw std::invalid_argument("make_chip_callable: storage exceeds wire size limit");
        buffer.insert(buffer.end(), package.begin(), package.end());
        auto *callable = reinterpret_cast<ChipCallable *>(buffer.data());
        callable->ccu_modules_offset_ = static_cast<uint32_t>(offset);
        callable->ccu_modules_size_ = static_cast<uint32_t>(package.size());
    }
    validate_chip_callable_buffer(buffer.data(), buffer.size(), signature_capacity);
    return buffer;
}

// The pointer-only registration entry points must check the fixed header
// before using any count or offset to walk the image.
inline const ChipCallable *validate_chip_callable_header(const void *raw, int max_signature) {
    if (raw == nullptr || reinterpret_cast<uintptr_t>(raw) % alignof(ChipCallable) != 0)
        throw std::invalid_argument("null or misaligned ChipCallable header");
    const auto *callable = static_cast<const ChipCallable *>(raw);
    if ((callable->wire_version_and_flags_ & ~CHIP_CALLABLE_DISABLE_CALENDAR_PGO) != CHIP_CALLABLE_WIRE_VERSION)
        throw std::invalid_argument("unsupported ChipCallable wire version; rebuild the artifact");
    const int capacity = callable->signature_capacity();
    if (capacity <= 0 || capacity > max_signature || (capacity != CHIP_MAX_SIGNATURE_ARGS && capacity != max_signature))
        throw std::invalid_argument("unsupported ChipCallable signature capacity");
    if (callable->sig_count_ < 0 || callable->sig_count_ > capacity)
        throw std::invalid_argument(
            "ChipCallable signature count " + std::to_string(callable->sig_count_) +
            " is outside the supported range [0, " + std::to_string(capacity) + "]"
        );
    if (callable->child_count_ < 0 || callable->child_count_ > ChipCallable::MAX_CHILDREN ||
        callable->func_name_len_ >= CALLABLE_FUNC_NAME_MAX || callable->config_name_len_ >= CALLABLE_FUNC_NAME_MAX ||
        callable->func_name_[callable->func_name_len_] != '\0' ||
        callable->config_name_[callable->config_name_len_] != '\0')
        throw std::invalid_argument("invalid ChipCallable header fields");
    return callable;
}

// Scan only declared directions, after validating the header and the signature range.
template <typename Entry>
inline void validate_callable_signature(const Entry &entry) {
    int32_t scalars = 0;
    for (int32_t i = 0; i < entry.sig_count(); ++i) {
        const auto direction = entry.sig(i);
        if (direction < ArgDirection::SCALAR || direction > ArgDirection::INOUT)
            throw std::invalid_argument("invalid callable signature direction");
        if (direction == ArgDirection::SCALAR) ++scalars;
    }
    if constexpr (std::is_same_v<Entry, ChipCallable>) {
        if (entry.signature_capacity() == CHIP_MAX_SIGNATURE_ARGS)
            validate_chip_signature_counts(entry.sig_count(), scalars, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS);
    }
}

inline void validate_chip_callable_buffer(const void *raw, size_t size, int max_signature) {
    constexpr size_t header_size = offsetof(ChipCallable, storage_);
    if (raw == nullptr || size < header_size) throw std::invalid_argument("ChipCallable header is truncated");
    const auto *callable = validate_chip_callable_header(raw, max_signature);
    const size_t storage_size = size - header_size;
    size_t end = callable->binary_end_in_storage();
    if (end > storage_size) throw std::invalid_argument("invalid ChipCallable header fields");
    validate_callable_signature(*callable);
    for (int32_t i = 0; i < callable->child_count_; ++i) {
        const size_t offset = callable->child_offsets_[i];
        if (offset % CALLABLE_CHILD_ALIGN != 0 || offset < end || offset > storage_size ||
            CoreCallable::binary_data_offset() > storage_size - offset)
            throw std::invalid_argument("invalid ChipCallable child range");
        const auto &child = callable->child(i);
        size_t expected_offset = 0;
        if (!try_compute_aligned_child_offset(
                header_size, end, CoreCallable::binary_data_offset(), child.binary_align_, &expected_offset
            ) ||
            offset != expected_offset)
            throw std::invalid_argument("invalid ChipCallable child alignment");
        if (child.sig_count_ < 0 || child.sig_count_ > CORE_MAX_TENSOR_ARGS ||
            child.binary_size_ > storage_size - offset - CoreCallable::binary_data_offset())
            throw std::invalid_argument("invalid CoreCallable header fields");
        validate_callable_signature(child);
        end = offset + CoreCallable::binary_data_offset() + child.binary_size_;
    }
    if (callable->ccu_modules_size_ != 0) {
        if (callable->ccu_modules_offset_ != end || callable->ccu_modules_offset_ > storage_size ||
            callable->ccu_modules_size_ != storage_size - callable->ccu_modules_offset_)
            throw std::invalid_argument("invalid ChipCallable CCU module range");
        callable->ccu_module_count();
        end = callable->ccu_modules_offset_ + static_cast<size_t>(callable->ccu_modules_size_);
    } else if (callable->ccu_modules_offset_ != 0) {
        throw std::invalid_argument("empty ChipCallable CCU module table has nonzero offset");
    }
    if (end != storage_size) throw std::invalid_argument("ChipCallable has trailing bytes");
}
