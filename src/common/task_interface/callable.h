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
 * Two concrete types, both using fixed-size arrays + flexible array member (FAM) storage:
 *
 *   CoreCallable = Callable<void, MaxSig, 0>              — leaf kernel binary
 *   ChipCallable = Callable<CoreCallable, MaxSig, MaxChildren> — orchestration + child kernels
 *
 * CoreCallable includes resolved_addr_ — a platform-resolved dispatch address
 * (binary code addr on onboard, func_ptr on sim) used by AICPU dispatch.
 * Binary data is placed at CALLABLE_ALIGN boundary within storage_ for
 * device-optimal alignment; binary_data() accounts for this automatically.
 *
 * Both types use placement-new via make_callable() factory functions.
 * The returned vector<uint8_t> owns the memory; reinterpret_cast to access.
 *
 * Higher-level callables (L3 HostCallable) are Python-only objects that
 * reference ChipCallable(s) by pointer. At L3+ submit, callables are passed as
 * an opaque uint64 Callable handle (see docs/task-flow.md); they never cross
 * the host-device boundary.
 *
 * Type aliases:
 *   CoreCallable = Callable<void, CORE_MAX_TENSOR_ARGS, 0>       — leaf kernel binary
 *   ChipCallable = Callable<CoreCallable, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_CHILDREN> — orchestration + child kernels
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

inline constexpr uint32_t CHIP_CALLABLE_WIRE_VERSION = 3U;
inline constexpr uint32_t CHIP_CALLABLE_WIRE_VERSION_MASK = 0xffffU;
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
// Static parent: Callable<Child, MaxSig, MaxChildren> — FAM + children
// ============================================================================

static constexpr int CALLABLE_FUNC_NAME_MAX = 64;

template <typename Child, int MaxSig, int MaxChildren>
struct Callable {
    static constexpr int MAX_CHILDREN = MaxChildren;

    ArgDirection signature_[MaxSig];
    int32_t sig_count_;
    uint32_t binary_size_;
    char func_name_[CALLABLE_FUNC_NAME_MAX];
    uint32_t func_name_len_;
    int32_t child_func_ids_[MaxChildren];
    uint32_t child_offsets_[MaxChildren];
    int32_t child_count_;
    char config_name_[CALLABLE_FUNC_NAME_MAX];
    uint32_t config_name_len_;
    // The low half is the wire version. The high half carries callable flags.
    uint32_t wire_version_and_flags_;
    uint32_t ccu_modules_offset_;
    uint32_t ccu_modules_size_;
    // Children live in storage_ at per-child aligned offsets chosen so each
    // child binary lands on its ELF-required alignment relative to the start of
    // ChipCallable. The all-uint32 header above can otherwise leave
    // offsetof(storage_) at 4-mod-8 or 8-mod-16; aligning storage_ to
    // CALLABLE_CHILD_ALIGN (>= alignof(Child)) keeps both storage_ and every
    // child struct aligned on host and device.
    alignas(CALLABLE_CHILD_ALIGN) char storage_[];

    ArgDirection sig(int32_t i) const {
        if (i < 0 || i >= sig_count_) throw std::out_of_range("Callable: sig index out of range");
        return signature_[i];
    }
    int32_t sig_count() const { return sig_count_; }
    const void *binary_data() const { return storage_; }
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
        if (sig_count_ < 0 || sig_count_ > MaxSig) {
            throw std::invalid_argument(
                "Callable: signature count " + std::to_string(sig_count_) + " is outside the supported range [0, " +
                std::to_string(MaxSig) + "]"
            );
        }
        return count_scalar_args(signature_, sig_count_);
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

    template <typename C, int MS, int MC>
    friend std::vector<uint8_t> make_callable(
        const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
        const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
        const char *config_name
    );
};

// ============================================================================
// Type aliases
// ============================================================================

using CoreCallable = Callable<void, CORE_MAX_TENSOR_ARGS, 0>;
using ChipCallable = Callable<CoreCallable, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_CHILDREN>;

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
static_assert(offsetof(ChipCallable, signature_) == 0, "ChipCallable wire ABI: signature offset changed");
static_assert(offsetof(ChipCallable, sig_count_) == 1024, "ChipCallable wire ABI: sig_count offset changed");
static_assert(offsetof(ChipCallable, binary_size_) == 1028, "ChipCallable wire ABI: binary_size offset changed");
static_assert(offsetof(ChipCallable, func_name_) == 1032, "ChipCallable wire ABI: func_name offset changed");
static_assert(offsetof(ChipCallable, func_name_len_) == 1096, "ChipCallable wire ABI: func_name_len offset changed");
static_assert(offsetof(ChipCallable, child_func_ids_) == 1100, "ChipCallable wire ABI: child_func_ids offset changed");
static_assert(offsetof(ChipCallable, child_offsets_) == 9292, "ChipCallable wire ABI: child_offsets offset changed");
static_assert(offsetof(ChipCallable, child_count_) == 17484, "ChipCallable wire ABI: child_count offset changed");
static_assert(offsetof(ChipCallable, config_name_) == 17488, "ChipCallable wire ABI: config_name offset changed");
static_assert(
    offsetof(ChipCallable, config_name_len_) == 17552, "ChipCallable wire ABI: config_name_len offset changed"
);
static_assert(
    offsetof(ChipCallable, wire_version_and_flags_) == 17556, "ChipCallable wire ABI: version and flags offset changed"
);
static_assert(offsetof(ChipCallable, ccu_modules_offset_) == 17560, "ChipCallable wire ABI: CCU module offset changed");
static_assert(offsetof(ChipCallable, ccu_modules_size_) == 17564, "ChipCallable wire ABI: CCU module size changed");
static_assert(offsetof(ChipCallable, storage_) == 17568, "ChipCallable wire ABI: storage offset changed");
static_assert(sizeof(ChipCallable) == 17568, "ChipCallable wire ABI: header size changed");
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

template <typename Child, int MaxSig, int MaxChildren>
std::vector<uint8_t> make_callable(
    const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
    const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
    // No default arg here: the friend declaration above has none, so a default
    // on this definition is a "redeclaration may not have default arguments"
    // error once ChipCallable is instantiated (the static_assert below does
    // that). Both call sites pass config_name explicitly (the binding defaults
    // it to "" at the nb::arg level), so the default was dead anyway.
    const char *config_name
) {
    if (sig_count > MaxSig) {
        throw std::invalid_argument(
            "make_callable: requested tensor count " + std::to_string(sig_count) + " exceeds supported tensor count " +
            std::to_string(MaxSig)
        );
    }
    if (child_count < 0 || child_count > MaxChildren)
        throw std::invalid_argument("make_callable: child_count exceeds MaxChildren");
    if (child_count > 0 && (child_func_ids == nullptr || child_buffers == nullptr))
        throw std::invalid_argument("make_callable: child arrays are required when child_count > 0");

    using T = Callable<Child, MaxSig, MaxChildren>;
    size_t header_size = offsetof(T, storage_);

    size_t offset = binary_size;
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
    for (int32_t i = 0; i < sig_count; ++i)
        obj->signature_[i] = sig[i];
    obj->sig_count_ = sig_count;
    obj->binary_size_ = binary_size;
    obj->wire_version_and_flags_ = CHIP_CALLABLE_WIRE_VERSION;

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

    if (binary_size > 0) std::memcpy(obj->storage_, binary, binary_size);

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

inline void validate_chip_callable_buffer(const void *raw, size_t size);

inline std::vector<uint8_t> make_chip_callable(
    const ArgDirection *sig, int32_t sig_count, const char *func_name, const void *binary, uint32_t binary_size,
    const int32_t *child_func_ids, const std::vector<uint8_t> *child_buffers, int32_t child_count,
    const char *config_name, const std::vector<std::vector<uint8_t>> &ccu_modules = {}
) {
    auto buffer = make_callable<CoreCallable, CHIP_MAX_TENSOR_ARGS, ChipCallable::MAX_CHILDREN>(
        sig, sig_count, func_name, binary, binary_size, child_func_ids, child_buffers, child_count, config_name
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
    validate_chip_callable_buffer(buffer.data(), buffer.size());
    return buffer;
}

inline void validate_chip_callable_buffer(const void *raw, size_t size) {
    constexpr size_t header_size = offsetof(ChipCallable, storage_);
    if (raw == nullptr || size < header_size) throw std::invalid_argument("ChipCallable header is truncated");
    const auto *callable = static_cast<const ChipCallable *>(raw);
    if ((callable->wire_version_and_flags_ & CHIP_CALLABLE_WIRE_VERSION_MASK) != CHIP_CALLABLE_WIRE_VERSION)
        throw std::invalid_argument("unsupported ChipCallable wire version; rebuild the artifact");
    if ((callable->wire_version_and_flags_ & ~(CHIP_CALLABLE_WIRE_VERSION_MASK | CHIP_CALLABLE_DISABLE_CALENDAR_PGO)) !=
        0)
        throw std::invalid_argument("unsupported ChipCallable flags");
    const size_t storage_size = size - header_size;
    if (callable->sig_count_ < 0 || callable->sig_count_ > CHIP_MAX_TENSOR_ARGS)
        throw std::invalid_argument(
            "ChipCallable signature count " + std::to_string(callable->sig_count_) +
            " is outside the supported range [0, " + std::to_string(CHIP_MAX_TENSOR_ARGS) + "]"
        );
    if (callable->child_count_ < 0 || callable->child_count_ > ChipCallable::MAX_CHILDREN ||
        callable->binary_size_ > storage_size || callable->func_name_len_ >= CALLABLE_FUNC_NAME_MAX ||
        callable->config_name_len_ >= CALLABLE_FUNC_NAME_MAX ||
        callable->func_name_[callable->func_name_len_] != '\0' ||
        callable->config_name_[callable->config_name_len_] != '\0')
        throw std::invalid_argument("invalid ChipCallable header fields");
    const auto validate_signature = [](const ArgDirection *signature, int32_t count) {
        for (int32_t i = 0; i < count; ++i) {
            const auto direction = static_cast<int32_t>(signature[i]);
            if (direction < static_cast<int32_t>(ArgDirection::SCALAR) ||
                direction > static_cast<int32_t>(ArgDirection::INOUT))
                throw std::invalid_argument("invalid callable signature direction");
        }
    };
    validate_signature(callable->signature_, callable->sig_count_);
    size_t end = callable->binary_size_;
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
        validate_signature(child.signature_, child.sig_count_);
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
