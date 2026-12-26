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

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "assert_compat.h"
#include "common/args_dump_task_metadata.h"

// The first mask word and the first sixteen scalar slots require no allocation.
class HbgDumpArgSelection {
public:
    void clear() {
        inline_masks_ = {};
        if (overflow_) {
            overflow_->masks.clear();
            overflow_->sources.clear();
            overflow_->dtypes.clear();
        }
        std::fill_n(inline_sources_, CORE_MAX_SCALAR_ARGS, uintptr_t{0});
        std::fill_n(inline_dtypes_, CORE_MAX_SCALAR_ARGS, uint8_t{0});
    }

    uint64_t dump_arg_mask() const { return inline_masks_.selected; }
    uint64_t dump_arg_index_ambiguous_mask() const { return inline_masks_.ambiguous; }
    const uint8_t *scalar_dtypes() const { return has_wide_scalars() ? overflow_->dtypes.data() : inline_dtypes_; }

    void mark_index(int32_t index) { word(index).selected |= bit(index); }

    void mark_all(int32_t tensors, int32_t scalars) {
        for (int32_t i = 0; i < tensors + scalars; ++i)
            mark_index(i);
    }

    bool mark_scalar_by_ptr(uintptr_t ptr, int32_t scalars, int32_t tensors) {
        const auto *sources = has_wide_scalars() ? overflow_->sources.data() : inline_sources_;
        const auto *first = std::find(sources, sources + scalars, ptr);
        if (first == sources + scalars) return false;
        const int32_t index = tensors + static_cast<int32_t>(first - sources);
        mark_index(index);
        if (std::find(first + 1, sources + scalars, ptr) != sources + scalars) word(index).ambiguous |= bit(index);
        return true;
    }

    void record_scalar_source(int32_t index, uintptr_t ptr, uint8_t dtype) {
        ensure_scalars(index + 1);
        (has_wide_scalars() ? overflow_->sources.data() : inline_sources_)[index] = ptr;
        (has_wide_scalars() ? overflow_->dtypes.data() : inline_dtypes_)[index] = dtype;
    }

    template <typename T>
    void record_scalar_sources(int32_t start, const T *values, int32_t count, uint8_t dtype) {
        ensure_scalars(start + count);
        auto *sources = has_wide_scalars() ? overflow_->sources.data() : inline_sources_;
        auto *dtypes = has_wide_scalars() ? overflow_->dtypes.data() : inline_dtypes_;
        std::fill_n(dtypes + start, count, dtype);
        for (int32_t i = 0; i < count; ++i)
            sources[start + i] = reinterpret_cast<uintptr_t>(values + i);
    }

    void clear_scalar_metadata(int32_t start, int32_t count) {
        ensure_scalars(start + count);
        std::fill_n((has_wide_scalars() ? overflow_->sources.data() : inline_sources_) + start, count, uintptr_t{0});
        std::fill_n((has_wide_scalars() ? overflow_->dtypes.data() : inline_dtypes_) + start, count, uint8_t{0});
    }

    void snapshot(ArgsDumpTaskMetadata &out, int32_t tensors, int32_t scalars, std::vector<uint64_t> *pool) const {
        const auto layout = args_dump_extension_layout(tensors, scalars);
        out.dump_arg_mask = inline_masks_.selected;
        out.dump_arg_flags = inline_masks_.ambiguous;
        if (layout.words == 0) {
            std::memcpy(out.scalar_dtypes, scalar_dtypes(), scalars);
            return;
        }
        always_assert(pool != nullptr);
        const size_t offset = pool->size();
        pool->resize(offset + layout.words);
        out.extension_offset = offset * sizeof(uint64_t);
        auto *selection = pool->data() + offset + layout.outputs;
        auto *ambiguity = selection + layout.masks;
        selection[0] = out.dump_arg_mask;
        ambiguity[0] = out.dump_arg_flags;
        if (overflow_) {
            for (size_t i = 0; i < overflow_->masks.size(); ++i) {
                selection[i + 1] = overflow_->masks[i].selected;
                ambiguity[i + 1] = overflow_->masks[i].ambiguous;
                out.dump_arg_mask |= selection[i + 1];
                out.dump_arg_flags |= ambiguity[i + 1];
            }
        }
        // The orchestration and Runtime may have different DFX settings.
        const size_t typed = has_wide_scalars() ? overflow_->dtypes.size() : CORE_MAX_SCALAR_ARGS;
        std::memcpy(ambiguity + layout.masks, scalar_dtypes(), std::min(typed, static_cast<size_t>(scalars)));
    }

private:
    struct Masks {
        uint64_t selected{};
        uint64_t ambiguous{};
    };

    struct Overflow {
        std::vector<Masks> masks;
        std::vector<uintptr_t> sources;
        std::vector<uint8_t> dtypes;
    };
    Overflow &overflow() {
        if (!overflow_) overflow_ = std::make_unique<Overflow>();
        return *overflow_;
    }
    bool has_wide_scalars() const { return overflow_ && !overflow_->sources.empty(); }

    static uint64_t bit(int32_t index) { return uint64_t{1} << (index % 64); }
    Masks &word(int32_t index) {
        const auto n = static_cast<size_t>(index / 64);
        if (n == 0) return inline_masks_;
        auto &words = overflow().masks;
        if (words.size() < n) words.resize(n);
        return words[n - 1];
    }

    void ensure_scalars(int32_t count) {
        if (count <= CORE_MAX_SCALAR_ARGS) return;
        auto &wide = overflow();
        if (static_cast<size_t>(count) <= wide.sources.size()) return;
        if (wide.sources.empty()) {
            wide.sources.assign(inline_sources_, inline_sources_ + CORE_MAX_SCALAR_ARGS);
            wide.dtypes.assign(inline_dtypes_, inline_dtypes_ + CORE_MAX_SCALAR_ARGS);
        }
        wide.sources.resize(count);
        wide.dtypes.resize(count);
    }

    Masks inline_masks_{};
    uintptr_t inline_sources_[CORE_MAX_SCALAR_ARGS]{};
    uint8_t inline_dtypes_[CORE_MAX_SCALAR_ARGS]{};
    std::unique_ptr<Overflow> overflow_;
};
