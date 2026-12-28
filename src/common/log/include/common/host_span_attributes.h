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

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace simpler::host_trace {

struct Hex {
    uint64_t value;
};

// Append literals and numbers directly into the record's bounded attribute field.
// Inlining lets the compiler fold literal field lengths and numeric bases.
// On overflow no partial key or value is visible to the trace reader.
template <size_t N, class... Parts>
__attribute__((always_inline)) inline bool format_attributes(char (&out)[N], Parts... parts) noexcept {
    char *cursor = out;
    char *const end = out + N - 1;
    auto text = [&](std::string_view s) __attribute__((always_inline)) {
        if (s.empty()) return true;
        if (s.size() > static_cast<size_t>(end - cursor)) return false;
        std::memcpy(cursor, s.data(), s.size());
        cursor += s.size();
        return true;
    };
    auto number = [&](auto value, int base) __attribute__((always_inline)) {
        const auto result = std::to_chars(cursor, end, value, base);
        cursor = result.ptr;
        return result.ec == std::errc{};
    };
    auto append = [&](auto part) __attribute__((always_inline)) {
        using T = decltype(part);
        if constexpr (std::is_integral_v<T>) {
            return number(+part, 10);
        } else if constexpr (std::is_same_v<T, Hex>) {
            return number(part.value, 16);
        } else if constexpr (std::is_convertible_v<T, std::string_view> && !std::is_null_pointer_v<T>) {
            return text(part);
        } else {
            const void *pointer = part;
            if (pointer != nullptr) return text("0x") && number(reinterpret_cast<uintptr_t>(pointer), 16);
            // The spelling of a null %p differs between libc implementations.
            const int n = std::snprintf(cursor, end - cursor + 1, "%p", pointer);
            if (n < 0 || n > end - cursor) return false;
            cursor += n;
            return true;
        }
    };
    const bool ok = (append(parts) && ...);
    *(ok ? cursor : out) = '\0';
    return ok;
}

}  // namespace simpler::host_trace
