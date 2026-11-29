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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace wse::temporary {
enum class Layout : uint32_t { ROW_MAJOR, COLUMN_MAJOR };
template <size_t Rows, size_t Cols, Layout Order = Layout::ROW_MAJOR>
struct Tile {
    static_assert(Rows > 0 && Rows <= 32 && Cols > 0 && Cols <= 32, "temporary WSE tiles require dimensions in [1,32]");
    static constexpr size_t rows = Rows;
    static constexpr size_t cols = Cols;
    static constexpr Layout layout = Order;
    std::array<float, Rows * Cols> values{};
    float &at(size_t r, size_t c) { return values[Order == Layout::ROW_MAJOR ? r * Cols + c : c * Rows + r]; }
    float at(size_t r, size_t c) const { return values[Order == Layout::ROW_MAJOR ? r * Cols + c : c * Rows + r]; }
};
struct TensorView {
    float *data;
    size_t elements;
    size_t rows;
    size_t cols;
    size_t row_stride;
    size_t col_stride;
    void validate(size_t required_rows, size_t required_cols) const {
        if (!data || !required_rows || !required_cols || rows < required_rows || cols < required_cols || !row_stride ||
            !col_stride)
            throw std::invalid_argument("invalid WSE tensor view");
        const auto limit = std::numeric_limits<size_t>::max();
        if (required_rows - 1 > limit / row_stride || required_cols - 1 > limit / col_stride)
            throw std::out_of_range("WSE tensor stride overflow");
        const auto r = (required_rows - 1) * row_stride, c = (required_cols - 1) * col_stride;
        if (r > limit - c || r + c >= elements) throw std::out_of_range("WSE tensor access exceeds view");
    }
};
template <typename T>
void TLOAD(T &dst, const TensorView &src) {
    src.validate(T::rows, T::cols);
    for (size_t r = 0; r < T::rows; ++r)
        for (size_t c = 0; c < T::cols; ++c)
            dst.at(r, c) = src.data[r * src.row_stride + c * src.col_stride];
}
template <typename T>
void TSTORE(const TensorView &dst, const T &src) {
    dst.validate(T::rows, T::cols);
    for (size_t r = 0; r < T::rows; ++r)
        for (size_t c = 0; c < T::cols; ++c)
            dst.data[r * dst.row_stride + c * dst.col_stride] = src.at(r, c);
}
template <typename C, typename A, typename B>
void TMATMUL(C &dst, const A &a, const B &b) {
    static_assert(A::cols == B::rows && C::rows == A::rows && C::cols == B::cols);
    C result;
    for (size_t r = 0; r < C::rows; ++r)
        for (size_t c = 0; c < C::cols; ++c) {
            float sum = 0;
            for (size_t k = 0; k < A::cols; ++k)
                sum += a.at(r, k) * b.at(k, c);
            result.at(r, c) = sum;
        }
    dst = result;
}
template <typename C, typename A, typename B>
void TMATMUL_ACC(C &dst, const C &initial, const A &a, const B &b) {
    static_assert(A::cols == B::rows && C::rows == A::rows && C::cols == B::cols);
    C result = initial;
    for (size_t r = 0; r < C::rows; ++r)
        for (size_t c = 0; c < C::cols; ++c)
            for (size_t k = 0; k < A::cols; ++k)
                result.at(r, c) += a.at(r, k) * b.at(k, c);
    dst = result;
}
template <typename D, typename S>
void TRELU(D &dst, const S &src) {
    static_assert(D::rows == S::rows && D::cols == S::cols);
    for (size_t r = 0; r < D::rows; ++r)
        for (size_t c = 0; c < D::cols; ++c) {
            const float v = src.at(r, c);
            dst.at(r, c) = v < 0 ? 0 : v;
        }
}

}  // namespace wse::temporary
