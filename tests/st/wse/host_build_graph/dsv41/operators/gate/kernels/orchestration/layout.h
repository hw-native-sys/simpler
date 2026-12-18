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
#include <initializer_list>
#include <cstdint>
namespace dsv41::gate {
enum Field : unsigned {
    X,
    SelectionField,
    Scores,
    Scratch,
    XFull,
    Table,
    Count,
    Map,
    PairField,
    InputQ,
    InputS,
    FieldCount
};
struct Layout {
    uint64_t offset[FieldCount]{}, size[FieldCount]{}, directories[4]{}, bytes;
    explicit Layout(unsigned cap) {
        uint64_t cursor = 0;
        auto reserve = [&](uint64_t count) {
            cursor = (cursor + 511) / 512 * 512;
            auto result = cursor;
            cursor += count;
            return result;
        };
        auto field = [&](Field name, uint64_t bytes) {
            size[name] = bytes;
            offset[name] = reserve(bytes);
        };
        field(X, 8 * 64 * 2);
        field(SelectionField, 48);
        field(Scores, 8 * 384 * 4);
        field(Scratch, 8192);
        field(XFull, 8 * 5120 * 2);
        field(Table, 8 * 48);
        field(Count, 8);
        field(Map, cap * 8);
        field(PairField, cap * 8);
        field(InputQ, cap * 5120);
        field(InputS, cap * 160);
        directories[0] = reserve(80 * 40);
        directories[1] = reserve(91 * 40);
        directories[2] = reserve(91 * 40);
        directories[3] = reserve(120 * 40);
        bytes = (cursor + 511) / 512 * 512;
    }
};
struct Blob {
    uint64_t weight = 0, bias = 5120 * 384 * 2, external_q = bias + 384 * 4, external_s, routes, x, bytes;
    Blob(unsigned cap, unsigned external) :
        external_s(external_q + uint64_t(external) * 8 * 5120),
        routes(external_s + uint64_t(external) * 8 * 160),
        x(routes + uint64_t(4) * cap * 8),
        bytes(x + 8 * 5120 * 2) {}
};
}  // namespace dsv41::gate
