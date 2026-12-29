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
#include "descriptor_table.h"
#include "ordinary_boundary_access.h"
#include <cassert>
#include <cstddef>
#include <stdexcept>

namespace {
struct Image {
    WseGraphDescriptor descriptor{};
    WseBoundaryView view{0x1000, 32, 32, {}, {}, 0, WseBoundaryRead | WseBoundaryWrite};
    WsePoolPlan pool{0, 0x2000, 32, 0, 0};
};

template <class Check>
void expect_invalid_table(Check check) {
    bool rejected = false;
    try {
        check();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}

void expect_rejection(const WseGraphDescriptor &descriptor) {
    expect_invalid_table([&] {
        (void)wse::ordinary_access(descriptor);
    });
}
}  // namespace

int main() {
    Image image;
    auto &d = image.descriptor;
    d.descriptor_bytes = sizeof(image);
    assert(wse::descriptor_table<WseBoundaryView>(d, 0, 0) == nullptr);
    assert(wse::descriptor_table<WseBoundaryView>(d, offsetof(Image, view), 1) == &image.view);
    assert(wse::descriptor_table<WsePoolPlan>(d, offsetof(Image, pool), 1) == &image.pool);

    // The scalar region packs uint64_t values followed by int32_t parameter IDs.
    constexpr uint64_t stride = sizeof(uint64_t) + sizeof(int32_t);
    constexpr uint64_t offset = sizeof(Image) - 2 * stride;
    assert(
        wse::descriptor_region(d, offset, 2, stride, alignof(uint64_t)) ==
        reinterpret_cast<const std::byte *>(&image) + offset
    );
    expect_invalid_table([&] {
        (void)wse::descriptor_region(d, offset, 3, stride, alignof(uint64_t));
    });
    expect_invalid_table([&] {
        (void)wse::descriptor_region(d, offset, 1, 0, alignof(uint64_t));
    });
    expect_invalid_table([&] {
        (void)wse::descriptor_region(d, offset, 1, stride, 0);
    });

    d.boundary_count = 1;
    d.boundary_offset = offsetof(Image, view);
    d.pool_count = 1;
    d.pool_offset = offsetof(Image, pool);
    auto access = wse::ordinary_access(d);
    access(0x1000, 1, 32, 0, false, false, false);
    access(0x1000, 1, 32, 0, true, false, false);

    // A zero count can use either the absent sentinel or a valid image offset,
    // including one-past-end. It cannot bypass the same bounds checks.
    d.boundary_count = d.pool_count = 0;
    d.boundary_offset = d.pool_offset = 0;
    (void)wse::ordinary_access(d);
    d.boundary_offset = d.pool_offset = sizeof(image);
    (void)wse::ordinary_access(d);

    d.boundary_offset = sizeof(WseGraphDescriptor) - alignof(WseBoundaryView);
    expect_rejection(d);
    d.boundary_offset = offsetof(Image, view) + 1;
    expect_rejection(d);
    d.boundary_offset = sizeof(image) + alignof(WseBoundaryView);
    expect_rejection(d);
    d.boundary_offset = 0;
    d.pool_offset = sizeof(image) + alignof(WsePoolPlan);
    expect_rejection(d);

    d.pool_offset = 0;
    d.boundary_count = 1;
    d.boundary_offset = sizeof(image);
    expect_rejection(d);
    d.boundary_offset = offsetof(Image, view);
    d.boundary_count = UINT64_MAX;
    expect_rejection(d);
}
