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

#include <gtest/gtest.h>

#include "callable_artifacts.h"

TEST(CallableArtifacts, RetainsExactCcuModuleBytes) {
    const std::vector<std::vector<uint8_t>> modules{{0x7f, 'E', 'L', 'F', 0}, {0, 1, 0, 2, 0}};
    const std::vector<ArgDirection> signature{ArgDirection::IN, ArgDirection::OUT};
    const auto bytes =
        make_chip_callable(signature.data(), signature.size(), "orch", "x", 1, nullptr, nullptr, 0, "", modules);

    const auto artifacts = RegisteredCallableArtifacts::capture(bytes.data(), bytes.size());

    EXPECT_EQ(artifacts.ccu_modules, modules);
    EXPECT_EQ(artifacts.signature, signature);
    const auto unsized = RegisteredCallableArtifacts::capture_unsized(bytes.data());
    EXPECT_EQ(unsized.ccu_modules, modules);
    EXPECT_EQ(unsized.signature, signature);
}

TEST(CallableArtifacts, RejectsTruncatedCallableBeforeRetainingModules) {
    const std::vector<std::vector<uint8_t>> modules{{1, 2, 3}};
    const auto bytes = make_chip_callable(nullptr, 0, "orch", "x", 1, nullptr, nullptr, 0, "", modules);

    EXPECT_THROW(RegisteredCallableArtifacts::capture(bytes.data(), bytes.size() - 1), std::invalid_argument);
}

TEST(CallableArtifacts, ValidatesHeaderBeforeUsingOffsets) {
    auto bytes = make_chip_callable(nullptr, 0, "orch", "x", 1, nullptr, nullptr, 0, "");
    bytes.insert(bytes.begin(), 0);
    EXPECT_THROW(RegisteredCallableArtifacts::capture(bytes.data() + 1, bytes.size() - 1), std::invalid_argument);
    EXPECT_THROW(RegisteredCallableArtifacts::capture_unsized(bytes.data() + 1), std::invalid_argument);

    bytes.erase(bytes.begin());
    auto *callable = reinterpret_cast<ChipCallable *>(bytes.data());
    callable->wire_version_and_flags_ = CHIP_CALLABLE_WIRE_VERSION - 1;
    EXPECT_THROW(RegisteredCallableArtifacts::capture_unsized(bytes.data()), std::invalid_argument);
}
