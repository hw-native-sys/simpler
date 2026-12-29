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

#include <cstdio>
#include <gtest/gtest.h>

#include "common/host_span_attributes.h"

TEST(HostSpanAttributes, PreservesTraceNumbersAndPointerSpelling) {
    char attrs[192];
    char expected[sizeof(attrs)];
    void *event = &attrs;
    void *empty = nullptr;
    std::snprintf(
        expected, sizeof(expected), "e=%p s=%p gen=%llu c=1 rc=-2147483648 hp=cff", event, empty,
        static_cast<unsigned long long>(UINT64_MAX)
    );
    ASSERT_TRUE(
        simpler::host_trace::format_attributes(
            attrs, "e=", event, " s=", nullptr, " gen=", UINT64_MAX, " c=", true, " rc=", INT32_MIN, " hp=c",
            simpler::host_trace::Hex{255}
        )
    );
    EXPECT_STREQ(attrs, expected);
}

TEST(HostSpanAttributes, ReservesTerminatorAndRejectsPartialFields) {
    char attrs[5];
    EXPECT_TRUE(simpler::host_trace::format_attributes(attrs, "e=", 42));
    EXPECT_STREQ(attrs, "e=42");
    EXPECT_FALSE(simpler::host_trace::format_attributes(attrs, "e=", 123));
    EXPECT_STREQ(attrs, "");
    EXPECT_FALSE(simpler::host_trace::format_attributes(attrs, "e=", 42, " "));
    EXPECT_STREQ(attrs, "");
}
