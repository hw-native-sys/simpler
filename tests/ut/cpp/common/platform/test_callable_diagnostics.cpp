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

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chip_callable_layout.h"
#include "host/callable_diagnostics.h"

namespace {

class CallableDiagnosticsTest : public ::testing::Test {
protected:
    void SetUp() override {
        logger_.set_level(simpler::log::LogLevel::TIMING);
        ASSERT_TRUE(logger_.flush(1000));
        testing::internal::CaptureStderr();
    }
    void TearDown() override {
        if (!collected_) {
            logger_.flush(1000);
            testing::internal::GetCapturedStderr();
        }
        logger_.set_level(simpler::log::LogLevel::NUL);
    }
    std::string collect() {
        EXPECT_TRUE(logger_.flush(1000));
        collected_ = true;
        return testing::internal::GetCapturedStderr();
    }
    static std::vector<uint8_t> callable() {
        const uint8_t first[] = {1, 2, 3, 4};
        const uint8_t second[124] = {5, 6, 7, 8};
        const std::vector<ArgDirection> directions(33, ArgDirection::IN);
        std::vector<uint8_t> children[] = {
            make_core_callable(directions.data(), directions.size(), first, sizeof(first), 256),
            make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, second, sizeof(second), 4),
        };
        const int32_t ids[] = {17, 3};
        const uint8_t orch[] = {0x7f, 'E', 'L', 'F'};
        return make_chip_callable(nullptr, 0, "orch", orch, sizeof(orch), ids, children, 2, "");
    }
    HostLogger &logger_ = HostLogger::get_instance();
    bool collected_{false};
};

TEST_F(CallableDiagnosticsTest, DefaultTimingReportsImagePlacementAndChildLayout) {
    auto caller = callable();
    const auto original = caller;
    const auto *source = reinterpret_cast<const ChipCallable *>(caller.data());
    auto image_bytes = caller;
    const auto layout = compute_chip_callable_layout(source);
    constexpr uint64_t kAllocBase = 0x100040;
    constexpr uint64_t kChipDev = 0x100100;
    patch_chip_callable_scratch_for_device(source, layout, kChipDev, image_bytes.data());
    auto &image = *reinterpret_cast<ChipCallable *>(image_bytes.data());

    const auto alloc = compute_aligned_chip_callable_alloc(image_bytes.size(), layout.max_code_align);
    log_callable_image(
        4, &image, 0x1234, {kAllocBase, kChipDev, alloc.alloc_bytes, image_bytes.size(), alloc.block_align}, image
    );
    const auto output = collect();
    EXPECT_NE(output.find("[TIMING] log_callable_image: Callable image: device=4"), std::string::npos);
    EXPECT_NE(
        output.find("chip_hash=0x1234 chip_dev=0x100100 alloc_base=0x100040 alignment_shift=192 block_align=256"),
        std::string::npos
    );
    EXPECT_NE(
        output.find(
            "alloc_bytes=18667 upload_bytes=18412 header_bytes=16560 signature_bytes=1536 "
            "orchestration_bytes=4 children=2"
        ),
        std::string::npos
    );
    EXPECT_NE(
        output.find(
            "func_id=17 child_offset=18112 child_padding=12 text_offset=18176 text_align=256 "
            "code_begin=0x104800 code_end_exclusive=0x104804 code_bytes=4 code_fnv1a64=0xbe7a5e775165785d"
        ),
        std::string::npos
    );
    EXPECT_NE(
        output.find(
            "func_id=3 child_offset=18224 child_padding=11 text_offset=18288 text_align=16 "
            "code_begin=0x104870 code_end_exclusive=0x1048ec code_bytes=124"
        ),
        std::string::npos
    );
    EXPECT_EQ(caller, original);
}

TEST_F(CallableDiagnosticsTest, CodeFingerprintChangesWithBytesAtTheSameAddress) {
    auto bytes = callable();
    auto &image = *reinterpret_cast<ChipCallable *>(bytes.data());
    const_cast<CoreCallable &>(image.child(0)).set_resolved_addr(0x200000);
    log_callable_image(0, &image, 0x1234, {0x100000, 0x100000, bytes.size(), bytes.size(), 256}, image);
    auto *code = static_cast<uint8_t *>(const_cast<void *>(image.child(0).binary_data()));
    code[0] ^= 0xff;
    log_callable_image(0, &image, 0x1234, {0x100000, 0x100000, bytes.size(), bytes.size(), 256}, image);
    const auto output = collect();
    EXPECT_NE(output.find("alloc_base=0x100000 alignment_shift=0"), std::string::npos);
    const auto first = output.find("func_id=17");
    ASSERT_NE(first, std::string::npos);
    const auto second = output.find("func_id=17", first + 1);
    ASSERT_NE(second, std::string::npos);
    const auto hash_at = [&](size_t start) {
        const auto at = output.find("code_fnv1a64=", start);
        return output.substr(at, output.find('\n', at) - at);
    };
    EXPECT_NE(hash_at(first), hash_at(second));
}

TEST_F(CallableDiagnosticsTest, ExplicitWarningThresholdSuppressesPublicationRecords) {
    auto bytes = callable();
    logger_.set_level(simpler::log::LogLevel::WARN);
    log_callable_image(
        0, bytes.data(), 1, {0x100000, 0x100000, bytes.size(), bytes.size(), 256},
        *reinterpret_cast<const ChipCallable *>(bytes.data())
    );
    EXPECT_EQ(collect(), "");
}

}  // namespace
