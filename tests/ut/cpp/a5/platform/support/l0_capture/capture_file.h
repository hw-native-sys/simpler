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

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

struct CoreSwimlaneCaptureFile {
    uint64_t payload_size{0};
    std::string metadata;
    std::string payload;
};

inline CoreSwimlaneCaptureFile
read_core_swimlane_capture(const std::filesystem::path &path, bool read_payload = false) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    std::array<char, 16> trailer{};
    const auto trailer_size = static_cast<std::streamoff>(trailer.size());
    if (size < trailer_size || !file.seekg(size - trailer_size).read(trailer.data(), trailer_size) ||
        std::string_view(trailer.data() + 8, 8) != "CSWIM001") {
        ADD_FAILURE() << "Missing or invalid Core Swimlane trailer in " << path;
        return {};
    }
    uint64_t metadata_size = 0;
    for (size_t i = 0; i < 8; ++i) {
        metadata_size |= static_cast<uint64_t>(static_cast<uint8_t>(trailer[i])) << (i * 8);
    }
    const auto content_size = static_cast<uint64_t>(size - trailer_size);
    if (metadata_size == 0 || metadata_size > content_size) {
        ADD_FAILURE() << "Invalid Core Swimlane metadata size in " << path;
        return {};
    }
    CoreSwimlaneCaptureFile capture;
    capture.payload_size = content_size - metadata_size;
    capture.metadata.resize(metadata_size);
    if (!file.seekg(capture.payload_size).read(capture.metadata.data(), metadata_size)) {
        ADD_FAILURE() << "Could not read Core Swimlane metadata from " << path;
        return {};
    }
    if (read_payload) {
        capture.payload.resize(capture.payload_size);
        if (!file.seekg(0).read(capture.payload.data(), capture.payload_size)) {
            ADD_FAILURE() << "Could not read Core Swimlane samples from " << path;
            return {};
        }
    }
    return capture;
}
