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

#include <cstdint>
#include <stdexcept>

namespace wse {
inline constexpr unsigned L2AddressBits = 48;
inline constexpr uint64_t L2AddressMask = (uint64_t{1} << L2AddressBits) - 1;
inline constexpr uint64_t global_address(uint32_t device, uint64_t l2_address) {
    if (device > UINT16_MAX || !l2_address || l2_address > L2AddressMask)
        throw std::out_of_range("invalid WSE global address");
    return (uint64_t{device} << L2AddressBits) | l2_address;
}
inline constexpr uint32_t global_device(uint64_t address) { return static_cast<uint32_t>(address >> L2AddressBits); }
inline constexpr uint64_t global_l2_address(uint64_t address) { return address & L2AddressMask; }

inline constexpr uint64_t checked_add_global_offset(uint64_t address, uint64_t offset) {
    if (!global_l2_address(address) || offset > L2AddressMask - global_l2_address(address))
        throw std::out_of_range("WSE global address offset crosses Device");
    return address + offset;
}
}  // namespace wse
