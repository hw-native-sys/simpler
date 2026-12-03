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
#include <arpa/inet.h>
#include <string>

namespace rdma_fixture {
inline bool fail_discovery = false;
inline int bootstrap_devices = 0;
}  // namespace rdma_fixture

struct rdev {
    uint32_t phyId = 0;
    int family = 0;
    union {
        in_addr addr;
        in6_addr addr6;
    } localIp{};
};

namespace pto::comm::rdma::in_die {
inline bool ParseAddress(const std::string &text, rdev &address) {
    address.family = AF_INET;
    if (inet_pton(AF_INET, text.c_str(), &address.localIp.addr) == 1) return true;
    address.family = AF_INET6;
    return inet_pton(AF_INET6, text.c_str(), &address.localIp.addr6) == 1;
}
struct Device {
    rdev address;
};
inline Device *AcquireDevice(rdev address) {
    if (rdma_fixture::fail_discovery || !ParseAddress("192.0.2.1", address)) return nullptr;
    ++rdma_fixture::bootstrap_devices;
    return new Device{address};
}
inline bool ReleaseDevice(Device *&device) {
    if (device != nullptr) {
        delete device;
        device = nullptr;
        --rdma_fixture::bootstrap_devices;
    }
    return true;
}
}  // namespace pto::comm::rdma::in_die
