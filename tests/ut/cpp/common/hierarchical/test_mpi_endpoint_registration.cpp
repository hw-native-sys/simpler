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

#include "mpi_direct_transport.h"
#include "ring.h"
#include "remote_wire.h"
#include "worker_manager.h"

namespace {

class RegistrationEndpoint final : public WorkerEndpoint {
public:
    RegistrationEndpoint(int id, bool sub) {
        caps_.worker_id = id;
        caps_.kind = sub ? WorkerEndpointKind::REMOTE_SUB : WorkerEndpointKind::REMOTE_L2;
    }
    const WorkerEndpointCaps &caps() const override { return caps_; }

private:
    WorkerEndpointCaps caps_;
};

TEST(MpiEndpointRegistration, RouteIdsAreStableAcrossTheTwoLogicalChildPools) {
    Ring ring;
    ring.init(65536);
    WorkerManager manager;
    manager.add_next_level_endpoint(std::make_unique<RegistrationEndpoint>(0, false));
    manager.add_sub_endpoint(std::make_unique<RegistrationEndpoint>(0, true));
    manager.start(&ring, [](WorkerCompletion) {}, {});
    ASSERT_NE(manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 0), nullptr);
    ASSERT_NE(manager.get_worker_by_id(WorkerType::SUB, 0), nullptr);
    EXPECT_NE(manager.get_worker_by_id(WorkerType::SUB, 0), manager.get_worker_by_id(WorkerType::NEXT_LEVEL, 0));
    manager.stop();
    ring.shutdown();
}

TEST(MpiEndpointRegistration, InvalidSubRegistrationInstallsNoEndpoint) {
    WorkerManager manager;
    EXPECT_THROW(manager.add_sub_endpoint(nullptr), std::invalid_argument);
    EXPECT_THROW(manager.add_sub_endpoint(std::make_unique<RegistrationEndpoint>(0, false)), std::invalid_argument);
    EXPECT_THROW(manager.add_sub_endpoint(std::make_unique<RegistrationEndpoint>(-1, true)), std::invalid_argument);
    EXPECT_NO_THROW(manager.add_sub_endpoint(std::make_unique<RegistrationEndpoint>(0, true)));
    EXPECT_THROW(manager.add_sub_endpoint(std::make_unique<RegistrationEndpoint>(0, true)), std::invalid_argument);
}

TEST(MpiEndpointRegistration, HelloMustProveAPositiveGrantWithinNativeDepth) {
    remote_l3::HelloPayload hello;
    hello.process_id = 1234;
    hello.session_id = 42;
    hello.worker_id = 0;
    hello.ready_state = remote_l3::ReadyState::READY;
    hello.comm_profile = "sim";
    hello.pipeline_depth = 3;
    for (uint32_t grant : {1u, 3u, 0u, 4u}) {
        hello.resource_sets = grant;
        if (!grant || grant > hello.pipeline_depth) {
            EXPECT_THROW(remote_l3::encode_hello(hello), std::exception);
            hello.resource_sets = 1;
            auto bytes = remote_l3::encode_hello(hello);
            // The final fields are the little-endian grant and process identifier.
            bytes[bytes.size() - 8] = static_cast<uint8_t>(grant);
            EXPECT_THROW(remote_l3::decode_hello(bytes.data(), bytes.size()), std::exception);
        } else {
            const auto bytes = remote_l3::encode_hello(hello);
            EXPECT_EQ(remote_l3::decode_hello(bytes.data(), bytes.size()).resource_sets, grant);
        }
    }
}

}  // namespace
