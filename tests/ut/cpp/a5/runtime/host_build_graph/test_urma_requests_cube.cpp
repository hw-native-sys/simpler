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

#include "inner_kernel.h"
#include "runtime_types.h"
#include "../urma_queue_fixture.h"
#include "../urma_request_fixture.h"
#include "backend/urma/urma_completion_kernel.h"

TEST(HbgUrmaCubeRequest, RejectsNativeRequestWithoutBuildingOrPosting) {
    struct Image {
        simpler::percounter::PercounterControl control{};
        UrmaRunBinding binding{};
        pto2::resident::AsyncGroupData group{};
        alignas(128) DeferredCompletionEntry entries[2]{};
    } image;
    simpler::test::UrmaQueueFixture queues;
    const CommWorkspace domain{queues.addr(), queues.workspace_size()};
    UrmaRowOwner owners[simpler::test::kRows]{};
    image.binding = {domain.addr, domain.size, reinterpret_cast<uint64_t>(owners), 0, 4, 2, 2};
    image.control.image_bytes = sizeof(image);
    image.control.urma = {offsetof(Image, binding), 1};
    image.group.generation = 1;
    image.group.capacity = 1;
    image.group.entries_offset = offsetof(Image, entries);
    image.group.entries_bytes = sizeof(image.entries);
    queues.info.gatherRuntimeBase = queues.addr();
    queues.info.gatherRuntimeStride = 128;
    AsyncCtx ctx{};
    ctx.resident_enabled = 1;
    ctx.resident = {reinterpret_cast<uint8_t *>(&image), sizeof(image), 1, offsetof(Image, group), 0};
    ASSERT_TRUE(async_ctx_is_deferred(ctx));

    PostScript script{};
    active_script = &script;
    using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
    using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
    using Tensor = pto::GlobalTensor<uint8_t, Shape, Stride>;
    const Shape shape(1, 1, 1, 1, 16);
    const Stride stride(16, 16, 16, 16, 1);
    const Tensor dst({0x10000}, shape, stride), src({0x20000}, shape, stride);
    EXPECT_FALSE(send_request_entry(ctx, UrmaTget(dst, src, domain, 1)));
    active_script = nullptr;
    EXPECT_EQ(script.session_builds, 0u);
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(image.group.count, 0u);
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}
