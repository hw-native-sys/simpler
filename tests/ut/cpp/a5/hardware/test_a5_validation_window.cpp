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

#include <acl/acl.h>
#include <runtime/rt.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include "host/scheduler_notification_address.h"
#include "support/validation_window.h"

namespace {
using namespace simpler::percounter;

struct Counter {
    aclrtCntNotify handle{};
    rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, 0};
    uint64_t address{};
    bool mapped{};
};

class ValidationWindow : public testing::Test {
protected:
    void SetUp() override {
        const char *resource = std::getenv("CTEST_RESOURCE_GROUP_0_NPUS");
        ASSERT_NE(resource, nullptr);
        int device = -1;
        ASSERT_EQ(std::sscanf(resource, "id:%d", &device), 1);
        ASSERT_GE(device, 0);
        ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
        initialized = true;
        ASSERT_EQ(aclrtCreateContext(&context, device), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
        std::ifstream file(VALIDATION_WINDOW_ELF, std::ios::binary);
        ASSERT_TRUE(file);
        elf.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        ASSERT_FALSE(elf.empty());
        rtDevBinary_t descriptor{};
        descriptor.magic = RT_DEV_BINARY_MAGIC_ELF;
        descriptor.data = elf.data();
        descriptor.length = elf.size();
        ASSERT_EQ(rtRegisterAllKernel(&descriptor, &binary), RT_ERROR_NONE);

        size_t space = sizeof(WindowImage) + alignof(WindowImage) - 1;
        ASSERT_EQ(aclrtMalloc(&allocation, space, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        image = allocation;
        ASSERT_NE(std::align(alignof(WindowImage), sizeof(WindowImage), image, space), nullptr);
        for (auto &slot : counters) {
            ASSERT_EQ(aclrtCntNotifyCreate(&slot.handle, 0), ACL_SUCCESS);
            ASSERT_EQ(aclrtCntNotifyGetId(slot.handle, &slot.mapping.resId), ACL_SUCCESS);
            uint32_t bytes = 0;
            rtDevResAddrInfo out{&slot.address, &bytes};
            ASSERT_EQ(rtGetDevResAddress(&slot.mapping, &out), 0);
            slot.mapped = true;
            ASSERT_GE(bytes, sizeof(uint32_t));
            ASSERT_NE(a5_soc_sram_add_address(slot.address), 0U);
        }
    }

    void TearDown() override {
        if (!initialized || in_flight) return;  // Retain borrows on a real stream fault.
        for (auto &slot : counters) {
            if (slot.mapped) ASSERT_EQ(rtReleaseDevResAddress(&slot.mapping), 0);
            if (slot.handle) EXPECT_EQ(aclrtCntNotifyDestroy(slot.handle), ACL_SUCCESS);
        }
        if (allocation) EXPECT_EQ(aclrtFree(allocation), ACL_SUCCESS);
        if (stream) EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
        if (context) EXPECT_EQ(aclrtDestroyContext(context), ACL_SUCCESS);
        EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
    }

    void launch(WindowImage &run) {
        ASSERT_EQ(aclrtMemcpy(image, sizeof(run), &run, sizeof(run), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        rtArgsEx_t args{};
        args.args = &image;
        args.argsSize = sizeof(image);
        rtTaskCfgInfo_t cfg{};
        cfg.schemMode = RT_SCHEM_MODE_BATCH;
        in_flight = true;
        for (auto &slot : counters)
            ASSERT_EQ(aclrtCntNotifyReset(slot.handle, stream), ACL_SUCCESS);
        ASSERT_EQ(rtKernelLaunchWithHandleV2(binary, 0, 1, &args, nullptr, stream, &cfg), RT_ERROR_NONE);
        // The lane reports an ordinary validation failure. The enclosing test kernel
        // returns normally, so all three records can be read even in the failing case.
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS) << aclGetRecentErrMsg();
        in_flight = false;
        ASSERT_EQ(aclrtMemcpy(&run, sizeof(run), image, sizeof(run), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    }

    aclrtContext context{};
    aclrtStream stream{};
    std::vector<char> elf;
    void *binary{};
    void *allocation{};
    void *image{};
    Counter counters[3]{};
    bool initialized{};
    bool in_flight{};
};

TEST_F(ValidationWindow, OnlyNonterminalFullMixExitPreventsStaging) {
    for (uint32_t exit_row : {0U, 1U}) {
        SCOPED_TRACE(exit_row);
        WindowImage run{};
        run.control.image_bytes = sizeof(run);
        run.control.task_count = 2;
        run.control.calendar_offset = offsetof(WindowImage, calendar);
        auto &calendar = run.calendar;
        calendar.header.source_bytes = calendar.header.execution_bytes = sizeof(calendar);
        calendar.header.worker_count = std::size(calendar.lanes);
        calendar.header.lanes_offset = offsetof(LaunchCalendar, lanes);
        calendar.header.barrier_kinds_offset = offsetof(LaunchCalendar, barrier);
        calendar.header.barrier_count = 1;
        calendar.barrier = CalendarBarrierKind::Mix;
        for (auto &lane : calendar.lanes) {
            lane.rows_offset = offsetof(LaunchCalendar, rows);
            lane.row_count = lane.business_end = std::size(calendar.rows);
            lane.dispatch_replica_stride = sizeof(calendar.replicas[0]);
        }
        for (uint32_t i = 0; i < std::size(calendar.rows); ++i) {
            auto &row = calendar.rows[i];
            row.flags = CALENDAR_EXEC_WINDOW | CALENDAR_EXEC_ZERO_MIX_DELTA;
            row.block_count = PLATFORM_NUM_DIES;
            row.dispatch_and_barriers = offsetof(LaunchCalendar, replicas) + i * sizeof(CalendarDispatch);
        }
        calendar.rows[exit_row].dispatch_and_barriers |= 1U << CALENDAR_BARRIER_EXIT_SHIFT;
        run.staged = UINT32_MAX;
        ASSERT_NO_FATAL_FAILURE(launch(run));
        EXPECT_EQ(run.staged, exit_row == 1);
    }
}

TEST_F(ValidationWindow, FailedMiddleCallWithholdsDoneAndStopsBeforeConsumer) {
    for (bool fail : {false, true}) {
        SCOPED_TRACE(fail);
        WindowImage run{};
        run.control.image_bytes = sizeof(run);
        run.control.task_count = 8;
        run.control.async_groups_offset = offsetof(WindowImage, group);
        run.control.async_entries_offset = offsetof(WindowImage, entries);
        run.values[0] = fail ? 1073741824 : 42;
        run.payload[1].args[2] = 129280;
        for (uint32_t i = 0; i < 3; ++i) {
            run.rows[i].dispatch_and_barriers = offsetof(WindowImage, dispatch) + i * sizeof(CalendarDispatch);
            run.rows[i].flags = CALENDAR_EXEC_ZERO_MIX_DELTA;
            run.rows[i].block_index = i + 1;
            run.rows[i].block_count = 4;
            run.dispatch[i].profile_task_id = 5 + i;
            run.dispatch[i].kernel_id = 218 + i;
            run.counter[i] = counters[i].address;
            run.dispatch[i].done_add_cmd = a5_soc_sram_add_address(run.counter[i]);
        }
        ASSERT_NO_FATAL_FAILURE(launch(run));
        ASSERT_EQ(run.bound, 3U);
        EXPECT_EQ(run.completed, !fail);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(run.entered[i], !fail || i < 2) << i;
            EXPECT_EQ(run.done[i], !fail || i == 0) << i;
        }
        EXPECT_EQ(run.control.lane_error, fail ? 106U : 0U);
        EXPECT_EQ(run.values[3], fail ? 0 : 42);
        if (fail) {
            const auto &error = run.control.kernel_failure;
            EXPECT_EQ(run.control.lane_error_task, 7U);
            EXPECT_EQ(error.code, 106);
            EXPECT_EQ(error.task, 6U);
            EXPECT_EQ(error.func, 219);
            EXPECT_EQ(error.block, 2);
            EXPECT_EQ(error.arg_index, 1);
            EXPECT_EQ(error.value, 1073741824);
            EXPECT_EQ(error.lower, 0);
            EXPECT_EQ(error.upper, 129280);
        }
    }
}
}  // namespace
