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
#include "ascend_hal.h"
constexpr unsigned int DSMI_MAIN_CMD_SOC_INFO = 0;
extern "C" int dsmi_get_device_info(unsigned int, unsigned int, unsigned int, void *, unsigned int *);
namespace pto::driver {
inline constexpr int32_t kCpuTopoHalInfoType = 59;
inline constexpr unsigned int kCpuTopoDsmiSubcommand = 2;
inline constexpr unsigned int kCpuTopoCapacity = 64;
struct SingleCpuTopology {
    unsigned long long cpu_mask;
    unsigned char cpu_id, is_share, phy_cpu_id, hyperthread_id;
};
struct CpuTopology {
    unsigned int total_nums;
    SingleCpuTopology single_cpu_topo_info[kCpuTopoCapacity];
};
}  // namespace pto::driver
