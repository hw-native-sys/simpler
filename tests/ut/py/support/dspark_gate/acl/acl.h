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

// Only the Host prepare entry is exercised. No device call may be linked
// into the probe; unused launch and communicator functions are discarded.
#include <cstdint>
using aclrtStream = void *;
using aclrtContext = void *;
using aclrtBinHandle = void *;
using aclrtFuncHandle = void *;
using aclrtStreamStatus = int;
enum {
    ACL_STREAM_STATUS_COMPLETE,
    ACL_MEMCPY_DEVICE_TO_HOST,
    ACL_MEMCPY_HOST_TO_DEVICE,
    ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE,
    ACL_RT_ENGINE_TYPE_AIV
};
struct aclrtLaunchKernelAttr {
    int id;
    struct {
        int engineType;
    } value;
};
struct aclrtLaunchKernelCfg {
    aclrtLaunchKernelAttr *attrs;
    int count;
};
int aclrtGetCurrentContext(...);
int aclrtGetDevice(...);
int aclrtSetCurrentContext(...);
int aclrtCreateStream(...);
int aclrtMemcpy(...);
int aclrtMemset(...);
int aclrtBinaryLoadFromFile(...);
int aclrtBinaryGetFunction(...);
int aclrtStreamQuery(...);
int aclrtLaunchKernelWithHostArgs(...);
int aclrtSynchronizeStreamWithTimeout(...);
int aclrtBinaryUnLoad(...);
int aclrtDestroyStream(...);
