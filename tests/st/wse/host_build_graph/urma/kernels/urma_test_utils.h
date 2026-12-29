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

#include "wse/urma.h"
#include <stdexcept>

namespace urma_test {
inline void complete(const int64_t *args, wse::UrmaEvent event) {
    wse::urma_wait(args, event);
    if (!wse::urma_test(args, event)) throw std::runtime_error("URMA event incomplete after wait");
    wse::urma_release(args, event);
}
}  // namespace urma_test
