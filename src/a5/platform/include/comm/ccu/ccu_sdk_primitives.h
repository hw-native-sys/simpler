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

#include "hcomm/ccu/ccu_primitives.hpp"

// CANN 9.3 SDKs define the primitives in one of these namespaces.
namespace AscendC::ccu {}
namespace hcomm::ccu {}

namespace simpler::ccu::primitives {
using namespace ::AscendC::ccu;
using namespace ::hcomm::ccu;
}  // namespace simpler::ccu::primitives
