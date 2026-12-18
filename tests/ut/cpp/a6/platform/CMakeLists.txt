# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# CPU-only tests. No A6 device, simulator or cross-compiler required.
simpler_ut_common_includes(a6 host _platform)
simpler_ut_add_target(NAME test_a6_calendar_platform
    SOURCES test_calendar_platform.cpp ${SIMPLER_SRC}/a6/platform/onboard/aicpu/inner_platform_regs.cpp
    INCLUDES ${_platform}
    LABEL no_hardware)
