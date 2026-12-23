# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from .....common.deployment import OPERATOR_WORKSPACE_BYTES

FN = 0
SCALE = 32768
BIAS = 32832
GAMMA = 32960
Z = 33088
FFN_COEFF = Z + 4096
NORM = FFN_COEFF + 768
WORKSPACE = NORM + 1024
FRAME_BYTES = WORKSPACE + OPERATOR_WORKSPACE_BYTES
