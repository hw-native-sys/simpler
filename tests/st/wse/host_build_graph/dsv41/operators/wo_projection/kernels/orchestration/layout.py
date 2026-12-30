# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

OUT = 0
PARTIAL = 1024
SCRATCH = PARTIAL + 8 * 5120 * 4
ACTIVATION = 8 * (4096 + 128)
WORKSPACE_BYTES = 149504
WEIGHTS = (("wa", (4096, 128)), ("sa", (128, 128)), ("wb", (128, 5120)), ("sb", (5120, 4)))
WEIGHT_BYTES = sum(rows * cols for _, (rows, cols) in WEIGHTS)
