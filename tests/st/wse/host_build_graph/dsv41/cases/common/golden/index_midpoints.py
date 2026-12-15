# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Values at the E2M1 boundaries in the dtype presented to the quantizer."""

import numpy as np


def midpoint_row():
    """All seven BF16 ties, then each immediate BF16 neighbor on both sides.

    A 6.0 anchor in every 32-value group fixes its MX scale to one.
    """
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
    bits = ties.view(np.uint32)
    below = (bits - np.uint32(1 << 16)).view(np.float32)
    above = (bits + np.uint32(1 << 16)).view(np.float32)
    return np.r_[ties, below, above, np.float32(6), np.zeros(10, np.float32)]
