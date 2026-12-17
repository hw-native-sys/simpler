# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Encode the BF16 RoPE coefficients used by DSv4.1 in the FP32 device ABI."""

import numpy as np

from .host_binding import bf16_bytes


def bf16_rotation(angles):
    bits = np.frombuffer(bf16_bytes(angles), dtype="<u2").astype("<u4")
    return (bits << 16).view("<f4").reshape(angles.shape)
