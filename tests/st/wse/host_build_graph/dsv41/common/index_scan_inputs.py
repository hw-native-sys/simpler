# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical fixture contract shared by the C1 and C2 scans."""

import numpy as np


def scan_context(inputs):
    query = np.asarray(inputs["query_codes"])
    weight = np.asarray(inputs["scan_weights"])
    if query.shape != (8, 32, 68) or query.dtype != np.uint8:
        raise ValueError("query_codes requires uint8 [8,32,68]: 64 code bytes then four scales")
    if weight.shape != (8, 32) or weight.dtype != np.dtype("<f4"):
        raise ValueError("scan_weights requires scaled FP32 [8,32]")
    return dict(query=query.reshape(8, 2176), weight=weight)
