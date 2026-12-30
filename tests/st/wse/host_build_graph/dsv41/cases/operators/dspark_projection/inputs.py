# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np


def sample():
    rng = np.random.default_rng(154)
    f = rng.standard_normal((8, 15360), dtype=np.float32)
    w = rng.standard_normal((15360, 5120), dtype=np.float32) * 0.008
    gamma = rng.uniform(0.8, 1.2, 5120).astype(np.float32)
    f[:4] = 0
    f[np.arange(4), [5119, 5120, 10239, 10240]] = 1
    w[5119] = 2.0**-13
    gamma[:] = 1.0
    return f, w, gamma
