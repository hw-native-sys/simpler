# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for window_cache."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated


def make_inputs(case):
    rng = np.random.default_rng(41093)
    paths = dict(cache_capture=str(generated("window-20")), kv_norm=str(generated("kv_norm")))
    angle = rng.uniform(-2, 2, (8, 32)).astype("f4")
    rng.standard_normal((8, 32768))  # Preserve the fixed case's KV fixture.
    kv = rng.normal(size=(8, 512)).astype("f4")
    kv[0] = 0
    if case == "low_amplitude":
        kv[1].fill(1e-5)
        angle[1].fill(0)
    return dict(
        paths=paths,
        kv=kv,
        rotation=np.stack((np.cos(angle), np.sin(angle)), axis=2),
    )
