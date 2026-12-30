# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import vocabulary


def reference(inputs):
    _, expected = vocabulary.reference(inputs)
    out = {}
    prefix = 16 * (np.arange(120 + 1) * 8080 // 120)
    for width in (1072, 1088):
        out[f"partial_{width}"] = np.stack(
            [expected[:, a:b] for a, b in zip(prefix[:-1], prefix[1:]) if b - a == width]
        )
    return out


def compare(actual, expected, *, atol=0, rtol=0, max_nrms=None):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    for value, reference in zip(actual, expected, strict=True):
        delta = value.astype(np.float64) - reference
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(reference))
        if max_nrms is not None:
            distance = np.linalg.norm(delta)
            norm = np.linalg.norm(reference.astype(np.float64))
            assert distance <= max_nrms * norm, (distance, norm)
