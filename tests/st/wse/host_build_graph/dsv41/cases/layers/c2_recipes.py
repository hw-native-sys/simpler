# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Per-owner C2 layer tolerances used by the Engram replay."""

import numpy as np

from ..common.golden import layer_math


def measure_tensor(actual, expected, *, state=False):
    """Match the elementwise and per-owner NRMS limits of the C2 examples."""
    atol, rtol = (1e-5, 1e-4) if state else (0.002, 0.016)
    rule = layer_math.LayerTolerance(atol, rtol, 0.0, "C2 application.example")
    result = layer_math._measure_layer_tensor(actual, expected, rule)
    if result["passed"]:
        reference = expected.astype(np.float64).reshape(len(expected), -1)
        diff = actual.reshape(reference.shape) - reference
        norms = np.linalg.norm(reference, axis=1)
        errors = np.linalg.norm(diff, axis=1)
        result["max_nrms"] = 0.008
        failed = np.flatnonzero((norms > 0) & (errors > 0.008 * norms))
        result["passed"] = not len(failed)
        if len(failed):
            result.update(reason="per-owner NRMS exceeded", first_owner=int(failed[0]))
    return result
