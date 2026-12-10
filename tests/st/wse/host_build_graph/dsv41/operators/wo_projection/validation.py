# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read-only assertions against intermediates exposed by the original reference."""

import numpy as np


def check_contract(actual, reference_state, full_result):
    partial_bits = actual["partial_bits"][0]
    complete_bits = actual["complete_bits"][0]
    for rank in range(64):
        group, column = divmod(rank, 8)
        codes = reference_state["codes"][group][:, 128 * column : 128 * (column + 1)]
        scales = reference_state["scales"][group][:, 4 * column : 4 * (column + 1)]
        for field, expected in (
            ("codes", codes),
            ("scales", scales),
            ("partial_bits", partial_bits),
            ("complete_bits", complete_bits),
        ):
            np.testing.assert_array_equal(actual[field][rank], expected, err_msg=f"WO {field}, logical owner {rank}")
    complete = (complete_bits.astype("<u4") << 16).view("<f4")
    np.testing.assert_allclose(complete, full_result, atol=0.002, rtol=0.016)
    error = complete.astype("f8") - full_result.astype("f8")
    nrms = np.linalg.norm(error) / max(np.linalg.norm(full_result.astype("f8")), 1e-30)
    assert np.isfinite(error).all() and nrms <= 0.008, f"WO complete result NRMS {nrms}"
