# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np


def check_rows(actual, expected, limit):
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    error = (actual.astype(np.float64) - expected).reshape(len(actual), -1)
    lengths = np.linalg.norm(expected.reshape(len(expected), -1).astype(np.float64), axis=1)
    norms = np.linalg.norm(error, axis=1)
    nrms = norms / np.where(lengths > 0, lengths, 1)
    columns = np.abs(error).argmax(axis=1)
    maxima = np.abs(error[np.arange(len(actual)), columns])
    assert np.all(norms <= limit * lengths), (nrms, maxima, columns)
    return dict(nrms=nrms.tolist(), max_abs=maxima.tolist(), column=columns.tolist())


def check_logits(actual, expected):
    assert actual.shape == (8, 129280)
    np.testing.assert_array_equal(actual[7], 0)
    return check_rows(actual[:7], expected[:7], 0.01)
