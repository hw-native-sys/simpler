# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reference used by the standalone Engram example."""

import numpy as np

from .golden import HIDDEN, LOW_AMPLITUDE, LOW_AMPLITUDE_CASES, LOW_AMPLITUDE_TOKEN, MX_GROUP, STREAMS, hash_rows
from .golden import make_inputs as make_fixture


def make_inputs(case, *, seed=4191):
    fixture = "masked" if case in ("remapped", "all_masked") else case
    inputs = make_fixture(fixture, seed=seed)
    if case in LOW_AMPLITUDE_CASES:
        rows = hash_rows(inputs["windows"], inputs["multipliers"], inputs["buckets"])
        slots = np.searchsorted(inputs["table_ids"], rows)
        low_slots = slots[LOW_AMPLITUDE_TOKEN]
        # Reserve the first MX group for the low token. One unit input in that
        # group projects to K = 2^-16 and V = 1 using the encoded weight scales.
        inputs["table_codes"][slots[:, 0], :MX_GROUP] = 0
        inputs["table_codes"][low_slots] = 0
        inputs["table_codes"][low_slots[0], 0] = 0x38  # E4M3FN 1.0
        inputs["table_scales"][low_slots[0], 0] = 127
        inputs["wkv_codes"][:, 0] = 0x38
        inputs["wkv_scales"][: STREAMS * HIDDEN, 0] = 127 - 16
        inputs["wkv_scales"][STREAMS * HIDDEN :, 0] = 127
        inputs["x"][LOW_AMPLITUDE_TOKEN] = LOW_AMPLITUDE
    if case == "all_masked":
        inputs["image_mask"].fill(True)
    return inputs
