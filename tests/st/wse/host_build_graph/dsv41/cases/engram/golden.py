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

from ..common.golden.engram import HIDDEN, MX_GROUP, OWNERS, SHARD, STREAMS, hash_rows, reference
from ..common.golden.engram import make_inputs as make_fixture
from ..common.golden.numerics import bf16, bf16_bytes

__all__ = ["make_inputs", "masked_rows", "reference"]

LOW_AMPLITUDE_CASES = ("masked", "remapped")
LOW_AMPLITUDE_TOKEN = 3
LOW_AMPLITUDE = 2.0**-16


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


def low_amplitude_reference(inputs):
    """Recipes reference for the unmasked token with known K and V."""
    x = inputs["x"][LOW_AMPLITUDE_TOKEN].astype(np.float64)
    key = np.full_like(x, LOW_AMPLITUDE)
    rms_eps = 1e-20
    gate_clamp = 1e-6
    rstd_x = 1 / np.sqrt(np.mean(x**2, axis=-1) + rms_eps)
    rstd_k = 1 / np.sqrt(np.mean(key**2, axis=-1) + rms_eps)
    score = np.sum(x * inputs["gate_weight"] * key, axis=-1) * rstd_x * rstd_k / np.sqrt(HIDDEN)
    magnitude = np.sqrt(np.maximum(np.abs(score), gate_clamp))
    gate = 1 / (1 + np.exp(np.where(score < 0, magnitude, -magnitude)))
    residual = bf16(x + gate[:, None])  # V is 1 in every channel.
    return np.stack(np.split(residual, OWNERS, axis=-1)).reshape(OWNERS, 1, STREAMS * SHARD)


def masked_rows(inputs):
    """Compare the raw BF16 bits of each masked output row to its input row."""
    expected = {}
    for token in np.flatnonzero(inputs["image_mask"]):
        shards = np.stack(np.split(inputs["x"][token], OWNERS, axis=-1))
        expected[f"masked_y_{token}"] = np.frombuffer(bf16_bytes(shards), dtype=np.uint8).reshape(
            OWNERS, 1, STREAMS * SHARD * 2
        )
    return expected
