# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Engram observation views and original whole-case comparisons."""

import numpy as np

from ...operators.engram import program
from . import golden

cases = ("fixed_batch", "masked", "remapped", "all_masked")


def deploy(worker, inputs, *, case, owners=None, **kwargs):
    if case == "remapped" and owners is None:
        raise ValueError("Engram remapped requires an explicit owners mapping")
    binding = program.deploy(worker, inputs, owners=owners, lookup_outputs=True, **kwargs)
    residual = binding.outputs["y"]
    row_bytes = golden.STREAMS * golden.SHARD * 2
    if case in golden.LOW_AMPLITUDE_CASES:
        binding.outputs["low_amplitude_y"] = tuple(
            e.slice(golden.LOW_AMPLITUDE_TOKEN * row_bytes, row_bytes) for e in residual
        )
    for token, masked in enumerate(inputs["image_mask"]):
        if masked:
            binding.outputs[f"masked_y_{token}"] = tuple(e.slice(token * row_bytes, row_bytes) for e in residual)
    return binding


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    if case != "all_masked":
        for name in ("rows", "codes", "scales"):
            compare(actual[name], expected[name])
        compare(actual["kv"], expected["kv"], atol=0.002, rtol=0.016, max_nrms=0.008)
    compare(actual["y"], expected["y"], atol=0.002, rtol=0.016, max_nrms=0.008)
    if case in golden.LOW_AMPLITUDE_CASES:
        token = golden.LOW_AMPLITUDE_TOKEN
        recipes_y = golden.low_amplitude_reference(inputs)
        np.testing.assert_array_equal(expected["y"][:, token : token + 1], recipes_y)
        compare(actual["low_amplitude_y"], recipes_y, exact=True)
    for name, value in golden.masked_rows(inputs).items():
        compare(actual[name], value)
