# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical K fixtures and independent numerical reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import (
    bf16_bits,
    decode,
    norm_tree_fixture,
    postprocess,
    quantize_k,
    sylvester,
)


def make_inputs(case):
    if case not in ("signed_permuted", "random", "zero", "cann_quant", "tree_sensitive", "key_midpoints"):
        raise ValueError("unknown K case " + case)
    rng = np.random.default_rng(119)
    reduced = rng.normal(size=(3, 128)).astype("<f4")
    gamma = bf16_bits(rng.uniform(0.7, 1.3, 128))
    sine = np.sin(np.arange(192).reshape(3, 64) * 0.03).astype("<f4")
    cosine = np.cos(np.arange(192).reshape(3, 64) * 0.03).astype("<f4")
    hadamard = sylvester()
    if case == "signed_permuted":
        hadamard = hadamard[:, rng.permutation(128)] * rng.choice([-1, 1], 128)[:, None]
    if case == "zero":
        reduced[:] = 0
    if case == "tree_sensitive":
        reduced, gamma_values, sine, cosine = norm_tree_fixture()
        gamma = bf16_bits(gamma_values)
    if case == "key_midpoints":
        edge = bf16_bits([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        row = np.r_[decode(edge), decode(edge - 1), decode(edge + 1), [6.0, -0.0], np.zeros(9)]
        gamma = bf16_bits(np.tile(row, 4) * np.repeat([1, -1, 0.5, -2], 32))
        reduced.fill(1)
        sine.fill(0)
        cosine.fill(1)
        # Cancel the Hadamard scale at the BF16 boundary to expose the input midpoints.
        hadamard = np.eye(128, dtype=np.float32) * np.sqrt(np.float32(128))
    return dict(
        reduced=reduced,
        gamma=gamma,
        sine=sine,
        cosine=cosine,
        ht=bf16_bits(hadamard.T.copy()),
        quant_mode=int(case == "cann_quant"),
    )


def reference(inputs):
    norm, rope, cube, output = postprocess(
        inputs["reduced"], decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
    )
    records = quantize_k(output, standalone=inputs["quant_mode"] == 0)
    result = dict(
        norm=norm,
        rope=rope,
        output=output,
        cube=cube,
        records=records,
        payload=records[:, :64].copy(),
        scales=records[:, 64:].copy(),
    )
    result.update({name: inputs[name] for name in ("reduced", "gamma", "sine", "cosine", "ht")})
    if not inputs.get("diagnostics", False):
        del result["cube"]
        del result["norm"]
    for name in ("gamma", "ht"):
        result[name] = decode(result[name])
    return {
        name: np.asarray(value).reshape(1, *((1, 128) if name == "gamma" else value.shape))
        for name, value in result.items()
    }
