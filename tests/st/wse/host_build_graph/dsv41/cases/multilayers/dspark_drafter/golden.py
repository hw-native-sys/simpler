# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent three-layer recurrence with precomputed unweighted remote EP rows."""

import numpy as np

from ...common.golden.numerics import bf16
from ...common.golden.vocabulary import make_inputs, reference_head
from ...dspark_projection.golden import project
from ...embedding.golden import embedding
from ...layers.dspark_swa.attention import make_params, reference
from ...layers.dspark_swa.moe import draft_moe


def fixture(anchor, f, n, *, seed=41095, wo_exponent=120):
    rng = np.random.default_rng(seed)
    table = np.zeros((129280, 5120), np.uint16)
    table[[anchor, 128799]] = (bf16(rng.normal(size=(2, 5120))).view(np.uint32) >> 16).astype(np.uint16)
    w = bf16(0.008 * rng.standard_normal((15360, 5120), dtype=np.float32))
    gamma = bf16(rng.uniform(0.875, 1.125, 5120))
    c = project(f, n, w, gamma)
    ids = np.array([anchor, 128799, 128799, 128799, 128799, 128799, 128799, -1], np.int32)
    x, mix = embedding(ids, table, 7)
    layers = []
    expected = []
    for index in range(3):
        params = make_params(index, seed=seed + 1, wo_exponent=wo_exponent)
        attn = reference(x, mix, c, n, params)
        inputs, tail = draft_moe(attn["post_z"], attn["xffn"], attn["ffn_coeff"], seed=seed + index + 2)
        layers.append(dict(attention=params, moe=inputs))
        expected.append({**attn, **tail})
        x, mix = tail["x"], tail["pre_mix"]
    head = (bf16(rng.uniform(0.875, 1.125, 5120)), make_inputs(None)["w"])
    logits, h, z = reference_head(x, mix, *head, target=False)
    weights = dict(projection=(w, gamma), embedding=table, layers=layers, head=head)
    return weights, dict(c=c, layers=expected, h=h, z=z, logits=logits)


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
