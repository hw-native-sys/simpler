# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full CPU recurrence including the remote EP returns consumed by the simulator."""

from functools import partial

import numpy as np

from ....multilayers.l0_l39.program import schedule
from ...common.golden.numerics import bf16
from ...common.golden.vocabulary import reference_head
from ...layers.dspark_swa.inputs import dspark_weights
from ...operators.embedding.golden import embedding
from ..dspark_drafter.inputs import fixture
from ..l0_l39.golden import Reference
from ..l0_l39.inputs import make_inputs
from .inputs import classifier, target


def prepare(root, *, first_mismatch=False):
    ids, table, gamma = target()
    np.testing.assert_array_equal(ids, [76, 17, 42, 8, 29, 6, 33, 90])
    seq = Reference()
    seq.boundary = embedding(ids, table, 8)
    samples = []
    features = {}
    for step in schedule():
        # Bound the residual update across forty independent random projections.
        sample = make_inputs(step, root / f"l{step.layer}", wo_exponent=120)
        sample.expert_weights = partial(dspark_weights, shared_seed=sample.options["expert_seed"])
        remote, _ = seq.advance(step, sample)
        samples.append((sample, remote))
        if step.layer in (36, 37, 38):
            features[step.layer] = bf16(seq.boundary[0].mean(axis=1))
    assert tuple(features) == (36, 37, 38)
    x, pre = seq.boundary
    f = np.concatenate([features[layer] for layer in (36, 37, 38)], axis=1)
    head = gamma, classifier(x, pre, gamma, first_mismatch=first_mismatch)
    predictions, h, z = reference_head(x, pre, *head, target=True)
    fixed = (129279, 42, 8, 29, 6, 33, 90, 17) if first_mismatch else (17, 42, 8, 29, 6, 33, 90, 129279)
    np.testing.assert_array_equal(predictions, fixed)
    mismatch = np.flatnonzero(predictions[:-1] != ids[1:])
    length = int(mismatch[0]) + 1 if mismatch.size else 8
    assert length == (1 if first_mismatch else 8)
    emitted = predictions[:length]
    weights, expected = fixture(int(emitted[-1]), f, length, wo_exponent=118)
    return (
        ids,
        samples,
        dict(embedding=table, head=head, draft=weights),
        dict(
            predictions=predictions,
            emitted=emitted,
            feature_taps=features,
            features=f,
            x=x,
            pre_mix=pre,
            h=h,
            z=z,
            draft=expected,
        ),
    )
