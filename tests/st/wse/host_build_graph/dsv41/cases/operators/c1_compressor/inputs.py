# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for c1_compressor."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import operands
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES

ROWS, HIDDEN, CHANNELS, SHARD_K = 8, 5120, 512, 64
WORK_CORES = HIDDEN // SHARD_K


def make_inputs(case):
    members = list(range(WORK_CORES))
    if case == "fixed_batch":
        fixed_x, _, _, weight, _, gamma, _, _ = operands(41012)
        seeds = (41012,)
    else:
        rng = np.random.default_rng(41020)
        weight = rng.uniform(-0.02, 0.02, (CHANNELS, HIDDEN))
        weight[:2] = 0
        weight[0, ::SHARD_K] = 0.015625
        weight[1, SHARD_K - 1 :: SHARD_K] = -0.015625
        weight = bf16(weight)
        gamma = bf16(rng.uniform(0.75, 1.25, CHANNELS))
        seeds = (41012, 41032)
        if case == "permuted_two_batches":
            members = [(11 + 29 * rank) % CORES for rank in range(WORK_CORES)]

    batches = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        generated_x = rng.normal(size=(ROWS, HIDDEN))
        x = fixed_x if case == "fixed_batch" else bf16(generated_x)
        batches.append(x)
    return dict(wk=weight, gamma=gamma, members=members, batches=batches)


INTERFACE_VERSION = 2
cases = ("fixed_batch", "two_batches", "permuted_two_batches")


def check_precision(case, views):
    from .golden import check_precision as check  # noqa: PLC0415

    return check(case, views)


final_checks = {"operator_precision": check_precision}


def example(case, run, compare):
    from . import golden  # noqa: PLC0415

    inputs = make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        if name.startswith("latent_out"):
            compare(actual[name], expected, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], expected, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        compare(actual[name], final_check="operator_precision")
