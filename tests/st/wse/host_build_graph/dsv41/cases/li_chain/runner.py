# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original two-case exact validation with fresh bindings on a reused Worker."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read

from .deploy import outputs as chain_outputs


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _read_outputs(worker, binding, producer):
    outputs = {}
    formats = dict(
        chain_q_records=("u1", (32, 68)),
        chain_weights=("bf16", (8, 32)),
        k_pipeline_partial=("<f4", (8, 128)),
        k_pipeline_rope=("bf16", (8, 128)),
        k_pipeline_output=("bf16", (8, 128)),
        k_pipeline_records=("u1", (8, 68)),
        bound_qr_payload=("u1", (1, 128)),
        bound_qr_scale=("u1", (1, 4)),
        bound_normalized_x=("bf16", (8, 64)),
        bound_latent_output=("bf16", (8, 512)),
    )
    endpoints = chain_outputs(binding) | (producer.outputs if producer is not None else {})
    for name, endpoints_for_name in endpoints.items():
        dtype, shape = formats[name]
        outputs[name] = np.stack([read(worker, endpoint, dtype, shape) for endpoint in endpoints_for_name])
    return outputs
