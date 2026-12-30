# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original paged writer chain and compare every declared byte."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _collect(worker, binding):
    if "endpoint" in binding:
        return read(worker, binding["endpoint"], "u1", binding["shape"])
    if isinstance(binding.get("endpoints"), (list, tuple)):
        return np.stack(
            [
                read(worker, endpoint, binding.get("dtype", "u1"), binding["shape"][1:])
                for endpoint in binding["endpoints"]
            ]
        )
    if binding["memory"] == "global":
        host = worker.create_buffer(binding["nbytes"])
        try:
            worker.copy_from(host, binding["addresses"][binding["owners"][0]])
            raw = bytes(host.host_view())
        finally:
            worker.release_buffer(host)
        return np.frombuffer(raw, "u1").copy().reshape((1, *binding["shape"]))
    return np.stack([read(worker, binding["endpoints"][owner], "u1", binding["shape"]) for owner in binding["owners"]])
