# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Expected bytes for the original token0 composition."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import unbf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q.golden import golden as q_reference


def reference(inputs):
    cores = inputs["resident_cores"]
    expected = q_reference(inputs, cores)
    size = inputs["plan"].exchanges()[0].source_bytes
    for owner in range(cores):
        source = bytearray(expected[owner, "source"])
        source[64 : 64 + size] = bytes([0xA5]) * size
        expected[owner, "source"] = bytes(source)
    payload, scale = quantize(unbf16(inputs["producer_gamma"]).reshape(1, 1280), "ocp_e4m3")
    scale = np.asarray(scale).reshape(1, 40)
    for owner in range(10):
        expected[owner, "producer_qa"] = inputs["producer_qa"].tobytes()
        columns = slice(128 * owner, 128 * (owner + 1))
        groups = slice(4 * owner, 4 * (owner + 1))
        expected[owner, "producer_gamma"] = inputs["producer_gamma"][columns].tobytes()
        expected[owner, "producer_payload"] = payload[0, columns].tobytes()
        expected[owner, "producer_scale"] = scale[0, groups].tobytes()
    return expected
