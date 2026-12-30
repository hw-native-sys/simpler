# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Short C2 inputs with an independent L2 reference for the L3 golden."""

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import inputs as full

# ── Request Preparation ───────────────


def make_inputs():
    source = context.make_inputs(2, "l2_c2_full")
    expected = context.reference(source)
    return {2: source, 3: reader_inputs(expected)}, expected


def reader_inputs(expected):
    """Use the independent L2 reference for all L3 golden inputs."""
    reader = full.make_inputs("l2_c2_full")
    reader.options.update(layer=3, rotated_cache_by_layer={"3": str(generated("window-3"))})
    headers = expected["selected_positions"].view("<i4").reshape(8, 513)
    reader.incoming = dict(
        table=expected["compressed_pages"].view("<u4").reshape(-1),
        pool=expected["compressed_pool"][0],
        ids=[row[1 : 1 + row[0]] for row in headers],
    )
    return reader
