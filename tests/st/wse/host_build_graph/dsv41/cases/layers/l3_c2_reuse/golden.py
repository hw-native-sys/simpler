# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.golden import (
    make_inputs as source_inputs,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import (
    bind_selection,
    private_window_and_cache,
)

from ...common.layer_outputs import check, measure


def make_inputs(case):
    if case != "l3_c2_reuse":
        raise ValueError(case)
    inp = source_inputs("l2_c2_full")
    inp.options["layer"] = 3
    base, cache, incoming = private_window_and_cache(inp, layer=3, cache_layer=2)
    bind_selection(inp, base, cache, incoming, id_layer=2)
    return inp


__all__ = ["make_inputs", "reference", "check", "measure"]
