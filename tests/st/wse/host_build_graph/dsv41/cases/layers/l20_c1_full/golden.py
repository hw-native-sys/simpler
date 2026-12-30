# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    check_layer_precision,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import c1_main

from .inputs import make_inputs


def check_precision(case, views, *, observations=None, provenance=None, exported=None):
    inputs = make_inputs(case)
    if provenance is not None and list(provenance) != list(inputs.incoming.get("provenance", ())):
        raise ValueError("native predecessor provenance differs from the actual layer inputs")
    return check_layer_precision(case, inputs, views, observations=observations, exported=exported)


__all__ = ["make_inputs", "reference", "check_precision"]


def replay_stages():
    return c1_main("l20_c1_full", sys.modules[__name__])


if __name__ == "__main__":
    raise SystemExit(replay_stages())
