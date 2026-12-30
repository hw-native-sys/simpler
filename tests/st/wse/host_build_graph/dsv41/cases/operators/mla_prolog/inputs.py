# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference from the eight residual inputs through the FA query and window replicas."""

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import fixture, qr_fixture

CASES = ("component_chain", "compensated_component_chain", "duplicate_window_slots", "swapped_cores")


def make_inputs(case):
    if case not in CASES:
        raise ValueError(f"unknown mla_prolog case: {case}")
    operands = fixture(41080)
    gamma, _ = qr_fixture(41080)
    options = {name: str(generated(name)) for name in ("projection", "kv_projection", "rotation", "kv_norm")}
    options["cache_capture"] = str(generated("window-20"))
    if case == "duplicate_window_slots":
        options.update(layer=0, rotated_cache_by_layer={"0": str(generated("window-20-duplicate"))})
    return dict(front=(operands, gamma), options=options, compensated_wq_b=case == "compensated_component_chain")
