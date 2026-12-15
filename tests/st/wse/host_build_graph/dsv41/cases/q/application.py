# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases and comparison contract; native launch is in program.py."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.q.golden import check_precision, golden
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import make_inputs

final_checks = {"operator_precision": check_precision}

cases = ("routes_small", "routes_default", "q_small")


def example(case, run, compare, *, spec=None):
    inputs = make_inputs(case, spec)
    actual = run(inputs)
    expected = golden(inputs, inputs["resident_cores"])
    for name in actual:
        shape = (
            (inputs["plan"].query_count, inputs["plan"].qr_width // (32 if name.endswith("scale") else 1))
            if name in ("qb_input_payload", "qb_input_scale")
            else (1, -1)
        )
        values = [
            np.frombuffer(value, np.uint8).reshape(shape)
            for (core, tensor), value in sorted(expected.items())
            if tensor == name
        ]
        compare(actual[name], np.stack(values), exact=True)
    for name in ("records", "progress"):
        if name in actual:
            compare(actual[name], final_check="operator_precision")
