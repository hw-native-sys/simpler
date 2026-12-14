# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.operators.c1_index_qw.program import build as build_spec
from tests.st.wse.host_build_graph.dsv41.operators.c1_index_qw.program import deploy

from . import golden

INTERFACE_VERSION = 2

cases = ("fixed_batch", "query_midpoints")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name == "scan_weights":
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name == "latent_k64":
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)


__all__ = ["build_spec", "deploy", "INTERFACE_VERSION", "cases", "example"]
