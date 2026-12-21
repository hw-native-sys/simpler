# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from contextlib import nullcontext
from tempfile import TemporaryDirectory

from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import golden
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program

INTERFACE_VERSION = 2

cases = ("synthetic", "fixed_batch")


final_checks = {"operator_precision": golden.check_precision}


def example(case, run, compare):
    fixture = TemporaryDirectory(prefix="window-qkv-") if case == "synthetic" else nullcontext()
    with fixture as directory:
        inputs = golden.make_inputs(case, fixture_dir=directory)
        expected = golden.reference(inputs)
        actual = run(inputs)
    # Enforce the tighter pointwise limits and NRMS on each logical shard.
    compare(actual["query"], expected["query"], atol=0.002, rtol=1 / 128, max_nrms=0.008)
    compare(actual["kv_sum"], expected["kv_sum"], atol=1e-5, rtol=1e-4, max_nrms=0.008)
    for name in ("kv_codes", "kv_scales"):
        compare(actual[name], expected[name])
    for output in actual.values():
        compare(output, final_check="operator_precision")


def deploy(worker, inputs, *, compensated=True, **kwargs):
    return program.prepare(worker, inputs, compensated=compensated, **kwargs)


def build_spec(**kwargs):
    return program.build(**kwargs)
