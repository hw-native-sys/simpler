# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from . import golden

INTERFACE_VERSION = 2
cases = ("fixed_batch", "two_batches", "permuted_two_batches")
final_checks = {"operator_precision": golden.check_precision}


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        if name.startswith("q_gather"):
            compare(actual[name], expected)
        elif name.startswith("latent_out"):
            compare(actual[name], expected, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], expected, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        compare(actual[name], final_check="operator_precision")
