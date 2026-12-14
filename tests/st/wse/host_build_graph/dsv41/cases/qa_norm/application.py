# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original qa_norm cases and final-check dispatch on native Simpler."""

from . import golden

INTERFACE_VERSION = 2
cases = ("fixed_batch", "random", "tail", "zero", "boundary")
final_checks = {"qa_norm_shards": golden.check_shards}


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    for actual in run(inputs).values():
        compare(actual, final_check="qa_norm_shards")
