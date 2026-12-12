# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import application as operator

from .golden import operator_cases

INTERFACE_VERSION = operator.INTERFACE_VERSION
build_spec = operator.build_spec
deploy = operator.deploy

cases = tuple(operator_cases)


def example(case, run, compare):
    operator.example(operator_cases[case], run, compare)


def _check_precision(case, views):
    return operator.final_checks["operator_precision"](operator_cases[case], views)


final_checks = {"operator_precision": _check_precision}
