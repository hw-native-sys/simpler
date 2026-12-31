# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from simpler.task_interface import TensorArgType, TensorTransfer

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.vocabulary import reference_head
from tests.st.wse.host_build_graph.dsv41.cases.operators.lm_head.golden import reference

__all__ = ["check_operands", "reference", "reference_head"]


def check_operands(binding):
    args = binding.root_args
    roles = [TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INPUT] * 120
    assert (args.tensor_count(), args.scalar_count()) == (len(roles), 15)
    for index, expected in enumerate(roles):
        assert args.tag(index) == expected and args.transfer(index) == TensorTransfer.NONE
        assert not args.no_dep(index)
    for rank in range(120):
        first, end = (16 * (8080 * i // 120) for i in (rank, rank + 1))
        assert binding.widths[rank] == end - first
        source, output = (binding.fields[rank, name] for name in ("source", "partial"))
        assert output.nbytes == 16 * (end - first)
        assert output.address.base == source.address.base + source.nbytes
        assert output.core == source.core == binding.placement[rank][1]
