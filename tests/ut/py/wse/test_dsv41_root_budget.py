# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the single-Device Root argument and physical Core boundaries."""

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse.chip_arg_limits import MAX_SCALAR_ARGS, MAX_SIGNATURE_ARGS, MAX_TENSOR_ARGS

from tests.st.wse.host_build_graph.dsv41.common.host_binding import physical_core_words, validate_root_budget
from tests.st.wse.host_build_graph.dsv41.common.topology import (
    DEFAULT_CORE_IDS,
    LI_GROUPS,
    physical_core_id,
    placement_override,
)


@pytest.fixture(scope="module")
def tensor():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        yield worker.device_memory().get_base_addr(coreid=0).tensor((1,), DataType.UINT8)


@pytest.mark.parametrize("extra_tensor", [0, 1])
def test_root_budget_at_framework_limit(tensor, extra_tensor):
    root = TaskArgs()
    for _ in range(MAX_TENSOR_ARGS + extra_tensor):
        root.add_tensor(tensor, TensorArgType.INOUT)
    for scalar in range(MAX_SCALAR_ARGS):
        root.add_scalar(scalar)
    if extra_tensor:
        with pytest.raises(ValueError, match=rf"Root Tensor count {MAX_TENSOR_ARGS + 1} exceeds the {MAX_TENSOR_ARGS}"):
            validate_root_budget(root)
    else:
        assert validate_root_budget(root) == (MAX_TENSOR_ARGS, MAX_SCALAR_ARGS)
        assert root.tensor_count() + root.scalar_count() == MAX_SIGNATURE_ARGS


def test_root_budget_rejects_too_many_scalars():
    root = TaskArgs()
    for scalar in range(MAX_SCALAR_ARGS + 1):
        root.add_scalar(scalar)
    with pytest.raises(ValueError, match="Root Scalar arguments"):
        validate_root_budget(root)


def test_root_checks_window_uniqueness_and_direction_order(tensor):
    root = TaskArgs()
    root.add_tensor(tensor, TensorArgType.INOUT)
    root.add_tensor(tensor, TensorArgType.INPUT)
    assert validate_root_budget(root, physical_windows=(0, 119), check_direction_order=True) == (2, 0)
    with pytest.raises(ValueError, match="physical SRAM windows"):
        validate_root_budget(root, physical_windows=(0, 0))
    root.add_tensor(tensor, TensorArgType.INOUT)
    with pytest.raises(ValueError, match="INOUT tensors must precede INPUT"):
        validate_root_budget(root, check_direction_order=True)


def test_physical_core_words_pack_eight_bits():
    cores = (119, 0, 72, 31, 32, 107, 110, 1, 80)
    words = physical_core_words(cores, capacity=16)
    assert b"".join(word.to_bytes(8, "little") for word in words) == bytes(cores) + bytes(7)


@pytest.mark.parametrize("cores", [(0, 0), (-1,), (120,)])
def test_physical_core_words_reject_invalid_placement(cores):
    with pytest.raises(ValueError, match="physical Core IDs"):
        physical_core_words(cores)


def test_standard_placement_keeps_retrieval_stripes_local():
    assert DEFAULT_CORE_IDS == tuple(range(120))
    for token, stripes in enumerate(LI_GROUPS):
        assert {physical_core_id(owner) // 30 for owner in stripes} == {token // 2}
    with pytest.raises(ValueError):
        placement_override((*DEFAULT_CORE_IDS[:-1], 120))
