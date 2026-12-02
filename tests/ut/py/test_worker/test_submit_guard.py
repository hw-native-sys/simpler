# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Submit-time argument guard: access ⊆ granted, and no overlapping writes within one task.

Both are checked where the values are final. `access ⊆ granted` cannot be trusted from add time
because a tag stays mutable afterwards; overlapping writes cannot be caught later because the two
args belong to one task node, so there is no order between them to express.
"""

import pytest
from _task_interface import _snapshot_local_task_args
from simpler.buffer import AccessMode, mint_owner_instance_id, wrap_process_local_host
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

_OID = mint_owner_instance_id()


def _ro_handle(nbytes=256):
    """A process-local host backing with a read-only grant."""
    return wrap_process_local_host(0x10000, nbytes, _OID, buffer_id=1, access=AccessMode.READ)


def _rw_handle(nbytes=256):
    return wrap_process_local_host(0x20000, nbytes, _OID, buffer_id=2, access=AccessMode.READWRITE)


def test_set_tag_cannot_smuggle_a_write_past_the_add_time_check():
    ro = _ro_handle()

    ta = TaskArgs()
    ta.add_tensor(ro.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.INPUT)  # accepted
    ta.set_tag(0, TensorArgType.OUTPUT_EXISTING)  # mutated afterwards, unchecked here

    with pytest.raises(ValueError, match="does not grant"):
        _snapshot_local_task_args(ta)


def test_overlapping_writes_in_one_task_rejected():
    rw = _rw_handle()

    ta = TaskArgs()
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    # [32, 96) overlaps [0, 64)
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32, byte_offset=32), TensorArgType.OUTPUT_EXISTING)

    with pytest.raises(ValueError, match="overlapping bytes"):
        _snapshot_local_task_args(ta)


def test_disjoint_slices_of_one_backing_are_legal():
    rw = _rw_handle()

    ta = TaskArgs()
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32, byte_offset=64), TensorArgType.OUTPUT_EXISTING)

    _snapshot_local_task_args(ta)  # must not raise — sharding one buffer across args is the point of byte offsets


def test_overlapping_reads_are_legal():
    rw = _rw_handle()

    ta = TaskArgs()
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
    ta.add_tensor(rw.tensor(shapes=(16,), dtype=DataType.FLOAT32, byte_offset=32), TensorArgType.INPUT)

    _snapshot_local_task_args(ta)  # two readers of the same bytes conflict with nothing


def test_same_offsets_on_different_backings_are_legal():
    a = _rw_handle()
    b = wrap_process_local_host(0x30000, 256, _OID, buffer_id=3, access=AccessMode.READWRITE)

    ta = TaskArgs()
    ta.add_tensor(a.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    ta.add_tensor(b.tensor(shapes=(16,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)

    _snapshot_local_task_args(ta)  # identity differs, so the byte ranges are unrelated


@pytest.mark.parametrize("torch_shared", [False, True])
def test_l2_borrows_host_tensor_and_mpi_parent_requires_named_backing(torch_shared):
    import torch  # noqa: PLC0415 -- only the tensor borrowing cases require PyTorch

    tensor = torch.zeros(16, dtype=torch.float32)
    if torch_shared:
        tensor.share_memory_()
    direct = Worker(level=2, device_id=0, platform="a2a3sim")
    parent = Worker(level=3, platform="a2a3sim")
    try:
        view = direct.make_tensor_arg(tensor, (16,), DataType.FLOAT32)
        args = TaskArgs()
        args.add_tensor(view, TensorArgType.OUTPUT_EXISTING)
        assert _snapshot_local_task_args(args).tensor(0) == view
        with pytest.raises(ValueError, match="must reference named storage"):
            parent.make_tensor_arg(tensor, (16,), DataType.FLOAT32)
    finally:
        parent.close()
        direct.close()
