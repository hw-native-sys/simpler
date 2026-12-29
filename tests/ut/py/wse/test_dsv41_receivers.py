# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check DSv4.1 graph storage reuse and the submitted SRAM window bounds."""

from types import SimpleNamespace

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.sram import audit_reuse
from tests.st.wse.host_build_graph.dsv41.common.host_binding import window_tensor
from tests.st.wse.host_build_graph.dsv41.common.orchestration.native_arguments import NativeBindings
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.bindings import Table
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import graph


@pytest.fixture(scope="module")
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


def test_chain_headers_include_remapped_window(worker, tmp_path):
    cores = (DEFAULT_CORE_IDS[-1], *DEFAULT_CORE_IDS[1:-1], DEFAULT_CORE_IDS[0])
    binding = NativeBindings(worker, core_ids=cores)
    root = binding.arguments()[0]
    root.add_tensor(
        worker.device_memory().get_base_addr(memory="global").tensor((64,), DataType.UINT8), TensorArgType.INOUT
    )
    layer = SimpleNamespace(
        bindings=binding,
        chain_tasks=(root,),
        device_ids=(0,),
        build_dir=tmp_path,
        stages={"front": {"bindings": binding}},
    )
    header = graph._headers({number: layer for number in graph.LAYERS})
    table = header.with_name("table.h").read_text()
    assert "RootTensors = 121," in table


def test_reuse_requires_completion_of_both_readers():
    slot = dict(core=0, address=4096, offset=0, reserved=10560)
    values = [dict(slot, first_task=0, last_task=2), dict(slot, first_task=4, last_task=5)]
    # Tasks 1 and 2 read independently. Task 4 reuses their slot through the join at task 3.
    bindings = [
        dict(task=t, blocks=[dict(views=[dict(base=4096, offset=10240 if t == 2 else 0)])]) for t in (0, 1, 2, 4, 5)
    ]
    waits = [[], [0], [0], [1, 2], [3], [4]]
    calendar = dict(waits=waits, bindings=bindings)
    audit_reuse(values, calendar)
    waits[3] = [2]
    with pytest.raises(AssertionError, match="reuses SRAM"):
        audit_reuse(values, calendar)


def test_nested_carrier_is_limited_to_submitted_bytes(worker):
    base = worker.device_memory().get_base_addr(coreid=0)
    root = TaskArgs()
    root.add_tensor(window_tensor(base, reserve=base.nbytes - 4096), TensorArgType.INOUT)
    for invalid in (-1, base.nbytes, base.nbytes + 1):
        with pytest.raises(MemoryError, match="invalid SRAM pool reservation"):
            window_tensor(base, reserve=invalid)
    table = Table(1, root)
    carrier = dict(
        window=0,
        offset=0,
        dtype=DataType.UINT8.value,
        tag=TensorArgType.INOUT.value,
        shapes=[base.nbytes],
        strides=[1],
        carrier=True,
    )
    table.record(dict(tensors=[carrier], scalars=[]), None)
    assert next(iter(table.layouts))[2] == (4096,)
    assert carrier["shapes"] == [base.nbytes]
