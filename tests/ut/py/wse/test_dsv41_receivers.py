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
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span, tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program as backbone
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program as graph


@pytest.fixture(scope="module")
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


def test_chain_headers_include_remapped_window(worker):
    model = graph.Chain(worker, 0, 1016, True)
    model.columns = [
        graph.Column(
            "QANorm.packet", core, TensorArgType.OUTPUT_EXISTING, DataType.UINT8, (132,), 256, (20, 24, 25), None
        )
        for core in (0, 119)
    ]
    with SramBinding(worker) as batch:
        graph._allocate(batch, model)
        assert model.args.tensor_count() == 2
        packet = model.args.tensor(1)
        ep = tensor_endpoint(packet, worker.device_memory(), child=0, core=119, device_id=0)
        assert ep is not None
        assert ep.nbytes == 2 * 256 + 132
        assert model.rows[25, "QANorm.packet", 119].address.base == ep.address.base + 512
        with pytest.raises(ValueError):
            tensor_endpoint(packet, worker.device_memory(), child=0, core=0, device_id=0)
    batch.close()


def test_l25_uses_l24_selection_and_l20_pool():
    rows = {(layer, "C1.fa", core): object() for layer in (20, 24) for core in graph.FA}
    binding = SimpleNamespace(completion=SimpleNamespace(finalized=True), model=SimpleNamespace(rows=rows))
    expected = tuple(rows[24, "C1.fa", core] for core in graph.FA)
    assert graph.selection(binding, 25) == expected
    assert graph.selection(binding, 25) != graph.selection(binding, 20)
    step = backbone.schedule()[25]
    assert (step.cache, step.selection) == (20, 24)
    binding.completion.finalized = False
    with pytest.raises(ValueError):
        graph.selection(binding, 25)


def test_reuse_requires_completion_of_both_readers():
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.test_l0_l39 import audit_reuse  # noqa: PLC0415

    slot = dict(core=0, address=4096, offset=0, reserved=10560)
    values = [dict(slot, first_task=0, last_task=2), dict(slot, first_task=4, last_task=5)]
    # Tasks 1 and 2 read independently. Task 4 reuses their slot through the join at task 3.
    bindings = []
    cores = [[], []]
    for t in (0, 1, 2, 4, 5):
        core = 1 if t == 1 else 0
        view = dict(base=4096, offset=10240 if t == 2 else 0)
        bindings.append(dict(task=t, blocks=[dict(core=core, views=[view])]))
        cores[core].append(dict(task=t, block=0, tick=t, ready_checks=int(t == 4)))
    waits = [[], [0], [0], [1, 2], [3], [4]]
    calendar = dict(waits=waits, bindings=bindings, cores=cores)
    audit_reuse(values, calendar)
    # An earlier tick and a Tensor Ready check cannot prove completion on another Core.
    waits[3] = [2]
    with pytest.raises(AssertionError, match="reuses SRAM.*before task 1 on Core 1"):
        audit_reuse(values, calendar)


def test_reuse_follows_local_block_order():
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.test_l0_l39 import audit_reuse  # noqa: PLC0415

    values = [dict(core=0, address=128, offset=0, reserved=128, first_task=t, last_task=t + 1) for t in (0, 2)]
    rows = [dict(task=t, block=0, tick=t) for t in range(4)]
    bindings = [dict(task=t, blocks=[dict(core=0, views=[dict(base=128)])]) for t in range(4)]
    waits = [[], [0], [], [2]]
    calendar = dict(bindings=bindings, cores=[rows], waits=waits)
    audit_reuse(values, calendar)
    # The new writer must follow the old reader even when the old writer has retired.
    calendar["cores"] = [[rows[0], rows[2], rows[1], rows[3]]]
    with pytest.raises(AssertionError, match="reuses SRAM.*before task 1"):
        audit_reuse(values, calendar)

    # A second reader Block in the same Task needs its own completion proof.
    bindings[1]["blocks"].append(dict(core=1, views=[dict(base=128)]))
    calendar["cores"] = [rows, [dict(task=1, block=1, tick=1)]]
    with pytest.raises(AssertionError, match="before task 1 on Core 1"):
        audit_reuse(values, calendar)
    waits[2] = [1]
    audit_reuse(values, calendar)


def test_nested_carrier_is_limited_to_submitted_bytes(worker):
    memory = worker.device_memory()
    window = memory.get_base_addr(coreid=0)
    assert backbone.POOL_BYTES == 32768 + ((10560 + 127) // 128) * 128

    def model(size):
        column = backbone.Column("layer_workspace", 0, TensorArgType.INOUT, DataType.UINT8, (size,), size, (0,), None)
        return SimpleNamespace(
            worker=worker,
            device=0,
            steps=(0,),
            columns=[column],
            rows={},
            peak_bytes={},
            caches={},
            args=TaskArgs(),
            signature=[],
        )

    live = model(4096)
    with SramBinding(worker) as batch:
        backbone._allocate(batch, live)
        tensor = live.args.tensor(0)
        assert native_span(tensor) == (window.base, 4096)
        assert tensor.shapes[0] == 4096
        assert window.nbytes > 4096
    batch.close()
    for size in (window.nbytes - backbone.POOL_BYTES + 1, window.nbytes, window.nbytes + 1):
        with pytest.raises(MemoryError), SramBinding(worker) as batch:
            backbone._allocate(batch, model(size))
