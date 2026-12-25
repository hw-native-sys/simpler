# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Retained operator writes and the only valid C1 terminal aliases."""

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import validate_c1_layout, verify_retained
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import allocate_cache
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import Region, Reservation, check_frame_writes
from tests.st.wse.host_build_graph.dsv41.common.workspace import allocate_workspaces


class WorkerTag:
    pass


def test_internal_frame_ownership():
    worker = WorkerTag()
    hold = Reservation(worker, [Region("owned", (4096,), 512)])
    writes = (Region("result", (4192,), 416),)
    try:
        check_frame_writes(worker, writes, hold)
        with pytest.raises(ValueError, match="overlaps retained"):
            check_frame_writes(worker, writes, None)
        for start, n in [(4095, 2), (4607, 2), (4608, 4)]:
            with pytest.raises(ValueError, match="outside"):
                check_frame_writes(worker, (Region("result", (start,), n),), hold)
        with pytest.raises(ValueError, match="no longer live"):
            check_frame_writes(WorkerTag(), writes, hold)
    finally:
        hold.close()
    with pytest.raises(ValueError, match="no longer live"):
        check_frame_writes(worker, writes, hold)


def test_candidate_root_identity():
    pool = [
        SimpleNamespace(
            child=i // 30, core=i % 30, device_id=3 - i // 30, nbytes=8196, address=SimpleNamespace(base=1024)
        )
        for i in range(120)
    ]
    roots = [g[0] for g in LI_GROUPS]
    heads = [pool[i] for i in roots]
    specs = dict(
        candidate_blocks=dict(owners=roots, endpoints=heads), cand_pool=dict(owners=list(range(120)), endpoints=pool)
    )
    verify_retained(specs)
    old = heads[0]
    heads[0] = SimpleNamespace(**vars(old))
    with pytest.raises(AssertionError):
        verify_retained(specs)
    heads[0] = old
    specs["other"] = dict(endpoints=[old])
    with pytest.raises(ValueError, match="overlaps"):
        verify_retained(specs)


def test_serialized_candidate_root_alias():
    source = dict(base=1024, address=1024, size=16384, identity="window")
    field = dict(
        address=1024,
        owner=0,
        backing_identity="window",
        address_space="sram",
        child=0,
        core=0,
        bytes=8196,
        sha256="a" * 64,
    )
    value = np.zeros((1, 8196), "u1")
    for first, second in (("cand_pool", "candidate_blocks"), ("candidate_blocks", "cand_pool")):
        held = {}
        validate_c1_layout(first, dict(layout=[source], owners=[field]), value, "|u1", held)
        for altered in (dict(field, owner=1), dict(field, sha256="b" * 64), dict(field, address=1028)):
            with pytest.raises(ValueError, match="physical endpoint"):
                validate_c1_layout(
                    second,
                    dict(layout=[dict(source, address=altered["address"])], owners=[altered]),
                    value,
                    "|u1",
                    held,
                )
        validate_c1_layout(second, dict(layout=[source], owners=[field]), value, "|u1", held)


@pytest.mark.parametrize("ratio", [1, 2])
def test_workspace_respects_resident_cache(ratio):
    inputs = dict(index=dict(history=([0], [0])), attention=dict(table=[0]), options=dict(index_ratio=ratio))
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
        transport="mailbox",
        platform="wsesim",
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        with ExitStack() as stack, ExitStack() as reader:
            # Different live prefixes must produce different physical offsets.
            prefix = memory.alloc_local((0,), shape=(129,), dtype=DataType.UINT8)
            stack.callback(memory.free_local, prefix)
            main, index = [], []
            fields = allocate_cache(worker, inputs, memory, main, index, reader, stack)
            reader.callback(Reservation(worker, main).close)
            stack.callback(Reservation(worker, index).close)
            assert len(fields["main_pages"]) == 8 // ratio
            assert len(fields["split_k"]) == 8
            with SramBinding(worker) as batch:
                stage: dict[str, Any] = dict(batch=batch, workspace_cores=((0, 0), (0, 1)))
                allocate_workspaces(batch, stage)
                for core, start in enumerate((256, 0)):
                    window = memory.get_base_addr(coreid=core)
                    assert fields["split_k"][core].base == window.base + start
                    last = max(field[core].base + field[core].nbytes for field in fields.values())
                    workspace = stage["workspace"][0, core]
                    assert workspace.base == (last + 127) // 128 * 128
                    assert workspace.offset + workspace.nbytes == window.nbytes // 128 * 128
            batch.close()
            reader.close()
            assert fields["main_pages"][0].identity not in worker._fixed_allocations
            assert fields["split_k"][0].identity in worker._fixed_allocations
        assert not worker._fixed_allocations
