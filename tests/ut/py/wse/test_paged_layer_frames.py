# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Retained operator writes and the only valid C1 terminal aliases."""

from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    validate_c1_layout,
    verify_retained,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import allocate_frames
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k.program import CacheGeneration, Region, require_disjoint


def test_internal_frame_ownership():
    worker = SimpleNamespace(
        _fixed_memory_lock=RLock(), _bound_input_ranges=set(), _fixed_write_leases={}, _release_fixed_inputs=Mock()
    )
    region = Region("owned", (4096,), 512)
    hold = CacheGeneration(worker, [region])
    writes = (Region("result", (4192,), 416),)
    hold.check(worker, 0, writes)
    with pytest.raises(ValueError, match="overlaps"):
        require_disjoint((region, *writes))
    for start, n in [(4095, 2), (4607, 2), (4608, 4)]:
        with pytest.raises(ValueError):
            hold.check(worker, 0, [Region("result", (start,), n)])
    with pytest.raises(ValueError, match="generation"):
        hold.check(object(), 0, writes)
    hold.close()
    with pytest.raises(ValueError, match="generation"):
        hold.check(worker, 0, writes)


def test_candidate_root_identity():
    pool = [
        SimpleNamespace(child=0, core=physical_core_id(i), device_id=0, nbytes=8196, address=SimpleNamespace(base=1024))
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
    table = np.array([0], "<u4")
    angles = np.zeros((8, 32, 2), "<f4")
    history = (table, table, None, None, angles, np.empty((0, 64), "u1"), np.empty((0, 4), "u1"))
    inputs = dict(
        index=dict(history=history),
        attention=dict(table=table, pool=np.zeros((128, 320), "u1")),
        options=dict(index_ratio=ratio, index_start=0),
    )
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        with SramBinding(worker) as batch:
            prefix = memory.alloc_local((0,), shape=(129,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, prefix)
            fields = key.bind_cache_fields(batch, inputs)
            assert len(fields["main_pages"]) == 8 // ratio
            assert len(fields["split_k"]) == 8
            pages = fields["roots"]["Cache.main_pages"]
            for core, view in enumerate(pages):
                assert DataType(view.dtype) == (DataType.UINT8 if core == 6 else DataType.UINT32)
            assert all(DataType(t.dtype) == DataType.UINT32 for t in fields["roots"]["Cache.combined_pages"])
            assert all(DataType(t.dtype) == DataType.UINT8 for t in fields["roots"]["Cache.split_pages"])
            assert fields["split_k"][0].address.base - memory.get_base_addr(coreid=0).base >= 256
            frames, _ = allocate_frames(batch, (0, 1), 32768)
            for core, workspace in enumerate(frames):
                window = memory.get_base_addr(coreid=core)
                last = max(
                    ep.address.base + ep.nbytes
                    for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages", "main_pages")
                    for ep in fields[name]
                    if ep.core == core
                )
                assert workspace.base == (last + 127) // 128 * 128
                assert workspace.base + workspace.nbytes <= window.base + window.nbytes
        batch.close()
        assert not worker._fixed_allocations
