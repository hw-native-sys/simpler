# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression cases for the bound Scan entry."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    LI_GROUPS,
    LOGICAL_OWNERS_PER_REGION,
    REGION_CORES,
    RETICLES,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    bound_scan_inputs,
    check_retrieval,
    native_span,
    read,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.sparse_attn.reuse_audit import (
    check_candidate_segments,
    check_scan_headers,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import inputs as samples
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program as attention

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


# ── Execution ─────────────────────────


def _scan_inputs(case, variant):
    inputs = samples.make_inputs(case)
    if variant == "remapped":
        inputs["core_ids"] = tuple(
            region * REGION_CORES + (REGION_CORES - 1 - 5 * index) % REGION_CORES
            for region in range(RETICLES)
            for index in range(LOGICAL_OWNERS_PER_REGION)
        )
    if variant == "delivery":
        inputs["core_ids"] = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0)
        inputs["candidate_offset"] = 6 << 20
    return inputs


def _check_selection_replicas(worker, scan, views, cores):
    for token, group in enumerate(LI_GROUPS):
        header = views["selected_positions"][group[0]].ravel()
        for stripe, owner in enumerate(group[:10]):
            replica = scan.outputs["selection_fa"][token, stripe // 5, stripe % 5]
            assert replica.core == cores[owner]
            np.testing.assert_array_equal(read(worker, replica, "<i4", header.shape), header)


@pytest.mark.parametrize(
    "case, variant",
    [
        *(pytest.param(case, "default", marks=pytest.mark.manual(["wsesim"])) for case in samples.C1_CASES),
        pytest.param("fixed_batch", "delivery", marks=pytest.mark.manual(["wsesim"])),
        pytest.param("fixed_batch", "bound-cache", marks=pytest.mark.manual(["wsesim"])),
        ("history_513", "remapped"),
        pytest.param("history_128k", "remapped", marks=pytest.mark.manual(["wsesim"])),
    ],
)
def test_c1_retrieval(case, variant, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = _scan_inputs(case, variant)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        if variant == "bound-cache":
            inputs = bound_scan_inputs(worker, inputs, st_device_ids)
            with pytest.raises(ValueError, match="page table"):
                program.prepare(worker, dict(inputs, start=256), mode=RetrievalMode.C1)
        if variant == "delivery":
            with pytest.raises(ValueError, match="overlaps"):
                program.prepare(worker, dict(inputs, candidate_offset=128), mode=RetrievalMode.C1)
        scan = program.prepare(worker, inputs, mode=RetrievalMode.C1)
        handle = None
        try:
            target = program.build_program(scan, tmp_path / "build")
            handle = worker.register(target)
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2 if case == "fixed_batch" else 1):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = check_retrieval(worker, scan, golden, inputs)
                    if case == "candidate_capacity":
                        check_candidate_segments(worker, scan, require_moved=False)
                    check_scan_headers(worker, scan, views)
                    assert golden.verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
            if variant == "remapped":
                _check_selection_replicas(worker, scan, views, inputs["core_ids"])
            if variant == "bound-cache":
                assert scan.outputs["compressed_pool"] is inputs["main_cache"]["pool"]
                assert scan.outputs["split_k"] is inputs["index_cache"]["split_k"]
            if variant == "delivery":
                replicas = scan.outputs["split_k"]["endpoints"]
                local = {ep.core: rank for rank, ep in replicas.items()}
                owners = {core: rank for rank, core in enumerate(inputs["core_ids"])}
                assert any(scan.arenas[key].core not in local for key in scan.cache_sources)
                for key, (source, _) in scan.cache_sources.items():
                    core = scan.arenas[key].core
                    rank = local.get(core, owners[core] % len(replicas))
                    assert source.base == replicas[rank].address.base
                stale = worker.register(target)
                worker.unregister(stale)
                with (
                    patch.object(worker, "_submit_l2_locked", wraps=worker._submit_l2_locked) as submit,
                    pytest.raises(KeyError, match="not live"),
                ):
                    program.launch(worker, stale, scan, CallConfig())
                submit.assert_not_called()
                with SramBinding(worker) as after_rejection:
                    pass
                after_rejection.close()
        finally:
            try:
                scan.batch.close()
            finally:
                if handle is not None and scan.batch._state == "closed":
                    worker.unregister(handle)


@pytest.mark.parametrize(
    "case, variant",
    [*((case, "default") for case in samples.C2_CASES), ("fixed_batch", "remapped"), ("fixed_batch", "bound-cache")],
)
def test_c2_retrieval(case, variant, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs(case, ratio=2)
    if variant == "remapped":
        inputs["core_ids"] = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        if variant == "bound-cache":
            inputs = bound_scan_inputs(worker, inputs, st_device_ids)
            with pytest.raises(ValueError, match="page table"):
                program.prepare(worker, dict(inputs, start=131064), mode=RetrievalMode.C2)
        scan = program.prepare(worker, inputs, mode=RetrievalMode.C2)
        try:
            assert len(scan.outputs["selection_fa"]) == 80
            expected_cores = tuple(physical_core_id(owner, inputs.get("core_ids")) for owner in range(CORES))
            for (token, half, lane), endpoint in scan.outputs["selection_fa"].items():
                owner = LI_GROUPS[token][5 * half + lane]
                assert (endpoint.child, endpoint.core, endpoint.device_id) == (
                    0,
                    expected_cores[owner],
                    scan.device_ids[0],
                )
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2 if case == "fixed_batch" else 1):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = check_retrieval(worker, scan, golden.C2_REFERENCE, inputs)
                    check_scan_headers(worker, scan, views)
                    assert golden.verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
            if variant == "bound-cache":
                assert scan.outputs["compressed_pool"] is inputs["main_cache"]["pool"]
                assert scan.outputs["split_k"] is inputs["index_cache"]["split_k"]
        finally:
            scan.batch.close()


def test_c2_external_fa_receiver(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify C2 FA publication when a receiver Core lies outside the 120 Scan Cores."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs("fixed_batch", ratio=2)
    scan_cores = tuple(range(CORES))
    ext_core = 128
    inputs["core_ids"] = scan_cores
    orig_fa_sites = program._fa_sites

    def remapped_fa_sites(plan):
        sites = orig_fa_sites(plan)
        moved = {}
        for site, fa in sites.items():
            moved[(0, ext_core) if fa == (0, 0, 1) else site] = fa
        return moved

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(program, "_fa_sites", side_effect=remapped_fa_sites):
            scan = program.prepare(worker, inputs, mode=RetrievalMode.C2)
        handle = None
        try:
            ext_ep = scan.outputs["selection_fa"][0, 0, 1]
            assert ext_ep.core == ext_core and ext_core not in scan_cores
            assert ext_ep.device_id == st_device_ids[0]
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = check_retrieval(worker, scan, golden.C2_REFERENCE, inputs)
                    check_scan_headers(worker, scan, views)
                    assert golden.verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
        finally:
            try:
                scan.batch.close()
            finally:
                if handle is not None and scan.batch._state == "closed":
                    worker.unregister(handle)


def test_c2_external_cache_and_fa_overlap(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify C2 retrieval when an external Core acts as both Cache Server and FA Receiver."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    base = samples.make_inputs("fixed_batch", ratio=2)
    scan_cores = tuple(range(8, 8 + CORES))
    base["core_ids"] = scan_cores
    orig_fa_sites = program._fa_sites

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        inputs = bound_scan_inputs(worker, base, st_device_ids)
        cache_cores = sorted({ep.core for ep in inputs["index_cache"]["split_k"]["endpoints"].values()})
        assert len(cache_cores) == 8 and set(cache_cores).isdisjoint(scan_cores)
        overlap_core = cache_cores[0]

        def remapped_fa_sites(plan):
            sites = orig_fa_sites(plan)
            moved = {}
            for site, fa in sites.items():
                moved[(0, overlap_core) if fa == (0, 0, 1) else site] = fa
            return moved

        with patch.object(program, "_fa_sites", side_effect=remapped_fa_sites):
            scan = program.prepare(worker, inputs, mode=RetrievalMode.C2)
        handle = None
        try:
            assert len(scan.arenas) == CORES
            assert scan.outputs["selection_fa"][0, 0, 1].core == overlap_core
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = check_retrieval(worker, scan, golden.C2_REFERENCE, inputs)
                    check_scan_headers(worker, scan, views)
                    assert golden.verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
        finally:
            try:
                scan.batch.close()
            finally:
                if handle is not None and scan.batch._state == "closed":
                    worker.unregister(handle)


# ── Resource Planning ─────────────────


@pytest.mark.parametrize("start", [8, 131064])
@pytest.mark.parametrize("rescan", [False, True])
def test_c1_fields(start, rescan, st_platform, st_device_ids):
    inputs, placement = samples.c1_request(start, rescan)
    table = inputs["index"]["history"][0]
    weights, workspace = program.scan_plan(inputs, placement)
    assert not weights and len(workspace) == 120
    full = start == 131064
    pages = {}
    for t, group in enumerate(placement.sites):
        blocks = (start + t + 8) // 8
        for s, (_, core) in enumerate(group):
            if placement.rows[t][s] and (core >= 8 or rescan):
                pages[core] = table if rescan else table[(blocks * s // 15) // 16 : (blocks * (s + 1) // 15 + 15) // 16]
    assert len(pages) == ((120 if rescan else 112) if full else 16)
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with SramBinding(worker) as batch:
            if rescan and not full:
                invalid = inputs["incoming"]["candidates"].copy()
                invalid[0, -1] = 0
                with pytest.raises(ValueError, match="candidate header"):
                    program.bind_scan_fields(
                        batch, dict(inputs, incoming=dict(inputs["incoming"], candidates=invalid)), placement
                    )
            scan = program.bind_scan_fields(batch, inputs, placement)
            wrong = list(scan["headers"])
            wrong[1], wrong[6] = wrong[6], wrong[1]
            with pytest.raises(ValueError, match="replica"):
                attention.bind_fa_fields(
                    batch, inputs, c1=True, scan=wrong, main=dict(table=table, slots=len(table) * 128)
                )
            main = dict(table=table, slots=len(table) * 128)
            if full:
                with pytest.raises(ValueError, match="page order"):
                    attention.bind_fa_fields(
                        batch, inputs, c1=True, scan=scan["headers"], main=dict(main, table=table[::-1])
                    )
            fa = attention.bind_fa_fields(batch, inputs, c1=True, scan=scan["headers"], main=main)
        try:
            lanes = 4 if full else 1
            assert len(fa["roots"]["FA.pages.C1"]) == 8 * lanes - int(not rescan)
            assert len(fa["roots"]["fa_length"]) == 16 * lanes
            assert len(fa["roots"]["fa_mask"]) == 80 - 16 * lanes
            assert len(fa["result"]) == 16
            assert all(
                DataType(x.dtype) == DataType.UINT8 for key in ("fa_length", "fa_mask") for x in fa["roots"][key]
            )
            assert tuple(ep.core for ep in scan["headers"]) == tuple(
                c for group in placement.sites for _, c in group[:10]
            )
            assert scan["selected_positions"] == scan["headers"][::10]
            _check_c1_columns(worker, scan, inputs, placement, pages)
        finally:
            batch.close()


# ── Results ───────────────────────────


def _check_c1_columns(worker, scan, inputs, placement, pages):
    start, rescan = placement.start, placement.rescan
    full = start == 131064
    device = scan["headers"][0].device_id
    ranks = {core: t for t, group in enumerate(placement.sites) for _, core in group}
    cursor = 0
    for field, owners in (
        ("Scan.pages.C1", pages),
        ("C1.candidate", ranks),
        ("C1.fa", {ep.core for ep in scan["headers"]}),
    ):
        for tensor, core in zip(scan["roots"][field], sorted(owners), strict=True):
            tag = scan["args"].tag(cursor)
            cursor += 1
            assert DataType(tensor.dtype) == DataType.UINT8
            addr, size = native_span(tensor)
            window = worker.device_memory().get_base_addr(coreid=core)
            assert addr % 4 == 0 and window.base <= addr <= window.base + window.nbytes - size
            ep = Endpoint(window + (addr - window.base), size, 0, core, device)
            t = ranks[core]
            if field == "Scan.pages.C1":
                assert tag == TensorArgType.INPUT
                np.testing.assert_array_equal(read(worker, ep, "<u4", (-1,)), pages[core])
                continue
            candidate = field == "C1.candidate"
            assert size == (8196 if candidate else 2052)
            if candidate and rescan:
                assert tag == TensorArgType.INPUT
                expected = np.r_[inputs["incoming"]["lengths"][t], inputs["incoming"]["candidates"][t]]
                np.testing.assert_array_equal(read(worker, ep, "<i4", (-1,)), expected)
            elif full:
                assert tag == TensorArgType.OUTPUT_EXISTING
            else:
                assert tag == TensorArgType.INOUT
                live = 4 * (1 + ((start + t + 8) // 8 if candidate else start + t + 1))
                assert np.all(read(worker, ep.slice(live, size - live), "<i4", (-1,)) == -1)
    assert cursor == scan["args"].tensor_count()
