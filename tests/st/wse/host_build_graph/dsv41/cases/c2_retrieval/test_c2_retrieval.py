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
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    bound_scan_inputs,
    check_retrieval,
    verify_scan_sources,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration import deploy as retrieval_deploy
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode

from . import application, golden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case, variant",
    [*((case, "default") for case in application.cases), ("fixed_batch", "remapped"), ("fixed_batch", "bound-cache")],
)
def test_c2_retrieval(case, variant, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    if variant == "remapped":
        inputs["core_ids"] = (143, *(physical_core_id(owner) for owner in range(1, CORES)))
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
                    views = check_retrieval(worker, scan, golden, inputs)
                    assert verify_scan_sources(worker, scan) > 0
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
    inputs = golden.make_inputs("fixed_batch")
    scan_cores = tuple(range(CORES))
    ext_core = 128
    inputs["core_ids"] = scan_cores
    orig_fa_sites = retrieval_deploy._fa_sites

    def remapped_fa_sites(plan):
        sites = orig_fa_sites(plan)
        moved = {}
        for site, fa in sites.items():
            moved[(0, ext_core) if fa == (0, 0, 1) else site] = fa
        return moved

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(retrieval_deploy, "_fa_sites", side_effect=remapped_fa_sites):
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
                    views = check_retrieval(worker, scan, golden, inputs)
                    assert verify_scan_sources(worker, scan) > 0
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
    base = golden.make_inputs("fixed_batch")
    scan_cores = tuple(range(8, 8 + CORES))
    base["core_ids"] = scan_cores
    orig_fa_sites = retrieval_deploy._fa_sites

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

        with patch.object(retrieval_deploy, "_fa_sites", side_effect=remapped_fa_sites):
            scan = program.prepare(worker, inputs, mode=RetrievalMode.C2)
        handle = None
        try:
            assert scan.task_args.tensor_count() == CORES * 5
            assert scan.outputs["selection_fa"][0, 0, 1].core == overlap_core
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = check_retrieval(worker, scan, golden, inputs)
                    assert verify_scan_sources(worker, scan) > 0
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
