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

from tests.st.wse.host_build_graph.dsv41.cases.common import SWAPPED_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    bound_scan_inputs,
    check_retrieval,
    verify_scan_sources,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, LI_GROUPS, REGION_CORES, physical_core_id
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
        inputs["core_ids"] = SWAPPED_CORE_IDS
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


@pytest.mark.parametrize("bound_cache", [False, True])
def test_c2_cross_query_fa_receiver(bound_cache, tmp_path, st_platform, st_device_ids, monkeypatch):
    """Send token 0's selection to another query's Scan block, optionally sharing a cache server."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs("fixed_batch")
    scan_cores = tuple((owner + REGION_CORES) % CORES for owner in range(CORES))
    inputs["core_ids"] = scan_cores
    # Stripe 10 is outside the ten FA lanes. Rotation places it on cache Core 2.
    receiver = scan_cores[LI_GROUPS[6][10]]
    assert receiver not in {scan_cores[owner] for owner in LI_GROUPS[0]}
    orig_fa_sites = retrieval_deploy._fa_sites

    def remapped_fa_sites(plan):
        sites = orig_fa_sites(plan)
        assert (0, receiver) not in sites
        return {(0, receiver) if fa == (0, 0, 1) else site: fa for site, fa in sites.items()}

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        if bound_cache:
            inputs = bound_scan_inputs(worker, inputs, st_device_ids)
            cache_cores = {ep.core for ep in inputs["index_cache"]["split_k"]["endpoints"].values()}
            assert len(cache_cores) == 8 and receiver in cache_cores

        with patch.object(retrieval_deploy, "_fa_sites", side_effect=remapped_fa_sites):
            scan = program.prepare(worker, inputs, mode=RetrievalMode.C2)
        handle = None
        try:
            assert scan.task_args.tensor_count() == CORES * 5
            assert {a.core for a in scan.arenas.values()} == set(range(CORES))
            assert len(scan.outputs["selection_fa"]) == 80
            endpoint = scan.outputs["selection_fa"][0, 0, 1]
            assert (endpoint.core, endpoint.device_id) == (receiver, st_device_ids[0])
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
