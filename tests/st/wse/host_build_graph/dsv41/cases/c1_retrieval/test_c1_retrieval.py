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
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import check_selection
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    bound_scan_inputs,
    check_retrieval,
    read,
    verify_scan_sources,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program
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
    [*((case, "default") for case in application.cases), ("fixed_batch", "delivery"), ("fixed_batch", "bound-cache")],
)
def test_c1_retrieval(case, variant, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    if variant == "delivery":
        inputs["core_ids"] = (143, *(physical_core_id(owner) for owner in range(1, CORES)))
        inputs["candidate_offset"] = 6 << 20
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
                    assert verify_scan_sources(worker, scan) > 0
                    if previous is not None:
                        for name, rows in views.items():
                            for owner, row in rows.items():
                                np.testing.assert_array_equal(row, previous[name][owner])
                    previous = views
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
                for group in LI_GROUPS:
                    for rank in group:
                        value = read(worker, scan.outputs["cand_pool"][rank], "<i4", (1, -1))
                        np.testing.assert_array_equal(value, views["candidate_blocks"][group[0]])
                stale = worker.register(target)
                worker.unregister(stale)
                with (
                    patch.object(program.storage, "begin_writes", wraps=program.storage.begin_writes) as writes,
                    pytest.raises(KeyError, match="not live"),
                ):
                    program.launch(worker, stale, scan, CallConfig())
                writes.assert_not_called()
                with SramBinding(worker) as after_rejection:
                    pass
                after_rejection.close()
        finally:
            try:
                scan.batch.close()
            finally:
                if handle is not None and scan.batch._state == "closed":
                    worker.unregister(handle)


def test_c1_tail_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    short = dict(golden.make_inputs("fixed_batch"), candidate_offset=6 << 20)
    long = dict(golden.make_inputs("candidate_capacity"), candidate_offset=6 << 20)
    full = dict(short, cand_pool=[[0, 1]] * 8)
    sparse = dict(short, cand_pool=[[], [0], [1], [1, 0], [], [1], [0], []])
    del full["candidate_offset"], sparse["candidate_offset"]
    images, regions = {}, {}
    prior = None
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for step, (label, data) in enumerate(
            (("long", long), ("short", short), ("long", long), ("full", full), ("sparse", sparse), ("full", full))
        ):
            scan = program.prepare(worker, data, mode=RetrievalMode.C1)
            if prior is not None:
                with pytest.raises(ValueError, match="generation"):
                    prior.validate()
            handle = worker.register(program.build_program(scan, tmp_path / f"build-{step}"))
            try:
                for field in ("selection_fa", "cand_pool"):
                    sites = tuple(r.starts for r in scan.fixed_regions if r.name == field)
                    if sites:
                        assert sites == regions.setdefault(field, sites)
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = {
                        name: {
                            owner: read(worker, ep, "<i4", (1, -1)) for owner, ep in scan.output_addresses[name].items()
                        }
                        for name in ("selected_positions", "candidate_blocks")
                    }
                    rescan = "cand_pool" in data
                    sample = (
                        dict(
                            data,
                            query=data["query_codes"],
                            weight=data["scan_weights"],
                            blocks=data.get("cand_pool"),
                            combined=data["read_only_cache"]["combined_k"],
                            combined_pages=data["history"][1],
                        )
                        if rescan
                        else data
                    )
                    errors, count = check_selection(sample, views, 1, rescan, check_attention=False, ordered=True)
                    assert count > 0 and not errors, errors
                    contents = tuple(row.tobytes() for values in views.values() for row in values.values())
                    assert contents == images.setdefault(label, contents)
            finally:
                worker.unregister(handle)
            prior = scan
        assert images["long"] != images["short"] and images["full"] != images["sparse"]
        prior.batch.close()
