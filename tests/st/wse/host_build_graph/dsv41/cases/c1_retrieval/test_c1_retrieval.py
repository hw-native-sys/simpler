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
from tests.st.wse.host_build_graph.dsv41.common.topology import (
    CORES,
    LI_GROUPS,
    LOGICAL_OWNERS_PER_REGION,
    REGION_CORES,
    RETICLES,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode

from . import application, golden

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _scan_inputs(case, variant):
    inputs = golden.make_inputs(case)
    if variant == "remapped":
        inputs["core_ids"] = tuple(
            region * REGION_CORES + (REGION_CORES - 1 - 5 * index) % REGION_CORES
            for region in range(RETICLES)
            for index in range(LOGICAL_OWNERS_PER_REGION)
        )
    if variant == "delivery":
        inputs["core_ids"] = (143, *(physical_core_id(owner) for owner in range(1, CORES)))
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
        *(pytest.param(case, "default", marks=pytest.mark.manual(["wsesim"])) for case in application.cases),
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
                    assert verify_scan_sources(worker, scan) > 0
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


@pytest.mark.manual(["wsesim"])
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


@pytest.mark.manual(["wsesim"])
def test_c1_uneven_reader_rounds_and_replay(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify independent 2-rank reader pairs under uneven rounds and repeated replay."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    base = golden.make_inputs("candidate_capacity")
    # Skew candidate pool counts across tokens so server cores serve unequal reader rounds (0, 1, 2, 3+).
    uneven = dict(
        base,
        core_ids=(143, *(physical_core_id(owner) for owner in range(1, CORES))),
        cand_pool=[list(range(300)), [], list(range(60)), list(range(500)), [], list(range(15)), list(range(700)), [0]],
    )
    sample = dict(
        uneven,
        query=uneven["query_codes"],
        weight=uneven["scan_weights"],
        blocks=uneven["cand_pool"],
        combined=uneven["read_only_cache"]["combined_k"],
        combined_pages=uneven["history"][1],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        scan = program.prepare(worker, uneven, mode=RetrievalMode.C1)
        handle = None
        try:
            handle = worker.register(program.build_program(scan, tmp_path / "build"))
            counts = {token: len(uneven["cand_pool"][token]) for token in range(8)}
            assert len(set(counts.values())) >= 4
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(3):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    views = {
                        name: {
                            owner: read(worker, ep, "<i4", (1, -1)) for owner, ep in scan.output_addresses[name].items()
                        }
                        for name in ("selected_positions", "candidate_blocks")
                    }
                    errors, count = check_selection(sample, views, 1, True, check_attention=False, ordered=True)
                    assert count > 0 and not errors, errors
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


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("rescan", [False, True])
def test_c1_disjoint_cache_and_scan(rescan, tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify full C1 retrieval and replay when all 8 cache replicas lie outside the 120 Scan Cores."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "candidate_capacity" if rescan else "fixed_batch"
    base = golden.make_inputs(case)
    # Place the 120 Scan Cores on physical Cores 8..127 while bound cache replicas stay on Cores 0..7.
    base["core_ids"] = tuple(range(8, 8 + CORES))
    if rescan:
        base["cand_pool"] = [
            list(range(240)),
            [],
            list(range(80)),
            list(range(480)),
            [],
            list(range(16)),
            list(range(600)),
            [0],
        ]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        inputs = bound_scan_inputs(worker, base, st_device_ids)
        cache_cores = {ep.core for ep in inputs["index_cache"]["split_k"]["endpoints"].values()}
        assert len(cache_cores) == 8 and not (cache_cores & set(base["core_ids"]))
        scan = program.prepare(worker, inputs, mode=RetrievalMode.C1)
        handle = None
        try:
            assert scan.task_args.tensor_count() == CORES * 5
            assert not ({a.core for a in scan.arenas.values()} & cache_cores)
            handle = worker.register(program.build_program(scan, tmp_path / f"build-{int(rescan)}"))
            previous = None
            with patch.object(worker, "copy_to", side_effect=AssertionError("Scan replay uploaded SRAM")):
                for _ in range(2):
                    scan.batch.wait(program.launch(worker, handle, scan, CallConfig()), timeout=300)
                    if rescan:
                        sample = dict(
                            inputs,
                            query=inputs["query_codes"],
                            weight=inputs["scan_weights"],
                            blocks=inputs["cand_pool"],
                            combined=inputs["read_only_cache"]["combined_k"],
                            combined_pages=inputs["history"][1],
                        )
                        views = {
                            name: {
                                owner: read(worker, ep, "<i4", (1, -1))
                                for owner, ep in scan.output_addresses[name].items()
                            }
                            for name in ("selected_positions", "candidate_blocks")
                        }
                        errors, count = check_selection(sample, views, 1, True, check_attention=False, ordered=True)
                        assert count > 0 and not errors, errors
                    else:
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
