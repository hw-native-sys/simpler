# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full retrieval cases on the original eight SRAM cache owners."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.c1_candidate_capacity import application as capacity
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import check_selection
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import (
    check_groups,
    check_retrieval_registration,
    verify_full_scan,
)
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import (
    check_candidate_segments,
    check_scan_args,
    check_scan_headers,
    invoke,
    measure_initialization,
)
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import bind_index_cache, bind_main_cache
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import launch, prepare
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application, golden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, endpoint, *, bf16=False, shape=None):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        value = np.frombuffer(host.host_view(), dtype="<u2" if bf16 else "<i4").copy()
    finally:
        worker.release_buffer(host)
    if bf16:
        value = (value.astype("<u4") << 16).view("<f4")
    return value.reshape(shape) if shape else value


def _run_whole_operator(
    case,
    tmp_path,
    st_platform,
    st_device_ids,
    native_profile,
    *,
    chip_level,
    bound_cache=False,
    remap=False,
    fanout=False,
):
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert st_platform == "wsesim" and len(devices) == 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    scenario = capacity if case == "candidate_capacity" else application
    scenario_case = "capacity" if scenario is capacity else case
    program = scenario.build_program(tmp_path / "build", pto_isa_root=None)
    check_retrieval_registration(program)
    views = {}
    outputs = {}
    checks = []
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            owners = range(120)
            if remap:
                owners = tuple(30 * c + (29 - 7 * b + c) % 30 for c in range(4) for b in range(30))
                inputs = dict(inputs, scope_owners=owners)
            if fanout:
                with pytest.raises(ValueError, match="overlaps"):
                    scenario.deploy(worker, dict(inputs, candidate_offset=128), device_ids=devices)
                inputs = dict(inputs, candidate_offset=6 << 20)
            bound_inputs = inputs
            global_offset = 0
            if bound_cache:
                initial = inputs["read_only_cache"]
                # Prepare externally owned input state using the public cache contract.
                main = bind_main_cache(
                    worker,
                    initial["pool"],
                    inputs["table"],
                    owners=range(8),
                    offset=0,
                    page_offset=0x3000000,
                    device_ids=devices,
                )
                pages = bind_index_cache(
                    worker,
                    *inputs["history"][:2],
                    owners=range(8),
                    offsets=dict(
                        split_k=0x1000000,
                        split_s=0x2000000,
                        combined_k=0x2100000,
                        split_pages=0x3001000,
                        combined_pages=0x3002000,
                    ),
                    initial=initial,
                    device_ids=devices,
                )
                bound_inputs = dict(inputs, main_cache=main, index_cache=pages)
                with pytest.raises(ValueError, match="page table"):
                    scenario.deploy(worker, dict(bound_inputs, start=256), device_ids=devices)
            with measure_initialization(tmp_path / "preparation", pool=not bound_cache) as prepared:
                deployment = scenario.deploy(worker, bound_inputs, device_ids=devices, global_offset=global_offset)
            check_scan_headers(worker, deployment, bound_inputs, prepared)
            assert len(deployment.fixed_writes) == (200 if fanout else 88)
            if bound_cache:
                assert deployment.next_global_offset >= main["pool"]["nbytes"]
                assert deployment.outputs["compressed_pool"] is main["pool"]
                assert deployment.outputs["split_k"] is pages["split_k"]
            handle = worker.register(program)
            previous = {}
            evidence = []
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = chip_level
                config.output_prefix = str(tmp_path / f"run_{generation}")

                args = invoke(
                    worker, lambda: launch(worker, handle, deployment, config), config, devices, (138,), timeout=2400
                )
                for child, task in enumerate(args):
                    check_scan_args(deployment, child, task)
                evidence.append(verify_full_scan(worker, deployment))
                check_candidate_segments(
                    worker, deployment, require_moved=case in ("candidate_capacity", "history_128k")
                )
                for name, endpoints in deployment.output_addresses.items():
                    if not endpoints or (name == "scan_scores" and not inputs.get("observe_scores")):
                        continue
                    is_bf16 = name in ("scan_weights", "scan_scores")
                    views[name] = {
                        owner: read(worker, endpoint, bf16=is_bf16, shape=(1, 32) if name == "scan_weights" else None)
                        for owner, endpoint in endpoints.items()
                    }
                selections = deployment.outputs["selection_fa"]
                assert len(selections) == 80
                for (token, half, lane), endpoint in selections.items():
                    owner = LI_GROUPS[token][5 * half + lane]
                    assert (endpoint.child, endpoint.core) == divmod(owners[owner], 30)
                    np.testing.assert_array_equal(
                        read(worker, endpoint), views["selected_positions"][LI_GROUPS[token][0]]
                    )
                evidence[-1]["selection_replicas"] = len(selections)
                if fanout:
                    pool = deployment.outputs["cand_pool"]
                    assert set(pool) == set(range(120))
                    for group in LI_GROUPS:
                        root = deployment.output_addresses["candidate_blocks"][group[0]]
                        assert root is pool[group[0]]
                        for rank in group:
                            ep = pool[rank]
                            assert (ep.child, ep.core) == divmod(owners[rank], 30)
                            assert ep.nbytes == 8196
                            np.testing.assert_array_equal(read(worker, ep), views["candidate_blocks"][group[0]])
                    evidence[-1]["candidate_replicas"] = len(pool)
                if previous:
                    for name, fields in views.items():
                        for owner, value in fields.items():
                            np.testing.assert_array_equal(value, previous[name][owner])
                previous = {
                    name: {owner: value.copy() for owner, value in fields.items()} for name, fields in views.items()
                }
            worker.unregister(handle)
            deployment.batch.close()
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence), indent=2) + "\n"
            )
            outputs.update(
                {name: np.stack([fields[owner] for owner in sorted(fields)]) for name, fields in views.items()}
            )
            return outputs

        groups = {}

        def compare(actual, expected=None, *, final_check=None):
            name = next(name for name, value in outputs.items() if value is actual)
            if final_check is not None:
                groups.setdefault(final_check, []).append(name)
            else:
                assert actual.dtype == expected.dtype
                np.testing.assert_array_equal(actual, expected)
                checks.append(dict(output=name, check="exact", elements=actual.size))

        scenario.example(scenario_case, run, compare)
        checks.extend(check_groups(scenario_case, scenario.final_checks, groups, views))
        (tmp_path / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    finally:
        worker.close()


@pytest.mark.parametrize("case", application.cases)
def test_c1_retrieval(request, case, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        case, tmp_path, st_platform, st_device_ids, native_profile, chip_level=requested_chip_level(request)
    )


def test_c1_retrieval_bound_cache(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        bound_cache=True,
    )


def test_c1_retrieval_remapped(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        remap=True,
    )


def test_c1_candidate_delivery(request, tmp_path, st_platform, st_device_ids, native_profile):
    _run_whole_operator(
        "fixed_batch",
        tmp_path,
        st_platform,
        st_device_ids,
        native_profile,
        chip_level=requested_chip_level(request),
        fanout=True,
        remap=True,
    )


def _check_public_headers(worker, scan, data, mode):
    views = {
        name: {owner: read(worker, ep) for owner, ep in scan.output_addresses[name].items()}
        for name in ("selected_positions", "candidate_blocks")
    }
    rescan = "cand_pool" in data
    if rescan:
        data = dict(
            data,
            query=data["query_codes"],
            weight=data["scan_weights"],
            blocks=data["cand_pool"],
            combined=data["read_only_cache"]["combined_k"],
            combined_pages=data["history"][1],
        )
    errors, count = check_selection(
        data, views, 1, rescan, check_attention=False, ordered=True, cutoff_last=mode is RetrievalMode.C2
    )
    assert count > 0 and not errors, errors
    for (token, _, _), ep in scan.outputs.get("selection_fa", {}).items():
        np.testing.assert_array_equal(read(worker, ep), views["selected_positions"][LI_GROUPS[token][0]])
    if "cand_pool" in scan.outputs:
        for group in LI_GROUPS:
            for rank in group:
                ep = scan.outputs["cand_pool"][rank]
                np.testing.assert_array_equal(read(worker, ep), views["candidate_blocks"][group[0]])
    return tuple(row.tobytes() for values in views.values() for row in values.values())


def _check_static_fields(worker, scan, mode, monkeypatch):
    """Probe the actual metadata and each present directory before replay."""
    names = {"cache", "summaries", "return"}
    if mode is RetrievalMode.C1:
        names.update(("header", "block"))
    checked = {}
    for site, frame in scan.frames.items():
        arena = scan.arenas[site]
        offset, size = frame.slots["meta"]
        assert offset == 0 and size in (16, 128)
        checked.setdefault(f"metadata{size}", arena.slice(offset, size))
        for name in names & frame.slots.keys():
            if frame.slots[name][1]:
                checked.setdefault(name, arena.slice(*frame.slots[name]))
    assert {"cache", "metadata128"} <= checked.keys()
    with monkeypatch.context() as guard:
        guard.setattr(Worker, "copy_to", lambda *_: pytest.fail("Scan field replacement reached H2D"))
        for ep in checked.values():
            with pytest.raises(ValueError, match="overlaps retained"):
                upload(worker, ep.address + (ep.nbytes - 1), b"\x00")
    scan.validate()


def _reject_occupied_header(worker, data, devices, monkeypatch):
    memory = worker.device_memory(worker_id=0)
    anchor = memory.alloc_local((0,), shape=(128,), dtype=DataType.UINT8)

    def reject(*args, **kwargs):
        pytest.fail("occupied selection header reached H2D")

    try:
        with monkeypatch.context() as guard:
            guard.setattr(Worker, "copy_to", reject)
            with pytest.raises(ValueError, match="low SRAM allocation"):
                application.deploy(worker, data, device_ids=devices)
    finally:
        memory.free_local(anchor)
    assert not worker._fixed_allocations


def test_c1_tail_rebind(request, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    """Fully overwrite both headers, shrink them at the same addresses and expand them again."""
    devices = tuple(st_device_ids)
    assert native_profile["hardware"]["core_count"] == 30 and len(devices) == 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    short = golden.make_inputs("fixed_batch")
    long = dict(golden.make_inputs("candidate_capacity"), candidate_offset=6 << 20)
    full = dict(short, cand_pool=[[0, 1]] * 8)
    sparse = dict(short, cand_pool=[[], [0], [1], [1, 0], [], [1], [0], []])
    sequence = (
        ("long", long),
        ("short", dict(short, candidate_offset=6 << 20)),
        ("long", long),
        ("full", full),
        ("sparse", sparse),
        ("full", full),
        ("c2", short),
    )
    try:
        worker.init()
        _reject_occupied_header(worker, short, devices, monkeypatch)
        handle = worker.register(application.build_program(tmp_path / "build"))
        originals, locations = {}, {}
        previous = None
        for step, (name, data) in enumerate(sequence):
            mode = RetrievalMode.C2 if name == "c2" else RetrievalMode.C1
            with measure_initialization(tmp_path / f"prepare-{step}", pool="cand_pool" not in data) as prepared:
                scan = prepare(worker, data, mode=mode, device_ids=devices)
            check_scan_headers(worker, scan, data, prepared)
            if previous is not None:
                with pytest.raises(ValueError, match="generation"):
                    previous.validate()
            for field in ("selection_fa", "cand_pool"):
                sites = tuple(r.starts for r in scan.fixed_regions if r.name == field)
                if sites:
                    assert sites == locations.setdefault(field, sites)
            for replay in (False, True):
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"{step}-{int(replay)}")
                submitted = invoke(
                    worker,
                    lambda: launch(worker, handle, scan, config),
                    config,
                    devices,
                    (138,),
                    timeout=2400,
                )
                for child, args in enumerate(submitted):
                    check_scan_args(scan, child, args)
                if not replay:
                    _check_static_fields(worker, scan, mode, monkeypatch)
                current = _check_public_headers(worker, scan, data, mode)
                assert current == originals.setdefault(name, current)
            previous = scan
        assert {name: len(set(sites)) for name, sites in locations.items()} == {"selection_fa": 80, "cand_pool": 120}
        assert originals["long"] != originals["short"] and originals["full"] != originals["sparse"]
        worker.unregister(handle)
        previous.batch.close()
        assert not worker._fixed_allocations
    finally:
        worker.close()
