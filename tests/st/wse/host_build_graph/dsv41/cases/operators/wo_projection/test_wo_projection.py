# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check WO Projection on one Device."""

import json
import os
from collections import Counter

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.swimlane import _execution_ends, _select_records
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_wo_calls
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.wo_hc.resident_chain import _check_reduce_scatter
from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection import golden as projection_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def run_projection(worker, binding, chip, config):
    """Retire only this call's registration once the device has released it."""
    batch = binding["batch"]
    if batch.worker is not worker:
        raise ValueError("WO projection belongs to another Worker")
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", None):
        raise RuntimeError("WO projection requires Worker teardown")
    handle = worker.register(chip)
    run = None
    try:
        run = wo_projection.launch(worker, handle, binding, config)
        batch.wait(run, timeout=180)
    except BaseException:
        if batch._state in ("quarantined", "interrupted") or (run is not None and not run.finalized):
            worker._dsv41_pending = (batch, handle)
        else:
            try:
                worker.unregister(handle)
            except BaseException as retirement:
                worker._dsv41_lost_registration = [(handle, type(retirement).__name__, str(retirement))]
        raise
    try:
        worker.unregister(handle)
    except BaseException as error:
        worker._dsv41_lost_registration = [(handle, type(error).__name__, str(error))]
        raise
    return run


def _check_dma(capture, device, cores):
    """One standalone WO task sends eight FP32 rows to each other owner."""
    traffic = Counter()
    for transfer in capture["dma_records"]:
        if transfer["phase"] != "submit":
            continue
        assert transfer["src_device_id"] == transfer["dst_device_id"] == device
        assert transfer["core_id"] == transfer["src_core"] and transfer["notify_op"] == "add_bytes"
        assert transfer["rows"] == 1 and transfer["row_bytes"] == transfer["notify_bytes"] == 256
        traffic[transfer["src_core"], transfer["dst_core"]] += 1
    assert traffic == {(src, dst): 8 for src in cores[:64] for dst in cores if src != dst}
    assert sum(traffic.values()) == 40_448


def _check_sync(path, device, cores):
    rows, headers, issues = read_records(
        path, folders=[path], capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1, issues
    assert len(kernels) == len(cores) == 80
    check_wo_calls(kernels.values(), rounds, device, cores, 0, group=(0, 2))


def _check_execution(path, device, cores, chip_level):
    calendar = json.loads((path / "calendar.json").read_bytes())
    jobs = [(core, job) for core, row in enumerate(calendar["cores"]) for job in row]
    assert sorted((job["block"], core) for core, job in jobs) == list(enumerate(cores))
    for _, job in jobs:
        assert job["task"] == 0 and job["sync_start"]
    if chip_level:
        capture = json.loads((path / "chip_swimlane_records.json").read_bytes())
        records, _ = _select_records(capture, 1)
        ends = _execution_ends(records)
        assert sorted((e["task_id"], e["block_idx"], e["core_id"]) for e in ends.values()) == [
            (0, rank, core) for rank, core in enumerate(cores)
        ]
        _check_dma(capture, device, cores)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        _check_sync(path, device, cores)


def _run(worker, binding, tmp_path, st_platform, compensated, chip_level):
    config = CallConfig()
    config.enable_dep_gen = True
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(tmp_path / "capture")
    chip = wo_projection.build_fields(st_platform, build_dir=tmp_path / "build", compensated_wo_a=compensated)
    run_projection(worker, binding, chip, config)


@pytest.mark.parametrize("case", samples.cases)
@pytest.mark.parametrize("compensated", [False, True], ids=["standard", "compensated"])
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch, compensated, request):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = wo_projection.prepare_fields(worker, inputs)
        chip_level = requested_chip_level(request, default=1)
        _run(worker, binding, tmp_path, st_platform, compensated, chip_level)
        cores = tuple(36 * (rank % 4) + rank // 4 for rank in range(80))
        _check_execution(tmp_path / "capture", st_device_ids[0], cores, chip_level)
        endpoints = wo_projection.output_bindings(worker, binding)["attention_out"]
        assert tuple(ep.core for ep in endpoints) == cores
        actual = {rank: read(worker, endpoint, "bf16", (8, 64)) for rank, endpoint in enumerate(endpoints)}
        _check_reduce_scatter(worker, binding, np.stack(list(actual.values())))
        errors, checked = projection_golden.check_precision(case, {"attention_out": actual})
        assert checked == 8 * 5120 and not errors, "\n".join(errors)
        binding["batch"].close()
