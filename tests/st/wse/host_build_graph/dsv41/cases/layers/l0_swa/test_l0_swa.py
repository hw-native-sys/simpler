# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the full L0 graph using the original layer outputs and a single Host submission."""

import json
import uuid
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common import SWAPPED_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.graph_dependencies import assert_front_branch_independence
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.runner import audit_launch, check_graphs
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _read_results(worker, binding, expected):
    specs = {
        name: dict(
            owners=list(range(len(binding.outputs[name]))),
            endpoints=binding.outputs[name],
            storage_dtype="bf16" if name == "engram_y" or name.endswith("_result") else value.dtype.str,
        )
        for name, value in expected.items()
    }
    return collect(worker, binding, expected, specs=specs)


@pytest.mark.parametrize("case", ["l0_swa", "with_engram", "remapped_output_stages"])
def test_whole_layer(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    remapped = case == "remapped_output_stages"
    inputs = golden.make_inputs("l0_swa" if remapped else case)
    expected = golden.reference(inputs)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    built = program.build(build_dir=tmp_path / "build")
    stage_placements = None
    if remapped:
        cores = tuple(physical_core_id(i) for i in range(CORES))
        stage_placements = {
            "wo_input": SWAPPED_CORE_IDS,
            "wo_projection": (*cores[1:4], cores[0], *cores[4:]),
            "hc_ffn": (*cores[1:8], cores[0], *cores[8:]),
            "gate": (*cores[1:2], cores[0], *cores[2:]),
            "ffn": (*cores[1:3], cores[0], *cores[3:]),
        }
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, inputs, built=built, config=config, stage_placements=stage_placements)
        try:
            submit.assert_called_once()
            audit_launch(binding, submit.call_args.args[1])
            assert len(binding.runs) == 1 and binding.completion.finalized
            checks = golden.check(_read_results(worker, binding, expected), expected)
            assert all(result["passed"] for result in checks.values()), {
                name: result for name, result in checks.items() if not result["passed"]
            }
            calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
            assert len(calendar["cores"]) == CORES and all(calendar["cores"])
            if remapped:
                assert binding.stages["wo_input"]["cores"][0] == SWAPPED_CORE_IDS[0]
                graph = json.loads((tmp_path / "capture/deps.json").read_text())
                (wo_input,) = (task["task_id"] for task in graph["tasks"] if 26 in task["kernel_ids"])
                assert any(
                    job["task"] == int(wo_input) and job["block"] == 0 for job in calendar["cores"][SWAPPED_CORE_IDS[0]]
                )
            check_graphs(tmp_path, engram=case == "with_engram")
        finally:
            binding.batch.close()


def _check_precision(actual, expected, *, changed):
    limits = {f"slot{i}_result": n for i, n in enumerate((1257, 1474, 1394, 1483))} if changed else {}
    checks = golden.check(actual, expected)
    assert len(checks) == 110 and limits.keys() <= checks.keys()
    for name, result in checks.items():
        if not result["passed"]:
            assert name in limits, (name, result)
            (owner,) = result["owners"]
            assert owner["bad"] <= limits[name] and owner["nrms"] <= result["max_nrms"], (name, result)


def test_changed_input(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    original = golden.make_inputs("l0_swa")
    operands, gamma = original.front
    changed_x = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
    changed = replace(original, front=((changed_x, *operands[1:]), gamma))
    expected, changed_expected = golden.reference(original), golden.reference(changed)
    built = program.build(build_dir=tmp_path / "build")
    worker_options = dict(
        spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph"
    )

    def run(worker, handle, binding, name, *, compiled_for=None):
        capture = tmp_path / name
        config = CallConfig()
        config.output_prefix = str(capture)
        config.enable_dep_gen = True
        config.enable_chip_swimlane = 2
        with (
            patch.object(worker, "copy_to", wraps=worker.copy_to) as copies,
            patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        ):
            program.complete(binding, program.launch(worker, handle, binding, config, compiled_for=compiled_for))
        copies.assert_not_called()
        submit.assert_called_once()
        audit_launch(binding, submit.call_args.args[1])
        program.output_bindings(binding)
        assert_front_branch_independence(capture / "deps.json")
        trace = generate_group_trace(capture)["metadata"]
        assert trace["status"] == "complete", trace["diagnostics"]
        assert trace["dispatches"] == 1 and trace["barrier_rounds"] > 0
        assert trace["member_waits"] > 0 and trace["kernel_intervals"] > 0

    with Worker(**worker_options) as worker:
        worker.init()
        binding = program.prepare(worker, original, built=built)
        manifest = binding.bindings._layout()
        handle = worker.register(program.compile(built, binding.bindings, binding.stages))
        try:
            run(worker, handle, binding, "original")
            first = _read_results(worker, binding, expected)
            _check_precision(first, expected, changed=False)
            run(worker, handle, binding, "replay")
            replay = _read_results(worker, binding, expected)
            for name in first:
                np.testing.assert_array_equal(replay[name], first[name], err_msg=name)
            compiled_for = binding
            binding = program.prepare(worker, changed, built=built)
            assert binding.bindings._layout() == manifest
            run(worker, handle, binding, "rebind", compiled_for=compiled_for)
            rebound = _read_results(worker, binding, changed_expected)
            _check_precision(rebound, changed_expected, changed=True)
            assert not np.array_equal(rebound["window"], first["window"])
        finally:
            binding.batch.close()
            worker.unregister(handle)
    with Worker(**worker_options) as worker:
        worker.init()
        binding = program.prepare(worker, changed, built=built)
        handle = worker.register(program.compile(built, binding.bindings, binding.stages))
        try:
            run(worker, handle, binding, "fresh")
            fresh = _read_results(worker, binding, changed_expected)
            _check_precision(fresh, changed_expected, changed=True)
            for name in fresh:
                np.testing.assert_array_equal(rebound[name], fresh[name], err_msg=name)
        finally:
            binding.batch.close()
            worker.unregister(handle)
