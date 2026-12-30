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
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TaskArgs

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    assert_front_branch_independence,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, FA_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa import golden
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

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
    built = program.build(build_dir=tmp_path / "build", with_engram=case == "with_engram")
    stage_placements = None
    if remapped:
        cores = tuple(physical_core_id(i) for i in range(CORES))
        stage_placements = {
            "wo_input": (143, *cores[1:]),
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
            assert sum(bool(row) for row in calendar["cores"]) == 120 + remapped
            if remapped:
                assert calendar["cores"][143]
            check_graphs(tmp_path, engram=case == "with_engram")
        finally:
            binding.batch.close()


def audit_launch(binding, arguments):
    roots = program.validate_fields(binding, arguments)
    assert len(roots["Window"]) == len(roots["compact"]) == 80
    # Each gathered query and writable history belong to the same physical receiver.
    front = binding.stages["mla"]["roots"]
    receivers = sorted(physical_core_id(owner) for group in FA_GROUPS for owner in group)
    for j, core in enumerate(receivers):
        window, query = front["Window"][j], front["compact"][j]
        assert window.core == query.core == core
        assert roots["Window"][j] == window.tensor(shapes=(256, 544))
        assert roots["compact"][j] == query.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
    for j, group in enumerate(FA_GROUPS):
        result = binding.stages["fa"]["result"][j]
        assert result.core == physical_core_id(group[0])
        assert roots["fa_result"][j] == result.tensor()
    assert len(roots["ModelWeights"]) == len(roots["layer_workspace"]) == 120
    assert len(roots["fa_result"]) == 16
    assert arguments.scalar_count() == 0
    # Swap two same-shaped windows or the two halves of the first attention result.
    for first, name in ((0, "Window"), (1770, "fa_result")):
        wrong = TaskArgs()
        for j in range(arguments.tensor_count()):
            src = first + 1 if j == first else first if j == first + 1 else j
            wrong.add_tensor(arguments.tensor(src), arguments.tag(j))
        with pytest.raises(ValueError, match=name):
            program.validate_fields(binding, wrong)


def check_graphs(work, *, engram=False):
    graph_checks = {
        str(path.relative_to(work)): assert_front_branch_independence(path)
        for path in sorted((work / "capture").rglob("deps.json"))
    }
    assert len(graph_checks) == 1, "one dependency graph is required for L0"
    for name in graph_checks:
        doc = json.loads((work / name).read_bytes())
        indexes = {kid: str(t["task_id"]) for t in doc["tasks"] for kid in t["kernel_ids"] if kid > 0}
        # Standalone K26 uses a single group even when every attention source is local.
        calendar = json.loads((work / name).with_name("calendar.json").read_bytes())
        groups = [g["group_id"] for g in calendar["groups"] if str(g["task"]) == indexes[26]]
        assert groups == [0], groups
        assert 136 not in indexes
        assert (104 in indexes) == engram
        if engram:
            edges = [(str(edge["pred"]), str(edge["succ"])) for edge in doc["edges"] if edge["source"] == "explicit"]
            assert edges.count((indexes[104], indexes[201])) == 1
    (work / "graph-checks.json").write_text(json.dumps(graph_checks, indent=2) + "\n")


def run_case(case, work, *, platform, device_id, chip_level=0):
    work.mkdir(parents=True, exist_ok=True)
    inputs = golden.make_inputs(case)
    expected = context.reference(inputs)
    built = program.build(build_dir=work / "build", with_engram=case == "with_engram")
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(work / "capture")
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, inputs, built=built, config=config)
        try:
            submit.assert_called_once()
            audit_launch(binding, submit.call_args.args[1])
            assert binding.completion.finalized and len(binding.runs) == 1
            assert len(binding.layout["ModelWeights"]) == CORES
            actual = _read_results(worker, binding, expected)
            checks = golden.check(actual, expected)
            check_graphs(work, engram="engram_y" in expected)
            evidence = dict(
                layer=inputs.options["layer"],
                case=case,
                checks=checks,
                functional=dict(attention_sources=True, gate_ffn_devices=True),
                output_names=sorted(actual),
                runs=len(binding.runs),
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            failures = {name: result for name, result in checks.items() if not result["passed"]}
            assert not failures, failures
            return evidence
        finally:
            binding.batch.close()


@pytest.mark.parametrize("context_name", ["short", "128k"])
def test_context(context_name, tmp_path, st_platform, st_device_ids, monkeypatch, request):
    from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.strict_chain.test_strict_chain import (  # noqa: PLC0415
        verify_run,
    )

    root = Path(os.environ.get("DSV41_LAYER_WORK", tmp_path)) / "standalone" / context_name
    monkeypatch.setenv("DSV41_FIXTURES", str(root / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    name = "l0_swa"
    case = name if context_name == "short" else name + "_128k"
    if context_name == "128k":
        visible = golden.make_inputs(case).sliding[0]
        lengths = np.arange(131065, 131073)
        np.testing.assert_array_equal(visible, (lengths[:, None] - 128 + np.arange(128)) % 256)
    level = requested_chip_level(request)
    evidence = run_case(case, root / name, platform=st_platform, device_id=st_device_ids[0], chip_level=level)
    verify_run(root, 0, context_name, True, evidence, level)


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    expected = context.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name in ("weights", "c2_state") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name == "engram_y" or name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)
