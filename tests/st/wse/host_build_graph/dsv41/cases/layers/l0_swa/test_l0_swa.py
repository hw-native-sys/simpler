# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full L0 acceptance across the public entry, physical remaps and replay."""

import json
import uuid
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.orchestrator import Orchestrator
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import check, collect
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.kernels.orchestration.deploy import (
    output_bindings,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from ...common.dispatch_counts import summarize
from .. import context
from . import golden
from .application import cases
from .runner import audit_launch, check_graphs, run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", [*cases, "remapped_devices", "remapped_output_stages", "changed_input"])
def test_whole_layer(request, case, tmp_path, st_device_ids, st_platform, monkeypatch):
    devices = tuple(st_device_ids)
    placement = None
    if case == "changed_input":
        _check_reuse(tmp_path, st_platform, devices, monkeypatch)
        return
    if case == "remapped_devices":
        devices = tuple(sorted(devices)[i] for i in (3, 1, 0, 2))
        _enable_group_capture(monkeypatch)
    if case == "remapped_output_stages":
        counts = {"wo_input": 30, "wo_projection": 20, "hc_ffn": 20, "gate": 30, "ffn": 30}
        placement = {
            name: tuple(tuple((7 * block + 5 * stage + child) % 30 for block in range(count)) for child in range(4))
            for stage, (name, count) in enumerate(counts.items(), start=1)
        }
    work = tmp_path / case
    evidence = run_case(
        case if case in cases else "l0_swa",
        work,
        device_ids=devices,
        chip_level=requested_chip_level(request, default=1),
        stage_placements=placement,
    )
    if evidence["layer"] == 0:
        assert summarize(work)["golden"]
    if case == "remapped_devices":
        assert len(evidence["checks"]) == 110 and evidence["single_dispatch"]
        _group_trace(work)


def _enable_group_capture(monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)


def _group_trace(work):
    trace = generate_group_trace(work / "capture")
    metadata = trace["metadata"]
    assert metadata["status"] == "complete", metadata["diagnostics"]
    assert metadata["dispatches"] == 4 and metadata["barrier_rounds"] > 0
    assert metadata["member_waits"] > 0 and metadata["kernel_intervals"] > 0
    (work / "groups.perfetto.json").write_text(json.dumps(trace) + "\n")
    (work / "groups-summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


def _check_precision(checks, *, changed):
    # Upper bounds observed with the same perturbed Host input on the staged baseline.
    limits = {f"slot{i}_result": n for i, n in enumerate((1257, 1474, 1394, 1483))} if changed else {}
    assert len(checks) == 110 and limits.keys() <= checks.keys()
    for name, result in checks.items():
        if not result["passed"]:
            assert name in limits, (name, result)
            (owner,) = result["owners"]
            assert owner["bad"] <= limits[name] and owner["nrms"] <= result["max_nrms"], (name, result)


def _read_results(worker, binding, expected):
    specs = {
        name: dict(
            owners=list(range(len(binding.outputs[name]))),
            endpoints=binding.outputs[name],
            storage_dtype="bf16" if name.endswith("_result") else value.dtype.str,
        )
        for name, value in expected.items()
    }
    return collect(worker, binding, expected, specs=specs)


def _manifest(binding):
    return (
        binding.bindings.records,
        binding.stages["front"]["bindings"].records,
        binding.stages["swa"]["bindings"].records,
    )


def _check_reuse(tmp_path, st_platform, st_device_ids, monkeypatch):
    _enable_group_capture(monkeypatch)
    inputs = golden.make_inputs("l0_swa")
    operands, gamma = inputs.front
    changed_x = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
    changed = replace(inputs, front=((changed_x, *operands[1:]), gamma))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    submissions = []
    submit = worker.submit

    def counted_submit(*args, **kwargs):
        submissions.append(1)
        return submit(*args, **kwargs)

    monkeypatch.setattr(worker, "submit", counted_submit)
    try:
        worker.init()
        binding = program.prepare(worker, inputs, device_ids=st_device_ids)
        built = program.build(st_platform, build_dir=tmp_path / "build")
        callable_ = program.compile(built, binding.bindings, binding.stages)
        handle = worker.register(callable_)
        assert not submissions
        initial = None
        compiled = _manifest(binding)
        for generation, sample in enumerate((inputs, inputs, changed)):
            output = tmp_path / ("0", "replay", "1")[generation]
            output.mkdir()
            if sample is changed:
                binding = program.prepare(worker, sample, device_ids=st_device_ids)
                assert _manifest(binding) == compiled
            expected = context.reference(sample)
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.enable_dep_gen = True
            config.output_prefix = str(output / "capture")

            with (
                patch.object(
                    Orchestrator,
                    "submit_next_level_group",
                    autospec=True,
                    side_effect=Orchestrator.submit_next_level_group,
                ) as grouped,
                patch.object(worker, "copy_to", wraps=worker.copy_to) as uploads,
            ):
                run = program.launch(worker, handle, binding, config)
                program.complete(binding, run)
            uploads.assert_not_called()
            grouped.assert_called_once()
            audit_launch(binding, grouped.call_args.args[2])
            assert len(submissions) == generation + 1
            output_bindings(binding)
            actual = _read_results(worker, binding, expected)
            checks = check(actual, expected)
            (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
            np.savez_compressed(output / "actual.npz", **actual)
            _check_precision(checks, changed=sample is changed)
            if initial is None:
                initial = actual
            elif sample is changed:
                assert not np.array_equal(actual["window"], initial["window"])
            else:
                for name in initial:
                    np.testing.assert_array_equal(initial[name], actual[name], err_msg=name)
            check_graphs(output)
            _group_trace(output)
        worker.unregister(handle)
    finally:
        worker.close()
    baseline = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        baseline.init()
        built = program.build(st_platform, build_dir=tmp_path / "fresh-build")
        with patch.object(
            Orchestrator, "submit_next_level_group", autospec=True, side_effect=Orchestrator.submit_next_level_group
        ) as grouped:
            binding = program.deploy(baseline, changed, built=built, device_ids=st_device_ids, config=CallConfig())
        grouped.assert_called_once()
        audit_launch(binding, grouped.call_args.args[2])
        fresh = _read_results(baseline, binding, expected)
        checks = check(fresh, expected)
        (tmp_path / "fresh-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        np.savez_compressed(tmp_path / "fresh-actual.npz", **fresh)
        _check_precision(checks, changed=True)
        for name in fresh:
            np.testing.assert_array_equal(actual[name], fresh[name], err_msg=name)
    finally:
        baseline.close()
