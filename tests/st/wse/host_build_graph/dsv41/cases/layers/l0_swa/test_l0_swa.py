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

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.kernels.orchestration.deploy import (
    output_bindings,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import golden
from .application import cases
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", [*cases, "remapped_devices", "remapped_output_stages", "changed_input"])
def test_whole_layer(request, case, tmp_path, st_device_ids, st_platform, dsv41_profile, monkeypatch):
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


def _check_reuse(tmp_path, st_platform, st_device_ids, monkeypatch):
    _enable_group_capture(monkeypatch)
    inputs = golden.make_inputs("l0_swa")
    operands, gamma = inputs.front
    changed_x = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
    changed = replace(inputs, front=((changed_x, *operands[1:]), gamma))
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    submissions = []
    submit = worker.submit

    def counted_submit(*args, **kwargs):
        submissions.append(1)
        return submit(*args, **kwargs)

    monkeypatch.setattr(worker, "submit", counted_submit)
    try:
        worker.init()
        binding = program.prepare(worker, inputs, device_ids=st_device_ids, global_offset=160 * 1024 * 1024)
        built = program.build(st_platform, build_dir=tmp_path / "build")
        callable_ = program.compile(built, binding.bindings, binding.stages)
        handle = worker.register(callable_)
        assert not submissions
        previous_window = None
        for generation, sample in enumerate((inputs, changed)):
            output = tmp_path / str(generation)
            output.mkdir()
            if generation:
                tensor = binding.stages["front"]["hc"]["inputs"][0]["x"][0]
                address, size = native_span(tensor)
                payload = encode_bf16(changed_x)
                assert len(payload) == size
                home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
                upload(worker, home + (address - home.base), payload)
            expected = golden.reference(sample)
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.enable_dep_gen = True
            config.output_prefix = str(output / "capture")

            run = program.launch(worker, handle, binding, config)
            program.complete(binding, run)
            assert len(submissions) == generation + 1
            output_bindings(binding)
            actual = _read_results(worker, binding, expected)
            checks = golden.check(actual, expected)
            (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
            np.savez_compressed(output / "actual.npz", **actual)
            _check_precision(checks, changed=bool(generation))
            if previous_window is not None:
                assert not np.array_equal(actual["window"], previous_window)
            previous_window = actual["window"].copy()
            _group_trace(output)
        worker.unregister(handle)
    finally:
        worker.close()
    baseline = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        baseline.init()
        built = program.build(st_platform, build_dir=tmp_path / "fresh-build")
        binding = program.deploy(baseline, changed, built=built, device_ids=st_device_ids, config=CallConfig())
        fresh = _read_results(baseline, binding, expected)
        checks = golden.check(fresh, expected)
        (tmp_path / "fresh-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        np.savez_compressed(tmp_path / "fresh-actual.npz", **fresh)
        _check_precision(checks, changed=True)
        for name in fresh:
            np.testing.assert_array_equal(actual[name], fresh[name], err_msg=name)
    finally:
        baseline.close()
