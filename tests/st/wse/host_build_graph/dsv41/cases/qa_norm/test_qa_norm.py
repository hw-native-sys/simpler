# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Whole-operator cases with the original exact encoding/floating checks."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog.audit import submitted
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def read_outputs(worker, binding):
    views = {}
    for name, shards in binding.output_endpoints.items():
        dtype, shape = ("bf16", (1, 128)) if name == "qr" else ("u1", (1, FIELDS[name][1]))
        views[name] = {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in shards.items()}
    return views


def check_dispatches(output, device_ids):
    devices = []
    participants = [(0, core, core, pe) for core in range(20) for pe in range(4)]
    for path in dispatch_files(output, "chip_swimlane_records.json"):
        records = json.loads(path.read_text())
        sram = json.loads(path.with_name("wse_sram.json").read_text())
        devices.append(sram["device_id"])
        assert [(task["task_id"], task["block_num"]) for task in records["tasks"]] == [(0, 20)]
        assert not records["tasks"][0]["waits"]
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            observed = sorted(
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            )
            assert observed == participants, (sram["device_id"], kind)
    assert sorted(devices) == sorted(device_ids)


@pytest.mark.parametrize("case", [*application.cases, "hc_sharded", "hc_boundary"])
def test_qa_norm(request, tmp_path, st_platform, st_device_ids, qa_norm_profile, case):
    resident = case.startswith("hc_")
    if resident:
        order = (3, 1, 0, 2) if case == "hc_boundary" else (0, 1, 2, 3)
        st_device_ids = tuple(sorted(st_device_ids)[index] for index in order)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        handles = program.register(worker, st_platform, build_dir=tmp_path / "build")
        if resident:
            producer = hc.register(worker, st_platform, build_dir=tmp_path / "hc")
        worker.init()
        if resident:
            check_resident(worker, producer, handles, st_device_ids, case[3:], tmp_path, requested_chip_level(request))
            return

        def run(inputs):
            binding = application.deploy(worker, inputs, device_ids=st_device_ids)
            assert len(binding.arenas) == 80
            config = CallConfig()
            config.enable_chip_swimlane = requested_chip_level(request)
            verify_reuse = case == "fixed_batch"
            first_views = None
            for iteration in range(2 if verify_reuse else 1):
                output = tmp_path / f"run-{iteration}"
                config.output_prefix = str(output)
                with submitted("qa", binding):
                    program.launch(worker, handles, binding, config).wait(timeout=180)
                views = read_outputs(worker, binding)
                assert all(tuple(parts) == tuple(range(80)) for parts in views.values())
                if first_views is None:
                    first_views = views
                else:
                    for name, owners in views.items():
                        for rank, value in owners.items():
                            assert value.tobytes() == first_views[name][rank].tobytes(), (name, rank)
                if config.enable_chip_swimlane:
                    check_dispatches(output, st_device_ids)

            if verify_reuse:
                arenas = tuple(arena.base for arena in binding.arenas)
                binding = program.prepare(worker, application.golden.make_inputs("random"), device_ids=st_device_ids)
                config.output_prefix = str(tmp_path / "changed-inputs")
                with submitted("qa", binding):
                    program.launch(worker, handles, binding, config).wait(timeout=180)
                changed_views = read_outputs(worker, binding)
                errors, checked = application.final_checks["qa_norm_shards"]("random", changed_views)
                assert checked > 0 and not errors, "\n".join(errors)
                assert any(
                    not np.array_equal(value, first_views["qr_codes"][rank])
                    for rank, value in changed_views["qr_codes"].items()
                )
                assert tuple(arena.base for arena in binding.arenas) == arenas
                codes_only = program.prepare(worker, inputs, device_ids=st_device_ids, publish_bf16=False)
                assert set(codes_only.output_endpoints) == {"qr_codes", "qr_scales"}
                assert all(frame.nbytes == 448 + 20480 for frame in codes_only.arenas)
                config.output_prefix = str(tmp_path / "codes-only")
                with submitted("qa", codes_only):
                    program.launch(worker, handles, codes_only, config).wait(timeout=180)
                assert np.any(first_views["qr"][0])
                for name, owners in read_outputs(worker, codes_only).items():
                    for rank, value in owners.items():
                        np.testing.assert_array_equal(value, first_views[name][rank])
            return {"qr_shards": first_views}

        def compare(actual, *, final_check):
            errors, checked = application.final_checks[final_check](case, actual)
            (tmp_path / "verdict.json").write_text(
                json.dumps(
                    dict(
                        case=case,
                        errors=errors,
                        checked=checked,
                        placement=[dict(rank=r, device_id=st_device_ids[r % 4], core=r // 4) for r in range(80)],
                        profile=qa_norm_profile,
                    ),
                    indent=2,
                )
                + "\n"
            )
            assert not errors, "\n".join(errors)

        application.example(case, run, compare)
    finally:
        worker.close()


def check_resident(worker, producer, handle, devices, case, directory, chip_level):
    inputs = hc_golden.make_inputs(case)
    gamma = application.golden.make_inputs("fixed_batch")["gamma"]
    # The QA collective adds K64 panels in logical rank order before BF16 rounding.
    front = hc_golden.compute(*inputs[0])
    reference_qa = qa_projection(front["q"], front["qscale"], *inputs[0][-2:])
    expected = application.golden.reference(dict(qa=reference_qa, gamma=gamma))
    h = hc.prepare(worker, inputs, device_ids=devices)
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.output_prefix = str(directory / "hc")
    hc.launch(worker, producer, h, config).wait(timeout=1800)
    q = program.prepare(
        worker,
        dict(qa=h["outputs"]["qa"], gamma=gamma),
        upstream=h,
        device_ids=devices,
        cores=h["cores"],
    )
    assert q.input_endpoints["qa"] == h.output_endpoints["qa"]
    for child, cores in enumerate(h["cores"]):
        args = program.arguments(q, child)
        for core in cores:
            source = h["outputs"]["qa"]["windows"][child][core]
            bound = args.tensor(20 + cores.index(core))
            assert bound.buffer == source.buffer and bound.byte_offset == source.byte_offset
            assert bound.shapes == source.shapes and bound.strides == source.strides
            assert bound.dtype == source.dtype
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    for iteration in range(2):
        output = directory / f"qa-{iteration}"
        config.output_prefix = str(output)
        with submitted("qa", q):
            program.launch(worker, handle, q, config).wait(timeout=180)
        if chip_level:
            check_dispatches(output, devices)
        actual = read_outputs(worker, q)
        assert actual.keys() == expected.keys()
        for name, reference in expected.items():
            np.testing.assert_array_equal(np.stack([actual[name][rank] for rank in range(80)]), reference)
