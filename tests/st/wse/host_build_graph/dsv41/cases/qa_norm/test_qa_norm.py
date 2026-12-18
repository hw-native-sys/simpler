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
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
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
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            observed = sorted(
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            )
            assert observed == participants, (sram["device_id"], kind)
    assert sorted(devices) == sorted(device_ids)


@pytest.mark.parametrize("case", application.cases)
def test_qa_norm(request, tmp_path, st_platform, st_device_ids, qa_norm_profile, case):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        handles = program.register(worker, st_platform, build_dir=tmp_path / "build")
        worker.init()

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
                codes_only = application.deploy(worker, inputs, device_ids=st_device_ids, publish_bf16=False)
                assert set(codes_only.output_endpoints) == {"qr_codes", "qr_scales"}
                qr_offset, qr_size = FIELDS["qr"]
                unpublished_qr = Endpoint(codes_only.arenas[0] + qr_offset, qr_size, 0, 0, st_device_ids[0])
                config.output_prefix = str(tmp_path / "codes-only")
                program.launch(worker, handles, codes_only, config).wait(timeout=180)
                assert np.any(first_views["qr"][0])
                assert not np.any(read(worker, unpublished_qr, "u1", (qr_size,)))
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
