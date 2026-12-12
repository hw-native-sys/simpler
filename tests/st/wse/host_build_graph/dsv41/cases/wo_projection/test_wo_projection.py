# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original full-shape WO inputs, all 80 output shards and original final_checks."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker

from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.kernels.orchestration import deploy
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.kernels.orchestration import layout as L
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application
from .wo_mx32_boundary import application as boundary_application

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


def collect_outputs(worker, deployment):
    shards = {}
    for rank in range(80):
        staging = worker.create_buffer(L.OUTBYTES)
        try:
            worker.copy_from(staging, deployment["arenas"][rank % 4, rank // 4] + L.OUT)
            bits = np.frombuffer(bytes(staging.shm.buf), dtype="<u2").reshape(8, 64)
            shards[rank] = (bits.astype(np.uint32) << 16).view(np.float32)
        finally:
            worker.release_buffer(staging)
    return {"attention_out": shards}


def run_case(
    case, output, *, platform="wsesim", device_ids=(0, 1, 2, 3), chip_level=0, build_dir=None, pto_isa_root=None
):
    selected_application = boundary_application if case in boundary_application.cases else application
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    programs = program.build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    devices = tuple(device_ids)
    with Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=list(devices),
        num_sub_workers=0,
    ) as worker:
        handles = program.register(worker, programs)
        worker.init()
        observations = {}

        def run(inputs):
            deployment = deploy.deploy(worker, inputs, devices)
            deploy.launch(worker, handles, deployment, output=output, chip_level=chip_level)
            return collect_outputs(worker, deployment)

        def compare(actual, *, final_check):
            errors, elements = selected_application.final_checks[final_check](case, {"attention_out": actual})
            observations["elements"] = elements
            assert not errors, "\n".join(errors)

        selected_application.example(case, run, compare)
    result = {
        "case": case,
        "alias_of": "native_grouped_projection" if case in boundary_application.cases else None,
        "status": "PASS",
        "elements": observations["elements"],
        "devices": list(devices),
        "compute_owners_per_device": [16] * 4,
        "output_owners_per_device": [20] * 4,
        "project_PE_entries": 64 * 4,
        "reduce_PE_entries": 80 * 4,
        "original_final_check": "operator_precision",
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


@pytest.mark.parametrize("case", (*application.cases, *boundary_application.cases))
def test_wo_projection(case, tmp_path, st_platform, st_device_ids, wo_profile, request):
    assert wo_profile["hardware"]["core_count"] == 30
    assert wo_profile["hardware"]["pe_per_core"] == 4
    output = Path(os.environ.get("DSV41_WORK_ROOT", str(tmp_path))) / case
    build_dir = output / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    run_case(
        case,
        output,
        platform=st_platform,
        device_ids=tuple(st_device_ids),
        chip_level=requested_chip_level(request),
        build_dir=str(build_dir),
        pto_isa_root=os.environ.get("PTO_ISA_ROOT"),
    )
