# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The original full-size HC-FFN case and unmodified final precision rules."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.hc_ffn import application
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn.kernels.orchestration.deploy import deploy, prepare
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn.kernels.orchestration.layout import REGIONS
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn.program import register

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def download(worker, address, nbytes):
    staging = worker.create_buffer(nbytes)
    try:
        worker.copy_from(staging, address)
        return bytes(staging.shm.buf)
    finally:
        worker.release_buffer(staging)


def read_views(worker, state):
    views = {name: {} for name in ("post_z", "xffn", "ffn_coeff")}
    for (child, core), address in state["addresses"].items():
        owner = 4 * core + child
        for public, private, shape, dtype in (
            ("post_z", "z", (32, 64), "<u2"),
            ("xffn", "norm", (8, 64), "<u2"),
            ("ffn_coeff", "ffn_coeff", (8, 24), "<f4"),
        ):
            offset, nbytes = REGIONS[private]
            value = np.frombuffer(download(worker, address + offset, nbytes), dtype).reshape(shape)
            if dtype == "<u2":
                value = (value.astype("<u4") << 16).view("<f4")
            views[public][owner] = value.copy()
    statistics = []
    offset, nbytes = REGIONS["statistics"]
    for address in state["addresses"].values():
        statistics.append(download(worker, address + offset, nbytes))
    assert len(statistics) == 80 and all(value == statistics[0] for value in statistics)
    return views


def run_case(
    case,
    output,
    *,
    platform="wsesim",
    chip_level=0,
    runtime_lib=None,
    build_dir=None,
    pto_isa_root=None,
    device_ids=(0, 1, 2, 3),
):
    from simpler import Worker  # noqa: PLC0415

    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    previous = RuntimeBuilder._LIB_DIR
    if runtime_lib is not None:
        RuntimeBuilder._LIB_DIR = Path(runtime_lib).resolve(strict=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    worker = Worker(
        level=3, platform=platform, runtime="host_build_graph", device_ids=list(device_ids), num_sub_workers=0
    )
    try:
        entry = register(worker, platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
        worker.init()
        verdicts = []

        def run(inputs):
            state = prepare(worker, inputs, device_ids=device_ids)
            assert sorted(state["placement"]) == list(range(80))
            assert all(sum(device == d for device, _ in state["placement"].values()) == 20 for d in device_ids)
            views = {}
            for generation in range(2):
                deploy(worker, entry, state, output=output / str(generation), chip_level=chip_level)
                views[str(generation)] = read_views(worker, state)
            assert state["completed_chip_invocations"] == 32
            return views

        def compare(views, *, final_check):
            errors, elements = application.final_checks[final_check](case, views)
            assert not errors, "\n".join(errors)
            verdicts.append(dict(case=case, elements=elements, status="PASS"))

        application.example(case, run, compare)
        result = dict(
            cases=verdicts,
            devices=list(device_ids),
            cores_per_device=30,
            active_owners_per_device=20,
            owner_formula="device=rank%4,core=rank//4",
            full_stats_replicas=80,
            full_coeff_replicas=80,
            same_buffers_invocations=2,
            chip_invocations=32,
        )
        (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        try:
            worker.close()
        finally:
            RuntimeBuilder._LIB_DIR = previous


@pytest.mark.parametrize("case", application.cases)
def test_hc_ffn(case, tmp_path, st_platform, st_device_ids, hc_ffn_profile, request):
    level = request.config.getoption("--enable-chip-swimlane")
    build = tmp_path / "build"
    build.mkdir()
    run_case(
        case,
        tmp_path,
        platform=st_platform,
        chip_level=level or 0,
        build_dir=str(build),
        runtime_lib=hc_ffn_profile["lib_dir"],
        device_ids=tuple(map(int, st_device_ids)),
    )
