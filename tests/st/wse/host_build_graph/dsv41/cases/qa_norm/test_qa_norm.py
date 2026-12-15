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
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS

from . import application, golden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def read_outputs(worker, binding):
    views = {name: {} for name in binding.outputs}
    for name, owners in binding.outputs.items():
        size = FIELDS[name][1]
        for rank, address in owners.items():
            host = worker.create_buffer(size)
            try:
                worker.copy_from(host, address)
                raw = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            if name == "qr":
                values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            else:
                values = np.frombuffer(raw, "u1").copy()
            views[name][rank] = values.reshape(1, -1)
    return views


@pytest.mark.parametrize("case", application.cases)
def test_qa_norm(tmp_path, st_platform, st_device_ids, qa_norm_profile, case):
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handle = program.register(worker, st_platform, build_dir=str(tmp_path))
        worker.init()
        binding = program.deploy(worker, golden.make_inputs(case), device_ids=st_device_ids)
        assert len(binding.arenas) == 80
        config = CallConfig()
        config.output_prefix = str(tmp_path / "run")
        program.launch(worker, handle, binding, config).wait(timeout=180)
        views = read_outputs(worker, binding)
        assert all(set(parts) == set(range(80)) for parts in views.values())
        errors, checked = application.final_checks["qa_norm_shards"](case, views)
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
    finally:
        worker.close()
