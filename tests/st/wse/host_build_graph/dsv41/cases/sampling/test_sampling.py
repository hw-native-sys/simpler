# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.sampling import golden
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.operators.sampling import program

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_compilation_cache"),
]


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as handle:
        handle.init()
        yield handle


@pytest.mark.parametrize("root", [0, 119])
def test_sampling(worker, tmp_path, root):
    logits = golden.logits()
    placement = (root, *DEFAULT_CORE_IDS[1:-1], DEFAULT_CORE_IDS[0]) if root else None
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "sampling")
    chip = program.build(build_dir=tmp_path)
    with program.prepare(worker, logits, chip=chip, placement=placement) as (run, result):
        assert result.core == root and result.nbytes == 36
        expected = golden.reference(logits)
        np.testing.assert_array_equal(expected[2:4], [1071, 1071])
        np.testing.assert_array_equal(run(config), expected, strict=True)
        np.testing.assert_array_equal(run(), expected, strict=True)

    calendar = json.loads((tmp_path / "sampling/calendar.json").read_text())
    owners = {index for index, row in enumerate(calendar["cores"]) if row}
    assert owners == set(placement or DEFAULT_CORE_IDS)
    assert {job["task"] for row in calendar["cores"] for job in row} == {0}


def test_invalid_scores(worker, tmp_path):
    logits = golden.logits()
    chip = program.build(build_dir=tmp_path)
    for col, value in (
        (0, np.nan),
        (267, -np.inf),
        (1071, np.nan),
        (1072, np.inf),
        (3231, -np.inf),
        (129279, np.inf),
        (129279, np.finfo(np.float32).max),
    ):
        logits[7, col] = value
        with pytest.raises(ValueError, match="non-finite scores"):
            golden.reference(logits)
        with pytest.raises(ValueError, match="non-finite Target logits"):
            program.sample(worker, logits, chip=chip)
        logits[7, col] = -10
