# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.operators.window_cache.kernels.orchestration.deploy import (
    LAYOUT,
    producer_core,
    receiver_core,
    slot_plan,
)
from tests.st.wse.host_build_graph.dsv41.operators.window_cache.program import deploy_window_cache

from . import application


@pytest.mark.platforms(["wsesim"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(4)
@pytest.mark.parametrize("case", application.cases)
def test_window_cache(case, dsv41_workspace):
    def run(inputs):
        views = deploy_window_cache(
            **application.golden.logical_inputs(inputs),
            device_ids=dsv41_workspace.devices,
            build_dir=dsv41_workspace.root / "window_cache" / "build",
        )
        return {"window": views}

    def compare(output, *, final_check):
        errors, elements = application.final_checks[final_check](case, output)
        assert elements > 0
        assert not errors, "\n".join(errors)

    application.example(case, run, compare)


def test_slot_plan():
    slots = np.array([3, 7, 3, 0, 255, 0, 7, 12], dtype="<u4")
    assert slot_plan(slots).tolist() == [[3, 2], [7, 6], [0, 5], [255, 4], [12, 7], *([[256, 0]] * 3)]
    with pytest.raises(ValueError, match="out of range"):
        slot_plan(np.full(8, 256, dtype="<u4"))
    with pytest.raises(ValueError, match="eight host slot IDs"):
        slot_plan(slots[:7])


def test_core_placement():
    cores = range(LAYOUT["ReticleCores"])
    producers = {producer_core(i) for i in range(LAYOUT["ProducerCores"])}
    receivers = {receiver_core(i) for i in range(LAYOUT["ReceiverCores"])}
    assert len(producers) == 8
    assert receivers == {core for core in cores if core % 3 != 2}
    assert not (producers & receivers)
    assert producers.issubset(cores)
