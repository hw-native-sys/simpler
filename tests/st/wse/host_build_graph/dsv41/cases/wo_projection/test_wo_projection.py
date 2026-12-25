# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases; execution belongs to the validation owner."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.application import cases
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.resident_chain import run_resident_chain
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_operator(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


@pytest.mark.parametrize("remapped", [False, True], ids=["default", "remapped"])
def test_whole_operator_finite_resident_chain(request, tmp_path, st_device_ids, remapped):
    run_resident_chain(
        tmp_path / "finite-resident-chain",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        remapped=remapped,
    )


def test_completed_chain(tmp_path, st_device_ids, st_platform):
    from simpler import Worker, WorkerSpec  # noqa: PLC0415

    from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.resident_chain import (  # noqa: PLC0415
        check_completed_chain,
    )

    devices = tuple(st_device_ids[i] for i in (2, 0, 3, 1))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        check_completed_chain(worker, devices, tmp_path)
    finally:
        worker.close()
