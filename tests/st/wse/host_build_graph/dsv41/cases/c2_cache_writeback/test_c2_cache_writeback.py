# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unchanged source whole-case precision with real native producer consumers."""

import pytest

from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from .application import cases
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_case(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_c2_writeback_probe_targets_remapped_physical_owner(request, tmp_path, st_device_ids):
    owners = list(range(120))
    for left, right in ((114, 115), (0, 1), (2, 34)):
        owners[left], owners[right] = owners[right], owners[left]
    verdict = run_case(
        "single_page",
        tmp_path / "remapped",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        scope_owners=owners,
    )
    first = verdict["records"][0]
    assert first["probe"] == dict(owner=115, device=st_device_ids[3], core=25)
    assert first["replicas"] == [34, 5, 18, 26, 44, 65, 89, 110]
    writeback = first["writeback"]
    assert writeback["remote_replicas"] == [34, 44, 65, 89, 110]
    # Each 68-byte record is published once. Every replica then consumes split and
    # combined code/scale spans. Alignment and the GM hop are not in this payload.
    assert writeback["publication_copies"] == 4 * 2
    assert writeback["planned_remote_bytes"] == 4 * 68
    assert writeback["consumption_copies"] == 4 * len(first["replicas"]) * 4
