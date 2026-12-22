# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""All 120 scan recipients consume their own Q records and scaled weights."""

import pytest

from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from .application import cases
from .runner import replay_and_rebind, run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.runtime("host_build_graph"),
]


@pytest.mark.parametrize("case", cases)
def test_indexer_qw(request, case, tmp_path, st_device_ids):
    run_case(
        case,
        tmp_path,
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
    )


def test_indexer_qw_remapped(request, tmp_path, st_device_ids):
    run_case("fixed_batch", tmp_path, device_ids=st_device_ids, chip_level=requested_chip_level(request), remap=True)


def test_replay_and_rebind(request, tmp_path, st_device_ids):
    replay_and_rebind(tmp_path, st_device_ids, requested_chip_level(request))
