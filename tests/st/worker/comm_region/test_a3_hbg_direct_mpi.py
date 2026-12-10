# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest

from tests.st.worker.comm_region._hbg_direct import _RUNTIME, build_hbg_callable, check_hbg_tree
from tests.st.worker.comm_region._mpi_prerequisites import require_direct_mpi


@pytest.mark.platforms(["a2a3", "a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a2a3sim"])
@pytest.mark.parametrize("level", [3, 4])
def test_a3_hbg_direct_mpi(st_platform, st_device_ids, level):
    require_direct_mpi()
    devices = [int(st_device_ids[0])]
    declaration = None
    if level == 4:
        declaration = {"children": [{"device_ids": devices, "platform": st_platform, "runtime": _RUNTIME}]}
    check_hbg_tree(build_hbg_callable(st_platform), platform=st_platform, device=devices, deployment=declaration)
