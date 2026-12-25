# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST for examples/workers/l3/worker_runtime_env."""

import sys

import pytest

from .main import run


@pytest.mark.parametrize(
    "transport",
    [pytest.param(None, marks=pytest.mark.direct_mpi)] if sys.platform == "linux" else ["mailbox"],
)
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.manual(["a2a3"])
def test_worker_runtime_env(st_platform, st_device_ids, require_mpi, transport):
    if transport is None:
        require_mpi(native=True, default_mpich=True)
    rc = run(st_platform, int(st_device_ids[0]), transport=transport or "auto")
    assert rc == 0
