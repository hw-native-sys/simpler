# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST for examples/workers/l3/allreduce.

Covers the demo only. The allreduce *algorithm* corpus — ring, twophase, ibing
and bidirectional-ring — lives in tests/st/worker/collectives/allreduce.
"""

import pytest

from tests.st.worker.comm_domain import fabric

from .main import run


# a2a3 only, which is what this demo's own README and CLI default document.
# The algorithm itself runs on a5 — tests/st/worker/collectives/allreduce
# declares all four platforms — so widening this is likely safe, but nobody has
# exercised *this* demo there yet.
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.manual(["a2a3sim", "a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    "transport",
    [
        "mailbox",
        pytest.param(
            "mpi",
            marks=[pytest.mark.direct_mpi, pytest.mark.coverage_skip(reason=fabric.A2_FABRIC_SKIP, platforms=["a2a3"])],
        ),
    ],
)
def test_allreduce(st_platform, st_device_ids, transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
        if st_platform == "a2a3":
            fabric.require_a3_fabric(st_device_ids[0])
    # run() takes (device_ids, platform) — the reverse of the single-device
    # demos in this tree, which take (platform, device_id).
    rc = run([int(d) for d in st_device_ids], platform=st_platform, l2_transport=transport)
    assert rc == 0
