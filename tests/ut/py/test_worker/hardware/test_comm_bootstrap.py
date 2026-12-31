# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-rank bootstrap with a leased predecessor generation."""

import fcntl
import logging
import os
from pathlib import Path

import pytest
import simpler.worker as worker_mod
from simpler.worker import Worker

from ..test_comm_bootstrap import isolated_bootstrap_paths  # noqa: F401


@pytest.mark.requires_hardware
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.device_count(2)
def test_two_rank_worker_bootstrap_with_predecessor_residue(monkeypatch, caplog, st_platform, st_device_ids, request):
    caplog.set_level(logging.INFO, logger="simpler")
    monkeypatch.setattr(worker_mod, "id", lambda _worker: 0x1234, raising=False)

    def make_worker():
        return Worker(
            level=3,
            num_sub_workers=0,
            device_ids=st_device_ids[:2],
            platform=st_platform,
            runtime="tensormap_and_ringbuffer",
        )

    assert len(st_device_ids) >= 2
    first = make_worker()
    try:
        first.init()
        first._ensure_comm_base()
        stale = Path(first._comm_plan_rootinfo_path())
        rootinfo = stale.read_bytes()
        markers = list(stale.parent.glob(f"barrier_{stale.name}_rootinfo_ready_*_0.ready"))
        assert len(markers) == 1
        marker = markers[0]
        marker_contents = marker.read_bytes()
        lease_fd = os.open(stale.parent / ".lease", os.O_RDONLY)
        request.addfinalizer(lambda: os.close(lease_fd))
        fcntl.flock(lease_fd, fcntl.LOCK_SH)
    finally:
        first.close()
    del first
    stale.write_bytes(rootinfo)
    marker.write_bytes(marker_contents)

    second = make_worker()
    try:
        current = Path(second._comm_plan_rootinfo_path())
        assert current != stale
        second.init()
        second._ensure_comm_base()
        current_rootinfo = current.read_bytes()
        second._ensure_comm_base()
        assert second._comm_base_ready
        assert current.read_bytes() == current_rootinfo
        assert stale.read_bytes() == rootinfo
        assert marker.read_bytes() == marker_contents
    finally:
        second.close()
    assert not current.exists()
    assert not list(current.parent.glob(f"barrier_{current.name}_*"))
