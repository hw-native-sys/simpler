# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A killed chip child refuses an already-held data plane and close sends no release.

The counter handle, payload read, and payload write are taken while the chip
child is still alive. The child is then killed. The first use of each entry
must fail, and close must not send a delegated release. Close may still report
that the killed child was reaped; that report is not a fate error.
"""

from __future__ import annotations

import ctypes

import pytest
from simpler import Worker, WorkerSpec
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp, WorkerOwnedRegionReason

from tests.st.worker.comm_region.recursive_single_owner._helpers import FAULT_PLATFORMS, close_owned_workers
from tests.st.worker.comm_region.recursive_single_owner._premise_helpers import read_proc_state, signal_chip_kill

_RUNTIME = "tensormap_and_ringbuffer"
_PAYLOAD_BYTES = 64
_COUNTER_BYTES = 128
_DEAD = frozenset({"Z", "gone"})


def _message_unknown(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable; the fate of its device memory "
        "is unknown; you can rebuild the Worker"
    )


def _assert_unknown(text: str, region_id: int) -> None:
    assert text == _message_unknown(region_id)
    assert "reclaimed" not in text
    assert "not reclaimed" not in text
    assert "leaked" not in text
    assert "freed" not in text


def _until_dead(pid: int) -> str:
    state = "unreadable"
    for _ in range(100000):
        state = read_proc_state(pid)
        if state in _DEAD:
            return state
    return state


def _host_bytes(nbytes: int) -> ctypes.Array:
    return (ctypes.c_uint8 * nbytes)()


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_killed_chip_refuses_held_entries_and_close_sends_no_release(st_platform, st_device_ids) -> None:
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    releases: list[object] = []
    closed = False
    try:
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        assert region._instance.state is RegionInstanceState.LIVE
        chip_pid = int(worker._chip_pids[0])
        assert read_proc_state(chip_pid) not in _DEAD
        original = worker._dispatch_delegated_release

        def _count_release(**kwargs):
            releases.append(kwargs)
            return original(**kwargs)

        worker._dispatch_delegated_release = _count_release
        payload = _host_bytes(_PAYLOAD_BYTES)
        before = bytes(payload)
        with worker._worker_chip_region_host_access():
            handle = region.counter(0)
            read_entry = region.payload_read
            write_entry = region.payload_write
        signal_chip_kill(chip_pid)
        assert _until_dead(chip_pid) == "Z"
        region_id = region.region_id
        with pytest.raises(RuntimeError) as notify_exc:
            with worker._worker_chip_region_host_access():
                handle.notify(1, NotifyOp.Set)
        _assert_unknown(f"{notify_exc.value}", region_id)
        with pytest.raises(RuntimeError) as test_exc:
            with worker._worker_chip_region_host_access():
                handle.test(0, WaitCmp.EQ)
        _assert_unknown(f"{test_exc.value}", region_id)
        with pytest.raises(RuntimeError) as read_exc:
            with worker._worker_chip_region_host_access():
                read_entry(0, payload)
        _assert_unknown(f"{read_exc.value}", region_id)
        assert bytes(payload) == before
        with pytest.raises(RuntimeError) as write_exc:
            with worker._worker_chip_region_host_access():
                write_entry(0, payload)
        _assert_unknown(f"{write_exc.value}", region_id)
        assert bytes(payload) == before
        assert region._instance.unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        close_error: RuntimeError | None = None
        try:
            worker.close()
        except RuntimeError as exc:
            close_error = exc
        closed = True
        assert releases == []
        assert region._instance.state is not RegionInstanceState.LIVE
        if close_error is not None:
            text = f"{close_error}"
            assert str(chip_pid) in text
            assert "killed by signal 9" in text
            assert "region" not in text
            assert "fate" not in text
            assert "unusable" not in text
            assert "release" not in text
    finally:
        if not closed:
            close_owned_workers(None, worker)
