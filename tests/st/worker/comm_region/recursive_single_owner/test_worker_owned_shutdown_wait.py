#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A chip child that still holds a worker-owned region exits only after SHUTDOWN.

Simulation forks the chip child, and the platform is not one that installs
child host mappings. The orchestration calls ``rt_report_fatal`` and returns,
which leaves the serve loop without exiting the process. ``close()`` must
receive the delegated release from that still-living process, and the process
must still be alive when SHUTDOWN is published. This file does not call
``force_reset_device`` and does not speak to device generation order.
"""

from __future__ import annotations

import pytest
from simpler import Worker, WorkerSpec
from simpler import worker as worker_module
from simpler.comm_region import RegionInstanceState

from tests.st.worker.comm_region.recursive_single_owner._cross_run_helpers import (
    _COUNTER_BYTES,
    _INPUT_OFFSET,
    _OUTPUT_OFFSET,
    _PAYLOAD_BYTES,
    _RUNTIME,
    DEVICE_FATAL,
    _stream_config,
    build_cross_run_chip_callable,
    close_owned_workers,
    cross_run_task_args,
)
from tests.st.worker.comm_region.recursive_single_owner._helpers import FAULT_PLATFORMS, LOGGER
from tests.st.worker.comm_region.recursive_single_owner._premise_helpers import read_proc_state

# read_proc_state reports a missing /proc/<pid>/status as gone, and a State:
# line it could not parse as unreadable. Neither is a live chip child. Z is a
# zombie. Anything else is the first State: token, such as S or R.
_NOT_ALIVE = frozenset({"Z", "gone", "unreadable"})


def _assert_alive(state: str, *, when: str) -> None:
    assert state not in _NOT_ALIVE, f"{when}: proc state {state!r}"


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_held_region_release_completes_before_shutdown_and_chip_exit(st_platform, st_device_ids, monkeypatch) -> None:
    assert st_platform not in worker_module._L3_HOST_MAP_PLATFORMS
    closed = False
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(st_device_ids[0]))]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mailbox",
    )
    try:
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        chip_pid = int(worker._chip_pids[0])
        _assert_alive(read_proc_state(chip_pid), when="after init")
        assert region._instance.state is RegionInstanceState.LIVE

        def orch(orch_handle, _args, cfg) -> None:
            # start_seq 0 is the kernel path that calls rt_report_fatal and
            # returns before any channel wait. The serve loop leaves; the
            # process does not.
            orch_handle.submit_next_level(
                chip_handle,
                cross_run_task_args(
                    region,
                    input_offset=_INPUT_OFFSET,
                    output_offset=_OUTPUT_OFFSET,
                    start_seq=0,
                ),
                cfg,
                worker=0,
            )

        entry = worker.register(orch, kind="orch")
        with pytest.raises(RuntimeError, match=DEVICE_FATAL):
            worker.run(entry, args=None, config=_stream_config())
        assert region._instance.state is RegionInstanceState.LIVE
        _assert_alive(read_proc_state(chip_pid), when="after fatal run")

        observed: dict[str, str] = {}
        order: list[str] = []
        original_release = worker._dispatch_delegated_release

        def _probe_release(**kwargs):
            result = original_release(**kwargs)
            order.append("release")
            observed["release"] = read_proc_state(chip_pid)
            return result

        original_shutdown = worker_module._request_child_shutdown

        def _probe_shutdown(buf) -> None:
            if "shutdown" not in observed:
                order.append("shutdown")
                observed["shutdown"] = read_proc_state(chip_pid)
            original_shutdown(buf)

        worker._dispatch_delegated_release = _probe_release
        monkeypatch.setattr(worker_module, "_request_child_shutdown", _probe_shutdown)
        worker.close()
        closed = True

        _assert_alive(observed["release"], when="delegated release")
        _assert_alive(observed["shutdown"], when="SHUTDOWN publish")
        assert order == ["release", "shutdown"]
        assert region._instance.state is RegionInstanceState.CLOSED
        assert read_proc_state(chip_pid) == "gone"
        LOGGER.info(
            "worker-owned shutdown wait platform=%s pid=%s release_state=%s shutdown_state=%s "
            "after_close=gone instance=%s",
            st_platform,
            chip_pid,
            observed["release"],
            observed["shutdown"],
            region._instance.state,
        )
    finally:
        if not closed:
            close_owned_workers(None, worker)
