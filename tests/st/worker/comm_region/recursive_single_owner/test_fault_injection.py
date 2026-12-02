#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private delegated-region fault injection for reply loss, timeout, child death, and fatal teardown."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest
from simpler.worker import Worker

from ._helpers import _RUNTIME, FAULT_PLATFORMS, _install_release_probe, _stream_config, create_live_region
from .mpi_scene import launch_scene


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return chain


def _run_expect_fatal(worker: Worker, orch) -> None:
    with pytest.raises(BaseException) as excinfo:  # noqa: PT011
        worker.run(orch, args=None, config=_stream_config())
    fatal = worker._delegated_session_fatal
    assert fatal is not None
    assert any(item is fatal for item in _exception_chain(excinfo.value))


def _assert_fatal_no_release(worker: Worker, releases: list[dict[str, object]]) -> None:
    assert worker._delegated_session_fatal is not None
    assert worker._region_instance_registry._delegated_admission_closed is True
    live = [instance for instance in worker._region_instance_registry._instances.values() if instance._ever_live]
    assert live == []
    assert releases == []


def exercise_fault(worker, params):
    case = params["case"]
    journal = Path(params["journal"])
    releases = _install_release_probe(worker)
    exchange = worker._exchange_delegated_region
    release = worker._dispatch_delegated_release

    def record_release(**kwargs):
        journal.with_suffix(".release").write_text("dispatched")
        return release(**kwargs)

    worker._dispatch_delegated_release = record_release

    def injected(staged):
        if case == "death":
            # Startup has authenticated and admitted this job's exact sibling process.
            pid = int(journal.with_suffix(".pid").read_text())
            journal.with_suffix(".death").write_text(str(pid))
            os.kill(pid, signal.SIGKILL)
        elif case == "timeout":
            raise RuntimeError("delegated_region timed out before side effect")
        exchange(staged)
        if case == "malformed":
            staged[:4] = b"XXXX"
        elif case == "lost":
            raise RuntimeError("delegated region reply lost after CONTROL_DONE")

    worker._exchange_delegated_region = injected
    path = "L4/L3[0]/L2[0]" if worker.level == 4 else "L3/L2[0]"

    def orch(orch_handle, _args, _cfg):
        create_live_region(orch_handle, path)

    _run_expect_fatal(worker, orch)
    _assert_fatal_no_release(worker, releases)
    worker.close()
    assert worker._region_instance_registry._instances == {}


@pytest.mark.platforms(FAULT_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    ("level", "case"), [(3, "malformed"), (3, "lost"), (3, "timeout"), (4, "lost"), (3, "death"), (4, "death")]
)
def test_delegated_fault(st_platform, st_device_ids, tmp_path, monkeypatch, level, case):
    launch_scene(level, st_platform, int(st_device_ids[0]), tmp_path, monkeypatch, case=case)
