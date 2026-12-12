# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Timeout ownership of a visible-device scene, exercised without devices."""

import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.st.vis_isolation import test_vis_isolation as scene

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux process sessions and waitid")


_SCENE_WITH_WORKER = """
import os, signal, socket, sys
signal.alarm(10)
if os.fork() == 0:
    signal.alarm(10)
    os.setpgid(0, 0)
    print("x" * 100_000 + "device error before hang", flush=True)
    with socket.socket(socket.AF_UNIX) as ready:
        ready.connect(sys.argv[1])
        ready.sendall(f"{os.getppid()} {os.getpid()}".encode())
signal.pause()
"""


@pytest.mark.parametrize("interrupt", [False, True], ids=["timeout", "sigint"])
def test_abort_reclaims_scene_and_worker_in_its_own_group(monkeypatch, tmp_path, interrupt, capsys):
    address = str(tmp_path / "ready.sock")
    pids = []
    waitid = os.waitid
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        listener.settimeout(5)

        def abort_after_worker_started(kind, pid, options):
            connection, _ = listener.accept()
            with connection:
                pids.extend(map(int, connection.makefile("rb").read().split()))
                assert pids[0] == pid
            if interrupt:
                signal.raise_signal(signal.SIGINT)
            return waitid(kind, pid, options)

        monkeypatch.setattr(os, "waitid", abort_after_worker_started)
        monkeypatch.setattr(scene, "_TIMEOUT_S", 0)
        with pytest.raises(KeyboardInterrupt if interrupt else subprocess.TimeoutExpired) as failure:
            scene._run_scene([sys.executable, "-c", _SCENE_WITH_WORKER, address], os.environ.copy())
    if not interrupt:
        assert failure.value.output.endswith(b"device error before hang\n")
        assert len(failure.value.output) < 100_000
        assert "device error before hang" in capsys.readouterr().err
    _assert_scene_exited(*pids)


def test_external_sigterm_reclaims_scene_and_worker(tmp_path):
    address = str(tmp_path / "ready.sock")
    controller_code = (
        "import os, sys; from tests.st.vis_isolation.test_vis_isolation import _run_scene; "
        "_run_scene(sys.argv[1:], os.environ.copy())"
    )
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        listener.settimeout(10)
        controller = subprocess.Popen(
            [sys.executable, "-c", controller_code, sys.executable, "-c", _SCENE_WITH_WORKER, address]
        )
        try:
            connection, _ = listener.accept()
            with connection:
                leader, worker = map(int, connection.makefile("rb").read().split())
            controller.terminate()
            assert controller.wait(timeout=6) == -signal.SIGTERM
            _assert_scene_exited(leader, worker)
        finally:
            controller.kill()
            controller.wait(timeout=2)


def _assert_scene_exited(leader, worker):
    assert not Path(f"/proc/{leader}").exists()
    try:
        state = Path(f"/proc/{worker}/stat").read_bytes().rsplit(b") ", 1)[1].split()[0]
    except FileNotFoundError:
        return
    assert state in (b"Z", b"X"), "worker still alive after scene abort"


@pytest.mark.parametrize("stop_fails", [True, False], ids=["session-stuck", "reap-stuck"])
def test_cleanup_failure_preserves_timeout_without_unbounded_wait(monkeypatch, stop_fails):
    child = Mock(pid=123)
    cleanup = TimeoutError("cleanup deadline")
    child.wait.side_effect = cleanup
    monkeypatch.setattr(scene.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(os, "waitid", lambda *_: None)
    monkeypatch.setattr(scene, "_TIMEOUT_S", 0)
    if stop_fails:
        monkeypatch.setattr(scene, "stop_session", Mock(side_effect=cleanup))
    else:
        monkeypatch.setattr(scene, "stop_session", Mock())

    with pytest.raises(subprocess.TimeoutExpired) as failure:
        scene._run_scene(["scene"], {})
    assert failure.value.__cause__ is cleanup
    if stop_fails:
        child.poll.assert_called_once_with()
        child.wait.assert_not_called()
    else:
        child.wait.assert_called_once()
        assert 0 <= child.wait.call_args.kwargs["timeout"] <= 5
