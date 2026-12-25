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
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.st.vis_isolation import test_vis_isolation as scene

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux process sessions and waitid")


_SCENE_WITH_WORKER = """
import os, signal, socket, sys
from multiprocessing.shared_memory import SharedMemory
from simpler import Worker, WorkerSpec
from simpler.worker import _shm_name
from simpler._host_exports import HostSharedMemory

signal.alarm(10)
spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
worker = Worker(spec, platform="a5", runtime="tensormap_and_ringbuffer", transport="mailbox")
worker._assign_shm_namespace()
mailbox = SharedMemory(name=_shm_name(worker._shm_token, "chip-0"), create=True, size=128)
buffer = HostSharedMemory(create=True, size=128)
if os.fork() == 0:
    signal.alarm(10)
    os.setpgid(0, 0)
    print("x" * 100_000 + "device error before hang", flush=True)
    with socket.socket(socket.AF_UNIX) as ready:
        ready.connect(sys.argv[1])
        ready.sendall(f"{os.getppid()} {os.getpid()} {mailbox.name} {buffer.name}".encode())
signal.pause()
"""


@pytest.fixture
def hung_scene(tmp_path):
    script = tmp_path / "hung_scene.py"
    script.write_text(_SCENE_WITH_WORKER)
    foreign = SharedMemory(create=True, size=128)
    names = []
    try:
        yield script, names, foreign.name
    finally:
        for name in names:
            (Path("/dev/shm") / name).unlink(missing_ok=True)
        foreign.close()
        foreign.unlink()


@pytest.mark.parametrize("interrupt", [False, True], ids=["timeout", "sigint"])
def test_abort_reclaims_scene_and_worker_in_its_own_group(monkeypatch, tmp_path, interrupt, capsys, hung_scene):
    script, names, foreign = hung_scene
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
                leader, worker, *owned = connection.makefile("rb").read().decode().split()
                names.extend(owned)
                pids.extend([int(leader), int(worker)])
                assert pids[0] == pid
            if interrupt:
                signal.raise_signal(signal.SIGINT)
            return waitid(kind, pid, options)

        monkeypatch.setattr(os, "waitid", abort_after_worker_started)
        monkeypatch.setattr(scene, "_TIMEOUT_S", 0)
        with pytest.raises(KeyboardInterrupt if interrupt else subprocess.TimeoutExpired) as failure:
            scene._run_scene([sys.executable, str(script), address], os.environ.copy())
    if not interrupt:
        assert failure.value.output.endswith(b"device error before hang\n")
        assert len(failure.value.output) < 100_000
        assert "device error before hang" in capsys.readouterr().err
    _assert_scene_exited(*pids, names, foreign)


def test_external_sigterm_reclaims_scene_and_worker(tmp_path, hung_scene):
    script, names, foreign = hung_scene
    address = str(tmp_path / "ready.sock")
    controller_code = (
        "import os, sys; from tests.st.vis_isolation.test_vis_isolation import _run_scene; "
        "_run_scene(sys.argv[1:], os.environ.copy())"
    )
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        listener.settimeout(10)
        controller = subprocess.Popen([sys.executable, "-c", controller_code, sys.executable, str(script), address])
        try:
            connection, _ = listener.accept()
            with connection:
                leader, worker, *owned = connection.makefile("rb").read().decode().split()
                names.extend(owned)
            controller.terminate()
            assert controller.wait(timeout=6) == -signal.SIGTERM
            _assert_scene_exited(int(leader), int(worker), names, foreign)
        finally:
            controller.kill()
            controller.wait(timeout=2)


def _assert_scene_exited(leader, worker, names, foreign):
    assert len(names) == 2
    assert (Path("/dev/shm") / foreign).exists()
    assert not [name for name in names if (Path("/dev/shm") / name).exists()]
    assert not Path(f"/proc/{leader}").exists()
    try:
        state = Path(f"/proc/{worker}/stat").read_bytes().rsplit(b") ", 1)[1].split()[0]
    except FileNotFoundError:
        return
    assert state in (b"Z", b"X"), "worker still alive after scene abort"


@pytest.mark.parametrize("stop_fails", [True, False], ids=["session-stuck", "reap-stuck"])
def test_cleanup_failure_preserves_timeout_without_unbounded_wait(monkeypatch, stop_fails):
    child = Mock(pid=123)
    monkeypatch.setattr(scene, "reserve_shm_scope", lambda: ("test", None))
    reclaim = Mock()
    monkeypatch.setattr(scene, "reclaim_shm_scope", reclaim)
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
        reclaim.assert_not_called()
        child.poll.assert_called_once_with()
        child.wait.assert_not_called()
    else:
        reclaim.assert_called_once_with("test", child.pid)
        child.wait.assert_called_once()
        assert 0 <= child.wait.call_args.kwargs["timeout"] <= 5
