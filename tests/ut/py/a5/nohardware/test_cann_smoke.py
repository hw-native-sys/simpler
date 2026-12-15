# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check CANN smoke inventory, device assignment and result reporting on the host."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Barrier, Event

import pytest

_ROOT = Path(__file__).resolve().parents[5]


@pytest.fixture
def smoke_tools(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    (tools / "cann-examples").mkdir(parents=True)
    for script in ("build_cann_examples.sh", "run_cann_smoke.py"):
        shutil.copy(_ROOT / "tools" / script, tools)
    # Exercise the smoke scripts and their exit codes on hosts without GNU timeout.
    timeout = tools / "timeout"
    timeout.write_text('#!/bin/sh\n[ "$1" = "--kill-after=5s" ] && [ "$2" -gt 0 ] || exit 2\nshift 2\nexec "$@"\n')
    timeout.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=os.pathsep)
    return tools


def test_build_for_smoke_publishes_only_after_success(tmp_path, monkeypatch, smoke_tools):
    examples = smoke_tools / "cann-examples"
    for name in ("cmake", "first", "second"):
        directory = examples / name
        directory.mkdir()
        (directory / "CMakeLists.txt").touch()
        smoke = directory / "smoke.sh"
        smoke.write_text("#!/bin/sh\nexit 1\n")
        smoke.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("cmake", "ctest"):
        executable = bin_dir / name
        executable.write_text('#!/bin/sh\nexit "${BUILD_RC:-0}"\n')
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    inventory = tmp_path / "built"
    build = [smoke_tools / "build_cann_examples.sh", "dav-c310-cube", "--build-for-smoke", inventory]
    subprocess.run(build, check=True)
    assert inventory.read_text().splitlines() == ["dav-c310-cube", "first", "second"]

    monkeypatch.setenv("BUILD_RC", "1")
    assert subprocess.run(build, check=False).returncode != 0
    assert not inventory.read_text()


@pytest.mark.parametrize("fault", ["none", "absent", "duplicate", "omitted", "empty", "wrong-arch"])
def test_run_only_requires_exact_smoke_inventory(tmp_path, monkeypatch, smoke_tools, fault):
    tool = smoke_tools / "cann-examples" / "example"
    tool.mkdir()
    script = smoke_tools / "build_cann_examples.sh"
    smoke = tool / "smoke.sh"
    smoke.write_text("#!/bin/sh\nexit 0\n")
    smoke.chmod(0o755)
    manifest = tmp_path / "manifest"
    content = ["dav-c310-cube", "example"]
    if fault == "absent":
        content.append("removed")
    if fault == "duplicate":
        content.append("example")
    if fault == "omitted":
        content.pop()
    if fault == "wrong-arch":
        content[0] = "dav-c220-cube"
    manifest.write_text("\n".join(content) + "\n" if fault != "empty" else "")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    result = subprocess.run(["bash", script, "dav-c310-cube", "--run-only", "0", manifest], check=False)
    assert (result.returncode == 0) == (fault == "none")


@pytest.mark.parametrize("last_rc", [0, 9])
def test_parallel_smoke_summary_preserves_run_outcomes(tmp_path, smoke_tools, last_rc):
    examples = smoke_tools / "cann-examples"
    outcomes = {"unsupported": 77, "build-only": None, "not-executable": None, "working": 0, "last": last_rc}
    for name, rc in outcomes.items():
        directory = examples / name
        directory.mkdir()
        script = directory / "smoke.sh"
        if name == "not-executable":
            script.touch()
        elif rc is not None:
            script.write_text(f"#!/bin/sh\necho example diagnostic\nexit {rc}\n")
            script.chmod(0o755)
    inventory = tmp_path / "inventory"
    inventory.write_text("\n".join(["a5", *outcomes]))
    result = subprocess.run(
        [sys.executable, smoke_tools / "run_cann_smoke.py", "a5", "2,5", inventory, "5"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(last_rc != 0), result.stdout
    assert "skipped by arch (1): unsupported" in result.stdout
    assert "build-only (2): build-only not-executable" in result.stdout
    assert "example diagnostic" in result.stdout
    assert ("passed (1): working" if last_rc else "passed (2): last working") in result.stdout
    assert ("failed (1): last" if last_rc else "failed (0): none") in result.stdout


def test_four_smokes_run_concurrently(tmp_path, smoke_tools, monkeypatch):
    devices = ["4", "5", "6", "7"]
    manifest = tmp_path / "manifest"
    manifest.write_text("\n".join(["a5", *devices]))
    for device in devices:
        script = smoke_tools / "cann-examples" / device / "smoke.sh"
        script.parent.mkdir()
        script.touch()
        script.chmod(0o755)

    all_started = Event()
    started = Barrier(4, action=all_started.set, timeout=10)

    def run_smoke(command, **kwargs):
        script, device = command[-2:]
        assert Path(script).parent.name == device
        started.wait()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run_smoke)
    main = runpy.run_path(str(smoke_tools / "run_cann_smoke.py"))["main"]
    assert main("a5", ",".join(devices), manifest, 5) == 0
    assert all_started.is_set()


@pytest.mark.parametrize("allocation", ["4,5,6,7", "2,2", "2,02"])
def test_parallel_smokes_execute_once_per_tool(tmp_path, smoke_tools, allocation):
    examples = smoke_tools / "cann-examples"
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]
    for name in names:
        directory = examples / name
        directory.mkdir()
        script = directory / "smoke.sh"
        script.write_text(
            '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nmkdir "../lock-$1"\n'
            'echo "$1" >> device.log\nrmdir "../lock-$1"\n'
        )
        script.chmod(0o755)
    manifest = tmp_path / "manifest"
    manifest.write_text("\n".join(["a5", *names]) + "\n")
    result = subprocess.run(
        [sys.executable, smoke_tools / "run_cann_smoke.py", "a5", allocation, manifest, "5"], check=False
    )
    logs = sorted(examples.glob("*/device.log"))
    if allocation == "4,5,6,7":
        assert result.returncode == 0
        assert [p.parent.name for p in logs] == names
        assert [p.read_text() for p in logs] == ["4\n", "5\n", "6\n", "7\n", "4\n", "5\n", "6\n"]
    else:
        assert result.returncode != 0 and not logs
