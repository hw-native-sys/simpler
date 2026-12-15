# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise RDMA dependency preparation against an isolated local HCOMM remote."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = Path("tools/ci/prepare_a2a3_rdma.sh")
_ACTION = "./.github/actions/setup-a2a3-rdma"


def _git(repo, *args, env):
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, text=True, capture_output=True, check=True, timeout=30
    ).stdout.strip()


@pytest.fixture
def hcomm(tmp_path):
    if sys.platform != "linux":
        pytest.skip("RDMA dependency preparation requires a Linux runner")
    root = tmp_path / "consumer with spaces"
    script = root / _SCRIPT
    script.parent.mkdir(parents=True)
    shutil.copyfile(_ROOT / _SCRIPT, script)
    binary = tmp_path / "bin"
    binary.mkdir()
    compiler = binary / "c++"
    compiler.write_text("#!/bin/sh\nexit 1\n")
    compiler.chmod(0o755)
    package_log = tmp_path / "package-commands"
    for command in ("sudo", "apt", "apt-get", "dnf", "yum"):
        stub = binary / command
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$0 $*" >> "$PACKAGE_LOG"\nexit 99\n')
        stub.chmod(0o755)
    env = {
        **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
        "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
        "PACKAGE_LOG": str(package_log),
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "CI",
        "GIT_AUTHOR_EMAIL": "ci@example.invalid",
        "GIT_COMMITTER_NAME": "CI",
        "GIT_COMMITTER_EMAIL": "ci@example.invalid",
        "GITHUB_ENV": str(tmp_path / "github-env"),
    }
    upstream = tmp_path / "hcomm-upstream"
    _git(tmp_path, "init", "-b", "main", str(upstream), env=env)
    _git(
        tmp_path,
        "config",
        "--global",
        f"url.{upstream.as_uri()}.insteadOf",
        "https://github.com/hicann/hcomm.git",
        env=env,
    )
    yield SimpleNamespace(root=root, upstream=upstream, env=env)
    assert not package_log.exists(), package_log.read_text()


def _commit_headers(hcomm, headers, *, pin=True):
    _git(hcomm.upstream, "rm", "-r", "--ignore-unmatch", ".", env=hcomm.env)
    for relative, contents in headers.items():
        path = hcomm.upstream / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    _git(hcomm.upstream, "add", ".", env=hcomm.env)
    _git(hcomm.upstream, "commit", "-m", "Update headers", env=hcomm.env)
    commit = _git(hcomm.upstream, "rev-parse", "HEAD", env=hcomm.env)
    if pin:
        (hcomm.root / "hcomm.pin").write_text(f"{commit}\n")
    return commit


def _prepare(hcomm):
    return subprocess.run(
        ["bash", str(hcomm.root / _SCRIPT)],
        cwd=hcomm.root.parent,
        env=hcomm.env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def _include_directory(hcomm):
    result = subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            'source "$1"; printf "%s" "$PTO_HCCP_INCLUDE_DIR"',
            "bash",
            str(hcomm.root / "build/ci-rdma/env.sh"),
        ],
        env=hcomm.env,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return Path(result.stdout)


def test_action_exports_pinned_hcomm_headers(hcomm):
    head = _commit_headers(hcomm, {"include/hccp.h": "hccp v1\n", "include/hccp_common.h": "common v1\n"})
    _commit_headers(hcomm, {"include/hccp.h": "v2\n", "include/hccp_common.h": "common v2\n"}, pin=False)
    action = yaml.safe_load((_ROOT / _ACTION / "action.yml").read_text())
    step = action["runs"]["steps"][0]
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=hcomm.root,
        env=hcomm.env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    include = _include_directory(hcomm)
    assert include == hcomm.root / "build/ci-rdma/hcomm/include"
    assert (include / "hccp.h").read_text() == "hccp v1\n"
    assert (include / "hccp_common.h").read_text() == "common v1\n"
    assert head in result.stdout
    assert Path(hcomm.env["GITHUB_ENV"]).read_text() == f"PTO_HCCP_INCLUDE_DIR={include}\n"


@pytest.mark.parametrize("has_verbs", [True, False], ids=["custom-include-path", "missing-headers"])
def test_host_build_uses_runner_verbs_headers(hcomm, has_verbs):
    _commit_headers(hcomm, {"include/hccp.h": "hccp\n", "include/hccp_common.h": "common\n"})
    include = hcomm.root / "rdma-core headers"
    if has_verbs:
        verbs = include / "infiniband" / "verbs.h"
        verbs.parent.mkdir(parents=True)
        verbs.touch()
    hcomm.env["CMAKE_INCLUDE_PATH"] = str(include)

    preparation = _prepare(hcomm)
    assert preparation.returncode == 0, preparation.stdout + preparation.stderr

    # Isolate the host target's header search from development packages on the machine running this test.
    lib = hcomm.root / "lib64" / "libhcomm.so"
    lib.parent.mkdir()
    lib.touch()
    build = hcomm.root / "host-build"
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(_ROOT / "src/a2a3/platform/onboard/host"),
            "-B",
            str(build),
            f"-DSIMPLER_CMAKE_DIR={_ROOT / 'cmake'}",
            "-DSIMPLER_RUNTIME_NAME=tensormap_and_ringbuffer",
            "-DCUSTOM_INCLUDE_DIRS=",
            f"-DPTO_ISA_ROOT={hcomm.root}",
            f"-DASCEND_HOME_PATH={hcomm.root}",
            f"-DCMAKE_FIND_ROOT_PATH={hcomm.root}",
            "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
        ],
        env={**os.environ, "PTO_HCCP_INCLUDE_DIR": str(_include_directory(hcomm)), "CMAKE_INCLUDE_PATH": str(include)},
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if has_verbs:
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"IBVERBS_INCLUDE_DIR:PATH={include}\n" in (build / "CMakeCache.txt").read_text()
    else:
        assert result.returncode != 0
        assert "requires infiniband/verbs.h" in result.stderr


def test_preparation_refreshes_moved_headers_only_when_pin_changes(hcomm):
    first = _commit_headers(hcomm, {"old/include/hccp.h": "v1\n", "old/include/hccp_common.h": "common\n"})
    result = _prepare(hcomm)
    assert result.returncode == 0, result.stdout + result.stderr
    assert first in result.stdout
    old_include = _include_directory(hcomm)
    latest = _commit_headers(hcomm, {"new/sdk/hccp.h": "v2\n", "new/sdk/hccp_common.h": "common v2\n"}, pin=False)

    result = _prepare(hcomm)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _git(old_include, "rev-parse", "HEAD", env=hcomm.env) == first
    assert (old_include / "hccp.h").read_text() == "v1\n"

    (hcomm.root / "hcomm.pin").write_text(f"{latest}\n")
    result = _prepare(hcomm)

    assert result.returncode == 0, result.stdout + result.stderr
    assert latest in result.stdout
    include = _include_directory(hcomm)
    assert include == hcomm.root / "build/ci-rdma/hcomm/new/sdk"
    assert (include / "hccp.h").read_text() == "v2\n"
    assert (include / "hccp_common.h").read_text() == "common v2\n"
    assert not (old_include / "hccp.h").exists()
    assert _git(include, "rev-parse", "HEAD", env=hcomm.env) == latest


def test_modified_cached_header_is_not_exported(hcomm):
    _commit_headers(hcomm, {"include/hccp.h": "valid\n", "include/hccp_common.h": "common\n"})
    assert _prepare(hcomm).returncode == 0
    (_include_directory(hcomm) / "hccp.h").write_text("modified\n")
    assert _prepare(hcomm).returncode != 0
    assert not (hcomm.root / "build/ci-rdma/env.sh").exists()


def test_untracked_common_header_cannot_complete_an_invalid_pin(hcomm):
    _commit_headers(hcomm, {"include/hccp.h": "incomplete\n"})
    assert _prepare(hcomm).returncode != 0
    (hcomm.root / "build/ci-rdma/hcomm/include/hccp_common.h").write_text("stale\n")
    result = _prepare(hcomm)
    assert result.returncode != 0
    assert "does not contain hccp_common.h" in result.stderr
    assert not (hcomm.root / "build/ci-rdma/env.sh").exists()


@pytest.mark.parametrize("pin", ["HEAD", "a" * 40], ids=["floating-ref", "unavailable-commit"])
def test_bad_pin_never_exports_cached_headers(hcomm, pin):
    _commit_headers(hcomm, {"include/hccp.h": "valid\n", "include/hccp_common.h": "common\n"})
    assert _prepare(hcomm).returncode == 0
    (hcomm.root / "hcomm.pin").write_text(f"{pin}\n")
    assert _prepare(hcomm).returncode != 0
    assert not (hcomm.root / "build/ci-rdma/env.sh").exists()


@pytest.mark.parametrize(
    "headers,error",
    [
        ({"include/hccp.h": "incomplete\n"}, "does not contain hccp_common.h"),
        (
            {
                "include/hccp.h": "one\n",
                "include/hccp_common.h": "common\n",
                "other/hccp.h": "two\n",
                "other/hccp_common.h": "common\n",
            },
            "expected exactly one hccp.h",
        ),
    ],
    ids=["missing-common-header", "ambiguous-header-directory"],
)
def test_invalid_remote_headers_fail_without_leaving_stale_environment(hcomm, headers, error):
    _commit_headers(hcomm, {"include/hccp.h": "valid\n", "include/hccp_common.h": "common\n"})
    result = _prepare(hcomm)
    assert result.returncode == 0, result.stdout + result.stderr
    environment = hcomm.root / "build/ci-rdma/env.sh"
    assert environment.is_file()
    _commit_headers(hcomm, headers)

    result = _prepare(hcomm)

    assert result.returncode != 0
    assert error in result.stderr
    assert not environment.exists()


@pytest.mark.parametrize("suite", ["ut-npu", "st-npu", "st-model"])
@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_onboard_workflows_prepare_rdma_before_building_only_on_a2a3(suite, platform):
    workflow = yaml.safe_load((_ROOT / f".github/workflows/_{suite}-{platform}.yml").read_text())
    steps = workflow["jobs"]["run"]["steps"]
    preparations = [index for index, step in enumerate(steps) if step.get("uses") == _ACTION]
    if platform == "a5":
        assert not preparations
    else:
        assert len(preparations) == 1
        setup = next(index for index, step in enumerate(steps) if step.get("uses") == "./.github/actions/setup-venv")
        checkout = next(
            index for index, step in enumerate(steps) if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout < preparations[0] < setup
