# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise RDMA dependency preparation against an isolated local HCOMM remote."""

import json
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


def _watch(hcomm, command, **env):
    return subprocess.run(
        [sys.executable, str(_ROOT / "tools/ci/hcomm_watch.py"), command],
        check=False,
        cwd=hcomm.root,
        env={**hcomm.env, **env},
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.mark.parametrize("change", ["same", "docs", "indirect", "move", "ambiguous", "missing"])
def test_watch_compares_pinned_and_default_header_trees_without_rewriting_pin(watch, change):
    headers = {"sdk/hccp.h": "h", "sdk/hccp_common.h": "c", "sdk/opcode.h": "v1"}
    pin = _commit_headers(watch, headers)
    if change == "move":
        headers = {"new/" + name: value for name, value in headers.items()}
    elif change == "indirect":
        headers["sdk/opcode.h"] = "v2"
    elif change == "docs":
        headers["README.md"] = "new"
    elif change == "missing":
        del headers["sdk/hccp_common.h"]
    elif change == "ambiguous":
        headers["extra/hccp.h"] = "h"
    candidate = pin if change == "same" else _commit_headers(watch, headers, pin=False)
    output = watch.root / "watch-output"
    result = _watch(watch, "probe", GITHUB_OUTPUT=str(output))
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert (watch.root / "hcomm.pin").read_text() == pin + "\n"
    if change in ("ambiguous", "missing"):
        assert result.returncode != 0 and "hccp" in result.stderr
        assert "changed" not in outputs
    else:
        assert result.returncode == 0, result.stderr
        assert outputs["pin"] == pin and outputs["candidate"] == candidate
        assert outputs["changed"] == ("true" if change in ("indirect", "move") else "false")


@pytest.fixture
def watch(hcomm):
    gh = hcomm.root.parent / "bin/gh"
    gh.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2" = "issue list" ]; then\n'
        '  echo "$@" >>reads\n'
        '  printf "%s\\n" "$ISSUES"\n'
        "else\n"
        '  printf "%s\\0" "$@" >>writes\n'
        "fi\n"
    )
    gh.chmod(0o755)
    hcomm.env.update(ISSUES="[]", RUN_URL="https://example.invalid/run")
    hcomm.writes = hcomm.root / "writes"
    return hcomm


def _probe(watch):
    output = watch.root / "probe"
    output.write_text("")
    result = _watch(watch, "probe", GITHUB_OUTPUT=str(output))
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


def _report(watch, outputs, stage):
    watch.writes.unlink(missing_ok=True)
    result = _watch(watch, "report", STAGE=stage, **{k.upper(): v for k, v in outputs.items()})
    assert result.returncode == 0, result.stderr
    return watch.writes.read_text().split("\0")[:-1] if watch.writes.exists() else []


def _track(watch, outputs, stage="passed"):
    args = _report(watch, outputs, stage)
    assert args[:2] == ["issue", "create"]
    issue = {
        "number": 12,
        "state": "OPEN",
        "title": args[args.index("--title") + 1],
        "body": args[args.index("--body") + 1],
    }
    watch.env["ISSUES"] = json.dumps([issue])
    return issue


def test_watch_reuses_only_a_pass_for_the_same_pin_path_and_tree(watch):
    headers = {"sdk/hccp.h": "old", "sdk/hccp_common.h": "base"}
    pin = _commit_headers(watch, headers)
    headers["sdk/hccp.h"] = "new"
    candidate = _commit_headers(watch, headers, pin=False)
    first = _probe(watch)
    assert first["changed"] == "true" and first["verified"] == "false"
    issue = _track(watch, first)
    assert f"/compare/{pin}...{candidate}" in issue["body"]
    assert watch.env["RUN_URL"] in issue["body"]
    assert _probe(watch)["verified"] == "true"

    watch.env["RUN_URL"] += "/retry"
    _commit_headers(watch, {**headers, "README.md": "docs"}, pin=False)
    docs = _probe(watch)
    assert docs["candidate"] != candidate and docs["verified"] == "true"
    assert not _report(watch, docs, "skipped")
    assert not _report(watch, docs, "passed")

    _commit_headers(watch, {f"new/{name}": data for name, data in headers.items()}, pin=False)
    assert _probe(watch)["verified"] == "false"
    _commit_headers(watch, {**headers, "sdk/other.h": "new"}, pin=False)
    assert _probe(watch)["verified"] == "false"
    new_pin = _commit_headers(watch, {"sdk/hccp.h": "v3", "sdk/hccp_common.h": "base"})
    _commit_headers(watch, headers, pin=False)
    updated = _probe(watch)
    assert updated["pin"] == new_pin and updated["changed"] == "true" and updated["verified"] == "false"


def test_watch_closes_on_upgrade_and_reopens_the_same_issue(watch):
    headers = {"sdk/hccp.h": "old", "sdk/hccp_common.h": "base"}
    _commit_headers(watch, headers)
    _commit_headers(watch, {**headers, "sdk/hccp.h": "new"}, pin=False)
    first = _probe(watch)
    issue = _track(watch, first)
    (watch.root / "hcomm.pin").write_text(first["candidate"] + "\n")
    current = _probe(watch)
    close = _report(watch, current, "skipped")
    assert "repos/{owner}/{repo}/issues/12" in close and "state=closed" in close
    assert any("skipped" in arg and current["pin"] in arg for arg in close)
    issue.update(state="CLOSED", body=next(a[5:] for a in close if a.startswith("body=")))
    watch.env["ISSUES"] = json.dumps([dict(issue, number=3, body="unrelated"), issue])
    assert not _report(watch, current, "skipped")
    _commit_headers(watch, headers, pin=False)
    new = _probe(watch)
    assert new["verified"] == "false"
    reopen = _report(watch, new, "passed")
    assert "repos/{owner}/{repo}/issues/12" in reopen and "state=open" in reopen
    assert any(f"/compare/{new['pin']}...{new['candidate']}" in arg for arg in reopen)
    for read in (watch.root / "reads").read_text().splitlines():
        assert "--state all" in read and "--app github-actions" in read


@pytest.mark.parametrize("stage", ["baseline", "candidate", "discovery"])
def test_watch_retries_failure_without_repeated_issue_writes(watch, stage):
    headers = {"sdk/hccp.h": "old", "sdk/hccp_common.h": "base"}
    _commit_headers(watch, headers)
    _commit_headers(watch, {**headers, "sdk/hccp.h": "new"}, pin=False)
    probe = _probe(watch)
    failed = {} if stage == "discovery" else probe
    issue = _track(watch, failed, stage)
    expected = {
        "baseline": "Candidate: not run",
        "candidate": "Candidate build or RDMA failed",
        "discovery": "Header discovery failed",
    }
    assert expected[stage] in issue["body"]
    assert _probe(watch)["verified"] == "false"
    watch.env["RUN_URL"] += "/retry"
    assert not _report(watch, failed, stage)
    recovery = _report(watch, probe, "passed")
    assert "state=open" in recovery and any("candidate validation passed" in arg for arg in recovery)
    (watch.root / "hcomm.pin").write_text(probe["candidate"] + "\n")
    current = _probe(watch)
    skipped = _report(watch, current, "skipped")
    if stage == "discovery":
        assert "state=closed" in skipped
    else:
        assert not skipped
    assert "state=closed" in _report(watch, current, "passed")


@pytest.mark.parametrize("scenario", ["stale", "prepare_error", "no_marker", "queue_error", "success"])
def test_watch_requires_fresh_builds_and_completed_device_validation(hcomm, scenario):
    action = yaml.safe_load((_ROOT / ".github/actions/check-hcomm/action.yml").read_text())
    script = action["runs"]["steps"][-1]["run"].replace("source /usr/local/Ascend/cann/set_env.sh", ":")
    root = hcomm.root
    (root / "build/ci-rdma").mkdir(parents=True)
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer"):
        library = root / f"build/lib/a2a3/onboard/{runtime}/libhost_runtime.so"
        library.parent.mkdir(parents=True)
        library.write_text("built")
        cache = root / f"build/cache/a2a3/onboard/{runtime}/host/CMakeCache.txt"
        cache.parent.mkdir(parents=True)
        path = "old" if scenario == "stale" and runtime == "host_build_graph" else "new"
        cache.write_text(f"PTO_HCCP_INCLUDE_DIR:PATH={path}\n")
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\necho "$@" >> steps\nexit "$PREPARE_STATUS"\n')
    python.chmod(0o755)
    queue = root.parent / "bin/task-submit"
    queue.write_text('#!/bin/sh\necho "$@" >> steps\necho "$MARKER"\nexit "$STATUS"\n')
    queue.chmod(0o755)
    env = dict(
        hcomm.env,
        PTO_HCCP_INCLUDE_DIR="new",
        PREPARE_STATUS="1" if scenario == "prepare_error" else "0",
        STATUS="1" if scenario == "queue_error" else "0",
        MARKER="skipped" if scenario == "no_marker" else "PASS put_get_256b",
    )
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script], check=False, cwd=root, env=env, capture_output=True, timeout=15
    )
    assert (result.returncode == 0) == (scenario == "success"), result.stderr
    if scenario == "stale":
        assert not (root / "steps").exists()
    elif scenario == "prepare_error":
        assert (root / "steps").read_text().splitlines() == ["-m tools.ci.hcomm_rdma prepare"]
    else:
        prepare, task = (root / "steps").read_text().splitlines()
        assert prepare == "-m tools.ci.hcomm_rdma prepare"
        assert "--device-num 2" in task and "tools.ci.hcomm_rdma device" in task


def test_watch_runs_weekly_or_manually_without_repository_writes():
    workflow = yaml.load((_ROOT / ".github/workflows/hcomm-watch.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert workflow["on"]["schedule"] == [{"cron": "23 19 * * 0"}]
    jobs = workflow["jobs"]
    assert set(jobs) == {"probe", "validate", "report"}
    assert workflow["permissions"] == {"contents": "read"}
    assert jobs["probe"]["permissions"] == {"contents": "read", "issues": "read"}
    assert "permissions" not in jobs["validate"]
    assert jobs["report"]["permissions"] == {"contents": "read", "issues": "write"}
    assert jobs["report"]["needs"] == ["probe", "validate"]
    report = jobs["report"]["steps"][-1]
    for field in ("pin", "candidate", "changed", "header_key"):
        assert report["env"][field.upper()] == "${{ needs.probe.outputs." + field + " }}"
    assert "needs.validate.result == 'skipped'" in report["env"]["STAGE"]
    assert "!cancelled()" in jobs["report"]["if"]
    assert "needs.validate.result == 'success'" not in jobs["report"]["if"]
    assert (
        jobs["validate"]["if"].split()
        == (
            "github.event_name == 'workflow_dispatch' || "
            "(needs.probe.outputs.changed == 'true' && needs.probe.outputs.verified != 'true')"
        ).split()
    )
    checks = [step for step in jobs["validate"]["steps"] if step.get("uses") == "./.github/actions/check-hcomm"]
    assert [step["with"]["revision"] for step in checks] == [
        "${{ needs.probe.outputs.pin }}",
        "${{ needs.probe.outputs.candidate }}",
    ]
