# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the Network1 queue step with a virtual clock and two offline queues."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

_GITHUB = Path(__file__).resolve().parents[3] / ".github"
_ACTION = _GITHUB / "actions/network1-run-pytest/action.yml"

# Each poll advances one minute. The peer starts at t=120 unless it stays pending.
# Neither queue executes the submitted command.
_QUEUES = r"""
mock_elapsed=0
date() { echo "$((10000 + mock_elapsed))"; }
sleep() {
    ((mock_elapsed += 60))
    echo "$mock_elapsed" > elapsed
    ((mock_elapsed <= 7500)) || exit 99
}
network1_task_ssh() {
    case "$1" in
        'task-submit --device '*) echo task_1 ;;
        'task-submit --status task_1')
            if [[ "$SCENARIO" == pending ]] || ((mock_elapsed < REMOTE_DELAY)); then
                echo pending
            else
                echo running
            fi ;;
        *grep*remote-task.env*)
            echo "$mock_elapsed" >> probes
            if [[ "$SCENARIO" == bad_marker ]]; then return 2; fi
            if [[ "$SCENARIO" == late_marker ]]; then
                ((mock_elapsed >= 240))
                return
            fi
            [[ "$SCENARIO" != missing_marker ]] ;;
        *) echo "unexpected peer command: $1" >&2; return 98 ;;
    esac
}
task-submit() {
    case "$1" in
        --device)
            echo "$mock_elapsed $2 $3 $4" >> submissions
            echo task_2 ;;
        --status)
            if [[ "$SCENARIO" == local_pending ]] || ((mock_elapsed < REMOTE_DELAY + 120)); then
                echo pending
            elif ((mock_elapsed < REMOTE_DELAY + 300)); then
                echo running
            else
                echo 'completed (exit=0)'
            fi ;;
        *) echo "unexpected local command: $1" >&2; return 98 ;;
    esac
}
"""


def _run_step(tmp_path, scenario, *, queue_timeout=300, remote_delay=120):
    steps = yaml.safe_load(_ACTION.read_text())["runs"]["steps"]
    script = next(step["run"] for step in steps if "task-submit --device" in step["run"])
    helper = tmp_path / "queues.sh"
    helper.write_text(_QUEUES)
    # The action can only find the tools used by the controller, even if a mock is bypassed.
    for tool in ("mkdir", "cat", "grep", "tail"):
        binary = shutil.which(tool, path=os.defpath)
        assert binary
        (tmp_path / tool).symlink_to(binary)
    return subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PATH": str(tmp_path),
            "SCENARIO": scenario,
            "QUEUE_TIMEOUT_S": str(queue_timeout),
            "REMOTE_DELAY": str(remote_delay),
            "NETWORK1_SSH_HELPER": str(helper),
            "RUN_DIR": str(tmp_path / "logs"),
            "REMOTE_WORKDIR": str(tmp_path / "peer"),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "1",
            "NETWORK1_MACHINE": "controller",
            "NETWORK1_REMOTE_MACHINE": "peer",
            "NETWORK1_LOCAL_DEVICES": "12,13",
            "NETWORK1_REMOTE_DEVICES": "14,15",
            "NETWORK1_LOCAL_IP": "127.0.0.1",
            "NETWORK1_REMOTE_HOST": "127.0.0.2",
            "NETWORK1_MPI_PYTHON": "unused",
            "NETWORK1_L3_SESSION_TIMEOUT_S": "180",
            "NETWORK1_CANN_ENV": os.devnull,
            "SIMPLER_SCHEDULER_TIMEOUT_MS": "2000",
            "SIMPLER_OP_EXECUTE_TIMEOUT_US": "3000000",
            "SIMPLER_STREAM_SYNC_TIMEOUT_MS": "6000",
            "PYTEST_ARGS": "examples tests/st --level 4",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=10,
        check=False,
    )


def test_network1_queue_preserves_execution_budget_after_long_wait(tmp_path):
    result = _run_step(tmp_path, "success", queue_timeout=7200, remote_delay=7020)
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "submissions").read_text().splitlines() == ["7020 12,13 --max-time 1800"]
    assert (tmp_path / "elapsed").read_text().strip() == "7320"
    for devices in ("14,15", "12,13"):
        pending = [line for line in result.stdout.splitlines() if devices in line and "pending" in line]
        assert len(pending) >= 2, result.stdout


@pytest.mark.parametrize(
    ("scenario", "deadline", "reason"),
    [
        ("pending", 300, "queue"),
        ("missing_marker", 240, "ready"),
        ("late_marker", 240, "ready"),
        ("bad_marker", 120, "marker check failed"),
    ],
)
def test_network1_peer_timeout_prevents_local_submission(tmp_path, scenario, deadline, reason):
    result = _run_step(tmp_path, scenario)
    assert result.returncode != 0, result.stdout
    assert "remote" in result.stdout and reason in result.stdout, result.stdout
    assert int((tmp_path / "elapsed").read_text()) == deadline
    assert (tmp_path / "probes").exists() == (scenario != "pending")
    assert not (tmp_path / "submissions").exists()


@pytest.mark.parametrize(("queue_timeout", "deadline"), [(300, 300), (7200, 1920)])
def test_network1_local_queue_is_bounded_by_shared_wait_and_peer_hold(tmp_path, queue_timeout, deadline):
    result = _run_step(tmp_path, "local_pending", queue_timeout=queue_timeout)
    assert result.returncode != 0 and "local device queue timeout" in result.stdout, result.stdout
    assert int((tmp_path / "elapsed").read_text()) == deadline


def test_network1_workflows_allow_queue_waits_outside_setup_and_pytest():
    def workflow(name):
        return yaml.load((_GITHUB / f"workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)

    workflow_def = workflow("_st-network1")
    job = workflow_def["jobs"]["run"]
    assert "timeout-minutes" not in job
    assert workflow_def["on"]["workflow_call"]["inputs"]["queue_timeout_seconds"]["default"] == "7200"
    assert job["env"]["QUEUE_TIMEOUT_S"] == "${{ inputs.queue_timeout_seconds }}"
    for step in job["steps"]:
        if step.get("uses") == "./.github/actions/network1-run-pytest":
            assert "timeout-minutes" not in step
            assert "--pto-session-timeout 1200" in step["with"]["pytest-args"]
        else:
            assert int(step["timeout-minutes"]) > 0
