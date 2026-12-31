# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 adapters for the PyPTO command/status/progress workflow protocol."""

import json
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]


def _workflow(name="ci-a5-comment"):
    return yaml.load((_ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)


def test_a5_hardware_jobs_run_automatically_only_for_affected_changes():
    ci = _workflow("ci")["jobs"]
    job = ci["ut-a5"]
    assert job["needs"] == ["detect-changes", "pre-commit"]
    assert job["if"] == (
        "needs.detect-changes.outputs.ut_hardware_a5 == 'true' || needs.detect-changes.outputs.ut_sdk_a5 == 'true'"
    )
    assert job["uses"] == "./.github/workflows/_ut-npu-a5.yml"
    assert json.loads(job["with"]["runs_on"]) == ["self-hosted", "a5"]
    assert "include_cann_examples" not in job["with"]
    assert "cann-smoke-a5" not in ci
    onboard = ci["st-onboard-a5"]
    assert onboard["uses"] == "./.github/workflows/_st-npu-a5.yml"
    assert onboard["with"]["ref"] == "${{ needs.detect-changes.outputs.checkout_sha }}"
    assert json.loads(onboard["with"]["runs_on"]) == ["self-hosted", "a5"]
    assert onboard["with"]["include_dfx_smokes"] == "false"
    assert ci["st-sim-a5"]["with"]["include_dfx_smokes"] == "true"
    framework = ci["st-framework-a5"]
    assert framework["needs"] == ["detect-changes", "pre-commit"]
    assert framework["if"] == (
        "needs.detect-changes.outputs.a5_changed == 'true' && needs.detect-changes.outputs.st_affected == 'true'"
        " && needs.detect-changes.outputs.capture_changes == ''"
    )
    assert framework["uses"] == "./.github/workflows/_st-framework.yml"
    assert framework["with"]["platform"] == "a5"
    for name in ("ut", "packaging-matrix", "st-sim-a5", "profiling-flags-smoke", "ut-a2a3", "st-onboard-a2a3"):
        assert name in ci
    daily = _workflow("daily")["jobs"]
    assert daily["ut-a5"]["uses"] == job["uses"]
    assert daily["ut-a5"]["with"] == {
        "runs_on": job["with"]["runs_on"],
        "run_sdk": "false",
        "run_hardware": "false",
        "include_cann_examples": "true",
        "queue_timeout_seconds": "10800",
    }
    assert _workflow("_ut-npu-a5")["on"]["workflow_call"]["inputs"]["include_cann_examples"]["default"] == "false"
    assert daily["st-onboard-a5"]["with"]["include_dfx_smokes"] == "true"
    assert daily["st-sim-a5"]["with"]["include_dfx_smokes"] == "true"
    assert "st-framework-a5" in daily


def test_a5_test_scope_and_pinned_checkout_are_preserved():
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["on"]) == {"workflow_dispatch"}
    jobs = workflow["jobs"]
    assert set(jobs) == {"prepare", "ut-a5", "st-onboard-a5", "a5-result"}
    steps = jobs["prepare"]["steps"]
    auth = next(i for i, step in enumerate(steps) if step.get("name") == "Authorize A5 dispatch")
    assert steps[auth]["run"].endswith("ci_control.py authorize-dispatch")
    assert steps[auth + 1]["run"].endswith("ci_control.py prepare")
    assert "if" not in steps[auth + 1] and "continue-on-error" not in steps[auth]
    for name, reusable in {"ut-a5": "_ut-npu-a5.yml", "st-onboard-a5": "_st-npu-a5.yml"}.items():
        suite = jobs[name]
        assert suite["needs"] == "prepare"
        assert suite["uses"] == f"./.github/workflows/{reusable}"
        assert suite["with"]["ref"] == "${{ needs.prepare.outputs.checkout_sha }}"
        assert suite["with"]["repository"] == "${{ github.repository }}"
        assert json.loads(suite["with"]["runs_on"]) == ["self-hosted", "a5"]
        assert suite["concurrency"]["cancel-in-progress"] == "false"
        assert suite["concurrency"]["queue"] == "max"
    assert "include_cann_examples" not in jobs["ut-a5"]["with"]
    assert jobs["st-onboard-a5"]["with"]["include_dfx_smokes"] == "true"
    assert "capture_changes" not in jobs["st-onboard-a5"]["with"]
    assert jobs["a5-result"]["needs"] == ["prepare", "ut-a5", "st-onboard-a5"]
    assert jobs["prepare"]["if"] == "false && github.ref == 'refs/heads/main'"
    assert jobs["a5-result"]["if"] == "always() && needs.prepare.result != 'skipped'"
    scripts = "\n".join(step.get("run", "") for step in jobs["a5-result"]["steps"])
    assert "ci_control.py aggregate" in scripts
    assert "ci-command-status.yml" in scripts and "wait_for_completion=true" in scripts
    assert "ci-command-progress.yml" in scripts


def test_command_and_aggregate_publishers_share_the_short_writer_queue():
    command = _workflow("ci-command")
    status = _workflow("ci-command-status")
    assert command["on"] == {"issue_comment": {"types": ["created"]}}
    assert set(command["jobs"]) == {"route", "dispatch", "feedback"}
    assert command["jobs"]["dispatch"]["name"] == (
        "Dispatch ${{ needs.route.outputs.command }} PR #${{ github.event.issue.number }} "
        "@${{ needs.route.outputs.head }} ci:${{ needs.route.outputs.ci_run_id }}"
    )
    assert "github.event.issue.pull_request &&" in command["jobs"]["route"]["if"]
    assert "&& 'a5-network1' || 'a3-network1'" in command["env"]["CI_COMMAND"]
    for alias in ("/run a5-network1", "/run-a5-network1"):
        assert f"contains(github.event.comment.body, '{alias}')" in command["env"]["CI_COMMAND"]
    dispatch_env = next(step["env"] for step in command["jobs"]["dispatch"]["steps"] if step.get("id") == "dispatch")
    assert command["jobs"]["route"]["permissions"]["actions"] == "read"
    assert command["jobs"]["route"]["permissions"]["statuses"] == "read"
    for field in ("head", "base", "merge", "ci_run_id", "checked_main"):
        assert command["jobs"]["route"]["outputs"][field] == "${{ steps.route.outputs." + field + " }}"
        assert dispatch_env[f"CI_ROUTED_{field.upper()}"] == "${{ needs.route.outputs." + field + " }}"
    lock = command["jobs"]["dispatch"]["concurrency"]
    assert lock == status["jobs"]["publish"]["concurrency"]
    assert lock["queue"] == "max" and lock["cancel-in-progress"] == "false"
    assert command["jobs"]["feedback"]["permissions"] == {"contents": "read", "pull-requests": "write"}
    assert status["jobs"]["publish"]["permissions"]["statuses"] == "write"
    progress_lock = _workflow("ci-command-progress")["jobs"]["progress"]["concurrency"]
    assert progress_lock["group"] != lock["group"]


def test_control_jobs_execute_only_trusted_main_files():
    for name in (
        "ci-command",
        "ci-a5-comment",
        "ci-a3-network1",
        "ci-a5-network1",
        "ci-command-status",
        "ci-command-progress",
    ):
        for job in _workflow(name)["jobs"].values():
            if "uses" in job:
                continue
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert step["with"]["ref"] == "${{ github.workflow_sha }}"
                    assert step["with"]["persist-credentials"] == "false"
                    assert ".github/ci-commands.json" in step["with"]["sparse-checkout"]
    assert not (_ROOT / ".github/scripts/pr_commands.cjs").exists()
    assert not (_ROOT / ".github/workflows/ci-command-feedback.yml").exists()
    assert not (_ROOT / ".github/workflows/ci-pod-comment.yml").exists()


def test_registered_suites_match_the_real_reusable_job_names():
    config = json.loads((_ROOT / ".github/ci-commands.json").read_text())
    assert set(config) == {"a5", "a3-network1", "a5-network1"}
    for label, api_name in config["a5"]["jobs"].items():
        reusable = "_ut-npu-a5" if label == "ut-a5" else "_st-npu-a5"
        inner_jobs = _workflow(reusable)["jobs"]
        assert api_name == f"{label} / {inner_jobs['run']['name']}"


def test_network1_dispatch_workflows_share_the_same_protocol():
    # Admission and status publication use the registered workflow and step names.
    a3 = json.dumps(_workflow("ci-a3-network1"), sort_keys=True)
    a5 = json.dumps(_workflow("ci-a5-network1"), sort_keys=True)
    assert a5 == a3.replace("a2a3", "a5").replace("a3-network1", "a5-network1").replace("A3 Network1", "A5 Network1")


@pytest.mark.parametrize("command,platform", [("a3-network1", "a2a3"), ("a5-network1", "a5")])
def test_network1_reuses_the_suite_with_the_admitted_merge_and_independent_feedback(command, platform):
    config = json.loads((_ROOT / ".github/ci-commands.json").read_text())[command]
    workflow = _workflow(Path(config["workflow"]).stem)
    jobs = workflow["jobs"]
    (suite,) = config["jobs"]
    daily = _workflow("daily")["jobs"]
    if platform == "a2a3":
        expected = daily[suite]["with"]
    else:
        assert suite not in daily and suite not in _workflow("ci")["jobs"]
        expected = {"platform": "a5", "runs_on": '["self-hosted","Linux","ARM64","a5pod"]'}
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["env"]["CI_COMMAND"] == command
    router = _workflow("ci-command")["jobs"]["route"]
    assert all(f"contains(github.event.comment.body, '{alias}')" in router["if"] for alias in config["aliases"])
    assert jobs[suite]["needs"] == "prepare"
    assert jobs[suite]["concurrency"]["cancel-in-progress"] == "false"
    assert jobs[suite]["concurrency"]["queue"] == "max"
    assert jobs[suite]["uses"] == daily["st-network1-onboard-a2a3"]["uses"] == "./.github/workflows/_st-network1.yml"
    assert jobs[suite]["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert jobs[suite]["with"] == {
        **expected,
        "repository": "${{ github.repository }}",
        "ref": "${{ needs.prepare.outputs.checkout_sha }}",
        "pr_number": "${{ inputs.pr_number }}",
        "head_sha": "${{ inputs.head_sha }}",
        "checked_main": "${{ needs.prepare.outputs.checked_main }}",
    }
    inner = _workflow("_st-network1")["jobs"]["run"]["name"].replace("${{ inputs.platform }}", platform)
    assert config["jobs"][suite] == f"{suite} / {inner}"
    assert jobs[config["result_job"]]["needs"] == ["prepare", suite]
    assert set(jobs) == {"prepare", suite, config["result_job"]}
    assert config["status_context"] == f"ci/run/{command}"
    for key in ("status_workflow", "progress_workflow"):
        publisher = _workflow(Path(config[key]).stem)
        assert set(publisher["on"]["workflow_run"]["workflows"]) == {
            "CI A3 Network1",
            "CI A5 Network1",
            _workflow()["name"],
        }
        assert command in publisher["on"]["workflow_dispatch"]["inputs"]["command"]["options"]
        assert (
            f"github.event.workflow_run.name == '{workflow['name']}' && '{command}'" in publisher["env"]["CI_COMMAND"]
        )


@pytest.mark.parametrize(
    "command,workflow", [("a5", "ci-a5-comment"), ("a3-network1", "ci-a3-network1"), ("a5-network1", "ci-a5-network1")]
)
def test_hardware_admission_serializes_with_comment_recovery(command, workflow):
    assert _workflow(workflow)["on"]["workflow_dispatch"]["inputs"]["ci_run_id"]["required"] == "true"
    admission = _workflow(workflow)["jobs"]["prepare"]
    dispatch = _workflow("ci-command")["jobs"]["dispatch"]["concurrency"]
    assert admission["concurrency"] == {
        **dispatch,
        "group": f"ci-command-status-{command}-${{{{ inputs.head_sha }}}}",
    }
    assert admission["permissions"]["statuses"] == "write"


def test_pr_jobs_pin_the_original_event_revision():
    jobs = _workflow("ci")["jobs"]
    detector = _workflow("_detect-changes")
    assert jobs["detect-changes"]["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    assert detector["jobs"]["detect"]["outputs"]["checkout_sha"] == "${{ github.sha }}"
    outputs = detector["on"]["workflow_call"]["outputs"]
    assert outputs["checkout_sha"]["value"] == "${{ jobs.detect.outputs.checkout_sha }}"
    for name, job in jobs.items():
        if name == "detect-changes":
            continue
        expected = "github.sha" if name == "pre-commit" else "needs.detect-changes.outputs.checkout_sha"
        assert job["with"]["ref"] == "${{ " + expected + " }}", name
        workflow = _workflow(Path(job["uses"]).stem)
        checkouts = [
            step
            for target in workflow["jobs"].values()
            for step in target["steps"]
            if step.get("uses", "").startswith("actions/checkout@") and not step.get("with", {}).get("path")
        ]
        assert checkouts and all(step["with"]["ref"] == "${{ inputs.ref || github.sha }}" for step in checkouts), name


@pytest.mark.parametrize("command, config", json.loads((_ROOT / ".github/ci-commands.json").read_text()).items())
def test_all_comment_suites_recheck_the_queued_pr_before_checkout(command, config):
    jobs = _workflow(Path(config["workflow"]).stem)["jobs"]
    assert jobs["prepare"]["outputs"]["checked_main"] == "${{ steps.target.outputs.checked_main }}"
    for suite in config["jobs"]:
        caller = jobs[suite]
        assert caller["permissions"] == {"contents": "read", "pull-requests": "read"}
        assert caller["with"]["ref"] == "${{ needs.prepare.outputs.checkout_sha }}"
        assert caller["with"]["checked_main"] == "${{ needs.prepare.outputs.checked_main }}"
        assert caller["with"]["pr_number"] == "${{ inputs.pr_number }}"
        assert caller["with"]["head_sha"] == "${{ inputs.head_sha }}"
        reusable = _workflow(Path(caller["uses"]).stem)
        steps = reusable["jobs"]["run"]["steps"]
        target = next(i for i, step in enumerate(steps) if step["name"] == "Checkout target")
        trusted, gate, checkout = steps[target - 2 : target + 1]
        assert trusted["if"] == gate["if"] == "inputs.pr_number != ''"
        assert trusted["with"]["ref"] == "${{ github.workflow_sha }}"
        assert trusted["with"]["persist-credentials"] == "false"
        assert "ci_control.py" in trusted["with"]["sparse-checkout"]
        assert trusted["with"]["path"] == ".ci-command"
        assert gate["run"] == "python3 -I .ci-command/.github/scripts/ci_control.py preflight"
        # Three API reads can each take two 20s attempts plus a 1s backoff.
        assert int(gate["timeout-minutes"]) * 60 > 180 + 3 * (2 * 20 + 1)
        assert gate["env"] == {
            "CI_COMMAND": command
            if command == "a5"
            else "${{ inputs.platform == 'a5' && 'a5-network1' || 'a3-network1' }}",
            "GH_TOKEN": "${{ github.token }}",
            "CI_PR_NUMBER": "${{ inputs.pr_number }}",
            "CI_HEAD_SHA": "${{ inputs.head_sha }}",
            "CI_CHECKOUT_SHA": "${{ inputs.ref }}",
            "CI_CHECKED_MAIN": "${{ inputs.checked_main }}",
        }
        assert "if" not in checkout and "continue-on-error" not in gate
        assert checkout["with"]["ref"] == "${{ inputs.ref || github.sha }}"
        for workflow in ("ci", "daily"):
            auto = _workflow(workflow)
            if suite in auto["jobs"]:
                job = auto["jobs"][suite]
                assert "pr_number" not in job["with"]
                assert job.get("permissions", auto["permissions"]) == {"contents": "read"}


def test_failed_preflight_does_not_run_checkout_dependent_cleanup():
    steps = _workflow("_st-network1")["jobs"]["run"]["steps"]
    teardown = next(step for step in steps if step.get("uses") == "./.github/actions/network1-teardown")
    assert "steps.stage.outcome != 'skipped'" in teardown["if"]
    for name in ("_st-network1", "_st-npu-a5"):
        steps = _workflow(name)["jobs"]["run"]["steps"]
        assert next(step for step in steps if step.get("id") == "checkout")["name"] == "Checkout target"
        diagnostics = next(step for step in steps if step.get("id") == "diagnostics")
        assert "steps.checkout.outcome == 'success'" in diagnostics["if"]
