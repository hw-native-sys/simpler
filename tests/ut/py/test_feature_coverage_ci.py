# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Workflow command and report contracts using CPU-only execution receipts."""

import ast
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import test_dispatch_receipts_prototype as receipt_tests
import yaml
from test_feature_coverage_prototype import FRAMEWORK, SOURCE
from test_test_environments import _run_pytest

from simpler_setup.hardware import REQUIREMENTS
from simpler_setup.tools.feature_coverage_report import report

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def execution():
    yield from receipt_tests.execution.__wrapped__()


def test_inventory_keeps_policy_failure_json(execution, tmp_path):
    inventory = tmp_path / "inventory.json"
    result, _, _ = execution(
        SOURCE.replace("def test_native_capture():", "def helper_native_capture():"),
        "--collect-only",
        "--verify-feature-coverage",
        "-p",
        "simpler_setup.tools.collection_inventory",
        "--collection-inventory",
        str(inventory),
    )
    assert result.returncode != 0
    assert "INTERNALERROR" not in result.stdout + result.stderr
    content = json.loads(inventory.read_text())
    assert "Required feature groups absent" in content["policy_error"]
    assert content["cases"] and "policy" not in content


def test_daily_pmu_skip_uses_real_declaration_and_reason(execution):
    path = ROOT / "tests/st/a2a3/host_build_graph/dfx/pmu/test_pmu_counting_window.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TestPmuCountingWindow")
    marker = next(
        node
        for node in cls.decorator_list
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.mark.coverage_skip"
    )
    skip = next(
        node for node in ast.walk(cls) if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.skip"
    )
    source = (
        SOURCE
        + "\n"
        + "@"
        + ast.unparse(marker)
        + "\n"
        + """
@pytest.mark.manual
@pytest.mark.runtime("host_build_graph")
def test_pmu_without_events():
    SKIP
""".replace("SKIP", ast.unparse(skip))
    )
    result, plan, _ = execution(source, "--verify-feature-coverage", "--manual", "include")
    assert result.returncode == 0, result.stdout + result.stderr
    counts = json.loads(plan.with_suffix(".coverage.json").read_text())["groups"]["program/host_build_graph"]
    assert counts["passed"] == 1 and counts["skipped"] == 1


def test_auxiliary_probe_is_not_a_feature_claim(execution):
    source = (
        SOURCE
        + """
@pytest.mark.runtime_product("auxiliary")
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_auxiliary_probe():
    pass
"""
    )
    result, plan, _ = execution(source, "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert "kernel/tensormap_and_ringbuffer/capture_replay" not in summary["not_delivered"]
    assert "auxiliary/tensormap_and_ringbuffer" in summary["groups"]


def _collect_feature_cases(tmp_path, path, environment, platform):
    inventory = tmp_path / "inventory.json"
    result, _, _ = _run_pytest(
        tmp_path,
        (ROOT / path).read_text(),
        "--collect-only",
        "--platform",
        platform,
        "--manual",
        "include",
        "-p",
        "simpler_setup.tools.collection_inventory",
        "--collection-inventory",
        str(inventory),
        profile=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(inventory.read_text())
    assert not content["classification_errors"]
    assert not content["duplicates"]
    assert content["cases"]
    return content["cases"]


def test_a5_mpi_device_domain_only_requires_fabric_for_device(tmp_path):
    path = "tests/st/worker/comm_domain/test_a5_mpi_workspaces.py"
    cases = _collect_feature_cases(tmp_path, path, "default", "a5")
    skips = {case["nodeid"].split("::")[-1]: case["feature"]["allowed_skip"] for case in cases}
    assert {name: skip for name, skip in skips.items() if name.startswith("test_mpi_device_domain[")} == {
        "test_mpi_device_domain[device]": REQUIREMENTS["a5_fabric"].reason,
        "test_mpi_device_domain[sdma]": None,
        "test_mpi_device_domain[urma]": None,
    }


@pytest.mark.parametrize(
    "path,environment,platform",
    [
        ("tests/st/worker/framework_kernel/test_native_submission.py", "torch_npu", "a2a3"),
        ("tests/st/worker/framework_kernel/test_native_submission.py", "torch_npu", "a5"),
        ("examples/a5/tensormap_and_ringbuffer/host_comm_domain/test_host_comm_domain.py", "default", "a5"),
    ],
)
def test_native_consumers_have_collectable_feature_declarations(tmp_path, path, environment, platform):
    cases = _collect_feature_cases(tmp_path, path, environment, platform)
    expected_product = "kernel" if environment == "torch_npu" else "program"
    expected_mode = "eager" if environment == "torch_npu" else None
    assert {case["feature"]["mode"] for case in cases} == {expected_mode}
    assert {case["feature"]["product"] for case in cases} == {expected_product}


@pytest.mark.parametrize("phase", ["setup", "call", "teardown", "call_and_teardown"])
def test_failed_framework_cases_have_feature_counts(tmp_path, phase):
    fixture = """
@pytest.fixture(autouse=True)
def fail_phase():
    BEFORE
    yield
    AFTER
""".replace("BEFORE", 'raise RuntimeError("setup broke")' if phase == "setup" else "pass").replace(
        "AFTER", 'raise RuntimeError("teardown broke")' if phase in ("teardown", "call_and_teardown") else "pass"
    )
    source = FRAMEWORK + fixture
    if phase in ("call", "call_and_teardown"):
        source = source.replace("    pass", '    raise RuntimeError("call broke")', 1)
    result, _, _ = _run_pytest(tmp_path, source, "--environment-receipts", "--verify-feature-coverage")
    assert result.returncode != 0
    assert report(tmp_path, "torch_npu", "a2a3", "exclude") == 1
    summary = json.loads((tmp_path / "coverage-summary.json").read_text())
    partition = summary["partitions"]["results"]
    assert partition["verification_status"] == "failed"
    for counts in partition["groups"].values():
        assert counts == {
            "selected": 1,
            "executed": int(phase != "setup"),
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "missing": 0,
        }
    assert "| Failed |" in (tmp_path / "coverage-summary.md").read_text()


@pytest.mark.parametrize("mutation", ["missing", "foreign", "duplicate", "unexpected_skip"])
def test_partial_framework_report_never_qualifies_bad_evidence(tmp_path, mutation):
    result, _, xml = _run_pytest(tmp_path, FRAMEWORK, "--environment-receipts", "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    tree = ET.parse(xml)
    suite = next(tree.getroot().iter("testsuite"))
    case = suite.find("testcase")
    assert case is not None
    if mutation == "missing":
        suite.remove(case)
    elif mutation == "foreign":
        source_property = case.find("properties/property[@name='simpler_source']")
        assert source_property is not None
        source_property.set("value", "foreign")
    elif mutation == "duplicate":
        suite.append(ET.fromstring(ET.tostring(case)))
    else:
        ET.SubElement(case, "skipped", {"type": "pytest.skip", "message": "unexpected"})
        suite.set("skipped", "1")
    tree.write(xml)
    assert report(tmp_path, "torch_npu", "a2a3", "exclude") == 1
    summary = json.loads((tmp_path / "coverage-summary.json").read_text())["partitions"]["results"]
    assert summary["verification_status"] != "verified"
    totals = {key: sum(group[key] for group in summary["groups"].values()) for key in ("passed", "missing", "skipped")}
    assert totals == {
        "passed": 1,
        "missing": int(mutation != "unexpected_skip"),
        "skipped": int(mutation == "unexpected_skip"),
    }


def test_missing_dispatcher_shard_retains_other_feature_counts(execution, tmp_path):
    result, plan, _ = execution(
        SOURCE, "--verify-feature-coverage", "--platform", "a5", "--exclude-level", "4", require_capture=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    shutil.copyfile(plan, tmp_path / "main.plan.json")
    manifest = json.loads(plan.with_suffix(".results.json").read_text())
    Path(manifest["files"][1]).unlink()
    (tmp_path / "main.plan.results.json").write_text(json.dumps(manifest))
    assert report(tmp_path, "default", "a5", "exclude") == 1
    partition = json.loads((tmp_path / "coverage-summary.json").read_text())["partitions"]["main"]
    assert partition["verification_status"] == "incomplete"
    assert sum(group["passed"] for group in partition["groups"].values()) > 0
    assert sum(group["missing"] for group in partition["groups"].values()) > 0


def test_inventory_preserves_collection_error(execution, tmp_path):
    inventory = tmp_path / "inventory.json"
    result, _, _ = execution(
        'raise ImportError("binding source mismatch")',
        "--collect-only",
        "--verify-feature-coverage",
        "-p",
        "simpler_setup.tools.collection_inventory",
        "--collection-inventory",
        str(inventory),
    )
    assert result.returncode == 2
    assert "binding source mismatch" in result.stdout
    assert "INTERNALERROR" not in result.stdout + result.stderr
    content = json.loads(inventory.read_text())
    assert content["collection_errors"] == 1
    assert "policy" not in content


@pytest.mark.parametrize("mutation", [None, "missing_shard", "wrong_scope", "wrong_source"])
def test_report_rechecks_real_dispatcher_results(execution, tmp_path, monkeypatch, mutation):
    result, plan, _ = execution(
        SOURCE, "--verify-feature-coverage", "--platform", "a5", "--exclude-level", "4", require_capture=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    shutil.copyfile(plan, tmp_path / "main.plan.json")
    shutil.copyfile(plan.with_suffix(".results.json"), tmp_path / "main.plan.results.json")
    manifest = json.loads((tmp_path / "main.plan.results.json").read_text())
    if mutation == "missing_shard":
        Path(manifest["files"][0]).unlink()
    elif mutation in ("wrong_scope", "wrong_source"):
        content = json.loads((tmp_path / "main.plan.json").read_text())
        if mutation == "wrong_scope":
            content["coverage"]["scope"]["manual"] = "include"
        else:
            content["source"] = "stale-source"
        (tmp_path / "main.plan.json").write_text(json.dumps(content))
    stale = tmp_path / "main.plan.coverage.json"
    stale.write_text('{"untrusted_cached_pass": true}')
    step_summary = tmp_path / "step-summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    assert report(tmp_path, "default", "a5", "exclude") == int(mutation is not None)
    rendered = (tmp_path / "coverage-summary.md").read_text()
    assert step_summary.read_text() == rendered
    if mutation:
        assert "Not verified" in rendered
        assert ("| Selected |" in rendered) == (mutation == "missing_shard")
        assert not stale.exists()
    else:
        assert "Verified receipts" in rendered
        assert "kernel/tensormap_and_ringbuffer/eager | 1 | 1 | 1 | 0" in rendered
        assert "Not delivered" not in rendered
        document = json.loads((tmp_path / "coverage-summary.json").read_text())
        assert document["run_url"] == "https://github.example/owner/project/actions/runs/123"
        assert document["partitions"]["main"]["identity"] == json.loads(plan.read_text())["identity"]


def test_environment_callers_keep_trigger_and_device_contracts():
    def workflow(name):
        return yaml.load((ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)

    ci, daily, comment = (workflow(name) for name in ("ci", "daily", "ci-a5-comment"))
    assert ci["on"] == {"pull_request": {"branches": ["main"]}}
    assert daily["on"] == {"workflow_dispatch": ""}
    assert "st-framework-a5" not in comment["jobs"]
    assert comment["jobs"]["st-onboard-a5"]["needs"] == "prepare"
    for platform in ("a2a3", "a5"):
        gate = (
            f"needs.detect-changes.outputs.{platform}_changed == 'true' && "
            "needs.detect-changes.outputs.st_affected == 'true'"
        )
        for family in ("onboard", "framework"):
            key = f"st-{family}-{platform}"
            job = ci["jobs"][key]
            assert job["needs"] == ["detect-changes", "pre-commit"]
            assert job["with"].get("manual_mode", "exclude") == "exclude"
            assert daily["jobs"][key]["with"]["manual_mode"] == "include"
            assert "capture_changes" not in daily["jobs"][key]["with"]
            if family == "onboard":
                assert job["if"] == gate
                assert job["with"]["capture_changes"] == "${{ needs.detect-changes.outputs.capture_changes }}"
            else:
                assert job["if"] == gate + " && needs.detect-changes.outputs.capture_changes == ''"
    for name in ("ci", "daily", "ci-a5-comment"):
        callers = workflow(name)["jobs"]
        suites = [job for job in callers.values() if job.get("uses") == "./.github/workflows/_st-framework.yml"]
        assert len({job["with"]["platform"] for job in suites}) == len(suites)
        assert all("capture" not in key for key in callers)


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_capture_changes_replace_the_full_onboard_sweep(platform):
    workflow = yaml.load((ROOT / f".github/workflows/_st-npu-{platform}.yml").read_text(), Loader=yaml.BaseLoader)
    capture = workflow["on"]["workflow_call"]["inputs"]["capture_changes"]
    assert capture["type"] == "string" and capture["default"] == ""
    steps = workflow["jobs"]["run"]["steps"]
    setup = next(i for i, step in enumerate(steps) if step.get("uses") == "./.github/actions/setup-venv")
    diagnostics = next(i for i, step in enumerate(steps) if step.get("id") == "diagnostics")
    sweep = steps[setup + 1 : diagnostics]
    focused = [step for step in sweep if "inputs.capture_changes == ''" not in step.get("if", "")]
    assert len(focused) == 1
    step = focused[0]
    assert step["if"] == "inputs.capture_changes != ''"
    assert step["env"]["CAPTURE_CHANGES"] == "${{ inputs.capture_changes }}"
    assert f"-m tests.st.common.kernel_capture.run_ci --platform {platform}" in step["run"]
    assert not step.get("continue-on-error")
    report_step = next(step for step in sweep if "feature_coverage_report" in step.get("run", ""))
    expected = "always() && inputs.capture_changes == ''"
    if platform == "a5":
        expected += " && steps.checkout.outcome == 'success'"
    assert report_step["if"] == expected


@pytest.mark.parametrize(
    "name",
    ["_ut-npu-a2a3", "_ut-npu-a5", "_st-npu-a2a3", "_st-npu-a5", "_st-framework", "_st-model-a2a3", "_st-model-a5"],
)
def test_onboard_queue_wait_does_not_consume_host_or_device_timeouts(name):
    workflow = yaml.load((ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["run"]
    assert "timeout-minutes" not in job
    assert workflow["on"]["workflow_call"]["inputs"]["queue_timeout_seconds"]["default"] == "7200"
    assert job["env"]["QUEUE_TIMEOUT_S"] == "${{ inputs.queue_timeout_seconds }}"
    assert any("task-submit --version" in step.get("run", "") for step in job["steps"])
    for step in job["steps"]:
        command = step.get("run", "")
        if "-m tests.st.common.kernel_capture.run_ci" in command:
            assert "timeout-minutes" not in step, step["name"]
            assert "task-submit --version" in command
        elif "task-submit" in command:
            assert "timeout-minutes" not in step, step["name"]
            assert '--timeout "$QUEUE_TIMEOUT_S"' in command
            assert "--max-time" in command
        elif step.get("uses") == "./.github/actions/run-onboard-dfx-smokes":
            assert "timeout-minutes" not in step
            assert step["with"]["queue-timeout-seconds"] == "${{ inputs.queue_timeout_seconds }}"
        else:
            assert int(step["timeout-minutes"]) > 0, step["name"]


def test_pr_onboard_jobs_use_the_shared_queue_timeout():
    jobs = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    for platform in ("a2a3", "a5"):
        for suite in ("ut", "st-onboard", "st-framework", "st-model-onboard"):
            name = f"{suite}-{platform}"
            assert "queue_timeout_seconds" not in jobs[name]["with"], name


def test_daily_onboard_timeouts():
    jobs = yaml.load((ROOT / ".github/workflows/daily.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    main_limits = {
        "session_timeout_seconds": "7200",
        "device_timeout_seconds": "9000",
        "queue_timeout_seconds": "10800",
    }
    for name in ("st-onboard-a2a3", "st-onboard-a5", "st-framework-a2a3", "st-framework-a5", "st-model-onboard-a5"):
        assert main_limits.items() <= jobs[name]["with"].items(), name


def test_report_requires_both_a2a3_sdma_receipts(execution, tmp_path):
    result, plan, _ = execution(
        SOURCE,
        "--verify-feature-coverage",
        "--exclude-level",
        "4",
        "-m",
        "not sdma and not sdma_fault",
        "--coverage-partition",
        "main",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    shutil.copyfile(plan, tmp_path / "main.plan.json")
    shutil.copyfile(plan.with_suffix(".results.json"), tmp_path / "main.plan.results.json")
    assert report(tmp_path, "default", "a2a3", "exclude") == 1
    rendered = (tmp_path / "coverage-summary.md").read_text()
    assert rendered.count("Not verified") == 2
    assert "### sdma\n" in rendered and "### sdma_fault\n" in rendered


@pytest.mark.parametrize("manual", ["exclude", "include"])
def test_a2a3_report_verifies_network1_excluded_sdma_receipts(execution, tmp_path, manual):
    source = (
        SOURCE
        + """
@pytest.mark.sdma
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_sdma():
    pass

@pytest.mark.sdma_fault
@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_sdma_fault():
    pass

@pytest.mark.sdma
class TestNetwork1:
    _st_level = 4
    _st_runtime = "tensormap_and_ringbuffer"
    CASES = [{"name": "network1", "platforms": ["a2a3"]}]
    def test_run(self):
        raise AssertionError("Network1 must not run in single-host partitions")
"""
    )
    for partition, selection, exclusion in (
        ("main", "not sdma and not sdma_fault", ["--exclude-level", "4"]),
        ("sdma", "sdma and not sdma_fault", ["--exclude-level", "4"]),
        ("sdma_fault", "sdma_fault", []),
    ):
        result, _, _ = execution(
            source,
            "--verify-feature-coverage",
            *exclusion,
            "--manual",
            manual if partition == "main" else "exclude",
            "-m",
            selection,
            "--coverage-partition",
            partition,
            "--junitxml",
            str(tmp_path / f"{partition}.xml"),
            require_capture=partition == "main",
        )
        assert result.returncode == 0, result.stdout + result.stderr
    assert report(tmp_path, "default", "a2a3", manual) == 0
    document = json.loads((tmp_path / "coverage-summary.json").read_text())
    assert set(document["partitions"]) == {"main", "sdma", "sdma_fault"}
    assert all(partition["verification_status"] == "verified" for partition in document["partitions"].values())


def test_manual_only_report_does_not_require_sdma(execution, tmp_path):
    source = SOURCE.replace("def test_program_hbg():", "@pytest.mark.manual\ndef test_program_hbg():")
    result, plan, _ = execution(
        source,
        "--verify-feature-coverage",
        "--exclude-level",
        "4",
        "--manual",
        "only",
        "-m",
        "not sdma and not sdma_fault",
        "--coverage-partition",
        "main",
        require_capture=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    shutil.copyfile(plan, tmp_path / "main.plan.json")
    shutil.copyfile(plan.with_suffix(".results.json"), tmp_path / "main.plan.results.json")
    assert report(tmp_path, "default", "a2a3", "only") == 0
    assert "### sdma" not in (tmp_path / "coverage-summary.md").read_text()


@pytest.mark.parametrize("empty", [False, True])
def test_framework_report_is_strict_and_empty_is_not_verified(tmp_path, empty):
    args = ["--environment-receipts", "--verify-feature-coverage"]
    if empty:
        args += ["--manual", "only"]
    result, _, _ = _run_pytest(tmp_path, FRAMEWORK, *args)
    assert (result.returncode != 0) == empty
    assert report(tmp_path, "torch_npu", "a2a3", "only" if empty else "exclude") == int(empty)
    rendered = (tmp_path / "coverage-summary.md").read_text()
    assert ("Not verified" in rendered) == empty


@pytest.mark.parametrize(
    "platform,step_name,filename,partition,coverage_partition",
    [
        ("a2a3", "Run pytest scene tests (a2a3)", "main", "not sdma and not sdma_fault", "main"),
        ("a2a3", "Run SDMA tests (a2a3)", "sdma", "sdma and not sdma_fault", "sdma"),
        ("a2a3", "Run SDMA fault-recovery tests (a2a3)", "sdma_fault", "sdma_fault", "sdma_fault"),
        ("a5", "Run pytest scene tests (a5)", "main", None, "all"),
    ],
)
@pytest.mark.parametrize("manual", ["exclude", "include"])
def test_default_workflow_commands_preserve_partition_and_receipt_path(
    tmp_path, platform, step_name, filename, partition, coverage_partition, manual
):
    caller = "daily" if manual == "include" else "ci"
    jobs = yaml.load((ROOT / f".github/workflows/{caller}.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    inputs = jobs[f"st-onboard-{platform}"]["with"]
    workflow = yaml.load((ROOT / f".github/workflows/_st-npu-{platform}.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["run"]["steps"] if s["name"] == step_name)
    binary = tmp_path / "bin"
    binary.mkdir()
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "if '--require-direct-mpi' in sys.argv:\n"
        "    assert os.environ['PATH'].split(':')[0] == os.path.abspath('.venv/bin')\n"
        "    assert os.environ['LD_LIBRARY_PATH'].split(':')[0] == os.path.abspath('.venv/lib')\n"
        "open(os.environ['COMMAND_LOG'],'w').write(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o755)
    task = binary / "task-submit"
    task.write_text(
        f"#!{sys.executable}\nimport json,os,subprocess,sys\n"
        "if sys.argv[1:] == ['--version']: sys.exit(0)\n"
        "with open(os.environ['TASK_LOG'], 'w') as out: json.dump(sys.argv[1:], out)\n"
        "subprocess.run(['bash','-e','-c',sys.argv[sys.argv.index('--run')+1]], "
        "env={**os.environ,'TASK_DEVICE':'3,5'},check=True)\n"
    )
    task.chmod(0o755)
    log = tmp_path / "commands.json"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"].replace("source /usr/local/Ascend/cann/set_env.sh", ":")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{binary}:{os.environ['PATH']}",
            "MANUAL_MODE": manual,
            "DEVICE_NUM": "2",
            "SESSION_TIMEOUT_S": inputs.get("session_timeout_seconds", "1200"),
            "QUEUE_TIMEOUT_S": inputs.get(
                "queue_timeout_seconds", workflow["on"]["workflow_call"]["inputs"]["queue_timeout_seconds"]["default"]
            ),
            "DEVICE_TIMEOUT_S": inputs.get("device_timeout_seconds", ""),
            "TASK_LOG": str(tmp_path / "task.json"),
            "COMMAND_LOG": str(log),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = json.loads(log.read_text())
    task_args = json.loads((tmp_path / "task.json").read_text())
    assert task_args[task_args.index("--timeout") + 1] == ("10800" if caller == "daily" else "7200")
    device_limit = task_args[task_args.index("--max-time") + 1]
    session_limit = args[args.index("--pto-session-timeout") + 1]
    assert args[:4] == ["-m", "pytest", "examples", "tests/st"]
    assert args[args.index("--platform") + 1] == platform
    assert args[args.index("--device") + 1] == "3,5"
    assert args[args.index("--junitxml") + 1] == f"outputs/default-ci/{filename}.xml"
    assert "--environment-receipts" in args and "--verify-feature-coverage" in args
    assert args[args.index("--coverage-partition") + 1] == coverage_partition
    assert "SIMPLER_ENABLE_PTO_RDMA_WORKSPACE" not in workflow["jobs"]["run"]["env"]
    assert "SIMPLER_ENABLE_PTO_RDMA_WORKSPACE" not in task_args
    if filename == "main":
        setup = next(s for s in workflow["jobs"]["run"]["steps"] if s["name"] == "Set up environment")
        assert setup["with"].get("direct-mpi") == "true"
        assert "--require-direct-mpi" in args
        rdma_demo = "rdma_deferred_completion_demo" if platform == "a5" else "rdma_async_completion_demo"
        rdma_ignores = {f"--ignore=examples/{platform}/tensormap_and_ringbuffer/{rdma_demo}"}
        if platform == "a2a3":
            rdma_ignores.add("--ignore=tests/st/a2a3/host_build_graph/rdma_defer_wait")
        assert rdma_ignores <= set(args)
        compile_step = next(
            s for s in workflow["jobs"]["run"]["steps"] if s["name"] == f"Compile scene-test kernels ({platform})"
        )
        compiled = subprocess.run(
            [
                "bash",
                "-e",
                "-o",
                "pipefail",
                "-c",
                compile_step["run"].replace("source /usr/local/Ascend/cann/set_env.sh", ":"),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "MANUAL_MODE": manual, "COMMAND_LOG": str(log)},
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        compile_args = json.loads(log.read_text())
        assert compile_args[:4] == ["-m", "simpler_setup.tools.scene_test_compile", "examples", "tests/st"]
        assert rdma_ignores <= set(compile_args)
        assert compile_args[compile_args.index("--manual") + 1] == manual
    if partition:
        assert args[args.index("-m", 2) + 1] == partition
    if filename == "main":
        assert (session_limit, device_limit) == (("7200", "9000") if caller == "daily" else ("1200", "1800"))
        assert args[args.index("--manual") + 1] == manual
        assert args[args.index("--exclude-level") + 1] == "4"
    else:
        assert (session_limit, device_limit) == ("600", "1800")
        assert "--manual" not in args
        if filename == "sdma":
            assert args[args.index("--exclude-level") + 1] == "4"
        else:
            assert "--exclude-level" not in args


def _network1_peer_request(tmp_path, elapsed, platform):
    workflow = yaml.load((ROOT / ".github/workflows/_st-network1.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["run"]
    timer = job["steps"][0]
    assert timer["name"] == "Record Network1 job start"
    action = yaml.load((ROOT / ".github/actions/network1-run-pytest/action.yml").read_text(), Loader=yaml.BaseLoader)
    reserve = next(step["run"] for step in action["runs"]["steps"] if "task-submit --device" in step["run"])

    # Stop at the first peer request without reserving any devices.
    helper = tmp_path / "ssh.sh"
    helper.write_text('network1_ssh() { printf "%s\\n" "$1" > "$RUN_DIR/request"; return 42; }\n')
    script = f"""date() {{ echo "$now"; }}
now=1000
{timer["run"]}
now=$((now + {elapsed}))
{reserve}
"""
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        check=False,
        cwd=tmp_path,
        env={
            "RUNNER_TEMP": str(tmp_path),
            "RUN_DIR": str(tmp_path),
            "NETWORK1_SSH_HELPER": str(helper),
            "REMOTE_WORKDIR": str(tmp_path),
            "NETWORK1_PLATFORM": platform,
            "NETWORK1_REMOTE_DEVICES": "0",
            "GITHUB_RUN_ID": "1",
            "GITHUB_RUN_ATTEMPT": "1",
        },
        timeout=10,
        capture_output=True,
        text=True,
    )
    return result, tmp_path / "request", int(job["timeout-minutes"]) * 60


@pytest.mark.parametrize(("elapsed", "remaining"), [(120, 3390), (3509, 1), (3510, 0)])
def test_network1_counts_checkout_and_preflight_against_the_job_timeout(tmp_path, elapsed, remaining):
    result, request, budget = _network1_peer_request(tmp_path, elapsed, "a2a3")
    assert elapsed + remaining + 90 == budget
    if remaining:
        assert result.returncode == 42, result.stderr
        assert f"--max-time {remaining} " in request.read_text()
    else:
        assert result.returncode == 1
        assert "network1 job time expired before task submission" in result.stderr
        assert not request.exists()


@pytest.mark.parametrize(("platform", "mode"), [("a2a3", "--hold"), ("a5", "--serve")])
@pytest.mark.parametrize("queued", [180, 300, 301])
def test_network1_peer_timeout_includes_queue_wait(tmp_path, queued, platform, mode):
    result, request, _ = _network1_peer_request(tmp_path, 3210, platform)
    assert result.returncode == 42, result.stderr
    assert "--max-time 300 " in request.read_text()

    # Replay the captured task-submit and bash -lc arguments on a simulated peer.
    timeout = tmp_path / "timeout"
    timeout.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > timeout-args\n')
    timeout.chmod(0o700)
    peer = """
date() { echo "$NOW"; }
npu-smi() { :; }
task-submit() { eval "$5"; }
bash() { eval "$2"; }
"""
    result = subprocess.run(
        ["/bin/bash", "-e", "-c", peer + request.read_text()],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "NOW": str(1000 + 3210 + queued),
            "TASKQUEUE_TASK_ID": "task_1",
            "TASK_DEVICE": "0",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    args = tmp_path / "timeout-args"
    if queued >= 300:
        assert result.returncode == 124, result.stderr
        assert not args.exists()
    else:
        assert result.returncode == 0, result.stderr
        command = args.read_text().splitlines()
        assert command[-4:] == ["120s", ".venv/bin/python", "tools/ci/network1_hydra.py", mode]
        assert "--kill-after=10s" in command


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize(
    ("scenario", "run_exit", "cleanup_exit"),
    [
        ("peer_timeout", 1, 1),
        ("exit_before_stop", 0, 1),
        ("exit_at_kill", 0, 1),
        ("no_ack", 0, 1),
        ("graceful", 0, 0),
        ("timeout_at_stop", 0, 1),
        ("deadline", 1, 0),
        ("local_error", 7, 0),
        ("log_failure", 0, 1),
        ("stop", 0, 0),
    ],
)
def test_network1_final_poll_and_peer_retirement(tmp_path, platform, scenario, run_exit, cleanup_exit):
    action = yaml.load((ROOT / ".github/actions/network1-run-pytest/action.yml").read_text(), Loader=yaml.BaseLoader)
    run, cleanup = action["runs"]["steps"][-2:]
    assert cleanup["if"] == "always()"
    (tmp_path / "network1-job-start").write_text("1000")
    helper = tmp_path / "ssh.sh"
    # Both tasks run through the first poll. Advance the queue between polls without running either payload.
    helper.write_text(
        """
RUNNER_TEMP=$RUN_DIR GITHUB_WORKSPACE=$RUN_DIR GITHUB_RUN_ID=1 GITHUB_RUN_ATTEMPT=1
NETWORK1_LOCAL_DEVICES=0 NETWORK1_REMOTE_DEVICES=0 NETWORK1_MACHINE=local NETWORK1_REMOTE_HOST=peer
NETWORK1_LOCAL_IP=local NETWORK1_MPI_PYTHON=dummy NETWORK1_L3_SESSION_TIMEOUT_S=1 NETWORK1_CANN_ENV=dummy
SIMPLER_SCHEDULER_TIMEOUT_MS=1 SIMPLER_OP_EXECUTE_TIMEOUT_US=1 SIMPLER_STREAM_SYNC_TIMEOUT_MS=1
REMOTE_TARGET=peer REMOTE_WORKDIR=/peer RSYNC_SSH=ssh PYTEST_ARGS=dummy

sleep() { touch final; }
date() { if [[ -e final && $SCENARIO == deadline ]]; then echo 4510; else echo 1000; fi; }
task-submit() {
  case "$1" in
    --device) echo task_1 ;;
    --status)
      if [[ ! -e final ]]; then echo running
      elif [[ "$2" == task_1 ]]; then
        if [[ $SCENARIO == local_error ]]; then echo 'completed (exit=7)'; else echo 'completed (exit=0)'; fi
      elif [[ $SCENARIO == peer_timeout || ($SCENARIO == timeout_at_stop && -e stopped) ]]; then
        echo 'completed (exit=124)'
      elif [[ $SCENARIO == graceful && -e stopped ]]; then
        echo 'completed (exit=0)'
      elif [[ -e exited ]]; then
        echo 'completed (exit=143)'
      elif [[ -e stopped || ($SCENARIO == exit_before_stop && -e cleanup) ]]; then
        echo 'completed (exit=130)'
      else echo running; fi ;;
    --kill)
      touch kill_attempted
      if [[ $SCENARIO == exit_at_kill ]]; then
        # The task completed after --status. The queue returns success without sending a signal.
        touch exited
        return 0
      fi
      touch stopped ;;
    --log) : ;;
    *) return 42 ;;
  esac
}
network1_ssh() {
  case "$1" in
    "task-submit --device "*) echo task_2 ;;
    "task-submit "*) set -- $1; shift; task-submit "$@" ;;
    *"network1_hydra.py --stop task_2")
      if [[ $SCENARIO == exit_at_kill || $SCENARIO == no_ack ]]; then return 1; fi
      touch stopped ;;
    "grep -Fxq "*) : ;;
    "test -d "*) [[ $NETWORK1_PLATFORM == a2a3 ]] ;;  # A5 must copy logs even if the probe fails.
    *) return 42 ;;
  esac
}
rsync() { touch copy_attempted; [[ $SCENARIO != log_failure ]]; }
"""
    )
    env = {
        "RUN_DIR": str(tmp_path),
        "NETWORK1_SSH_HELPER": str(helper),
        "NETWORK1_PLATFORM": platform,
        "SCENARIO": scenario,
    }

    def execute(step):
        return subprocess.run(
            ["bash", "-eo", "pipefail", "-c", step["run"]],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )

    result = execute(run)
    (tmp_path / "cleanup").touch()
    retired = execute(cleanup)
    assert result.returncode == run_exit, result.stderr
    assert retired.returncode == cleanup_exit, retired.stderr
    assert (tmp_path / "kill_attempted").exists() == (scenario in ("exit_at_kill", "no_ack"))
    assert (tmp_path / "stopped").exists() == (scenario not in ("peer_timeout", "exit_before_stop", "exit_at_kill"))
    assert (tmp_path / "copy_attempted").exists()
    assert json.loads((tmp_path / "cleanup.json").read_text()) == {"complete": scenario != "log_failure"}
    if scenario == "peer_timeout":
        assert "exit=124" in result.stderr
    elif scenario == "exit_at_kill":
        assert (tmp_path / "exited").exists()
        assert "exit=143" in retired.stderr
    elif scenario == "no_ack":
        assert "exit=130" in retired.stderr
    elif scenario == "deadline":
        assert "job time expired" in result.stderr
    elif scenario == "stop":
        assert "remote task task_2: completed (exit=130)" in retired.stdout


def test_network1_prepares_selected_scenes_before_reserving_either_host(tmp_path):
    action = yaml.load((ROOT / ".github/actions/network1-run-pytest/action.yml").read_text(), Loader=yaml.BaseLoader)
    steps = action["runs"]["steps"]
    reserve = next(i for i, step in enumerate(steps) if "task-submit --device" in step["run"])
    prepare = [s for s in steps[:reserve] if "simpler_setup.tools.scene_test_compile" in s["run"]]
    assert len(prepare) == 1
    assert prepare[0]["env"]["PYTEST_ARGS"] == steps[reserve]["env"]["PYTEST_ARGS"] == "${{ inputs.pytest-args }}"
    assert "--require-direct-mpi" in steps[reserve]["run"]

    # A failed standalone preparation must stop the action before the peer is requested.
    compiler = tmp_path / ".venv/bin/python"
    compiler.parent.mkdir(parents=True)
    compiler.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 7\n')
    compiler.chmod(0o755)
    selection = "examples tests/st --level 4 --platform a2a3 --device 2,3 --max-parallel 1"
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", prepare[0]["run"]],
        cwd=tmp_path,
        env={**os.environ, "NETWORK1_CANN_ENV": os.devnull, "PYTEST_ARGS": selection},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.stdout.splitlines() == ["-m", "simpler_setup.tools.scene_test_compile", *selection.split()]
    assert result.returncode == 7
