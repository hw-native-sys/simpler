# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the A5 Network1 acceptance checks with per-run artifacts."""

import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import pytest
import yaml

from simpler_setup.test_environments import _plan_digest, _source
from tools.ci import network1_hydra
from tools.ci.verify_a5_network1 import verify


@pytest.fixture
def results(tmp_path, request):
    (tmp_path / "cleanup.json").write_text('{"complete":true}')
    (tmp_path / "local-task-id").write_text("task_1")
    (tmp_path / "remote-task-id").write_text("task_2")
    source = _source()
    (tmp_path / "peer").mkdir()
    for side in (tmp_path, tmp_path / "peer"):
        (side / "revision.txt").write_text(source)
        (side / "pins.sha256").write_text("matching pins")
    plan = {"source": source, "environment": "default", "platform": "a5", "cases": [], "identity": {}}
    suite = ET.Element("testsuite")
    case = "test_mpi_same_domain_peer_network1"
    for first, second in product(("single", "explicit", "template"), repeat=2):
        name = f"{case}[{first}-{second}]"
        plan["cases"].append(
            {"nodeid": f"test_peer.py::{name}", "name": name, "classname": "test_peer", "execution_mode": "eager"}
        )
        directory = tmp_path / "pytest" / "parent-local" / "ascend" / name
        directory.mkdir(parents=True)
        receipt = {
            "case": case,
            "first": first,
            "second": second,
            "cleanup": dict.fromkeys(("0", "1", "2"), "succeeded"),
        }
        (directory / "network1-result.json").write_text(json.dumps(receipt))
    directory = tmp_path / "pytest" / "shard-test"
    directory.mkdir()
    plan["cases"] = plan["cases"][: getattr(request, "param", None)]
    for item in plan["cases"]:
        test = ET.SubElement(suite, "testcase", name=item["name"], classname=item["classname"])
        properties = ET.SubElement(test, "properties")
        for key, value in (
            ("simpler_nodeid", item["nodeid"]),
            ("simpler_source", source),
            ("simpler_environment", "default"),
            ("simpler_plan", _plan_digest(plan)),
            ("l2_transport", "direct_mpi"),
        ):
            ET.SubElement(properties, "property", name=key, value=value)
    xml = directory / "results.xml"
    ET.ElementTree(suite).write(xml)
    (directory.parent / "results.plan.json").write_text(json.dumps(plan))
    (directory.parent / "results.plan.results.json").write_text(json.dumps({"files": [str(xml)], "retries": {}}))
    return tmp_path


def test_a5_network1_accepts_complete_matrix(results):
    verify(results)


@pytest.mark.parametrize("results", [8], indirect=True)
def test_a5_network1_rejects_a_passing_subset(results):
    with pytest.raises(ValueError, match="JUnit mismatch"):
        verify(results)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "skipped", "failure", "error", "transport", "source"])
def test_a5_network1_rejects_incomplete_execution(results, defect):
    path = results / "pytest" / "shard-test" / "results.xml"
    junit = ET.parse(path)
    suite = junit.getroot()
    if defect == "missing":
        suite.remove(suite[0])
    elif defect == "duplicate":
        suite[0] = suite[1]
    elif defect in {"transport", "source"}:
        key = "l2_transport" if defect == "transport" else "simpler_source"
        prop = suite[0].find(f"properties/property[@name='{key}']")
        assert prop is not None
        prop.set("value", "wrong")
    else:
        ET.SubElement(suite[0], defect)
    junit.write(path)
    with pytest.raises(ValueError, match="not executed|duplicate|did not pass|Direct MPI|wrong source"):
        verify(results)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "rank", "task", "revision.txt", "pins.sha256"])
def test_a5_network1_rejects_unverified_results(results, defect):
    path = next(results.rglob("network1-result.json"))
    receipt = json.loads(path.read_text())
    if defect == "missing":
        path.unlink()
    elif defect in {"revision.txt", "pins.sha256"}:
        (results / "peer" / defect).write_text("different")
    elif defect == "task":
        (results / "cleanup.json").write_text('{"complete":false}')
    else:
        if defect == "duplicate":
            receipt["first"] = "explicit" if receipt["first"] == "single" else "single"
        else:
            del receipt["cleanup"]["2"]
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt mismatch|cleanup|peer"):
        verify(results)


@pytest.mark.parametrize(
    "missing",
    [None, "network1_hydra.py", "verify_a5_network1.py", "network1-stage", "network1-run-pytest"],
)
def test_a5_network1_checks_pinned_checkout_before_setup(tmp_path, missing):
    root = Path(__file__).parents[3]
    workflow = yaml.load((root / ".github/workflows/_st-network1.yml").read_text(), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["run"]["steps"]
    checkout = next(i for i, step in enumerate(steps) if step.get("id") == "checkout")
    gate = steps[checkout + 1]
    assert gate.get("if") == "inputs.platform == 'a5'"
    assert "continue-on-error" not in gate
    for name in ("network1_hydra.py", "verify_a5_network1.py"):
        path = Path("tools/ci") / name
        (tmp_path / path.parent).mkdir(parents=True, exist_ok=True)
        if name != missing:
            shutil.copyfile(root / path, tmp_path / path)
    for name in ("network1-stage", "network1-run-pytest"):
        path = Path(".github/actions") / name / "action.yml"
        (tmp_path / path.parent).mkdir(parents=True)
        if name == missing:
            (tmp_path / path).write_text("runs: {using: composite, steps: []}\n")
        else:
            shutil.copyfile(root / path, tmp_path / path)
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", gate["run"]], cwd=tmp_path, text=True, capture_output=True, check=False
    )
    if missing:
        assert result.returncode != 0
        assert "update the PR branch" in result.stdout and "automatic CI" in result.stdout
    else:
        assert result.returncode == 0, result.stderr


def test_peer_launcher_requires_an_allocation(monkeypatch):
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    with pytest.raises(RuntimeError, match="device allocation"):
        network1_hydra.serve()


def test_network1_stop_rejects_a_stale_acknowledgement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = network1_hydra.stop_request("task_1")
    request.with_suffix(".ack").touch()
    with pytest.raises(SystemExit, match="did not acknowledge stop for task_1"):
        network1_hydra.stop("task_1")
    assert request.exists()


@pytest.mark.parametrize("mode", ["--hold", "--serve"])
def test_network1_peer_serves_until_its_own_stop_request(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TASKQUEUE_TASK_ID", "task_test")
    monkeypatch.setenv("TASK_DEVICE", "3")
    marker = network1_hydra.MARKER
    marker.parent.mkdir(parents=True)
    marker.with_suffix(".env.tmp").write_text("task_test")
    proxy = tmp_path / ".venv/bin/hydra_pmi_proxy"
    proxy.parent.mkdir(parents=True)
    proxy.write_text('#!/bin/sh\necho "$TASKQUEUE_TASK_ID:$TASK_DEVICE:$2" >> launches\nexit "$1"\n')
    proxy.chmod(0o700)

    other = network1_hydra.stop_request("task_other")
    other.touch()
    script = Path(network1_hydra.__file__)
    peer = subprocess.Popen([sys.executable, script, mode])
    try:
        deadline = time.monotonic() + 10
        while not marker.exists():
            assert peer.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        assert marker.read_text() == "task_test"
        if mode == "--serve":
            assert (tmp_path / network1_hydra.SOCKET).stat().st_mode & 0o777 == 0o600
            for status in (7, 0):
                result = subprocess.run([sys.executable, script, str(status), "two words"], timeout=5, check=False)
                assert result.returncode == status
            assert (tmp_path / "launches").read_text().splitlines() == ["task_test:3:two words"] * 2
        else:
            assert not (tmp_path / network1_hydra.SOCKET).exists()
        subprocess.run([sys.executable, script, "--stop", "task_test"], timeout=5, check=True)
        assert peer.wait(timeout=5) == 0
        assert other.exists()
    finally:
        if peer.poll() is None:
            peer.kill()
            peer.wait()
