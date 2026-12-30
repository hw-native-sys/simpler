# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU-only negative checks for DSv4.1 layer reports."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_layer
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.strict_chain import test_strict_chain as context
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.strict_chain.predecessor_status import accepted_for_handoff


def test_short_reuse_evidence_cannot_certify_128k(tmp_path):
    root = tmp_path / "standalone" / "128k"
    work = root / context.NAMES[3]
    work.mkdir(parents=True)
    checks = {name: {"passed": True} for name in ("selected", "weights", "slot0_count", "slot0_result")}
    evidence = dict(case="l3_c2_reuse_standalone", runs=1, checks=checks)
    with pytest.raises(AssertionError):
        context.verify_run(root, 3, "128k", True, evidence, 0)
    assert not (work / "verification.json").exists()


def _smoke(tmp_path, level):
    root = tmp_path / "standalone" / "short"
    work = root / context.NAMES[0]
    work.mkdir(parents=True)
    names = sorted(context.layer_output_owners(0, "l0_swa"))
    evidence: dict = dict(
        case="l0_swa",
        layer=0,
        chip_swimlane_level=level,
        runs=1,
        functional=dict(attention_sources=True, gate_ffn_devices=True),
        output_names=names,
        checks={name: dict(passed=True, elements=1) for name in names},
    )
    (work / "evidence.json").write_text(json.dumps(evidence))
    return root, evidence, work / "verification.json"


def test_no_pe_capture_is_not_an_acceptance_pass(tmp_path):
    root, evidence, path = _smoke(tmp_path, 0)
    context.verify_run(root, 0, "short", True, evidence, 0)
    report = json.loads(path.read_text())
    assert report["protocol_checks"]["pe_records"] == report["protocol_status"] == "NOT_RUN"
    assert report["status"] == "INCOMPLETE"


def test_missing_requested_capture_invalidates_old_report(tmp_path):
    root, evidence, path = _smoke(tmp_path, 1)
    path.write_text('{"status":"PASS"}')
    with pytest.raises(AssertionError, match="incomplete PE captures"):
        context.verify_run(root, 0, "short", True, evidence, 1)
    assert not path.exists()


def test_missing_output_and_wrong_mode_are_rejected(tmp_path):
    root, evidence, path = _smoke(tmp_path, 0)
    with pytest.raises(AssertionError):
        context.verify_run(root, 0, "short", False, evidence, 0)
    del evidence["checks"]["slot2_result"]
    (path.parent / "evidence.json").write_text(json.dumps(evidence))
    with pytest.raises(AssertionError):
        context.verify_run(root, 0, "short", True, evidence, 0)
    assert not path.exists()


def test_sync_requires_trace_when_requested(monkeypatch):
    binding = SimpleNamespace(capture_prefix=None)
    monkeypatch.delenv("SIMPLER_WSE_CAPTURE_SYNC", raising=False)
    assert check_layer(binding, 24) is False
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    with pytest.raises(AssertionError, match="trace prefix"):
        check_layer(binding, 24)


def test_handoff_decision_is_bound_to_execution_and_verification(tmp_path):
    execution = b'{"runs":1}'
    assert accepted_for_handoff(tmp_path, {"status": "PASS"}, execution)
    report = dict(status="FAIL", execution_status="PASS", protocol_status="PASS", application_status="FAIL")
    path = tmp_path / "verification.json"
    path.write_text(json.dumps(report))
    assert not accepted_for_handoff(tmp_path, report, execution)
    decision = dict(
        disposition="accepted-for-handoff",
        execution_sha256=hashlib.sha256(execution).hexdigest(),
        verification_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (tmp_path / "accepted-for-handoff.json").write_text(json.dumps(decision))
    assert accepted_for_handoff(tmp_path, report, execution)
    assert not accepted_for_handoff(tmp_path, dict(report, protocol_status="FAIL"), execution)
    assert not accepted_for_handoff(tmp_path, report, execution + b" ")
    path.write_text(json.dumps(report) + "\n")
    assert not accepted_for_handoff(tmp_path, report, execution)
    assert report["status"] == "FAIL"
