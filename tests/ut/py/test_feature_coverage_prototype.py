# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Actual collection/dispatch checks for feature obligations and scoped skips."""

import json
import xml.etree.ElementTree as ET

import pytest
import test_dispatch_receipts_prototype as receipt_tests
from test_test_environments import _run_pytest

from simpler_setup.test_environments import verify_result_files


@pytest.fixture
def execution():
    yield from receipt_tests.execution.__wrapped__()


SOURCE = """
import pytest

@pytest.mark.runtime("host_build_graph")
def test_program_hbg():
    pass

@pytest.mark.runtime("tensormap_and_ringbuffer")
def test_program_tmr():
    pass

@pytest.mark.runtime_product("kernel")
@pytest.mark.runtime("host_build_graph")
@pytest.mark.execution_mode("eager")
@pytest.mark.device_count(1)
@pytest.mark.parametrize("index", [0, 1])
def test_native(index):
    pass

@pytest.mark.runtime_product("kernel")
@pytest.mark.execution_mode("eager")
class TestL2:
    _st_level = 2
    _st_runtime = "tensormap_and_ringbuffer"
    CASES = [{"name": "cpu", "platforms": ["a2a3", "a5"]}]
    def test_run(self):
        pass

@pytest.mark.runtime_product("kernel")
@pytest.mark.runtime("host_build_graph")
@pytest.mark.execution_mode("capture_replay")
@pytest.mark.platforms(["a2a3", "a5"])
def test_native_capture():
    pass
"""

OPTIONAL = """
@pytest.mark.runtime_product("kernel")
@pytest.mark.runtime("host_build_graph")
@pytest.mark.execution_mode("eager")
@pytest.mark.coverage_skip(platforms=["a2a3"], reason="optional probe unavailable")
def test_optional_probe():
    pytest.skip("optional probe unavailable")
"""


def test_complete_feature_matrix_and_parallel_dispatch(execution):
    result, plan, _ = execution(
        SOURCE, "--verify-feature-coverage", "-p", "xdist", "--max-parallel", "2", "--device", "0-1"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(plan.read_text())
    assert len(content["coverage"]["required_groups"]) == 5
    assert len(content["coverage"]["required_nodeids"]) == 6
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["groups"]["kernel/host_build_graph/eager"]["passed"] == 2
    assert not report["not_delivered"]


def test_inherited_scene_declarations_and_explicit_method_override(execution):
    source = SOURCE.replace(
        '@pytest.mark.runtime_product("kernel")\n@pytest.mark.execution_mode("eager")\nclass TestL2:',
        'class SceneBase:\n    _st_runtime_product = "kernel"\n    _st_execution_mode = "eager"\n\n'
        "class TestL2(SceneBase):",
    )
    source = source.replace(
        "    def test_run(self):\n        pass",
        """    def test_run(self):
        pass

    @pytest.mark.runtime_product("auxiliary")
    @pytest.mark.coverage_skip(platforms=["a2a3"], reason="placeholder")
    def test_placeholder(self):
        pytest.skip("placeholder")
""",
    )
    result, plan, _ = execution(source, "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["groups"]["kernel/tensormap_and_ringbuffer/eager"]["passed"] == 1
    assert report["groups"]["auxiliary/tensormap_and_ringbuffer"]["skipped"] == 1


def test_coverage_runtime_does_not_change_runtime_filter(execution):
    source = (
        SOURCE
        + """
@pytest.mark.runtime_product("auxiliary")
@pytest.mark.coverage_runtime("common")
def test_runtime_independent_probe():
    pass
"""
    )
    result, plan, _ = execution(source, "--verify-feature-coverage", "--runtime", "host_build_graph")
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(plan.read_text())
    assert any(case["nodeid"].endswith("test_runtime_independent_probe") for case in content["cases"])


@pytest.mark.parametrize("expression", ["not test_native_capture", "not test_native[1]", "not TestL2"])
def test_required_group_and_member_cannot_be_filtered_out(execution, expression):
    result, _, _ = execution(SOURCE, "--verify-feature-coverage", "-k", expression)
    assert result.returncode != 0
    assert "Required feature cases deselected" in result.stderr


def test_missing_group_is_detected_independently_of_selection(execution):
    source = SOURCE.replace("def test_program_hbg():", "def helper_program_hbg():")
    result, _, _ = execution(source, "--verify-feature-coverage")
    assert result.returncode != 0
    assert "Required feature groups absent" in result.stderr


def test_missing_classification_cannot_hide_behind_k(execution):
    source = SOURCE.replace(
        '@pytest.mark.runtime("host_build_graph")\ndef test_program_hbg():',
        "def test_program_hbg():",
        1,
    )
    result, _, _ = execution(source, "--verify-feature-coverage", "-k", "not program_hbg")
    assert result.returncode != 0
    assert "feature classification" in result.stderr


def test_fabric_requirement_only_exempts_the_mpi_parameter(execution):
    source = (
        SOURCE
        + """
from types import SimpleNamespace
from simpler_setup import a3_fabric, hardware

@pytest.fixture(autouse=True)
def allocated_a2(monkeypatch):
    monkeypatch.setattr(a3_fabric, "supports_a3_fabric", lambda device: False)

@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.parametrize("transport", [
    "mailbox",
    pytest.param("mpi", marks=[pytest.mark.direct_mpi, pytest.mark.requires_capability("a3_fabric")]),
])
def test_domain(st_device_ids, transport):
    assert transport == "mailbox"
    hardware.verify_l2_transport(SimpleNamespace(_mpi_direct_worker_ids=[]), transport, len(st_device_ids))
"""
    )
    result, plan, paths = execution(source, "--verify-feature-coverage", "--require-direct-mpi", "--device", "4,5")
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(plan.read_text())
    required = content["coverage"]["required_nodeids"]
    assert "test_cpu.py::test_domain[mailbox]" in required
    assert "test_cpu.py::test_domain[mpi]" not in required
    transports = [
        (case.get("name"), prop.get("value"))
        for path in paths
        for case in ET.parse(path).iter("testcase")
        for prop in case.findall("properties/property[@name='l2_transport']")
    ]
    assert transports == [("test_domain[mailbox]", "mailbox")]
    assert 'device_family={"4": "A2", "5": "A2"} outcome=skipped nodeid=test_cpu.py::test_domain[mpi]' in result.stdout
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    group = report["groups"]["program/host_build_graph"]
    assert group["selected"] == 3 and group["executed"] == group["passed"] == 2 and group["skipped"] == 1


def test_inherited_default_worker_skips_before_init_and_reports_all_devices(execution):
    source = (
        SOURCE
        + """
from simpler_setup import SceneTestCase, a3_fabric

@pytest.fixture(autouse=True)
def allocated_devices(monkeypatch):
    monkeypatch.setattr(a3_fabric, "supports_a3_fabric", lambda device: device == 5)
    monkeypatch.setattr("simpler.worker.Worker", lambda **kw: pytest.fail("unexpected Worker"))

@pytest.mark.requires_capability("a3_fabric")
class FabricScene(SceneTestCase):
    _st_level = 3
    _st_runtime = "host_build_graph"
    _st_runtime_product = "kernel"
    _st_execution_mode = "eager"
    _st_mpi_platforms = ("a3",)
    CASES = [{"name": "peer", "platforms": ["a2a3"], "config": {"device_count": 2}}]

class TestPeer(FabricScene):
    pass
"""
    )
    result, plan, paths = execution(source, "--verify-feature-coverage", "--device", "4,5")
    assert result.returncode == 0, result.stdout + result.stderr
    required = json.loads(plan.read_text())["coverage"]["required_nodeids"]
    assert "test_cpu.py::TestPeer::test_run" not in required
    (case,) = [
        case
        for path in paths
        for case in ET.parse(path).iter("testcase")
        if case.get("classname", "").endswith("TestPeer")
    ]
    skipped = case.find("skipped")
    assert skipped is not None
    assert "all allocated devices" in skipped.get("message", "")
    assert [p.get("value") for p in case.findall("properties/property[@name='hardware_probe']")] == [
        'device_family={"4": "A2", "5": "A3"}'
    ]


def test_custom_worker_cannot_grant_an_unchecked_skip(execution):
    source = (
        SOURCE
        + """
@pytest.fixture
def st_worker():
    return object()

@pytest.mark.requires_capability("a3_fabric")
def test_custom(st_worker):
    pass
"""
    )
    result, _, _ = execution(source)
    assert result.returncode != 0
    assert "requires_capability needs" in result.stderr


def test_host_sdma_mapping_exempts_only_the_transfer(execution):
    source = (
        SOURCE
        + """
from simpler_setup import hardware

@pytest.fixture(autouse=True)
def host_mapping(monkeypatch):
    monkeypatch.setattr(hardware, "_probe_devices", lambda script, label, devices: [0, 1])

@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("host_sdma_mapping")
def test_transfer(st_device_ids):
    pytest.fail("unsupported transfer ran")

@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_rejection(st_device_ids):
    assert hardware.host_sdma_capabilities(st_device_ids) == [0, 1]
"""
    )
    result, plan, paths = execution(source, "--verify-feature-coverage", "--require-direct-mpi", "--device", "4,7")
    assert result.returncode == 0, result.stdout + result.stderr
    required = json.loads(plan.read_text())["coverage"]["required_nodeids"]
    assert "test_cpu.py::test_transfer" not in required
    assert "test_cpu.py::test_rejection" in required
    group = json.loads(plan.with_suffix(".coverage.json").read_text())["groups"]["program/tensormap_and_ringbuffer"]
    assert group["selected"] == 3 and group["executed"] == group["passed"] == 2 and group["skipped"] == 1
    reasons = [skip.get("message") for path in paths for skip in ET.parse(path).iter("skipped")]
    assert reasons == ["Host SDMA unsupported on the allocated devices"]
    records = [line for line in result.stdout.splitlines() if line.startswith("HARDWARE_PROBE ")]
    assert sorted(records) == [
        'HARDWARE_PROBE host_sdma_mapping={"4": 0, "7": 1} outcome=passed nodeid=test_cpu.py::test_rejection',
        'HARDWARE_PROBE host_sdma_mapping={"4": 0, "7": 1} outcome=skipped nodeid=test_cpu.py::test_transfer',
    ]


def test_allowed_skip_is_not_a_pass(execution):
    result, plan, _ = execution(SOURCE + OPTIONAL, "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["groups"]["kernel/host_build_graph/eager"] == {
        "failed": 0,
        "missing": 0,
        "selected": 3,
        "executed": 3,
        "passed": 2,
        "skipped": 1,
    }


def test_setup_skip_is_not_counted_as_executed(execution):
    source = OPTIONAL.replace(
        "def test_optional_probe():",
        '@pytest.mark.skip(reason="optional probe unavailable")\ndef test_optional_probe():',
    )
    result, plan, _ = execution(SOURCE + source, "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["groups"]["kernel/host_build_graph/eager"] == {
        "failed": 0,
        "missing": 0,
        "selected": 3,
        "executed": 2,
        "passed": 2,
        "skipped": 1,
    }


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("declared", [True, False])
def test_quarantined_scene_skip_is_visible_but_not_execution(execution, platform, declared):
    quarantine = """
@pytest.mark.skip(reason="known device timeout")
@pytest.mark.coverage_skip(platforms=["a2a3", "a5"], reason="known device timeout")
class TestQuarantined:
    _st_level = 3
    _st_runtime = "tensormap_and_ringbuffer"
    _st_runtime_product = "program"
    _st_execution_mode = "eager"
    CASES = [{"name": "quarantined", "platforms": ["a5"]}]
    def test_run(self):
        raise AssertionError("quarantined test must not run")
"""
    if not declared:
        quarantine = quarantine.replace(
            '@pytest.mark.coverage_skip(platforms=["a2a3", "a5"], reason="known device timeout")', ""
        )
    result, plan, _ = execution(
        SOURCE + quarantine, "--verify-feature-coverage", "--platform", platform, require_capture=False
    )
    content = json.loads(plan.read_text())
    target = next(case for case in content["cases"] if "TestQuarantined" in case["nodeid"])
    assert (target["nodeid"] in content["coverage"]["required_nodeids"]) != declared
    if not declared:
        assert result.returncode != 0
        assert "Selected test environment reports a failure, error or skip" in result.stderr
        assert not plan.with_suffix(".coverage.json").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["groups"]["program/tensormap_and_ringbuffer"] == {
        "failed": 0,
        "missing": 0,
        "selected": 2,
        "executed": 1,
        "passed": 1,
        "skipped": 1,
    }


def test_passing_without_call_evidence_is_rejected(execution):
    result, plan, paths = execution(SOURCE, "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    tree = ET.parse(paths[0])
    prop = next(p for p in tree.getroot().iter("property") if p.get("name") == "simpler_executed")
    prop.set("value", "false")
    tree.write(paths[0])
    with pytest.raises(ValueError, match="without call execution"):
        verify_result_files(plan, paths, dispatcher=True)


@pytest.mark.parametrize("change", ["reason", "platform", "xfail", "mandatory"])
def test_skip_exception_is_exact_and_scoped(execution, change):
    optional = OPTIONAL
    if change == "reason":
        optional = optional.replace('pytest.skip("optional probe unavailable")', 'pytest.skip("unexpected failure")')
    elif change == "platform":
        optional = optional.replace('platforms=["a2a3"]', 'platforms=["a5"]')
    elif change == "xfail":
        optional = optional.replace("pytest.skip(", "pytest.xfail(")
    else:
        optional = optional.replace(
            '@pytest.mark.coverage_skip(platforms=["a2a3"], reason="optional probe unavailable")', ""
        )
    result, _, _ = execution(SOURCE + optional, "--verify-feature-coverage")
    assert result.returncode != 0
    assert "VERIFICATION_FAILED" in result.stderr


def test_skip_exemption_cannot_replace_required_group(execution):
    source = SOURCE.replace(
        "@pytest.mark.device_count(1)", '@pytest.mark.coverage_skip(platforms=["a2a3"], reason="unavailable")'
    )
    result, _, _ = execution(source, "--verify-feature-coverage")
    assert result.returncode != 0
    assert "Required feature groups absent" in result.stderr


def test_a5_requires_native_hbg_capture(execution):
    result, plan, _ = execution(SOURCE, "--verify-feature-coverage", "--platform", "a5", require_capture=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert "kernel/host_build_graph/capture_replay" in json.loads(plan.read_text())["coverage"]["required_groups"]
    assert report["groups"]["kernel/host_build_graph/capture_replay"]["passed"] == 1
    assert not report["not_delivered"]


def test_manual_only_does_not_demand_nonmanual_groups(execution):
    source = SOURCE.replace("def test_program_hbg():", "@pytest.mark.manual\ndef test_program_hbg():")
    result, plan, _ = execution(source, "--verify-feature-coverage", "--manual", "only", require_capture=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert list(report["groups"]) == ["program/host_build_graph"]
    assert "kernel/host_build_graph/capture_replay" in report["not_in_scope"]


def test_sdma_partition_does_not_demand_main_capture(execution):
    source = SOURCE.replace("def test_program_hbg():", "@pytest.mark.sdma\ndef test_program_hbg():")
    result, plan, _ = execution(
        source,
        "--verify-feature-coverage",
        "-m",
        "sdma and not sdma_fault",
        "--coverage-partition",
        "sdma",
        require_capture=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert list(report["groups"]) == ["program/host_build_graph"]
    assert report["scope"]["partition"] == "sdma"


def test_partition_is_not_inferred_from_mark_expression(execution):
    result, plan, _ = execution(
        SOURCE, "--verify-feature-coverage", "-m", "not sdma_fault and not sdma", require_capture=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["scope"]["partition"] == "all"


FRAMEWORK = """
import pytest
pytestmark = [pytest.mark.test_environment("torch_npu"),
              pytest.mark.runtime_product("kernel"), pytest.mark.execution_mode("eager")]
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_argument_capture(runtime):
    pass
"""


def test_framework_argument_capture_stays_eager(tmp_path):
    result, plan, _ = _run_pytest(tmp_path, FRAMEWORK, "--environment-receipts", "--verify-feature-coverage")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert len(report["groups"]) == 2
    assert all(group.endswith("/eager") for group in report["groups"])
    assert len(report["not_delivered"]) == 2


@pytest.mark.parametrize("deselect", [False, True])
def test_declared_framework_graph_capture_is_required(tmp_path, deselect):
    source = FRAMEWORK.replace(', pytest.mark.execution_mode("eager")', "")
    source = source.replace(
        "def test_argument_capture(runtime):",
        '@pytest.mark.execution_mode("eager")\ndef test_argument_capture(runtime):',
    )
    source += """
@pytest.mark.execution_mode("capture_replay")
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_graph_replay(runtime):
    pass
"""
    args = ["--environment-receipts", "--verify-feature-coverage"]
    if deselect:
        args += ["-k", "not graph_replay"]
    result, plan, _ = _run_pytest(tmp_path, source, *args)
    if deselect:
        assert result.returncode != 0
        assert "Required feature cases deselected" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(plan.with_suffix(".coverage.json").read_text())
        assert not report["not_delivered"]
        assert report["groups"]["kernel/host_build_graph/capture_replay"]["passed"] == 1


def test_framework_skip_rules_are_not_weakened(tmp_path):
    source = FRAMEWORK.replace("    pass", '    pytest.skip("optional probe unavailable")')
    result, _, _ = _run_pytest(tmp_path, source, "--environment-receipts", "--verify-feature-coverage")
    assert result.returncode != 0
    assert "VERIFICATION_FAILED" in result.stderr


def test_framework_cannot_declare_skip_exception(tmp_path):
    source = FRAMEWORK.replace(
        "def test_argument_capture(runtime):",
        '@pytest.mark.coverage_skip(platforms=["a2a3"], reason="unavailable")\ndef test_argument_capture(runtime):',
    )
    result, _, _ = _run_pytest(tmp_path, source, "--environment-receipts", "--verify-feature-coverage")
    assert result.returncode != 0
    assert "framework skip exceptions are forbidden" in result.stderr


@pytest.mark.parametrize("mutation", ["program_capture", "runtime_conflict", "execution_mode_conflict"])
def test_invalid_feature_combinations_fail_before_execution(execution, mutation):
    source = SOURCE
    if mutation == "program_capture":
        source = source.replace(
            '@pytest.mark.runtime("host_build_graph")',
            '@pytest.mark.execution_mode("capture_replay")\n@pytest.mark.runtime("host_build_graph")',
            1,
        )
    elif mutation == "runtime_conflict":
        source = source.replace("class TestL2:", '@pytest.mark.runtime("host_build_graph")\nclass TestL2:')
    else:
        source += """
@pytest.mark.runtime_product("kernel")
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.execution_mode("eager")
@pytest.mark.execution_mode("capture_replay")
def test_conflicting_modes():
    raise AssertionError("must not execute")
"""
    result, _, _ = execution(source, "--verify-feature-coverage")
    assert result.returncode != 0
    assert "must not execute" not in result.stdout
    if mutation == "program_capture":
        assert "execution_mode is Kernel-only" in result.stderr


def test_daily_include_keeps_manual_members_required(execution):
    source = SOURCE.replace("def test_program_hbg():", "@pytest.mark.manual\ndef test_program_hbg():")
    result, _, _ = execution(source, "--verify-feature-coverage", "--manual", "include", "-k", "not program_hbg")
    assert result.returncode != 0
    assert "Required feature cases deselected" in result.stderr


def test_optional_setup_skip_and_poison_retry_remain_distinct(execution):
    poison = receipt_tests.POISON[len(receipt_tests.CASES) :].replace(
        "class TestPoison:", '@pytest.mark.runtime_product("kernel")\nclass TestPoison:'
    )
    optional = OPTIONAL.replace(
        "def test_optional_probe():",
        '@pytest.mark.skip(reason="optional probe unavailable")\ndef test_optional_probe():',
    )
    result, plan, _ = execution(
        SOURCE + poison + optional,
        "--verify-feature-coverage",
        "-p",
        "xdist",
        "--max-parallel",
        "2",
        "--device",
        "0-1",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert report["recovered"] == 1
    assert report["groups"]["kernel/host_build_graph/eager"] == {
        "failed": 0,
        "missing": 0,
        "selected": 3,
        "executed": 2,
        "passed": 2,
        "skipped": 1,
    }
    assert report["groups"]["kernel/tensormap_and_ringbuffer/eager"] == {
        "failed": 0,
        "missing": 0,
        "selected": 2,
        "executed": 2,
        "passed": 2,
        "skipped": 0,
    }


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("selection", ["absent", "selected", "deselected"])
def test_native_tmr_capture_is_optional(execution, platform, selection):
    source = SOURCE
    options = ["--verify-feature-coverage", "--platform", platform]
    if selection != "absent":
        source += """
@pytest.mark.runtime_product("kernel")
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.execution_mode("capture_replay")
def test_optional_tmr_capture():
    pass
"""
    if selection == "deselected":
        options += ["-k", "not optional_tmr_capture"]
    result, plan, _ = execution(source, *options, require_capture=False)
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(plan.read_text())
    capture = "kernel/tensormap_and_ringbuffer/capture_replay"
    assert capture not in content["coverage"]["required_groups"]
    assert "kernel/host_build_graph/capture_replay" in content["coverage"]["required_groups"]
    report = json.loads(plan.with_suffix(".coverage.json").read_text())
    assert capture not in report["not_delivered"]
    if selection == "selected":
        assert report["groups"][capture]["passed"] == 1
    else:
        assert capture not in report["groups"]
