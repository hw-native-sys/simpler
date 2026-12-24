# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check A6 registration and preparation with a CPU transport and stubbed device submissions."""

import subprocess
from pathlib import Path

import pytest

from tests.ut.py.hardware.runtime_publication_probes import build_probe

pytestmark = [pytest.mark.requires_toolkit, pytest.mark.platforms(["a6"])]


@pytest.fixture(scope="module")
def caller_probe(tmp_path_factory):
    binary = tmp_path_factory.mktemp("a6_caller") / "run_caller_launch"
    build_probe("a6", "host_build_graph", binary)
    return binary


def test_a6_rejects_unsupported_diagnostics_before_bind(caller_probe, tmp_path):
    subprocess.run([caller_probe, "--a6-caller-diagnostics"], cwd=tmp_path, check=True, timeout=30)


@pytest.mark.parametrize("scenario", ["program-output", "output-copy-error"])
def test_a6_program_output_transfer(caller_probe, tmp_path, scenario):
    subprocess.run([caller_probe, "--observer", scenario, "5"], cwd=tmp_path, check=True, timeout=30)


@pytest.mark.parametrize(("override", "expected"), [(None, 4), ("1", 1), ("99", 4)])
def test_a6_pmu_event_selection(caller_probe, tmp_path, monkeypatch, override, expected):
    if override is None:
        monkeypatch.delenv("SIMPLER_PMU_EVENT_TYPE", raising=False)
    else:
        monkeypatch.setenv("SIMPLER_PMU_EVENT_TYPE", override)
    result = subprocess.run(
        [caller_probe, "--a6-pmu-event", str(expected)], cwd=tmp_path, check=True, timeout=30, capture_output=True
    )
    if override == "99":
        assert b"Invalid SIMPLER_PMU_EVENT_TYPE=99, keeping event type 4" in result.stderr
    else:
        assert b"Invalid SIMPLER_PMU_EVENT_TYPE" not in result.stderr


@pytest.mark.parametrize("variant", ["missing", "version", "size", "match"])
def test_a6_orchestration_abi(caller_probe, tmp_path, variant):
    common = Path(__file__).resolve().parents[4] / "src/common"
    source = tmp_path / "orch.cpp"
    checker = ""
    if variant != "missing":
        version = "ORCH_ABI_VERSION + 1" if variant == "version" else "ORCH_ABI_VERSION"
        size = "sizeof(OrchOps) - 1" if variant == "size" else "sizeof(OrchOps)"
        checker = (
            'extern "C" bool framework_check_orch_abi(uint32_t version, uint32_t bytes, uint32_t caps) {\n'
            f"    return version == {version} && bytes == {size} && caps == 0;\n"
            "}\n"
        )
    source.write_text(
        '#include "host_build_graph/host/orch_ops.h"\n'
        "#include <cstdio>\n"
        'extern "C" void probe(const void *) {}\n'
        'extern "C" void framework_bind_orch_context(void *) {}\n'
        'extern "C" void framework_finish_orch() {}\n'
        'extern "C" int simpler_host_log_bind_state(void *) { return 0; }\n'
        '__attribute__((destructor)) void unloaded() { if (auto *f = std::fopen("unloaded", "w")) std::fclose(f); }\n'
        + checker
    )
    image = tmp_path / "orch.so"
    includes = [
        common,
        common / "task_interface",
        common.parent / "a6/platform/include",
        common / "platform/include",
        common / "platform/include/common",
        common / "log/include",
    ]
    subprocess.run(
        ["c++", "-std=c++17", "-shared", "-fPIC", *(f"-I{path}" for path in includes), source, "-o", image],
        check=True,
        timeout=30,
    )
    subprocess.run([caller_probe, "--a6-orch-abi", image, variant], cwd=tmp_path, check=True, timeout=30)
