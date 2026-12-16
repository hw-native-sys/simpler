# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the host-side C++ build steps without a toolkit or device."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("arch", ["a2a3", "a5"])
@pytest.mark.parametrize("suite", ["toolkit", "hardware"])
def test_npu_cpp_build(tmp_path, arch, suite):
    workflow = yaml.safe_load((_ROOT / f".github/workflows/_ut-npu-{arch}.yml").read_text())
    step = "sdk_cpp" if suite == "toolkit" else "hardware_cpp"
    script = next(s["run"] for s in workflow["jobs"]["run"]["steps"] if s.get("id") == step)
    command = f"bash tools/ci/build_npu_ut.sh {arch} {suite}"
    assert command in script.splitlines()

    cmake = tmp_path / "cmake"
    cmake.write_text('#!/bin/bash\necho "$*"\n')
    cmake.chmod(0o755)
    ccache = tmp_path / "ccache"
    ccache.write_text(
        "#!/bin/bash\n"
        'case "$1" in\n'
        "  --help) echo --show-log-stats ;;\n"
        '  --show-log-stats) echo "stats $CCACHE_BASEDIR $CCACHE_STATSLOG" ;;\n'
        "  --zero-stats) echo reset ;;\n"
        "esac\n"
    )
    ccache.chmod(0o755)
    result = subprocess.run(
        ["bash", str(_ROOT / "tools/ci/build_npu_ut.sh"), arch, suite],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path), "CXX": "c++"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"--build build/ut-{suite} --target ut_{suite}_{arch} --parallel 4" in result.stdout
    assert f"stats {tmp_path} {tmp_path}/" in result.stdout
    assert "reset" not in result.stdout


@pytest.mark.parametrize(
    "compiler,launcher,cached,expected",
    [
        ("g++", None, False, ["ccache"]),
        ("g++", "distcc", False, ["distcc"]),
        ("g++", "", False, []),
        ("g++", None, True, ["distcc"]),
        ("c++", None, False, ["c++"]),
    ],
)
def test_npu_cpp_launcher(tmp_path, compiler, launcher, cached, expected):
    source = tmp_path / "tests/ut/cpp"
    source.mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(probe LANGUAGES CXX)\n"
        "add_library(ut_toolkit_a5 OBJECT probe.cpp)\n"
    )
    (source / "probe.cpp").write_text("int probe;\n")
    # Record the wrappers that actually receive the source file, including nested launchers.
    wrapper = tmp_path / "ccache"
    wrapper.write_text(
        "#!/bin/bash\n"
        'case "$1" in --show-stats|--help) exit 0 ;; esac\n'
        'if [[ "$*" == *probe.cpp* ]]; then echo "${0##*/}" >> "$CALLS"; fi\n'
        'if [[ ${0##*/} == c++ ]]; then exec g++ "$@"; fi\n'
        'exec "$@"\n'
    )
    wrapper.chmod(0o755)
    (tmp_path / "distcc").symlink_to(wrapper)
    (tmp_path / "c++").symlink_to(wrapper)
    calls = tmp_path / "calls"
    calls.touch()
    env = {**os.environ, "PATH": f"{tmp_path}:{os.defpath}:{os.environ['PATH']}", "CXX": compiler, "CALLS": str(calls)}
    env.pop("CMAKE_CXX_COMPILER_LAUNCHER", None)
    if launcher is not None:
        env["CMAKE_CXX_COMPILER_LAUNCHER"] = launcher
    if cached:
        subprocess.run(
            ["cmake", "-S", str(source), "-B", "build/ut-toolkit", "-DCMAKE_CXX_COMPILER_LAUNCHER=distcc"],
            cwd=tmp_path,
            env=env,
            check=True,
        )
    subprocess.run(
        ["bash", str(_ROOT / "tools/ci/build_npu_ut.sh"), "a5", "toolkit"], cwd=tmp_path, env=env, check=True
    )
    assert calls.read_text().splitlines() == expected


@pytest.mark.parametrize("exit_code", [0, 9])
def test_npu_cpp_build_preserves_status_without_ccache(tmp_path, exit_code):
    cmake = tmp_path / "cmake"
    cmake.write_text(f'#!/bin/bash\necho "$*"\nif [[ $1 == --build ]]; then exit {exit_code}; fi\n')
    cmake.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", str(_ROOT / "tools/ci/build_npu_ut.sh"), "a5", "toolkit"],
        check=False,
        cwd=tmp_path,
        env={"PATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code
    assert "COMPILER_LAUNCHER" not in result.stdout
    assert "--target ut_toolkit_a5" in result.stdout
