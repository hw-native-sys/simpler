# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Onboard bootstrap file protocol without device execution."""

import os
import subprocess
from pathlib import Path

import pytest
import simpler.worker as worker_mod

from ..test_comm_bootstrap import isolated_bootstrap_paths, make_unstarted_worker  # noqa: F401


@pytest.fixture(
    scope="module", params=[pytest.param(arch, marks=pytest.mark.platforms([arch])) for arch in ("a2a3", "a5")]
)
def bootstrap_binary(request, tmp_path_factory):
    from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

    root = Path(__file__).resolve().parents[5]
    build = tmp_path_factory.mktemp("comm_bootstrap")
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann"))
    if not (cann / "include/hccl/hccl_comm.h").exists():
        pytest.skip("bootstrap protocol fixture requires CANN headers, no device")
    for engine in ("sdma", "urma", "rdma"):
        header = build / f"pto/comm/async/{engine}/{engine}_workspace_manager.hpp"
        header.parent.mkdir(parents=True)
        header.write_text('#include "comm_workspace_managers.h"\n')
    log = build / "common/unified_log.h"
    log.parent.mkdir()
    log.write_text(
        "#pragma once\n#include <cstdio>\n"
        + "".join(
            f"#define LOG_{level}(...) std::fprintf(stderr, __VA_ARGS__)\n"
            for level in ("ERROR", "WARN", "INFO", "DEBUG")
        )
    )
    isa = Path(ensure_pto_isa_root())
    binary = build / "bootstrap"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-UNDEBUG",
            "-pthread",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            f"-I{build}",
            f"-I{isa}/include",
            f"-I{cann}/include",
            f"-I{cann}/pkg_inc/base",
            f"-I{root}/src/{request.param}/platform/include",
            f"-I{root}/src/common/platform/include",
            f"-I{root}/src/common",
            f"-I{root}/src/common/task_interface",
            f"-I{root}/src/common/worker",
            f"-I{root}/src/{request.param}/platform/onboard/host",
            f"-I{root}/tests/ut/py/support",
            str(root / "tests/ut/py/support/comm_bootstrap.cpp"),
            "-ldl",
            "-lrt",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


@pytest.mark.parametrize("first_rank", [0, 1])
@pytest.mark.requires_toolkit
def test_native_bootstrap_ignores_predecessor_files(bootstrap_binary, monkeypatch, tmp_path, first_rank):
    monkeypatch.setattr(worker_mod, "id", lambda _worker: 0x1234, raising=False)
    first = make_unstarted_worker()
    try:
        stale = tmp_path / Path(first._comm_plan_rootinfo_path()).name
    finally:
        first.close()
    del first
    second = make_unstarted_worker()
    try:
        current = tmp_path / Path(second._comm_plan_rootinfo_path()).name
        subprocess.run([str(bootstrap_binary), str(stale), str(current), str(first_rank)], check=True, timeout=20)
    finally:
        second.close()


@pytest.mark.requires_toolkit
def test_bootstrap_timeout_identifies_generation_and_missing_rank(bootstrap_binary, tmp_path):
    current = tmp_path / "rootinfo.bin"
    result = subprocess.run(
        [str(bootstrap_binary), str(current), str(current), "timeout"],
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
    )
    assert "[comm rank 0]" in result.stderr
    assert "waiting for rank 1" in result.stderr
    assert "rootinfo_ready" in result.stderr
    assert f"path={current}" in result.stderr
    assert "token=222 nranks=2" in result.stderr
