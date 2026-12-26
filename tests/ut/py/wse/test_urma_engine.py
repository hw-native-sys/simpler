# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check URMA window protection, ticket ownership, notification ordering and abort."""

import json
import os
import subprocess
import sys
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler


def test_urma_request_completion(tmp_path):
    compiler = KernelCompiler("wsesim")
    platform = compiler.project_root / "src/wse/platform"
    binary = tmp_path / "urma_engine_check"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-O2",
            "-pthread",
            *(["-fno-builtin-memcpy", "-Wl,--wrap=memcpy", "-Wl,--wrap=mmap"] if sys.platform == "linux" else []),
            "-I" + str(platform / "include"),
            "-I" + str(platform / "sim/host"),
            str(platform / "sim/host/urma_engine.cpp"),
            str(platform / "sim/host/urma_transport.cpp"),
            str(Path(__file__).with_name("urma_engine_check.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    command = [str(binary), str(tmp_path / "session")]
    log = tmp_path / "urma.jsonl"
    env = os.environ.copy()
    env.pop("SIMPLER_WSE_URMA_TRACE", None)
    subprocess.run(command, env=env, check=True, timeout=20)
    env["SIMPLER_WSE_URMA_TRACE"] = str(log)
    subprocess.run(command, env=env, check=True, timeout=20)
    _check_trace([json.loads(line) for line in log.read_text().splitlines()])


def _check_trace(records):
    # The first exchange posts two strided writes before the receiver starts.
    ordered = sorted(records, key=lambda row: row["monotonic_ns"])
    first = ordered[0]
    assert first["run"] == "session" and first["event"] == "submit"
    tx = [r for r in ordered if r["engine"] == first["engine"] and r.get("ticket") == 1]
    assert [r["event"] for r in tx] == ["submit", "ipc_ready", "wait_done", "release"]
    assert tx[1]["seq"] == 1
    rx = next(r for r in ordered if r["event"] == "rx_write" and r["seq"] == 1)
    events = [r for r in ordered if r["engine"] == rx["engine"] and r.get("seq") == 1]
    assert [r["event"] for r in events] == ["rx_write", "notify", "commit"]
    for row in tx + events:
        assert (row["src"], row["src_core"], row["src_window"], row["src_generation"]) == (3, 0, 1, 7)
        assert (row["dst"], row["dst_core"], row["dst_window"], row["dst_generation"]) == (7, 0, 2, 7)
        assert (row["src_offset"], row["dst_offset"], row["rows"], row["row_bytes"]) == (4, 8, 3, 12)
        assert (row["src_stride_bytes"], row["dst_stride_bytes"], row["bytes"]) == (20, 24, 36)
    consume = next(r for r in ordered if r["event"] == "consume")
    for key in ("engine", "dst", "dst_core", "notify", "notify_generation", "offset", "epoch"):
        assert consume[key] == events[1][key]
    assert tx[1]["monotonic_ns"] <= events[0]["monotonic_ns"]
    assert events[1]["monotonic_ns"] <= consume["monotonic_ns"]
    assert events[2]["monotonic_ns"] <= tx[2]["monotonic_ns"]
    assert any(r["event"] == "notify" and r["bytes"] == 0 for r in records)
    assert any(r["event"] == "commit" and "notify" not in r for r in records)
    assert any(r["event"] == "cancel" and r["device"] == 3 for r in records)

    # A read response reaches the requester before any local copy or completion.
    pull = next(r for r in ordered if r.get("op") == "read" and r["event"] == "submit")
    ipc = next(
        r
        for r in ordered
        if r["event"] == "ipc_ready" and r["engine"] == pull["engine"] and r.get("ticket") == pull["ticket"]
    )
    release = next(
        r
        for r in ordered
        if r["event"] == "release" and r["engine"] == pull["engine"] and r.get("ticket") == pull["ticket"]
    )
    group = [
        r
        for r in ordered
        if r.get("op") == "read"
        and r.get("seq") == ipc["seq"]
        and r["src"] == pull["src"]
        and r["dst"] == pull["dst"]
        and r["run"] == pull["run"]
        and ipc["monotonic_ns"] <= r["monotonic_ns"] <= release["monotonic_ns"]
    ]
    assert [r["event"] for r in group] == [
        "ipc_ready",
        "read_response",
        "rx_write",
        "notify",
        "commit",
        "wait_done",
        "release",
    ]
    assert group[1]["engine"] != pull["engine"]
    assert all(r["engine"] == pull["engine"] for r in group[2:])
    assert all(r["src_memory"] == r["dst_memory"] == "gm" for r in group)

    timeouts = [r for r in records if r["event"] == "timeout"]
    (notice,) = [r for r in timeouts if "notify" in r]
    assert (notice["dst"], notice["dst_core"], notice["worker"], notice["notify"], notice["offset"]) == (7, 0, 0, 3, 4)
    assert (notice["expected"], notice["observed"]) == (13, 12)
    submits = {(r["engine"], r["ticket"]): r["op"] for r in records if r["event"] == "submit"}
    assert sorted(submits[r["engine"], r["ticket"]] for r in timeouts if "ticket" in r) == ["read", "write"]
