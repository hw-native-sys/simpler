# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check global address protection, Batcher staging, destination DMA and URMA lifecycle."""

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
            *(["-Wl,--wrap=mmap", "-Wl,--wrap=write"] if sys.platform == "linux" else []),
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
    subprocess.run(command, env=env, check=True, timeout=30)
    env["SIMPLER_WSE_URMA_TRACE"] = str(log)
    subprocess.run(command, env=env, check=True, timeout=30)
    _check_trace([json.loads(line) for line in log.read_text().splitlines()])
    # The unresponsive peer is an actual process-liveness regression using the
    # production 30 s failed-drain deadline; never fake an owner acknowledgement.
    env.pop("SIMPLER_WSE_URMA_TRACE", None)
    subprocess.run([str(binary), str(tmp_path / "unresponsive"), "unresponsive"], env=env, check=True, timeout=45)


def _global(device, low):
    return (device << 48) | low


def _check_trace(records):
    ordered = sorted(records, key=lambda row: row["monotonic_ns"])
    first = ordered[0]
    assert first["run"] == "session" and first["event"] == "submit"
    write = [r for r in ordered if r["run"] == "session" and r.get("op") == "write" and r.get("seq") == 1]
    assert [r["event"] for r in write] == [
        "submit",
        "ipc_ready",
        "grant",
        "stage_ready",
        "dma_submit",
        "dma_complete",
        "rx_write",
        "notify",
        "commit",
        "wait_done",
        "release",
    ]
    issuer, destination = write[0]["engine"], write[2]["engine"]
    assert issuer != destination
    assert all(write[i]["engine"] == issuer for i in (0, 1, 3, 9, 10))
    assert all(write[i]["engine"] == destination for i in (2, 4, 5, 6, 7, 8))
    for row in write:
        assert (row["src"], row["src_core"], row["src_addr"]) == (3, 0, _global(3, 0x1004))
        assert (row["dst"], row["dst_core"], row["dst_addr"]) == (7, 0, _global(7, 0x1000 + 1032))
        assert (row["rows"], row["row_bytes"], row["src_stride_bytes"], row["dst_stride_bytes"], row["bytes"]) == (
            3,
            12,
            20,
            24,
            36,
        )
    consume = next(r for r in ordered if r["event"] == "consume")
    for key in ("engine", "dst", "dst_core", "notify", "epoch"):
        assert consume[key] == write[7][key]
    assert write[7]["monotonic_ns"] <= consume["monotonic_ns"]

    # A zero payload notification travels by control messages only.
    for op, seq in (("write", 3), ("read", 1)):
        zero = [r for r in ordered if r["run"] == "session" and r.get("op") == op and r.get("seq") == seq]
        assert any(r["event"] == "notify" and r["bytes"] == 0 for r in zero)
        assert not any(r["event"] in ("grant", "dma_submit", "dma_complete") for r in zero)
    assert any(r["event"] == "commit" and "notify" not in r for r in records)

    # The destination reserves its Batcher before a ReadRequest goes out;
    # the source stages the payload, then the destination executes its DMA.
    pull = [r for r in ordered if r["run"] == "session-mix" and r.get("op") == "read" and r.get("seq") == 1]
    assert [r["event"] for r in pull] == [
        "submit",
        "grant",
        "ipc_ready",
        "read_response",
        "stage_ready",
        "dma_submit",
        "dma_complete",
        "rx_write",
        "notify",
        "commit",
        "wait_done",
        "release",
    ]
    requester = pull[0]["engine"]
    assert requester != pull[3]["engine"] == pull[4]["engine"]
    assert all(r["engine"] == requester for i, r in enumerate(pull) if i not in (3, 4))
    assert all(r["src_addr"] == _global(0x8000, 0x200001) for r in pull)
    assert all(r["dst_addr"] == _global(0xFFFF, 0x200080) for r in pull)

    # Both public operands used owning-Device L2 addresses. The internal
    # trace still encodes physical Device IDs and the inferred remote Core.
    endpoints = [r for r in ordered if r["run"] == "session-logical-endpoints" and r["event"] == "submit"]
    assert [(r["op"], r["src_core"], r["src_addr"], r["dst_core"], r["dst_addr"], r["notify"]) for r in endpoints] == [
        ("write", 0, _global(3, 0x1008), 1, _global(7, 0x100008), _global(7, 0x100000 + 1984)),
        ("read", 1, _global(7, 0x100008), 0, _global(3, 0x1020), _global(3, 0x1000 + 1984)),
    ]

    # On cancellation, the accepted DMA is drained without publishing success.
    failed = [r for r in ordered if r["run"] == "session-drain"]
    assert any(r["event"] == "dma_submit" for r in failed)
    assert not any(r["event"] in ("notify", "commit", "wait_done") for r in failed)
    # Cancellation at the data-visible / completion-authorization boundary
    # must prevent the successful Notify, even though the DMA has completed.
    if sys.platform == "linux":
        boundary = [r for r in ordered if r["run"] == "session-commit-cancel"]
        assert any(r["event"] == "dma_complete" for r in boundary)
        assert any(r["event"] == "rx_write" for r in boundary)
        assert any(r["event"] == "cancel" for r in boundary)
        assert not any(r["event"] in ("notify", "commit", "wait_done") for r in boundary)

    # Bypass an unfit cross-peer head, then reserve capacity after the
    # bounded number of grants. The large request precedes remaining grants.
    fair = [r for r in ordered if r["run"] == "session-fair" and r["event"] == "grant"]
    large = next(i for i, r in enumerate(fair) if r["src"] == 3 and r["bytes"] == 2048)
    assert sum(r["src"] == 9 for r in fair[:large]) == 8
    assert sum(r["src"] == 9 for r in fair[large + 1 :]) == 2

    for i in range(3):
        bad = [r for r in ordered if r["run"] == f"session-invalid-{i}"]
        assert any(r["event"] == "cancel" for r in bad)
        assert not any(r["event"] in ("grant", "stage_ready", "dma_submit", "notify", "commit") for r in bad)

    timeouts = [r for r in records if r["event"] == "timeout"]
    (notice,) = [r for r in timeouts if "notify" in r]
    assert (notice["dst"], notice["dst_core"], notice["worker"], notice["notify"]) == (
        7,
        0,
        0,
        _global(7, 0x1000 + 1984),
    )
    assert (notice["expected"], notice["observed"]) == (13, 12)
    submits = {(r["engine"], r["ticket"]): r["op"] for r in records if r["event"] == "submit"}
    assert sorted(submits[r["engine"], r["ticket"]] for r in timeouts if "ticket" in r) == ["read", "write", "write"]
