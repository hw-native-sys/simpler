# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read-only replica and bridge assertions after the complete native graph."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import tail_pipeline as tail
from .front_pipeline import CL, FA, QL


def verify_replicas(s):
    from .program import EXPECTED_NATIVE_INVOCATIONS  # noqa: PLC0415 -- Avoid the program/replica module cycle.

    if len(s.ledger) != EXPECTED_NATIVE_INVOCATIONS:
        raise AssertionError(f"Replica acceptance requires the complete {EXPECTED_NATIVE_INVOCATIONS}-invocation graph")
    modules = tail._components()
    wo = modules["wo_projection"]
    hf = modules["hc_ffn"]
    gate = modules["gate"]
    ffn = modules["ffn"]
    M = 1024 * 1024
    checks = []

    def read(endpoint, offset, size):
        return s.download(s.local(*endpoint, offset), size)

    def dense(r):
        return (r % 4, r // 4)

    def equal_replicas(name, owners, offset, size, placement):
        first = None
        digests = []
        for owner in owners:
            raw = read(placement(owner), offset, size)
            if first is None:
                first = raw
            else:
                assert raw == first, (name, owner)
            digests.append(hashlib.sha256(raw).hexdigest())
        checks.append(
            {
                "name": name,
                "replicas": len(digests),
                "bytes_per_replica": size,
                "all_bitwise_equal": True,
                "sha256": digests[0],
            }
        )
        return first

    hcl = json.loads((Path(tail.hc_ffn.__file__).parents[1] / "hc_qa/kernels/layout.json").read_text())
    for field in ["Qa", "Packed", "Coefficients"]:
        equal_replicas("hc_qa." + field, range(80), hcl[field]["offset"], hcl[field]["bytes"], dense)
    equal_replicas("window_kv.Partial", range(80, 120), M + QL["Partial"], 16384, dense)
    complete = equal_replicas("wo_projection.Complete", range(64), 8 * M + wo.LAYOUT["Complete"], 81920, dense)
    equal_replicas("wo_projection.Partial", range(64), 8 * M + wo.LAYOUT["Partial"], 163840, dense)
    shards = np.stack(
        [np.frombuffer(read(dense(r), 8 * M + wo.LAYOUT["Output"], 1024), "<u2").reshape(8, 64) for r in range(80)]
    )
    full = shards.transpose(1, 0, 2).reshape(8, 5120).copy().tobytes()
    assert complete == full
    checks.append({"name": "all80 WO Output shards reconstruct all64 complete BF16 copies", "pass": True})
    for field in ["Statistics", "Coefficients"]:
        equal_replicas("hc_ffn." + field, range(80), 10 * M + hf.L[field]["offset"], hf.L[field]["bytes"], dense)
    for slot, (up, down) in enumerate(zip(ffn.source.EXPERT_UP, ffn.source.DOWN_GROUPS)):
        members = up + tuple(r for r in down if r not in up)
        equal_replicas(
            f"ffn.slot{slot}.FullQ",
            members,
            12 * M + ffn.L["FullQ"]["offset"] + slot * 16 * 2304,
            16 * 2304,
            lambda r: ffn.P[r],
        )
        equal_replicas(
            f"ffn.slot{slot}.FullS",
            members,
            12 * M + ffn.L["FullS"]["offset"] + slot * 16 * 72,
            16 * 72,
            lambda r: ffn.P[r],
        )
        for field in ["Map", "Pair", "Count"]:
            equal_replicas(
                f"gate.slot{slot}." + field,
                up,
                11 * M + gate.L[field]["offset"],
                gate.L[field]["bytes"],
                lambda r: gate.P[r],
            )
        for r in up:
            for source, destination, size in [
                ("InputQ", "InputQ", 81920),
                ("InputS", "InputS", 2560),
                ("Count", "InputCount", 8),
            ]:
                assert read(gate.P[r], 11 * M + gate.L[source]["offset"], size) == read(
                    ffn.P[r], 12 * M + ffn.L[destination]["offset"], size
                )
        checks.append(
            {"name": f"gate.slot{slot} to FFN original q/s/count", "owners": len(up), "all_declared_bytes_match": True}
        )
    for r in FA:
        for source, dest, size in [("Window", 32768, 139264), ("Query", 0, 32768)]:
            assert read(dense(r), 4 * M + CL[source], size) == read((r // 30, r % 30), 5 * M + dest, size)
    checks.append({"name": "actual cache to FA geometry placement", "all80_Q_and_Window_device_payloads_match": True})
    result = {
        "status": "PASS",
        "full_layer_run": str(s.work.relative_to(s.work)),
        "checks_after_complete_graph_before_close": True,
        "native_invocations": len(s.ledger),
        "logical_source_stages": 33,
        "host_numerical_payload_writes_after_initialization": False,
        "only_readonly_post_run_DFX": True,
        "checks": checks,
    }
    (s.work / "internal-replicas.json").write_text(json.dumps(result, indent=2))
    if len(checks) != 34:
        raise AssertionError("Layer replica/bridge check set differs from the complete contract")
    print("FULL_LAYER_INTERNAL_REPLICAS_PASS", len(checks), flush=True)
    return result
