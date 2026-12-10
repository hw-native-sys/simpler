# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and execute the complete native L25 graph in one Worker."""

import json
import time
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program as cache
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo

from . import attention_pipeline as attention
from . import front_pipeline as front
from . import tail_pipeline as tail
from .build_bridge import build as build_bridge
from .build_front import build as build_front
from .fixtures import prepare
from .replicas import verify_replicas
from .session import Session

# The existing non-WO graph contributes 58 real invocations. WO contributes
# its actual public phase schedule, currently 1 + 1 + 2 + 1, rather than seven.
# This count update does not establish acceptance of the modified full layer.
EXPECTED_NATIVE_INVOCATIONS = 58 + sum(len(wo.phases(stage)) for stage in range(len(wo.STAGES)))


def compare(actual, expected):
    if set(actual) != set(expected):
        raise ValueError("Layer terminal field names differ from original contract")
    result = {}
    for name, reference in expected.items():
        a = actual[name]
        assert a.shape == reference.shape, (name, a.shape, reference.shape)
        if a.dtype.kind == "f":
            d = a.astype("f8") - reference.astype("f8")
            atol, rtol = (0.002, 0.016) if name.endswith("_result") else (1e-5, 1e-4)
            nrms = float(np.linalg.norm(d) / max(np.linalg.norm(reference.astype("f8")), 1e-30))
            passed = bool(
                np.isfinite(d).all() and np.all(np.abs(d) <= atol + rtol * np.abs(reference)) and nrms <= 0.008
            )
            result[name] = {
                "pass": passed,
                "max_abs": float(np.max(np.abs(d))),
                "nrms": nrms,
                "atol": atol,
                "rtol": rtol,
            }
        else:
            result[name] = {
                "pass": bool(np.array_equal(a, reference)),
                "mismatches": int(np.count_nonzero(a != reference)),
            }
    return result


def run(work):
    work = Path(work)
    inputs, expected = prepare(work / "fixtures")
    programs = build_front()
    programs["bridge"] = build_bridge()
    calls = cache.build()
    for name in ["gather_segments", "publish_cache_slots"]:
        programs["cache/" + name] = calls[name]
    programs["c1_reuse_fa"] = attention.build()
    programs.update(tail.build())
    session = Session(programs, inputs, work / "execution")
    begin = time.monotonic()
    try:
        session.init()
        zero = bytes(16 * 1024 * 1024)
        for device in range(4):
            for core in range(30):
                session.upload(session.local(device, core), zero)
        front.initialize(session)
        attention.initialize(session)
        tail.initialize(session)
        front.execute(session)
        attention.execute(session)
        tail.execute(session)
        actual = tail.outputs(session)
        metrics = compare(actual, expected)
        np.savez(work / "terminal.actual.npz", **actual)
        result = {
            "full_layer": True,
            "same_single_Worker": True,
            "host_intermediate_payload_download_or_recompute": False,
            "stages": len(session.ledger),
            "logical_source_stages": 33,
            "communication_boundary_decomposition": True,
            "elapsed_seconds": time.monotonic() - begin,
            "metrics": metrics,
            "pass": all(v["pass"] for v in metrics.values()),
            "predecessors": inputs.incoming["provenance"],
        }
        assert result["stages"] == EXPECTED_NATIVE_INVOCATIONS
        assert result["pass"], "Original layer golden mismatch"
        result["replicas"] = verify_replicas(session)
        (work / "results.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        session.close()
