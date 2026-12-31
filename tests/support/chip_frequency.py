# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check each short eager or replay window against its own device log and trace."""

import re

_DECISION = re.compile(r"AI Core frequency seq=(\d+) (?:skipped=(\w+)|cpu=\d+ queries=(\d+) points=(\d+))")


def frequency_decisions(logs):
    decisions = {}
    for path in logs.glob("debug/device-*/*.log"):
        for sequence, reason, queries, points in _DECISION.findall(path.read_text(errors="replace")):
            assert int(sequence) not in decisions, f"Duplicate frequency decision for execution {sequence}"
            decisions[int(sequence)] = (reason, int(queries or 0), int(points or 0))
    assert decisions, f"No device frequency decisions in {logs}"
    return decisions


def check_frequency_window(raw, decisions):
    end = raw["metadata"]["collection"]["execution_end"]
    sequence = end["sequence"]
    assert sequence in decisions, f"Missing frequency decision for execution {sequence}"
    reason, queries, produced = decisions[sequence]
    samples = raw.get("soc_frequency", {}).get("aicore_mhz", [])
    assert all(end["start_cycle"] <= cycle < end["end_cycle"] and mhz > 0 for cycle, mhz in samples)
    assert all(a[0] < b[0] for a, b in zip(samples, samples[1:]))
    # A short launch can retire before its selected callback makes a query.
    # These small fixtures cannot wrap the ring. Every produced point must arrive.
    assert len(samples) == produced <= queries, (sequence, decisions[sequence], len(samples))
    if not reason:
        assert raw["soc_frequency"]["period_ns"] == 1_000_000
    if queries:
        assert samples, f"No valid AI Core frequency from {queries} queries in execution {sequence}"
    else:
        assert reason in {"", "no_verified_idle_core", "no_dropped_callback", "no_ring"}, (sequence, reason)


def check_frequency_trace(raw, trace):
    events = trace["traceEvents"]
    assert all(event["ph"] in ("M", "X", "C") for event in events)
    counters = [event for event in events if event["ph"] == "C"]
    origin = trace["metadata"]["device_origin_cycles"]
    hz = raw["metadata"]["clock_freq_hz"]
    samples = raw.get("soc_frequency", {}).get("aicore_mhz", [])
    assert [(e["cat"], e["name"], e["ts"], e["args"]) for e in counters] == [
        ("frequency", "AI Core", (cycle - origin) * 1_000_000 / hz, {"MHz": mhz})
        for cycle, mhz in samples
        if cycle >= origin
    ]
