# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Place lightweight chip execution envelopes using saved Host brackets."""

import math
from collections import defaultdict
from typing import Any

from . import containment
from .strace_timing import _PIPELINE_IDENTITY_FIELDS, _parsed_attrs

CHIP_CLOCK_FIELDS = {"dev_id", "dev_start_cycle", "dev_end_cycle", "dev_cnt_hz"}


CLOCK_SAMPLE = "chip.clock_sample"
CORE_WALL = "chip.run.runner_run.aicore_wall"
WALL_ENTRY = containment.DEVICE_WALL_SPAN + ".entry"
WALL_EXIT = containment.DEVICE_WALL_SPAN + ".exit"


def _observations(spans):
    """Only exact record/consume pairs can tighten the device placement bound."""
    marks = defaultdict(lambda: defaultdict(list))
    for span in spans:
        if span.is_device or span.name not in ("chip.run.proof.record", "chip.run.proof.consume"):
            continue
        attrs = _parsed_attrs(span)
        name = span.name.rsplit(".", 1)[-1]
        if name == "consume" and (attrs.get("owner"), attrs.get("c"), attrs.get("rc")) != (1, 1, 0):
            continue
        key = span.pid, attrs.get("disp"), attrs.get("slot"), attrs.get("gen")
        marks[key][name, attrs.get("role")].append((span, attrs))
    return marks


def _event_observation(markers, invocation):
    consumed = []
    for role in (0, 1):
        records = markers["record", role]
        consumes = markers["consume", role]
        if len(records) != 1 or len(consumes) != 1:
            return None
        issued, source = records[0]
        observed, result = consumes[0]
        if issued.inv != invocation or issued.ts > observed.ts:
            return None
        if any(not source.get(key) or source[key] != result.get(key) for key in ("f", "e")):
            return None
        consumed.append(observed)
    return consumed


def _clock_samples(spans):
    samples = defaultdict(list)
    for span in spans:
        if span.name == CLOCK_SAMPLE and not span.is_device:
            attrs = _parsed_attrs(span)
            samples[span.pid, attrs.get("dev_id")].append(attrs)
    return samples


def _clock_bounds(samples, lower, upper, anchor_ns):
    """Bracket an absolute counter reading with the corresponding Host record/query."""
    if not samples:
        return lower, upper, "unavailable"
    if len(samples) != 4 or {(a.get("phase"), a.get("sample")) for a in samples} != {(0, 0), (0, 1), (1, 0), (1, 1)}:
        return lower, upper, "incomplete"
    lo, hi = lower, upper
    for attrs in samples:
        before, after, stamp = (attrs.get(k) for k in ("before_ns", "after_ns", "device_us"))
        if not all(type(x) is int for x in (before, after, stamp)) or before > after or stamp <= 0:
            return lower, upper, "invalid"
        # The timestamp is in whole microseconds. Allow either rounding direction.
        delta = anchor_ns - stamp * 1000
        lo, hi = max(lo, before + delta - 1000), min(hi, after + delta + 1000)
    if hi < lo:
        return lower, upper, "inconsistent"
    return lo, hi, "calibrated"


def _core_interval(span, frequency):
    if span is None or not span.is_device:
        return None
    attrs = _parsed_attrs(span)
    start, end, hz = (attrs.get("aicore_" + field) for field in ("start_cycle", "end_cycle", "cnt_hz"))
    if type(start) is not int or type(end) is not int or type(hz) is not int:
        return None
    if hz != frequency or start <= 0 or end <= start or span.dur <= 0:
        return None
    if abs(containment._cycles_to_ns(end - start, hz) - span.dur) > math.ceil(containment._cycles_to_ns(1, hz)):
        return None
    return start, end, span.dur


def _wall_phases(wall, phases):
    """Keep only measured edges of this RunWall. Leave contradictory records unplaced."""
    if wall.ts != 0 or len({s.name for s in phases}) != len(phases):
        return ()
    valid = [
        s
        for s in phases
        if (s.tid, s.hid) == (wall.tid, wall.hid)
        and 0 < s.dur < wall.dur
        and s.ts == (0 if s.name == WALL_ENTRY else wall.dur - s.dur)
    ]
    return valid if sum(s.dur for s in valid) <= wall.dur else ()


def _append_wall_phases(events, row):
    """Nest measured edges under the RunWall just placed on the serial AICPU track."""
    parent = events[-1]
    track = parent["args"]
    track["hi"] = f"RunWall/{track['host_invocation']}"
    for phase in row["phases"]:
        events.append(
            dict(
                parent,
                cat="host_device_phase",
                name=phase.name,
                ts=parent["ts"] + phase.ts / 1000,
                dur=phase.dur / 1000,
                args=dict(
                    row["identity"],
                    device_id=row["device_id"],
                    ht=track["ht"],
                    hs=track["hs"],
                    hp=track["hi"],
                    device_ts_ns=phase.ts,
                    time_kind=track["time_kind"],
                ),
            )
        )


def chip_execution_events(spans, invocations, *, origin_ns) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preserve same-chip counter spacing within the common Host placement bounds."""
    samples = _clock_samples(spans)
    markers = _observations(spans)
    selected = defaultdict(dict)
    phases = defaultdict(list)
    for span in spans:
        key = span.pid, span.inv
        if key not in invocations:
            continue
        if span.name in (WALL_ENTRY, WALL_EXIT) and span.is_device:
            phases[key].append(span)
            continue
        if span.name not in {
            containment.RUN_SPAN,
            containment.RUNNER_SPAN,
            containment.DEVICE_WALL_SPAN,
            containment.AICPU_LAUNCH_SPAN,
            CORE_WALL,
        }:
            continue
        if span.name in selected[key]:
            raise ValueError("duplicate invocation timing marker")
        selected[key][span.name] = span
    by_device = defaultdict(list)
    for key in sorted(invocations):
        group = selected[key]
        core = group.pop(CORE_WALL, None)
        if len(group) != 4:
            raise ValueError("selected invocation lacks lightweight chip timing")
        root = group[containment.RUN_SPAN]
        runner = group[containment.RUNNER_SPAN]
        wall = group[containment.DEVICE_WALL_SPAN]
        identity = _parsed_attrs(root)
        attrs = _parsed_attrs(wall)
        if not wall.is_device or not all(type(identity.get(k)) is int for k in _PIPELINE_IDENTITY_FIELDS):
            raise ValueError("chip envelope lacks native identity or device clock")
        if not all(type(attrs.get(k)) is int for k in CHIP_CLOCK_FIELDS):
            raise ValueError("chip envelope lacks absolute cycle boundaries")
        first, last, frequency = attrs["dev_start_cycle"], attrs["dev_end_cycle"], attrs["dev_cnt_hz"]
        if frequency <= 0 or last <= first or wall.dur <= 0:
            raise ValueError("chip cycle interval is invalid")
        duration = containment._cycles_to_ns(last - first, frequency)
        if abs(duration - wall.dur) > math.ceil(containment._cycles_to_ns(1, frequency)):
            raise ValueError("chip duration contradicts cycle interval")
        if root.is_device or runner.is_device:
            raise ValueError("chip envelopes require Host-clock enclosing spans")
        host = containment.host_windows(group.values())[0]
        placement = containment.place(host)
        proof = root.pid, identity["dispatch_id"], identity["slot_id"], identity["generation"]
        observed = _event_observation(markers[proof], root.inv)
        by_device[attrs["dev_id"]].append(
            dict(
                identity=dict(
                    os_pid=root.pid, host_invocation=root.inv, **{k: identity[k] for k in _PIPELINE_IDENTITY_FIELDS}
                ),
                start_cycle=first,
                end_cycle=last,
                frequency=frequency,
                device_id=attrs["dev_id"],
                duration_ns=wall.dur,
                phases=_wall_phases(wall, phases[key]),
                placement=placement,
                core=_core_interval(core, frequency),
                cpu_observed=observed[1].ts if observed else None,
                core_observed=observed[0].ts if observed else None,
            )
        )
    if not by_device:
        raise ValueError("no selected chip invocations")
    events, devices = [], []
    for device, rows in sorted(by_device.items()):
        workers = {r["identity"]["os_pid"] for r in rows}
        readings = [a for pid in workers for a in samples[pid, device]]
        intervals, placement = _place_device(rows, origin_ns, readings)
        events.extend(intervals)
        devices.append(placement)
    return events, {"devices": devices}


def _place_device(rows, origin_ns, samples):
    """Both streams share one clock on a chip. Never combine clocks across chips."""
    if len({r["frequency"] for r in rows}) != 1:
        raise ValueError("inconsistent counter frequency on one chip")
    rows.sort(key=lambda r: r["start_cycle"])
    anchor = rows[0]["start_cycle"]
    frequency = rows[0]["frequency"]

    def relative(tick):
        return containment._cycles_to_ns(tick - anchor, frequency)

    lower = math.ceil(max(r["placement"].place_lo_ns - relative(r["start_cycle"]) for r in rows))
    upper = math.floor(min(r["placement"].place_hi_ns - relative(r["start_cycle"]) for r in rows))
    if upper < lower:
        raise ValueError("chip intervals have no common Host clock placement")
    for row in rows:
        if row["cpu_observed"] is not None:
            upper = min(upper, math.floor(row["cpu_observed"] - relative(row["end_cycle"])))
        if row["core"]:
            start, end, _ = row["core"]
            lower = max(lower, math.ceil(row["placement"].place_lo_ns - relative(start)))
            if row["core_observed"] is not None:
                upper = min(upper, math.floor(row["core_observed"] - relative(end)))
    if upper < lower:
        raise ValueError("stream observation contradicts common Host clock bounds")
    # Keep absolute cycles integral even on a machine with a long uptime.
    anchor_ns = (anchor * 1_000_000_000 + frequency // 2) // frequency
    lower, upper, status = _clock_bounds(samples, lower, upper, anchor_ns)
    calibrated = status == "calibrated"
    center = (lower + upper) // 2 if calibrated else lower
    clock = dict(
        calibration_status=status,
        clock_sample_count=len(samples),
        placement_uncertainty_ns=upper - lower,
        placement_error_bound_ns=max(center - lower, upper - center),
        placement_method="four clock samples and stream bounds, midpoint" if calibrated else "stream bounds, earliest",
    )
    events, instances = [], []
    previous = {}
    for row in rows:
        identity = row["identity"]
        item = dict(identity, device_id=row["device_id"], counter_frequency_hz=frequency, **clock)
        for kind, interval in (
            ("device", (row["start_cycle"], row["end_cycle"], row["duration_ns"])),
            ("aicore", row["core"]),
        ):
            if not interval:
                continue
            start, end, duration = interval
            gap = containment._cycles_to_ns(start - previous[kind], frequency) if kind in previous else None
            previous[kind] = end
            bounds = (
                {"start_cycle": start, "end_cycle": end}
                if kind == "device"
                else {
                    "aicore_start_cycle": start,
                    "aicore_end_cycle": end,
                }
            )
            item.update(bounds, **{f"{kind}_wall_ns": duration, f"previous_{kind}_gap_ns": gap})
            events.append(
                dict(
                    ph="X",
                    pid=identity["os_pid"],
                    tid=0,
                    cat=f"host_{kind}_execution",
                    name=f"chip.run.runner_run.{kind}_wall",
                    ts=(center - origin_ns + relative(start)) / 1000,
                    dur=duration / 1000,
                    args=dict(
                        item,
                        ht=("AICPU" if kind == "device" else "AICore") + f"_Stream_/_device_{row['device_id']}",
                        hs=1,
                        time_kind="measured chip duration with bounded Host placement",
                    ),
                )
            )
            if kind == "device" and row["phases"]:
                _append_wall_phases(events, row)
        instances.append(item)
    return events, dict(
        device_id=rows[0]["device_id"],
        counter_frequency_hz=frequency,
        host_anchor_min_ns=lower,
        host_anchor_max_ns=upper,
        host_anchor_ns=center,
        instances=instances,
        **clock,
    )
