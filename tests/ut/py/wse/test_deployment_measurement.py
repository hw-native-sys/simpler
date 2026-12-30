# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check byte accounting independently of placement policy."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import (
    Segment,
    classify_uploads,
    reconcile,
)


def test_split_and_packed_uploads_compare_actual_subinterval_bytes():
    def record(at, data):
        return Segment(data, op="h2d", memory="sram", core="0/6", offset=at, nbytes=len(data), worker=1, owner="frame")

    regions = {"0/6": [(8, 4, "metadata"), (12, 8, "padding")]}
    expected = [record(8, b"abcd"), record(12, b"01234567")]
    split = [record(8, b"ab"), record(10, b"cd012"), record(15, b"34567")]
    result = reconcile(split, regions, expected, [], expected_writes=[])
    assert result["calls"] == {"packed": 1, "metadata": 1, "padding": 1}
    assert result["nbytes"] == {"metadata": 4, "padding": 8}
    assert reconcile([record(8, b"abcd01234567")], regions, expected, [], expected_writes=[])["calls"] == {"packed": 1}
    split[1] = record(10, b"cd011")
    with pytest.raises(ValueError, match="static bytes changed"):
        reconcile(split, regions, expected, [], expected_writes=[])


@pytest.mark.parametrize("change", ["drop", "duplicate", "core", "owner", "batch", "size"])
def test_runtime_declarations_need_exact_allocation_and_multiplicity(change):
    writes = [dict(core="0/6", worker=1, batch=3, owner="frame", offset=16, nbytes=128)]
    assert reconcile([], {}, [], writes, expected_writes=writes)["calls"] == {}
    if change == "drop":
        altered = []
    elif change == "duplicate":
        altered = writes * 2
    else:
        updates = {
            "core": ("core", "0/30"),
            "owner": ("owner", "other"),
            "batch": ("batch", 4),
            "size": ("nbytes", 129),
        }
        name, value = updates[change]
        altered = [dict(writes[0], **{name: value})]
    with pytest.raises(ValueError, match="runtime write declaration differs"):
        reconcile([], {}, [], altered, expected_writes=writes)


def test_split_copy_at_field_boundary():
    events = [dict(op="h2d", memory="sram", core="3/8", offset=16, nbytes=80), dict(op="submit")]
    regions = {"3/8": [(64, 48, "weights"), (0, 64, "input")]}
    assert classify_uploads(events, regions) == {"calls": {"packed": 1}, "nbytes": {"input": 48, "weights": 32}}


@pytest.mark.parametrize("second", [63, 65])
def test_gap_or_overlap(second):
    with pytest.raises(ValueError, match="overlap or gap"):
        classify_uploads(
            [dict(op="h2d", memory="sram", core="0/7", offset=0, nbytes=128)],
            {"0/7": [(0, 64, "input"), (second, 65, "weights")]},
        )


@pytest.mark.parametrize("fault", ["duplicate", "missing", "owner", "digest", "runtime", "shifted"])
def test_static_bytes_are_consumed_once_per_allocation(fault):
    starts = [8256 + i * 16384 for i in range(4)]
    regions = {"0/6": [(x, 8192, "padding") for x in starts]}
    stable = [dict(core="0/6", offset=x, nbytes=8192, worker=1, owner="g1", sha256="zeros") for x in starts]
    events = [dict(row, op="h2d", memory="sram") for row in stable]
    writes = [dict(core="0/6", offset=64, nbytes=8192, owner="g1", worker=1, batch=3)]
    declared = [writes[0].copy()]
    assert reconcile(events, regions, stable, writes, expected_writes=declared)["nbytes"] == {"padding": 32768}
    diagnostic = {
        "duplicate": "duplicate",
        "missing": "incomplete",
        "owner": "generation",
        "digest": "changed",
        "runtime": "overlaps static",
        "shifted": "overlap or gap",
    }
    if fault == "duplicate":
        events[1] = events[0]
    elif fault == "missing":
        events.pop()
    elif fault == "owner":
        events[0]["owner"] = "g2"
    elif fault == "digest":
        events[1]["sha256"] = "other"
    elif fault == "runtime":
        writes[0]["nbytes"] += 1
    else:
        events[0]["offset"] -= 1
    with pytest.raises(ValueError, match=diagnostic[fault]):
        reconcile(events, regions, stable, writes, expected_writes=declared)
