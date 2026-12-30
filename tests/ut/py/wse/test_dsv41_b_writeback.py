# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cache writeback graph and immutable-row checks shared with the real WSE runners."""

from types import SimpleNamespace
from typing import TypedDict

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback.verification import assert_cache_graph
from tests.st.wse.host_build_graph.dsv41.operators.k.program import initial_segments


class _Graph(TypedDict):
    runtime: str
    tasks: list[dict[str, object]]
    edges: list[dict[str, str]]


def _chain(kernels, blocks) -> _Graph:
    tasks: list[dict[str, object]] = [
        dict(task_id=str(2**60 + i), kernel_ids=[-1, k, -1], block_num=n)
        for i, (k, n) in enumerate(zip(kernels, blocks, strict=True))
    ]
    edges = [
        dict(pred=str(u["task_id"]), succ=str(v["task_id"]), source="explicit")
        for u, v in zip(tasks[:-1], tasks[1:], strict=True)
    ]
    return _Graph(runtime="host_build_graph", tasks=list(reversed(tasks)), edges=edges)


@pytest.mark.parametrize("child", (0, 1, 2, 3))
@pytest.mark.parametrize("compressor", (60, 61))
def test_cross_page_probe_acknowledges_both_batches(child, compressor):
    parameters = dict(child=child, compression=compressor, batches=2, scan=False)
    graph = _chain([compressor, 132, 62, 132, 62], [80, 8, 120, 8, 120])
    if child:
        with pytest.raises(AssertionError):
            assert_cache_graph(graph, **parameters)
        return
    result = assert_cache_graph(graph, **parameters)
    assert result[str(2**60)] == (compressor, 80)
    assert result[str(2**60 + 4)] == (62, 120)
    edge = graph["edges"][2]
    edge["source"] = "automatic"
    with pytest.raises(AssertionError, match="missing explicit"):
        assert_cache_graph(graph, **parameters)


@pytest.mark.parametrize("fault", ["extra_writer", "duplicate", "cycle", "missing_owner"])
def test_reject_wrong_midpoint_graph(fault):
    graph = _chain([132, 62], [8, 120])
    parameters = dict(child=0, compression=None, batches=1, scan=False)
    assert_cache_graph(graph, **parameters)
    if fault == "extra_writer":
        graph["tasks"].append(dict(task_id="other", kernel_ids=[132], block_num=8))
        error = "incorrect cache roles"
    elif fault == "duplicate":
        graph["tasks"].append(dict(graph["tasks"][0]))
        error = "duplicate task"
    elif fault == "cycle":
        graph["edges"].append(dict(pred=str(2**60 + 1), succ=str(2**60), source="explicit"))
        error = "cycle"
    else:
        graph["tasks"][0]["block_num"] = 119
        error = "incorrect cache roles"
    with pytest.raises(AssertionError, match=error):
        assert_cache_graph(graph, **parameters)


def test_scan_requires_both_projection_and_cache_completion():
    graph = _chain([61, 132, 62, 131, 130, 130, 138], [80, 8, 120, 80, 64, 120, 120])
    graph["edges"].append(dict(pred=str(2**60 + 2), succ=str(2**60 + 6), source="explicit"))
    parameters = dict(child=0, compression=61, batches=1, scan=True)
    assert_cache_graph(graph, **parameters)
    graph["edges"].pop()
    with pytest.raises(AssertionError, match="missing cache and projection join"):
        assert_cache_graph(graph, **parameters)


class Address:
    def __init__(self, base):
        self.base = base

    def __add__(self, offset):
        return Address(self.base + offset)


def _field(address, nbytes, *, child=1):
    return SimpleNamespace(child=child, core=15, address=Address(address), nbytes=nbytes)


def test_initial_image_excludes_exact_runtime_spans():
    page = _field(1024, 24)
    plan = SimpleNamespace(copies=((page.address, bytes(range(24)), page),))
    targets = ((_field(1040, 4), _field(1026, 8)), (_field(1034, 2), _field(1040, 4, child=2)))
    kept = [(addr.base, list(data)) for addr, data, _ in initial_segments(plan, targets)]
    assert kept == [(1024, [0, 1]), (1036, [12, 13, 14, 15]), (1044, [20, 21, 22, 23])]
    for bad in (_field(1033, 2), _field(1047, 2)):
        with pytest.raises(ValueError, match="overlap or exceed"):
            tuple(initial_segments(plan, (*targets, (bad,))))
