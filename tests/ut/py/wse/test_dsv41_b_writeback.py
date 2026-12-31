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
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k.program import initial_segments


class _Graph(TypedDict):
    runtime: str
    tasks: list[dict[str, object]]
    edges: list[dict[str, object]]


def _record(size):
    return dict(
        tensor_id="record",
        consumer_dtype="UINT8",
        consumer_shape=[size],
        producer_shape=[size],
        consumer_strides=[1],
        producer_strides=[1],
        consumer_start_offset="64",
        producer_start_offset="64",
    )


def _chain(kernels, blocks) -> _Graph:
    tasks: list[dict[str, object]] = [
        dict(task_id=str(2**60 + i), kernel_ids=[-1, k, -1], block_num=n)
        for i, (k, n) in enumerate(zip(kernels, blocks, strict=True))
    ]
    edges: list[dict[str, object]] = []
    for i, k in enumerate(kernels):
        if k == 62:
            edges.append(
                dict(
                    pred=str(2**60 + i - 1),
                    succ=str(2**60 + i),
                    source="tensormap",
                    **_record(544 if kernels[0] == 60 else 272),
                )
            )
    return _Graph(runtime="host_build_graph", tasks=list(reversed(tasks)), edges=edges)


def _prefixes(compressor, key) -> list[dict[str, object]]:
    return [
        dict(
            pred=str(2**60),
            succ=str(2**60 + key),
            source="tensormap",
            tensor_id=str(8 * key + rank),
            producer_shape=[8 if compressor == 60 else 4, 64],
            consumer_shape=[128, 64],
            producer_start_offset="0",
            consumer_start_offset="0",
        )
        for rank in range(8)
    ]


@pytest.mark.parametrize("child", (0, 1, 2, 3))
@pytest.mark.parametrize("compressor", (60, 61))
def test_cross_page_batches_require_their_own_writers(child, compressor):
    parameters = dict(child=child, compression=compressor, batches=2, scan=None, distributed=True)
    graph = _chain([compressor, 132, 62, 132, 62], [80, 8, 120, 8, 120])
    graph["edges"] = graph["edges"] + _prefixes(compressor, 1) + _prefixes(compressor, 3)
    if child:
        with pytest.raises(AssertionError):
            assert_cache_graph(graph, **parameters)
        return
    result = assert_cache_graph(graph, **parameters)
    assert result[str(2**60)] == (compressor, 80)
    assert result[str(2**60 + 4)] == (62, 120)
    for i in range(len(graph["edges"])):
        broken = dict(graph, edges=[e for j, e in enumerate(graph["edges"]) if j != i])
        with pytest.raises(AssertionError, match="dependency"):
            assert_cache_graph(broken, **parameters)
    unwanted = dict(pred=str(2**60 + 2), succ=str(2**60 + 3), source="explicit")
    with pytest.raises(AssertionError, match="cross-batch"):
        assert_cache_graph(dict(graph, edges=[*graph["edges"], unwanted]), **parameters)
    first, second = graph["edges"][:2]
    first["succ"], second["succ"] = second["succ"], first["succ"]
    with pytest.raises(AssertionError):
        assert_cache_graph(graph, **parameters)


@pytest.mark.parametrize("fault", ["extra_writer", "duplicate", "cycle", "missing_owner"])
def test_reject_wrong_midpoint_graph(fault):
    graph = _chain([132, 62], [8, 120])
    parameters = dict(child=0, compression=None, batches=1, scan=None, distributed=True)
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


def _scan(first):
    return SimpleNamespace(
        inputs={"start": 2 * first, "history": ((0, 1),)},
        frames={0: SimpleNamespace(fragment=SimpleNamespace(first=0, rows=128))},
        cache_sources={0: (SimpleNamespace(base=0), None)},
    )


@pytest.mark.parametrize("distributed", [True, False])
def test_scan_requires_both_projection_and_cache_completion(distributed):
    kernels, blocks = ([61, 132, 62], [80, 8, 120]) if distributed else ([61, 132], [80, 8])
    graph = _chain([*kernels, 131, 130, 130, 138], [*blocks, 80, 64, 120, 120])
    w = len(kernels)
    graph["edges"].extend(_prefixes(61, 1))
    for a, b in ((w - 1, w + 3), (w, w + 2), (w + 1, w + 2), (w + 2, w + 3)):
        graph["edges"].append(dict(pred=str(2**60 + a), succ=str(2**60 + b), source="tensormap"))
    parameters = dict(child=0, compression=61, batches=1, scan=_scan(125), distributed=distributed)
    assert_cache_graph(graph, **parameters)
    for i in range(len(graph["edges"])):
        broken = dict(graph, edges=[e for j, e in enumerate(graph["edges"]) if j != i])
        with pytest.raises(AssertionError):
            assert_cache_graph(broken, **parameters)
    if distributed:
        for fault in ([graph["edges"][0]] * 2, [dict(graph["edges"][0], consumer_start_offset="1")]):
            with pytest.raises(AssertionError):
                assert_cache_graph(dict(graph, edges=[*fault, *graph["edges"][1:]]), **parameters)
    with pytest.raises(AssertionError, match="incorrect cache roles"):
        assert_cache_graph(graph, **dict(parameters, distributed=not distributed))
    graph["edges"].append(dict(pred=str(2**60 + 1), succ=str(2**60 + w), source="explicit"))
    with pytest.raises(AssertionError, match="unexpected ancestor path"):
        assert_cache_graph(graph, **parameters)


def _two_batch_scan():
    graph = _chain([61, 132, 62, 132, 62, 131, 130, 130, 138], [80, 8, 120, 8, 120, 80, 64, 120, 120])
    edges = graph["edges"] + _prefixes(61, 1) + _prefixes(61, 3)
    for a, b in ((2, 8), (5, 7), (6, 7), (7, 8)):
        edges.append(dict(pred=str(2**60 + a), succ=str(2**60 + b), source="tensormap"))
    return graph, edges


@pytest.mark.parametrize("first", [124, 125])
def test_scan_requires_only_the_batches_in_the_final_tile(first):
    graph, edges = _two_batch_scan()
    read: dict[str, object] = dict(
        pred=str(2**60 + 4),
        succ=str(2**60 + 8),
        source="tensormap",
        producer_start_offset="0",
        producer_shape=[128],
        consumer_start_offset="0",
        consumer_shape=[128],
    )
    extra: dict[str, object] = dict(read, source="explicit")
    params = dict(child=0, compression=61, batches=2, scan=_scan(first), distributed=True)
    graph["edges"] = [*edges, read] if first == 125 else edges
    assert_cache_graph(graph, **params)
    for replacement in ([extra], [read, extra], [] if first == 125 else [read]):
        graph["edges"] = [*edges, *replacement]
        with pytest.raises(AssertionError):
            assert_cache_graph(graph, **params)


def test_scan_gap_requires_exact_views():
    graph, edges = _two_batch_scan()
    endpoints: dict[str, object] = dict(pred=str(2**60 + 4), succ=str(2**60 + 8))
    reads: list[dict[str, object]] = [
        dict(
            endpoints,
            source="tensormap",
            producer_start_offset=str(first * width),
            producer_shape=[2 * width],
            consumer_start_offset="0",
            consumer_shape=[384 * width],
        )
        for first in (128, 130)
        for width in (4, 64)
    ]
    scan = _scan(252)
    scan.inputs["history"] = ((0, 2, 1),)
    scan.frames[0].fragment.rows = 256
    params = dict(child=0, compression=61, batches=2, scan=scan, distributed=True)
    graph["edges"] = [*edges, *reads]
    assert_cache_graph(graph, **params)
    for bad in ([], reads[:-1], [*reads, reads[0]], [*reads, dict(endpoints, source="explicit")]):
        graph["edges"] = [*edges, *bad]
        with pytest.raises(AssertionError):
            assert_cache_graph(graph, **params)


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
