# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check MLA numerical outputs and branch dependencies on one WSE Device."""

import json
from graphlib import TopologicalSorter
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.mla_prolog import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_cache.test_window_cache import check_window_sums
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _check_branches(trace, *, compensated):
    graphs = list(trace.rglob("deps.json"))
    assert len(graphs) == 1
    for path in graphs:
        graph = json.loads(path.read_text())
        kernels = {str(t["task_id"]): t["kernel_ids"][0] for t in graph["tasks"]}
        query = 137 if compensated else 17
        assert len(kernels) == 10 and set(kernels.values()) == {201, 229, 1, 14, 226, query, 216, 18, 20, 221}
        ids = {kernel: task for task, kernel in kernels.items()}
        check_window_sums(graph, ids[18], ids[20], 8)
        parents = {kernel: set() for kernel in kernels.values()}
        for edge in graph["edges"]:
            parents[kernels[str(edge["succ"])]].add(kernels[str(edge["pred"])])
        ancestors = {}
        for kernel in TopologicalSorter(parents).static_order():
            ancestors[kernel] = set(parents[kernel])
            for parent in parents[kernel]:
                ancestors[kernel].update(ancestors[parent])
        for chain in ((201, 1, 14, 226, query, 216), (201, 229, 18, 20, 221)):
            for source, target in zip(chain[:-1], chain[1:], strict=True):
                assert source in ancestors[target], (path, source, target)
                assert any(
                    edge["source"] == "tensormap"
                    and kernels[str(edge["pred"])] == source
                    and kernels[str(edge["succ"])] == target
                    for edge in graph["edges"]
                ), (path, source, target)
        for source, target, count, size in ((query, 216, 64, 8192), (20, 221, 32, 136)):
            records = [
                e for e in graph["edges"] if kernels[str(e["pred"])] == source and kernels[str(e["succ"])] == target
            ]
            assert len(records) == len({e["tensor_id"] for e in records}) == count
            for edge in records:
                assert edge["source"] == "tensormap" and edge["consumer_dtype"] == "UINT8"
                assert edge["producer_shape"] == edge["consumer_shape"] == [size]
                assert edge["producer_start_offset"] == edge["consumer_start_offset"]
        assert 229 not in ancestors[1] and 1 not in ancestors[229], path
        # The full-die gathers reuse Cores from both branches.
        for q in (1, 14, 226, query, 216):
            for kv in (18, 20, 221):
                assert q not in ancestors[kv] and kv not in ancestors[q], (path, q, kv)


@pytest.mark.parametrize("case", golden.CASES)
def test_mla_prolog(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        placement = {}
        if case == "swapped_cores":
            qa_cores = [list(range(20)) for _ in range(4)]
            kv_cores = [list(range(20, 30)) for _ in range(4)]
            qa_cores[0][0], qa_cores[0][12] = qa_cores[0][12], qa_cores[0][0]
            kv_cores[0][0], kv_cores[0][7] = kv_cores[0][7], kv_cores[0][0]
            placement.update(qa_cores=qa_cores, kv_cores=kv_cores)
        binding = program.deploy(worker, inputs, **placement)
        if case == "swapped_cores":
            for field in ("MLA.qr", "MLA.hidden", "QKV.query", "compact", "Window"):
                endpoints = binding["roots"][field]
                wrong = (endpoints[1], endpoints[0], *endpoints[2:])
                with patch.dict(binding["roots"], {field: wrong}), pytest.raises(ValueError, match="receiver at slot"):
                    program.validate_receivers(binding)
        entry = program.register(worker, program.build(binding, build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        actual = _observe(worker, entry, binding, config)
        with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs again during replay")):
            replayed = _observe(worker, entry, binding, config)
        _same_outputs(actual, replayed)
        errors, checked = golden.check_precision(case, actual)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for core in calendar["cores"] for job in core} == set(range(10))
        assert sum(bool(core) for core in calendar["cores"]) == 120
        _check_branches(tmp_path / "capture", compensated=inputs["compensated_wq_b"])
        binding["batch"].close()
        entry.unregister()


def _observe(worker, entry, binding, config=None):
    run = program.launch(worker, entry, binding, config)
    binding["batch"].wait(run, timeout=300)
    endpoints = program.output_bindings(binding)
    return {
        name: {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in endpoints[name].items()}
        for name, (_, shape, dtype) in golden.OUTPUTS.items()
    }


def _same_outputs(first, second):
    assert first.keys() == second.keys()
    for name, owners in first.items():
        assert owners.keys() == second[name].keys()
        for rank, value in owners.items():
            assert value.tobytes() == second[name][rank].tobytes(), (name, rank)


def test_fixed_compact_receivers(tmp_path, monkeypatch, st_platform, st_device_ids):
    """K134 moves to core 113. The fixed K216 and K221 receivers stay on their original cores."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs("compensated_component_chain")
    query = ((0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17),) * 4
    kv = ((21, 22, 24, 25, 27, 28, 26, 29, 20, 23),) * 4
    receivers = [30 * region + j for region in range(4) for j in range(30) if j % 3 != 2]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for remapped in (False, True):
            request = dict(inputs, rotation_bytes=remapped)
            with SramBinding(worker) as batch:
                front = program.bind_mla_fields(batch, request, query, kv)
            try:
                compact = front["roots"]["compact"]
                assert [ep.core for ep in compact] == receivers == [ep.core for ep in front["window"]]
                shape, dtype = (32768,), DataType.UINT8
                for index, ep in enumerate(compact, 80):
                    assert ep.nbytes == 32768 and ep.address.base % 64 == 0
                    assert front["args"].tag(index) == TensorArgType.OUTPUT_EXISTING
                    assert front["args"].tensor(index) == ep.tensor(shapes=shape, dtype=dtype)
            finally:
                batch.close()
