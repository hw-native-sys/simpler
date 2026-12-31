# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check each compressor's actual K writeback and the subsequent cache readers."""

import uuid
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import index_keys
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id, region_owner
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_cache_writeback.runner import compare
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback import application as c2
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback.runner import _read_binding
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback.verification import check_dispatch
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    ("case", "placement"),
    [(case, "default") for case in c2.cases]
    + [
        ("scan_top512", "swap"),
        ("scan_top512", "scatter"),
        ("cross_page_two_batches", "scatter"),
        ("cross_page_two_batches", "scatter_gap"),
        ("single_page", "remapped_replicas"),
    ],
)
def test_whole_case(case, placement, tmp_path, st_platform, st_device_ids, monkeypatch):
    if case == "delayed_index_writer":
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        built = program.build(build_dir=tmp_path)
        config = CallConfig()
        config.enable_dep_gen = True
        capture = tmp_path / "capture"
        config.output_prefix = str(capture)
        scope, members = list(range(CORES)), None
        if placement == "swap":
            scope[:2] = [1, 0]
        if placement in ("scatter", "scatter_gap"):
            scope[:] = [region_owner(child, (29 - 7 * core + child) % 30) for child in range(4) for core in range(30)]
            members = tuple(range(8))
        if placement == "remapped_replicas":
            for first, second in ((114, 115), (0, 1), (2, 34)):
                scope[first], scope[second] = scope[second], scope[first]

        def run(inputs):
            with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
                outputs, plan, scan = c2.deploy(
                    worker,
                    inputs,
                    built=built,
                    device_ids=tuple(st_device_ids),
                    scope_owners=tuple(scope),
                    k_members=members,
                    config=config,
                )
            try:
                submit.assert_called_once()
                for key in plan.keys:
                    assert key.arguments.scalar(7) == inputs.get("publish_delay_iters", 0)
                graph = check_dispatch(capture, plan)
                if placement != "default":
                    _check_placement(plan, scan, scope, placement, graph)
                return {name: _read_binding(worker, name, field) for name, field in outputs.items()}
            finally:
                plan.batch.close()

        if case == "cross_page_two_batches" and placement in ("scatter", "scatter_gap"):
            _check_two_batch_scan(run, gap=placement == "scatter_gap")
        else:
            c2.example(case, run, compare)


def _check_two_batch_scan(run, *, gap):
    # At 251, observing the last eight-row tile reaches the second batch.
    # At 505, the last tile ends before it and the second batch is in a physical page gap.
    inputs = c2.golden.make_inputs("cross_page_two_batches")
    inputs["query"] = c2.golden.make_inputs("delayed_index_writer")["query"]
    if gap:
        for i, batch in enumerate(inputs["batches"]):
            batch["start"] = 505 + 8 * i
        inputs["keys"], inputs["scales"] = index_keys(41083, 252, {"index_ratio": 2})
    actual = run(inputs)
    expected = c2.golden.reference(inputs)
    for name, value in expected.items():
        compare(actual[name], value, exact=True)
    roots = [members[0] for members in c2.LI_GROUPS]
    errors, count = c2.golden.check_retrieval(
        dict(
            start=inputs["batches"][0]["start"],
            query_codes=expected["scan_q"][roots, 0],
            scan_weights=expected["scan_weights"][roots, 0],
            history=(inputs["split"],),
            read_only_cache={name: expected[name][0] for name in ("split_k", "split_s")},
            observe_scores=True,
        ),
        {name: actual[name] for name in ("selected_positions", "scan_scores")},
        2,
        False,
        check_attention=False,
        ordered=True,
        cutoff_last=True,
    )
    assert count and not errors, errors


def _check_placement(plan, scan, scope, placement, graph):
    kernels = {kernel for task in graph["tasks"] for kernel in task["kernel_ids"]}
    assert 132 in kernels and (62 in kernels) == (placement != "swap")
    for stage, write in zip(plan.keys, plan.writes, strict=True):
        assert sum(ep.nbytes for row in write.targets for ep in row) == 8 * stage.rows * 136
        owners = range(8) if scan is not None else c2.CACHE_OWNERS
        assert {e.core for e in write.targets[0]} == {physical_core_id(scope[i]) for i in owners}
        if placement == "swap":
            assert stage.targets == write.targets and write.arguments is None
        else:
            assert not stage.targets and write.arguments is not None
    if scan is not None:
        assert scan["retrieval"]["actual_cache_endpoints"] == 2 * CORES
