# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run all eight Retrieval tokens on one standard WSE Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.c1_retrieval import golden as c1
from tests.st.wse.host_build_graph.dsv41.cases.c2_retrieval import golden as c2
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_registration
from tests.st.wse.host_build_graph.dsv41.common.topology import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.single_device import deploy_device
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import build_device_program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def check_calendar(path, cores):
    calendar = json.loads(path.read_text())
    assert calendar["waits"] == [[]]
    groups = calendar["groups"]
    assert sorted(group["group_id"] for group in groups) == list(range(32))
    slots = [set() for _ in range(4)]
    for group in groups:
        region = group["group_id"] // 8
        assert (group["task"], group["scope"], group["region"]) == (0, "local", region)
        assert 0 <= group["slot"] < 16
        slots[region].add(group["slot"])
    assert all(len(used) == 8 for used in slots)
    expected = [[] for _ in range(144)]
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            expected[cores[owner]].append((0, 15 * token + stripe))
    assert "pes" not in calendar
    assert len(calendar["cores"]) == 144
    assert sum(not queue for queue in calendar["cores"]) == 24
    assert sum(len(queue) for queue in calendar["cores"]) == 120
    for core, queue in enumerate(calendar["cores"]):
        assert [(row["task"], row["block"]) for row in queue] == expected[core]
        ticks = [row["tick"] for row in queue]
        assert all(before < after for before, after in zip(ticks, ticks[1:]))


def check_cache_bindings(deployment, device, cores):
    # The replicas contain identical data. Check the actual tensor passed for each logical owner.
    pool = deployment.outputs["compressed_pool"]
    assert len(pool["home_tensors"]) == 1
    assert len({address.base for address in pool["addresses"].values()}) == 1
    for owner in range(8):
        for i, field in enumerate(("split_k", "split_s")):
            endpoint = deployment.outputs[field]["endpoints"][owner]
            assert (endpoint.device_id, endpoint.core) == (device, cores[owner])
            assert deployment.args.tensor(120 + 2 * owner + i) == endpoint.tensor()


def check_outputs(worker, deployment, golden, inputs, device, cores):
    def read(endpoint, owner, *, bf16=False):
        assert (endpoint.device_id, endpoint.core) == (device, cores[owner])
        window = worker.device_memory().get_base_addr(coreid=cores[owner])
        assert 0 <= endpoint.address.base - window.base <= window.nbytes - endpoint.nbytes
        data = np.empty(endpoint.nbytes, dtype=np.uint8)
        worker.copy_from(data, endpoint.address)
        if bf16:
            return (data.view("<u2").astype("<u4") << 16).view("<f4")
        return data.view("<i4")

    views = {}
    for name, endpoints in deployment.output_addresses.items():
        if not endpoints:
            continue
        views[name] = {
            owner: read(endpoint, owner, bf16=name in ("scan_scores", "scan_weights"))
            for owner, endpoint in endpoints.items()
        }
    weights = np.stack([views["scan_weights"][owner] for owner in range(120)])[:, None, :]
    np.testing.assert_array_equal(weights, golden.reference(inputs)["scan_weights"])
    errors, count = golden.selection_reference(inputs, views)
    assert count > 0
    assert not errors, "\n".join(errors)
    if golden is c1:
        assert len(deployment.selection_fa) == 80
        for token, group in enumerate(LI_GROUPS):
            for stripe, owner in enumerate(group[:10]):
                replica = deployment.selection_fa[token, stripe // 5, stripe % 5]
                np.testing.assert_array_equal(read(replica, owner), views["selected_positions"][group[0]])
    else:
        assert not deployment.selection_fa


@pytest.mark.parametrize(
    "mode, case",
    [
        pytest.param(RetrievalMode.C1, "history_513", id="c1-history-513-remapped"),
        pytest.param(RetrievalMode.C1, "history_128k", id="c1-128k-remapped", marks=pytest.mark.manual(["wsesim"])),
        pytest.param(
            RetrievalMode.C2, "cross_page_top512", id="c2-cross-page-top512", marks=pytest.mark.manual(["wsesim"])
        ),
    ],
)
def test_retrieval(request, tmp_path, monkeypatch, st_platform, st_device_ids, mode, case):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    device = st_device_ids[0]
    if mode is RetrievalMode.C1:
        golden = c1
        cores = tuple(36 * region + (35 - 5 * index) % 36 for region in range(4) for index in range(30))
        placement = {"core_ids": cores}
    else:
        golden = c2
        cores = tuple(36 * region + index for region in range(4) for index in range(30))
        placement = {}
    inputs = golden.make_inputs(case)
    inputs["observe_scores"] = True
    inputs["query_codes"].flags.writeable = False
    program = build_device_program(tmp_path / "build", platform=st_platform)
    check_registration(
        program,
        chip_args=[D.INOUT] * 120 + [D.IN] * 16 + [D.SCALAR] * 15,
        core_args=[D.INOUT, D.IN, D.IN, D.SCALAR],
    )
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        handle = worker.register(program)
        worker.init()
        for invalid in (cores[0], 144):
            with pytest.raises(ValueError):
                deploy_device(worker, inputs, mode=mode, device_id=device, core_ids=cores[:-1] + (invalid,))
        available = worker.device_memory().get_base_addr(coreid=cores[0]).nbytes
        with pytest.raises(ValueError, match=rf"split_k on Core {cores[0]} .*{available}-byte application SRAM"):
            deploy_device(worker, inputs, mode=mode, device_id=device, core_ids=cores, workspace_offset=available)
        gm = worker.device_memory().get_base_addr(memory="global")
        with pytest.raises(ValueError, match="main cache payload"):
            deploy_device(worker, inputs, mode=mode, device_id=device, core_ids=cores, global_offset=gm.nbytes)
        deployment = deploy_device(worker, inputs, mode=mode, device_id=device, workspace_offset=512, **placement)
        check_cache_bindings(deployment, device, cores)
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path)
        worker.submit(handle, deployment.args, config).wait(timeout=2400)
        check_calendar(tmp_path / "calendar.json", cores)
        check_outputs(worker, deployment, golden, inputs, device, cores)
