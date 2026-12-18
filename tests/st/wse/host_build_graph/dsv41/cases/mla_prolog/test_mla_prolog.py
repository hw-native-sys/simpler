# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone MLA Prolog on four Devices with resident replay and parallel QA and KV dispatch."""

import json
from collections import Counter

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups, read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import application, golden
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import FIELDS as HC_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS as QA_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.window_cache.kernels.orchestration.layout import (
    FIELDS as CACHE_FIELDS,
)
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.layout import FIELDS as QKV_FIELDS
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def _read_outputs(worker, binding):
    # The public qr_scales endpoint holds the gathered Q input. Also read the producer's four-byte shards.
    endpoints = dict(binding.outputs, qr_scale_shards=binding.qa.output_endpoints["qr_scales"])
    return {
        name: {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in endpoints[name].items()}
        for name, (_, shape, dtype) in golden.OUTPUTS.items()
    }


def _check_placement(worker, binding, device_ids, qa_cores, kv_cores):
    mib = 1024 * 1024
    outputs = binding.outputs
    for endpoints, counts, (offset, nbytes), frame, cores in (
        (outputs["norm"], 80, HC_FIELDS["norm"], 0, qa_cores),
        (outputs["qa"], 80, HC_FIELDS["qa"], 0, qa_cores),
        (binding.qa.output_endpoints["qr_codes"], 80, QA_FIELDS["qr_codes"], mib, qa_cores),
        (binding.qa.output_endpoints["qr_scales"], 80, QA_FIELDS["qr_scales"], mib, qa_cores),
        (outputs["projected_query"], 64, QKV_FIELDS["query"], 2 * mib, qa_cores),
        (outputs["kv_sum"], 40, QKV_FIELDS["kv_sum"], 2 * mib, kv_cores),
        (binding.qkv.output_endpoints["kv_rotation"], 32, QKV_FIELDS["kv_rotation"], 2 * mib, kv_cores),
        (outputs["kv_shards"], 32, CACHE_FIELDS["shard"], 4 * mib, kv_cores),
    ):
        assert set(endpoints) == set(range(counts))
        for rank, endpoint in endpoints.items():
            block, child = divmod(rank, 4)
            core = cores[child][block]
            assert (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes) == (
                child,
                core,
                device_ids[child],
                nbytes,
            )
            actual_window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            assert endpoint.address.identity == actual_window.identity
            assert endpoint.address.base == actual_window.base + frame + offset
    recipients = {owner for members in FA_GROUPS for owner in members}
    for name, nbytes in (("query", 32 * 512 * 2), ("window", 256 * 544)):
        assert set(outputs[name]) == recipients
        for owner, endpoint in outputs[name].items():
            child, core = divmod(owner, 30)
            assert (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes) == (
                child,
                core,
                device_ids[child],
                nbytes,
            )


def _check_dispatches(trace, handle, device_ids, qa_cores, kv_cores):
    seen = Counter()
    for path in dispatch_files(trace, "chip_swimlane_records.json"):
        digest = json.loads(path.with_name("dispatch_identity.json").read_text())["callable_digest"]
        assert digest == handle.digest.hex()
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        child = device_ids.index(device)
        qa, kv, fence = qa_cores[child], kv_cores[child], [0]
        cores = [
            qa,
            fence,
            qa,
            fence,
            qa,
            fence,  # HC statistics and normalization
            kv,
            qa,
            fence,
            qa,
            fence,
            qa,  # hidden gather and HC projection
            qa,
            kv,
            fence,  # QA normalization and KV projection
            qa,
            qa,
            qa[:16],
            kv,
            fence,  # both QR gathers, query projection and KV reduction
            kv,
            kv[:8],
            fence,
            range(30),
            range(30),  # KV gather, prepare and both outputs
        ]
        records = json.loads(path.read_text())
        tasks = records["tasks"]
        assert [task["block_num"] for task in tasks] == [len(row) for row in cores]
        placements = {
            (task["task_id"], block, core)
            for task, row in zip(tasks, cores, strict=True)
            for block, core in enumerate(row)
        }
        participants = {
            (task, block, core, pe)
            for task, block, core in placements
            for pe in range(1 if cores[task] is fence else 4)
        }
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            observed = [
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            ]
            assert len(observed) == len(participants) and set(observed) == participants

        calendar = json.loads(path.with_name("calendar.json").read_text())
        rows = [(core, row) for core, entries in enumerate(calendar["cores"]) for row in entries]
        assert len(rows) == len(placements)
        assert {(row["task"], row["block"], core) for core, row in rows} == placements
        # The runtime adds operand hazards independently to each branch.
        for first, second in ((6, 7), (12, 13), (15, 18)):
            assert set(tasks[first]["waits"]) & set(tasks[second]["waits"]) == {first - 1}
            assert set(tasks[second + 1]["waits"]) == {second - 1, second}
            assert len({row["tick"] for _, row in rows if row["task"] in (first, second)}) == 1
        seen[device] += 1
    assert seen == {device: 1 for device in device_ids}


def _run_twice(worker, binding, tmp_path, device_ids, qa_cores, kv_cores, chip_level):
    _check_placement(worker, binding, device_ids, qa_cores, kv_cores)
    assert "qr" not in binding.qa.output_endpoints
    assert binding.qa.input_endpoints["qa"] == binding.front.output_endpoints["qa"]
    assert binding.cache.input_endpoints["kv_sum"] == {
        rank: binding.qkv.output_endpoints["kv_sum"][rank] for rank in range(32)
    }
    assert binding.cache.input_endpoints["rotation"] == binding.qkv.output_endpoints["kv_rotation"]
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    previous = None
    for iteration in range(2):
        trace = tmp_path / "trace" / str(iteration)
        config.output_prefix = str(trace)
        run = program.launch(worker, binding, config)
        run.wait(timeout=3600)
        if chip_level:
            _check_dispatches(trace, binding.submission.handle, device_ids, qa_cores, kv_cores)
        codes = binding.qa.output_endpoints["qr_codes"]
        scales = binding.qa.output_endpoints["qr_scales"]
        source = program.qr_source(codes, dict(reversed(tuple(scales.items()))), run)
        assert source["shards"] == [
            dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=codes[rank], scale=scales[rank])
            for rank in range(80)
        ]
        actual = _read_outputs(worker, binding)
        if previous is not None:
            for name, owners in actual.items():
                assert owners.keys() == previous[name].keys()
                for rank, value in owners.items():
                    np.testing.assert_array_equal(value, previous[name][rank], err_msg=f"{name}[{rank}]")
        previous = actual
    return previous


def _check_overwritten_shard(case, views):
    # Token 7 overwrites token 0 at slot 17. Corrupt only token 0, keeping every final window intact.
    shards = views["kv_shards"].copy()
    assert not np.array_equal(shards[0], shards[28])
    np.testing.assert_array_equal(views["window"][FA_GROUPS[0][0]][17, :128], shards[28][:128])
    shards[0] = shards[0].copy()
    shards[0][0] ^= 1
    errors, _ = application.final_checks["operator_precision"](case, dict(views, kv_shards=shards))
    assert len(errors) == 1 and "kv_shards" in errors[0], errors


@pytest.mark.parametrize("case", application.cases)
def test_mla_prolog(request, case, tmp_path, native_profile, st_platform, st_device_ids):
    qa_cores = [list(range(20)) for _ in range(4)]
    kv_cores = [list(range(20, 30)) for _ in range(4)]
    swapped = case == "swapped_cores"
    if swapped:
        qa_cores[0][0], qa_cores[0][12] = qa_cores[0][12], qa_cores[0][0]
        kv_cores[0][0], kv_cores[0][7] = kv_cores[0][7], kv_cores[0][0]
    device_ids = tuple(st_device_ids)
    built = application.build_spec(st_platform, build_dir=str(tmp_path / "build"))
    worker = Worker(level=3, platform=st_platform, runtime="host_build_graph", device_ids=device_ids, num_sub_workers=0)
    try:
        worker.init()
        views = {}
        chip_level = requested_chip_level(request)
        groups = {}

        def run(inputs):
            placement = dict(qa_cores=qa_cores, kv_cores=kv_cores) if swapped else {}
            binding = application.deploy(worker, inputs, built=built, device_ids=device_ids, **placement)
            actual = _run_twice(worker, binding, tmp_path, device_ids, qa_cores, kv_cores, chip_level)
            views.update(actual)
            return views

        def compare(actual, *, final_check):
            name = next(name for name, value in views.items() if value is actual)
            groups.setdefault(final_check, []).append(name)

        application.example(case, run, compare)
        assert groups.keys() == application.final_checks.keys()
        results = {}
        checks = check_groups(case, application.final_checks, groups, views, observations=results)
        if case == "duplicate_window_slots":
            _check_overwritten_shard(case, views)
        (tmp_path / "validation.json").write_text(
            json.dumps(
                dict(
                    scope="MLA Prolog",
                    case=case,
                    device_ids=device_ids,
                    qa_cores=qa_cores,
                    kv_cores=kv_cores,
                    repetitions=2,
                    checks=checks,
                    results=results,
                    chip_swimlane_level=chip_level,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
