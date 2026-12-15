# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Real resident MLA component chain, explicitly outside full-layer acceptance."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import peer_routes, read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import application, golden
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import FIELDS as HC_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS as QA_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.window_cache.kernels.orchestration.layout import (
    FIELDS as CACHE_FIELDS,
)
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.layout import FIELDS as QKV_FIELDS

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]
SHAPES = dict(
    y=((8, 64), "bf16"),
    norm=((8, 64), "bf16"),
    qa=((8, 1280), "bf16"),
    coefficients=((8, 24), "f4"),
    qr_codes=((128,), "u1"),
    qr_scales=((4,), "u1"),
    projected_query=((8, 512), "bf16"),
    kv_codes=((8, 128), "u1"),
    kv_scales=((8, 4), "u1"),
    kv_sum=((8, 512), "f4"),
    query=((32, 512), "bf16"),
    window=((256, 544), "u1"),
)


def _window_override(inputs, directory):
    directory.mkdir()
    options = inputs["options"]
    original = Path(options["cache_capture"]) / "initial.bin"
    initial = np.roll(np.fromfile(original, "u1").reshape(256, 544), 1, axis=0)
    initial.tofile(directory / "initial.bin")
    slots = np.array([17, 21, 0, 255, 15, 2, 8, 17], dtype="<u4")
    slots.tofile(directory / "slots.bin")
    inputs["options"] = dict(options, layer=0, rotated_cache_by_layer={"0": directory})
    return initial, slots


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


def _check_dispatches(trace, handles, device_ids, qa_cores, kv_cores, query_mode):
    launches = {
        handles["hc_qa"].digest.hex(): (6, lambda child: (qa_cores[child],)),
        handles["parallel"].digest.hex(): (1, lambda child: (qa_cores[child], kv_cores[child])),
        handles["window_qkv"][18].digest.hex(): (2, lambda child: (kv_cores[child],)),
        handles["window_qkv"][query_mode].digest.hex(): (1, lambda child: (qa_cores[child][:16],)),
        handles["window_cache"].digest.hex(): (1, lambda child: (kv_cores[child][:8],)),
    }
    seen = Counter()
    for path in dispatch_files(trace, "chip_swimlane_records.json"):
        digest = json.loads(path.with_name("dispatch_identity.json").read_text())["callable_digest"]
        if digest not in launches:
            continue
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        _, core_rows = launches[digest]
        cores = core_rows(device_ids.index(device))
        records = json.loads(path.read_text())
        tasks = records["tasks"]
        assert [task["block_num"] for task in tasks] == [len(row) for row in cores]
        placements = {
            (task["task_id"], block, core)
            for task, row in zip(tasks, cores, strict=True)
            for block, core in enumerate(row)
        }
        participants = {(task, block, core, pe) for task, block, core in placements for pe in range(4)}
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            observed = [
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            ]
            assert len(observed) == len(participants) and set(observed) == participants
        if len(cores) == 2:
            assert all(not task["waits"] for task in tasks)
            calendar = json.loads(path.with_name("calendar.json").read_text())
            rows = [(core, row) for core, entries in enumerate(calendar["cores"]) for row in entries]
            assert len(rows) == 30
            assert {row["tick"] for _, row in rows} == {0}
            assert {(row["task"], row["block"], core) for core, row in rows} == placements
        seen[digest, device] += 1
    assert seen == {(digest, device): count for digest, (count, _) in launches.items() for device in device_ids}


def _check_window_writeback(worker, shards, windows, initial, slots):
    kv = np.stack([read(worker, shards[rank], "u1", (136,)) for rank in range(32)]).reshape(8, 4, 136)
    records = np.concatenate((kv[:, :, :128].reshape(8, 512), kv[:, :, 128:].reshape(8, 32)), axis=1)
    assert not np.array_equal(records[0], records[-1])
    updated = initial.copy()
    for slot, record in zip(slots, records, strict=True):
        updated[slot] = record
    for window in windows.values():
        np.testing.assert_array_equal(window, updated)


@pytest.mark.parametrize("case", (*application.cases, "duplicate_window_slots", "swapped_cores"))
def test_mla_prolog_component_chain(case, tmp_path, native_profile, st_platform, st_device_ids):
    duplicate_slots = case == "duplicate_window_slots"
    swapped = case == "swapped_cores"
    inputs = golden.make_inputs("component_chain" if duplicate_slots or swapped else case)
    qa_cores = [list(range(20)) for _ in range(4)]
    kv_cores = [list(range(20, 30)) for _ in range(4)]
    if swapped:
        qa_cores[0][0], qa_cores[0][12] = qa_cores[0][12], qa_cores[0][0]
        kv_cores[0][0], kv_cores[0][7] = kv_cores[0][7], kv_cores[0][0]
    device_ids = tuple(st_device_ids)
    if duplicate_slots:
        initial, slots = _window_override(inputs, tmp_path / "cache_override")
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    worker = Worker(level=3, platform=st_platform, runtime="host_build_graph", device_ids=device_ids, num_sub_workers=0)
    try:
        handles = program.register(worker, built)
        worker.init()
        placement = dict(qa_cores=qa_cores, kv_cores=kv_cores) if swapped else {}
        binding = program.deploy(worker, inputs, built=built, device_ids=device_ids, **placement)
        _check_placement(worker, binding, device_ids, qa_cores, kv_cores)
        assert "qr" not in binding.qa.output_endpoints
        assert binding.qa.input_endpoints["qa"] == binding.front.output_endpoints["qa"]
        assert binding.cache.input_endpoints["kv_sum"] == {
            rank: binding.qkv.output_endpoints["kv_sum"][rank] for rank in range(32)
        }
        assert binding.cache.input_endpoints["rotation"] == binding.qkv.output_endpoints["kv_rotation"]
        expected = golden.reference(inputs)
        previous = None
        observations = []
        config = CallConfig()
        config.enable_chip_swimlane = 2
        for iteration in range(2):
            trace = tmp_path / "trace" / str(iteration)
            config.output_prefix = str(trace)
            run = program.launch(worker, handles, binding, config)
            run.wait(timeout=3600)
            _check_dispatches(trace, handles, device_ids, qa_cores, kv_cores, 137 if binding.compensated else 17)
            codes = binding.qa.output_endpoints["qr_codes"]
            scales = binding.qa.output_endpoints["qr_scales"]
            source = program.qr_source(codes, dict(reversed(tuple(scales.items()))), run)
            assert source["shards"] == [
                dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=codes[rank], scale=scales[rank])
                for rank in range(80)
            ]
            actual = {
                name: {
                    rank: read(worker, endpoint, dtype, shape)
                    for rank, endpoint in (
                        binding.qa.output_endpoints[name]
                        if name in ("qr_codes", "qr_scales")
                        else binding.outputs[name]
                    ).items()
                }
                for name, (shape, dtype) in SHAPES.items()
            }
            results = golden.check(actual, expected)
            assert all(result["passed"] for result in results.values()), json.dumps(
                {name: value for name, value in results.items() if not value["passed"]}
            )
            if duplicate_slots:
                _check_window_writeback(worker, binding.outputs["kv_shards"], actual["window"], initial, slots)
            qr_codes = np.stack([actual["qr_codes"][rank] for rank in range(80)]).reshape(8, 1280)
            qr_scales = np.stack([actual["qr_scales"][rank] for rank in range(80)]).reshape(8, 40)
            assert set(binding.outputs["qr_input"]) == set(range(64))
            assert set(binding.outputs["qr_scales"]) == set(range(64))
            for owner in range(64):
                np.testing.assert_array_equal(
                    read(worker, binding.outputs["qr_input"][owner], "u1", (8, 1280)), qr_codes
                )
                np.testing.assert_array_equal(
                    read(worker, binding.outputs["qr_scales"][owner], "u1", (8, 40)), qr_scales
                )
            if previous is not None:
                assert all(
                    np.array_equal(value, previous[name][owner])
                    for name, owners in actual.items()
                    for owner, value in owners.items()
                )
            observations.append(
                dict(
                    transfers=binding.verify_routes(worker),
                    hc=peer_routes(worker, binding.front, 80),
                    kv=peer_routes(worker, binding.qkv, 40),
                )
            )
            previous = actual
        (tmp_path / "validation.json").write_text(
            json.dumps(
                dict(
                    scope="MLA component chain; not full L25",
                    case=case,
                    device_ids=device_ids,
                    qa_cores=qa_cores,
                    kv_cores=kv_cores,
                    repetitions=2,
                    results=results,
                    routes=observations,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
