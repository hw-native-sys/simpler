# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate native projection, reduction, and reuse of the same buffers."""

import json
from collections import Counter
from ctypes import string_at

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import application
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.layout import ARENA_BYTES, FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv_collective import program
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv_collective.kernels.orchestration.deploy import (
    PARTIAL_BYTES,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]
SHAPES = {
    "query": ((8, 512), "bf16"),
    "kv_sum": ((8, 512), "f4"),
    "kv_codes": ((8, 128), "u1"),
    "kv_scales": ((8, 4), "u1"),
}


def check_kv_reduction(worker, binding):
    """Check every replica against the original FP32 contributions in rank order."""
    shape = (8, 512)
    assert set(binding.partials) == set(binding.output_endpoints["kv_sum"]) == set(range(40))
    expected = read(worker, binding.partials[0], "<f4", shape).copy()
    for rank in range(1, 40):
        expected += read(worker, binding.partials[rank], "<f4", shape)
    for endpoint in binding.output_endpoints["kv_sum"].values():
        result = read(worker, endpoint, "<f4", shape)
        np.testing.assert_array_equal(result.view("<u4"), expected.view("<u4"))
    return dict(ranks=40, payload_bytes=expected.nbytes, bitwise_equal=True)


def poison_outputs(worker, binding):
    host = worker.create_buffer(max(PARTIAL_BYTES, binding.output_endpoints["kv_sum"][0].nbytes))
    try:
        host.host_view()[:] = b"\xff" * len(host.host_view())
        for partial in binding.partials.values():
            worker.copy_to(partial.address, host, nbytes=partial.nbytes)
        for name in SHAPES:
            for endpoint in binding.output_endpoints[name].values():
                worker.copy_to(endpoint.address, host, nbytes=endpoint.nbytes)
    finally:
        worker.release_buffer(host)


def check_dispatches(trace, device_ids, query_handle):
    dispatches = Counter()
    query_devices = []
    dma_dispatches = Counter()
    completions, exits = [], []
    for path in dispatch_files(trace, "chip_swimlane_records.json"):
        records = json.loads(path.read_text())
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        counts = [task["block_num"] for task in records["tasks"]]
        if counts == [16]:
            identity = json.loads(path.with_name("dispatch_identity.json").read_text())
            assert identity["callable_digest"] == query_handle.digest.hex()
            query_devices.append(device)
            continue
        assert counts == [10]
        cores = {record["core_id"] for record in records["pe_records"] if record["kind"] == "KERNEL_BEGIN"}
        assert cores == set(range(20, 30)), f"Device {device} dispatched KV on {sorted(cores)}"
        dispatches[device] += 1
        transfers = records.get("dma_records", [])
        if transfers:
            # Each source pushes its contributions, then eight owners per Device push replicas.
            dma_dispatches[device] += 1
            completions.extend(t["monotonic_ns"] for t in transfers if t["phase"] == "complete")
            exits.extend(t["monotonic_ns"] for t in records["pe_records"] if t["kind"] == "KERNEL_END")
            expected = 2 * 8 * 39
            assert Counter(t["phase"] for t in transfers) == dict(submit=expected, begin=expected, complete=expected)
            submitted = [t for t in transfers if t["phase"] == "submit"]
            assert all((t["rows"], t["row_bytes"]) == (1, 512) for t in submitted)
            assert {t["tag_id"] for t in submitted} == {18}
            assert all(t["src_device_id"] == device and t["src_core"] == t["core_id"] for t in submitted)
            for t in submitted:
                src = (t["src_core"] - 20) * 4 + device_ids.index(device)
                dst = (t["dst_core"] - 20) * 4 + device_ids.index(t["dst_device_id"])
                if t["dst_offset"] >= ARENA_BYTES:
                    assert t["dst_offset"] == ARENA_BYTES + src * 512
                    assert t["src_offset"] == ARENA_BYTES + 40 * 512 + dst * 512
                else:
                    assert t["dst_offset"] == t["src_offset"] == FIELDS["kv_sum"][0] + src * 512
            pairs = Counter((t["dst_device_id"], t["dst_core"], t["src_core"], t["pe_id"]) for t in submitted)
            assert pairs == Counter(
                (target, dst, src, 0)
                for target in device_ids
                for src in range(20, 30)
                for dst in range(20, 30)
                if (target, dst) != (device, src)
                for owner in (src, dst)
                if owner < 28
            )
            for phase in ("begin", "complete"):
                assert Counter((t["core_id"], t["request_id"]) for t in transfers if t["phase"] == phase) == Counter(
                    (t["core_id"], t["request_id"]) for t in submitted
                )
    assert dma_dispatches == {device: 1 for device in device_ids}
    assert len(exits) == 40 * 4 and max(completions) <= min(exits)
    assert dispatches == {device: 2 for device in device_ids}
    assert sorted(query_devices) == sorted(device_ids)


@pytest.mark.parametrize(
    ("case", "compensated"),
    [
        *(pytest.param(case, None, id=case) for case in application.cases),
        pytest.param("synthetic", False, id="synthetic-uncompensated"),
    ],
)
def test_window_qkv(request, case, compensated, tmp_path, dsv41_profile, st_platform, st_device_ids):
    launch_options = {} if compensated is None else dict(compensated=compensated)
    query_mode = 17 if compensated is False else 137
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    standard, compensated_core = (built[mode].child(0) for mode in (17, 137))
    assert string_at(standard.buffer_ptr(), standard.buffer_size()) != string_at(
        compensated_core.buffer_ptr(), compensated_core.buffer_size()
    )
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handles = {mode: worker.register(built[mode]) for mode in (query_mode, 18)}
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path / "trace")
        all_values = {}
        checks = set()
        reductions = []

        def run(inputs):
            binding = program.deploy(worker, inputs, device_ids=st_device_ids)
            for iteration in range(2):
                if iteration:
                    poison_outputs(worker, binding)
                run_iteration(binding, iteration)
            return all_values

        def run_iteration(binding, iteration):
            trace = tmp_path / "trace" / str(iteration)
            config.output_prefix = str(trace)
            program.launch(worker, handles, binding, config, **launch_options).wait(timeout=1800)
            if config.enable_chip_swimlane:
                check_dispatches(trace, st_device_ids, handles[query_mode])
            values = {
                name: {
                    rank: read(worker, endpoint, dtype, shape)
                    for rank, endpoint in binding.output_endpoints[name].items()
                }
                for name, (shape, dtype) in SHAPES.items()
            }
            if all_values:
                for name, owners in values.items():
                    for rank, value in owners.items():
                        assert np.array_equal(value, all_values[name][rank])
            all_values.update(values)
            reductions.append(check_kv_reduction(worker, binding))

        def compare(actual, expected=None, *, final_check=None, atol=0, rtol=0, max_nrms=None):
            if final_check is not None:
                checks.add(final_check)
                return
            values = np.stack([actual[rank] for rank in sorted(actual)])
            assert values.shape == expected.shape
            assert values.dtype == expected.dtype
            if max_nrms is None and atol == 0 and rtol == 0:
                assert np.array_equal(values, expected)
                return
            for value, reference in zip(values, expected, strict=True):
                delta = value.astype("f8") - reference
                assert np.isfinite(delta).all()
                assert np.all(np.abs(delta) <= atol + rtol * np.abs(reference))
                if max_nrms is not None:
                    distance = np.linalg.norm(delta)
                    reference_norm = np.linalg.norm(reference.astype("f8"))
                    assert distance <= max_nrms * reference_norm

        application.example(case, run, compare)
        for check in checks:
            errors, count = application.final_checks[check](case, all_values)
            assert count > 0 and not errors, "\n".join(errors)
        (tmp_path / "validation.json").write_text(
            json.dumps(
                dict(
                    case=case,
                    compensated=query_mode == 137,
                    devices=st_device_ids,
                    repetitions=2,
                    checks=sorted(checks),
                    reductions=reductions,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
