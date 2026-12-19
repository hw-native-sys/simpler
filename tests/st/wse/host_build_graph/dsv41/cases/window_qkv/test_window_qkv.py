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
from ctypes import string_at

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.layout import ARENA_BYTES
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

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


def reset_replay_buffers(worker, binding):
    kv_sums = binding.output_endpoints["kv_sum"]
    sum_bytes = kv_sums[0].nbytes
    host = worker.create_buffer(sum_bytes)
    try:
        # Every output and foreign publication must be recreated by the next launch.
        host.host_view()[:] = b"\xff" * sum_bytes
        for name in SHAPES:
            for endpoint in binding.output_endpoints[name].values():
                worker.copy_to(endpoint.address, host, nbytes=endpoint.nbytes)
        for child, cores in enumerate(binding["kv_cores"]):
            for core in cores:
                worker.copy_to(binding["allocations"][child][core] + ARENA_BYTES, host, nbytes=1600)
    finally:
        worker.release_buffer(host)


def check_dispatches(trace, device_ids, handle):
    seen = []
    rows = [tuple(range(16))] + [tuple(range(20, 30))] * 3
    for path in dispatch_files(trace, "chip_swimlane_records.json"):
        records = json.loads(path.read_text())
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        identity = json.loads(path.with_name("dispatch_identity.json").read_text())
        assert identity["callable_digest"] == handle.digest.hex()
        tasks = records["tasks"]
        assert [task["block_num"] for task in tasks] == [len(row) for row in rows]
        expected = {
            (task["task_id"], block, core, pe)
            for task, row in zip(tasks, rows, strict=True)
            for block, core in enumerate(row)
            for pe in range(4)
        }
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            actual = [
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            ]
            assert len(actual) == len(expected) and set(actual) == expected
        for task in tasks[1:]:
            assert tasks[0]["task_id"] not in task["waits"]
        for previous, current in zip(tasks[1:-1], tasks[2:], strict=True):
            assert previous["task_id"] in current["waits"]
        seen.append(device)
    assert sorted(seen) == sorted(device_ids)


@pytest.mark.parametrize(
    ("case", "compensated"),
    [
        *(pytest.param(case, None, id=case) for case in application.cases),
        pytest.param("synthetic", False, id="synthetic-uncompensated"),
    ],
)
def test_window_qkv(request, case, compensated, tmp_path, native_profile, st_platform, st_device_ids):
    query_mode = 17 if compensated is False else 137
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    children = {built.child_func_id(index): built.child(index) for index in range(built.child_count)}
    standard, compensated_core = (children[mode] for mode in (17, 137))
    assert string_at(standard.buffer_ptr(), standard.buffer_size()) != string_at(
        compensated_core.buffer_ptr(), compensated_core.buffer_size()
    )
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handle = worker.register(built)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path / "trace")
        all_values = {}
        checks = set()

        def run(inputs):
            binding = application.deploy(worker, inputs, device_ids=st_device_ids, compensated=query_mode == 137)
            for iteration in range(2):
                if iteration:
                    reset_replay_buffers(worker, binding)
                run_iteration(binding, iteration)
            return all_values

        def run_iteration(binding, iteration):
            trace = tmp_path / "trace" / str(iteration)
            config.output_prefix = str(trace)
            program.launch(worker, handle, binding, config).wait(timeout=1800)
            if config.enable_chip_swimlane:
                check_dispatches(trace, st_device_ids, handle)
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
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
