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
import struct
from collections import Counter
from ctypes import string_at

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import peer_routes, read
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program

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
ROUTE_OBSERVATION = struct.Struct("<QQQQQIIII")


def reset_replay_buffers(worker, binding, *, poison_outputs):
    kv_sums = binding.output_endpoints["kv_sum"]
    sum_bytes = kv_sums[0].nbytes
    host = worker.create_buffer(sum_bytes)
    try:
        host.shm.buf[:] = bytes(sum_bytes)
        for endpoint in binding.observations.values():
            worker.copy_to(endpoint.address, host, nbytes=endpoint.nbytes)
        if poison_outputs:
            # Every output and foreign publication must be recreated by the next launch.
            host.shm.buf[:] = b"\xff" * sum_bytes
            for name in SHAPES:
                for endpoint in binding.output_endpoints[name].values():
                    worker.copy_to(endpoint.address, host, nbytes=endpoint.nbytes)
            for rank, endpoint in kv_sums.items():
                slot = binding.peers.publications[rank][endpoint.child]
                worker.copy_to(slot, host)
    finally:
        worker.release_buffer(host)


def check_routes(worker, binding):
    routes = peer_routes(worker, binding, len(binding.observations))
    read_bytes = [0, 0]
    for endpoint in binding.observations.values():
        raw = read(worker, endpoint, "u1", (endpoint.nbytes,))
        for _, _, _, _, count, _, _, _, foreign in ROUTE_OBSERVATION.iter_unpack(raw):
            read_bytes[foreign] += count
    assert all(read_bytes), "each launch must read from both local SRAM and foreign GM"
    return dict(owners=routes, local_sram_bytes=read_bytes[0], foreign_gm_bytes=read_bytes[1])


def check_dispatches(trace, device_ids, query_handle):
    dispatches = Counter()
    query_devices = []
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
    assert dispatches == {device: 3 for device in device_ids}
    assert sorted(query_devices) == sorted(device_ids)


@pytest.mark.parametrize(
    ("case", "compensated"),
    [
        *(pytest.param(case, None, id=case) for case in application.cases),
        pytest.param("synthetic", False, id="synthetic-uncompensated"),
    ],
)
def test_window_qkv(case, compensated, tmp_path, native_profile, st_platform, st_device_ids):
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
        config.enable_chip_swimlane = 2
        config.output_prefix = str(tmp_path / "trace")
        all_values = {}
        checks = set()
        routes = []

        def run(inputs):
            binding = program.deploy(worker, inputs, device_ids=st_device_ids)
            for iteration in range(2):
                reset_replay_buffers(worker, binding, poison_outputs=iteration > 0)
                run_iteration(binding, iteration)
            return all_values

        def run_iteration(binding, iteration):
            trace = tmp_path / "trace" / str(iteration)
            config.output_prefix = str(trace)
            program.launch(worker, handles, binding, config, **launch_options).wait(timeout=1800)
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
            routes.append(check_routes(worker, binding))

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
                    routes=routes,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
