# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator precision, mixed source routes, barriers and completed-buffer reuse."""

import json
import os
import struct

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.common import index_qw as qw
from tests.st.wse.host_build_graph.dsv41.operators.c2_index_qw import program

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def _read(worker, address, size):
    staging = worker.create_buffer(size)
    try:
        worker.copy_from(staging, address)
        return bytes(staging.shm.buf)
    finally:
        worker.release_buffer(staging)


def read_outputs(worker, deployment):
    actual = {}
    for name, binding in deployment["outputs"].items():
        values = []
        for owner in binding["owners"]:
            raw = _read(worker, binding["addresses"][owner], binding["nbytes"])
            dtype = {"u8": "u1", "fp32": "<f4", "bf16": "<u2"}[binding["dtype"]]
            value = np.frombuffer(raw, dtype).copy()
            if binding["dtype"] == "bf16":
                value = (value.astype("<u4") << 16).view("<f4")
            values.append(value.reshape(binding["shape"]))
        actual[name] = np.stack(values)
    return actual


def compare(actual, expected, **options):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if "max_nrms" not in options:
        np.testing.assert_array_equal(actual, expected)
        return
    # The original framework judges each complete owner view independently.
    for owner, (value, reference) in enumerate(zip(actual, expected, strict=True)):
        delta = value.astype("f8") - reference
        limit = options["atol"] + options["rtol"] * np.abs(reference)
        assert np.isfinite(delta).all() and np.all(np.abs(delta) <= limit), f"owner {owner}: {np.max(np.abs(delta))}"
        assert np.linalg.norm(delta) <= options["max_nrms"] * np.linalg.norm(reference.astype("f8")), owner


def check_routes(worker, deployment):
    summaries = {}
    devices = deployment["device_ids"]
    for label, offset, members, consumers, pes in (
        ("W_reduce", qw.REDUCE_OBSERVATIONS, 80, range(64, 72), range(2)),
        ("scan", qw.SCAN_OBSERVATIONS, 80, range(120), range(4)),
    ):
        counts = {"local_sram": 0, "foreign_publication": 0}
        for owner in consumers:
            raw = _read(worker, deployment["arenas"][owner] + offset, 4 * members * 56)
            query = qw.QUERY_FOR_OWNER[owner] if label == "scan" else owner - 64
            for pe in pes:
                expected_sources = (
                    set(range(80)) if label == "W_reduce" else set(range(16 * pe, 16 * (pe + 1))) | {64 + query}
                )
                seen = set()
                for source in range(members):
                    record = struct.unpack_from("<5Q4I", raw, 56 * (members * pe + source))
                    source_base, extent, relative, address, nbytes, device, core, consumer, foreign = record
                    if not nbytes:
                        continue
                    route = deployment["routes"][owner % 4][source]
                    assert source_base == route["sram"] and extent == qw.ARENA_BYTES
                    assert relative <= extent and nbytes <= extent - relative
                    assert (device, core) == (route["device_id"], route["core_id"])
                    assert consumer == devices[owner % 4] and foreign == int(device != consumer)
                    assert address == (route["published"] if foreign else route["sram"]) + relative
                    if label == "W_reduce":
                        assert relative == qw.WEIGHT + query * 32 * 4 + 16 * pe * 4 and nbytes == 64
                    elif source < 64:
                        assert relative == qw.QUERY + query * 64 * 4 and nbytes == 256
                    else:
                        assert relative == qw.WEIGHT + query * 32 * 4 + 8 * pe * 4 and nbytes == 32
                    seen.add(source)
                    counts["foreign_publication" if foreign else "local_sram"] += 1
                assert seen == expected_sources, (label, owner, pe, seen, expected_sources)
        assert counts["local_sram"] and counts["foreign_publication"]
        summaries[label] = counts
    if "latent_k64" in deployment["outputs"] and deployment["weight_dtype"] == "fp32":
        counts = {"local_sram": 0, "foreign_publication": 0}
        for owner in range(8):
            raw = _read(worker, deployment["arenas"][owner] + qw.LATENT_OBSERVATIONS, 8 * 56)
            for source in range(8):
                source_base, extent, relative, address, nbytes, device, core, consumer, foreign = struct.unpack_from(
                    "<5Q4I", raw, 56 * source
                )
                route = deployment["routes"][owner % 4][source]
                assert source_base == route["sram"] and extent == qw.ARENA_BYTES
                assert relative == qw.LATENTOUTPUT + owner * 64 * 2 and nbytes == 128
                assert (device, core, consumer, foreign) == (
                    route["device_id"],
                    route["core_id"],
                    devices[owner % 4],
                    int(route["device_id"] != devices[owner % 4]),
                )
                assert address == (route["published"] if foreign else source_base) + relative
                counts["foreign_publication" if foreign else "local_sram"] += 1
        assert counts == {"local_sram": 16, "foreign_publication": 48}
        summaries["latent_gather"] = counts
    return summaries


def check_sync(path, deployment):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return {"status": "not requested"}
    trace = generate_group_trace(path)
    metadata = trace["metadata"]
    assert metadata["status"] == "complete", metadata
    assert metadata["barrier_rounds"] == 8
    assert metadata["block_rounds"] == 32
    expected = sum(len(phase["endpoints"]) for phase in deployment["launch_metadata"])
    assert metadata["kernel_intervals"] == expected, metadata
    # Actual scheduled kernels and barrier waits share the physical Device/Core/PE lane.
    starts = [event["args"] for event in trace["traceEvents"] if event.get("cat") == "wse.kernel"]
    assert {row["device_id"] for row in starts} == set(deployment["device_ids"])
    for phase in deployment["launch_metadata"]:
        stage = generate_group_trace(path / phase["name"])
        assert stage["metadata"]["status"] == "complete"
        actual = [event["args"] for event in stage["traceEvents"] if event.get("cat") == "wse.kernel"]
        expected = {(row["device_id"], row["core_id"], row["pe_id"]) for row in phase["endpoints"]}
        assert {(row["device_id"], row["core_id"], row["pe_id"]) for row in actual} == expected
        assert len(actual) == len(expected)
        assert {row["group_size"] for row in actual} == {4}
        assert {row["group_index"] for row in actual} == {0, 1, 2, 3}
        occupancy = {device: 0 for device in deployment["device_ids"]}
        for row in actual:
            occupancy[row["device_id"]] += 1
        assert len(set(occupancy.values())) == 1
    (path / "sync.perfetto.json").write_text(json.dumps(trace))
    return metadata


@pytest.mark.parametrize("case", application.cases)
def test_c2_index_qw(tmp_path, st_platform, st_device_ids, index_qw_profile, case):
    build = tmp_path / "build"
    build.mkdir()
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    observations = []
    try:
        handle = program.register(worker, st_platform, build_dir=str(build), pto_isa_root=None)
        worker.init()

        def run(inputs):
            deployment = program.deploy(worker, inputs, device_ids=st_device_ids)
            first = None
            for repetition in range(2):
                path = tmp_path / f"run-{repetition}"
                path.mkdir()
                config = CallConfig()
                config.enable_chip_swimlane = 2
                config.output_prefix = str(path)
                task = program.launch(worker, handle, deployment, config)
                task.wait(timeout=600)
                actual = read_outputs(worker, deployment)
                routing = check_routes(worker, deployment)
                sync = check_sync(path, deployment)
                if first is not None:
                    for name in actual:
                        np.testing.assert_array_equal(actual[name], first[name])
                first = actual
                observations.append(
                    dict(repetition=repetition, routing=routing, sync=sync, phases=deployment["launch_metadata"])
                )
            return actual

        application.example(case, run, compare)
        (tmp_path / "verdict.json").write_text(
            json.dumps(
                dict(case=case, profile=index_qw_profile, whole_operator_precision="passed", records=observations),
                indent=2,
            )
            + "\n"
        )
    finally:
        worker.close()
