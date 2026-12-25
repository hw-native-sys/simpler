# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the full C2 layer using the original layer outputs and a single Host submission."""

import json
import os
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect, tail_fields
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_layer
from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache  # noqa: F401
from tests.st.wse.host_build_graph.dsv41.cases.layers import context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.runner import fields, run_case, run_pair
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as successor_golden
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as successor
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_compilation_cache"),
]


@pytest.mark.parametrize(
    "case,remap",
    [
        pytest.param("l2_c2_full", False, id="l2_c2_full"),
        pytest.param("with_engram", False, id="with_engram"),
        pytest.param("l2_c2_full", True, id="remapped"),
    ],
)
def test_whole_layer(case, remap, tmp_path, st_platform, st_device_ids, monkeypatch, request):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    if remap or os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    run_case(
        case,
        tmp_path,
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
        remap=remap,
    )


def test_delayed_index_writer(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(tmp_path / "delayed_index_writer" / "native"))
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    evidence = run_case(
        "l2_c2_full",
        tmp_path / "delayed_index_writer",
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
        publish_delay_iters=8_388_608,
    )
    assert evidence["sync_checked"] and evidence["functional"]["indexer"]["cache_targets"] == 128


def _owner_norm(y, gamma):
    """HC Norm sums two 32-lane halves per owner, then the 80 owners in rank order."""
    halves = (y * y).reshape(8, 80, 2, 32)
    sums = np.add.accumulate(halves, axis=-1)[..., -1]
    total = np.add.accumulate(sums[:, :, 0] + sums[:, :, 1], axis=1)[:, -1:]
    inverse = np.float32(1) / np.sqrt(total * np.float32(1 / 5120) + np.float32(1e-20))
    return bf16((y * inverse) * gamma)


def _wse_reference(sample):
    """Evaluate L2 with WSE's 80-owner mHC and HC Norm reduction order on pure CPU inputs."""
    hc = layer_math._recipes_hc_pre_rms
    front_gamma = sample.front[0][3]
    norms = []

    def with_owner_norm(x, pre, fn, gamma, *args, **kwargs):
        mix = hc(x, pre, fn, gamma, *args, **kwargs)
        if gamma is front_gamma:
            norm = _owner_norm(mix["y"], gamma)
            norms.append(norm)
            mix["norm"] = norm
        return mix

    with patch.object(layer_math, "_recipes_hc_pre_rms", with_owner_norm):
        expected = context.reference(sample)
    (norm,) = norms
    return expected, norm


def _assert_checks(checks):
    failed = {
        run: {name: item for name, item in results.items() if not item["passed"]} for run, results in checks.items()
    }
    assert not any(failed.values()), failed


def _read_layer(worker, binding, expected):
    raw = {}
    actual = collect(worker, binding, expected, specs=fields(binding, expected), raw_owners=raw)
    return actual, raw


def test_l2_selection_resident_l3(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_pair(
        tmp_path / "resident",
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
    )


def _read_replay_fields(worker, binding, expected):
    raw = []
    for name, spec in fields(binding, expected).items():
        for endpoint in spec["endpoints"]:
            read(worker, endpoint, spec["storage_dtype"], expected[name].shape[1:], capture=raw)
    return raw


def test_scan_attention_replay_and_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    _assert_checks(_replay_and_rebind("sink-and-visible", tmp_path, st_platform, st_device_ids, monkeypatch))


def test_scan_attention_replay_changed_input_fresh(tmp_path, st_platform, st_device_ids, monkeypatch):
    _assert_checks(_replay_and_rebind("x", tmp_path, st_platform, st_device_ids, monkeypatch))


def _replay_and_rebind(change, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if sync:
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    case = "l2_c2_full"
    inputs = golden.make_inputs(case)
    expected = context.reference(inputs)
    built = program.build(build_dir=tmp_path / "build")
    execute = program._execute

    def capture(path):
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(path)
        if sync:
            config.enable_chip_swimlane = 2
        return config

    def deploy(worker, sample, config=None, stage_placements=None):
        return program.deploy(
            worker,
            sample,
            built=built,
            build_dir=tmp_path / "build",
            config=config,
            stage_placements=stage_placements,
        )

    replay_path = tmp_path / "capture-replay"

    def run_twice(binding, prepared, handle, *, config=None):
        first = execute(binding, prepared, handle, config=config)
        initial = _read_replay_fields(binding.worker, binding, expected)
        with patch.object(binding.worker, "copy_to", side_effect=AssertionError("replay attempted H2D")):
            replay = execute(binding, prepared, handle, config=capture(replay_path))
        assert replay is not first and binding.calls.completed == (first, replay)
        assert all(version == generation.revision == 2 for _, generation, version in prepared.producer.versions)
        repeated = _read_replay_fields(binding.worker, binding, expected)
        assert initial == repeated
        return replay

    if change == "x":
        operands, gamma = inputs.front
        changed = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
        sample = replace(inputs, front=((changed, *operands[1:]), gamma))
    else:
        visible = inputs.attention["visible"].copy()
        visible[:, 0] = -1
        visible[:, 2] = visible[:, 1]
        sample = replace(
            inputs,
            attention=dict(inputs.attention, sink=inputs.attention["sink"] + np.float32(0.125), visible=visible),
        )
    changed_expected, changed_norm = _wse_reference(sample)
    worker_options = dict(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0])
    with Worker(**worker_options) as worker:
        worker.init()
        if change == "x":
            allocations = set(worker._fixed_allocations)
            copy_to = worker.copy_to
            for _ in range(2):
                transfers = []

                def fail_third(*args, **kwargs):
                    if len(transfers) == 2:
                        raise OSError("injected SRAM upload failure")
                    transfers.append(args[0])
                    return copy_to(*args, **kwargs)

                with (
                    patch.object(worker, "copy_to", side_effect=fail_third),
                    patch.object(worker, "submit") as submit,
                    pytest.raises(OSError, match="injected SRAM upload failure"),
                ):
                    deploy(worker, inputs)
                submit.assert_not_called()
                assert len(transfers) == 2 and set(worker._fixed_allocations) == allocations
        with patch.object(program, "_execute", side_effect=run_twice):
            prior = deploy(worker, inputs, capture(tmp_path / "capture"))
        try:
            check_layer(prior, inputs.options["layer"], replay=replay_path)
            first, _ = _read_layer(worker, prior, expected)
            assert all(result["passed"] for result in golden.check(first, expected).values())
            placement = None
            if change == "sink-and-visible":
                cores = tuple(physical_core_id(owner) for owner in range(CORES))
                remapped = (143, *cores[1:])
                placement = dict(q=remapped, attention=remapped, gate=remapped)
            rebound = deploy(worker, sample, stage_placements=placement)
            try:
                with pytest.raises(ValueError, match="no longer live"):
                    prior.stages["scan_attention"].producer.require_live()
                shards = rebound.stages["front"]["hc"].output_endpoints["norm"]
                actual_norm = np.concatenate([read(worker, shards[i], "bf16", (8, 64)) for i in range(80)], axis=1)
                np.testing.assert_array_equal(actual_norm, changed_norm, err_msg="L2 rebind HC Norm")
                changed_actual, changed_raw = _read_layer(worker, rebound, changed_expected)
            finally:
                rebound.batch.close()
        finally:
            prior.batch.close()
    with Worker(**worker_options) as worker:
        worker.init()
        fresh = deploy(worker, sample)
        try:
            shards = fresh.stages["front"]["hc"].output_endpoints["norm"]
            actual_norm = np.concatenate([read(worker, shards[i], "bf16", (8, 64)) for i in range(80)], axis=1)
            np.testing.assert_array_equal(actual_norm, changed_norm, err_msg="L2 fresh HC Norm")
            fresh_actual, fresh_raw = _read_layer(worker, fresh, changed_expected)
        finally:
            fresh.batch.close()
    assert changed_raw.keys() == fresh_raw.keys()
    assert [key for key in changed_raw if changed_raw[key] != fresh_raw[key]] == []
    checks = {
        "rebound": golden.check(changed_actual, changed_expected),
        "fresh": golden.check(fresh_actual, changed_expected),
    }
    (tmp_path / "rebind-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks


def test_l2_cross_batch_selection_lease(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    case = "l2_c2_full"
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    built = program.build(build_dir=tmp_path / "layer2")
    device = st_device_ids[0]
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=device) as worker:
        worker.init()
        producer = program.deploy(worker, inputs, built=built, build_dir=tmp_path / "layer2")
        try:
            profile, topology = direct_profile(worker, device)
            checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
            acceptance = export_layer(
                producer,
                tmp_path / "layers" / case / "run",
                layer=2,
                case=case,
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )
            native = program.resident_outputs(producer, acceptance=acceptance)
            lease = native["lease"]
            roots = native["selection_sources"]
            retained_tensor = roots[0].tensor()
            downstream = successor_golden.make_inputs("l3_c2_reuse")
            downstream.incoming["resident"] = native
            expected_l3 = successor_golden.reference(downstream)
            execute = successor.execute_reuse

            def check_read(binding, sample, sources):
                assert lease.state == "reading"
                assert all(a is b for a, b in zip(sources["selection_sources"], roots, strict=True))
                assert sources["pool"] is producer.outputs["main_cache"]["pool"]
                assert sources["pool_binding"] is native["home_tensors"]
                with pytest.raises(ValueError, match="busy"):
                    lease.release()
                with pytest.raises(ValueError, match="overlaps retained"):
                    upload(worker, roots[0].address, bytes(roots[0].nbytes))
                with pytest.raises(ValueError, match="overlaps retained"):
                    program.edge.check_pool(worker, vars(inputs))
                return execute(binding, sample, sources)

            with patch.object(successor, "execute_reuse", side_effect=check_read):
                result = successor.deploy(
                    worker,
                    downstream,
                    built=successor.build(build_dir=tmp_path / "layer3"),
                    build_dir=tmp_path / "layer3",
                    global_offset=producer.next_global_offset,
                )
            try:
                actual = collect(worker, result, expected_l3, specs=tail_fields(result, expected_l3))
                assert all(item["passed"] for item in successor_golden.check(actual, expected_l3).values())
                assert lease.state == "released" and result.completion.finalized
                assert all(root.address.identity not in worker._fixed_allocations for root in roots)
                program.edge.check_pool(worker, vars(inputs))
                with pytest.raises(ValueError, match="lease"):
                    lease.verify(worker, native)
                with (
                    patch.object(worker, "copy_to", side_effect=AssertionError("expired selection reached H2D")),
                    patch.object(worker, "submit", side_effect=AssertionError("expired selection reached submit")),
                    pytest.raises(ValueError, match="stale|revoked"),
                ):
                    worker.device_memory().bind_input(
                        retained_tensor, shape=retained_tensor.shapes, dtype=DataType.UINT8
                    )
            finally:
                result.batch.close()
        finally:
            producer.batch.close()
