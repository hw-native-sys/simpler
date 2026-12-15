# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import json

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import OBSERVATION_BYTES
from tests.st.wse.host_build_graph.dsv41.operators.c2_reuse_fa.kernels.orchestration.deploy import deploy
from tests.st.wse.host_build_graph.dsv41.operators.c2_reuse_fa.program import build_program

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, address, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    host = worker.create_buffer(count)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.shm.buf, dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


@pytest.mark.parametrize("case", application.cases)
def test_c2_reuse_fa(case, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = build_program(tmp_path / "build", pto_isa_root=None)
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    views = {}
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def reject_write(*args, **kwargs):
            pytest.fail("invalid C2 inputs reached a device write")

        def run(inputs):
            with monkeypatch.context() as guard:
                guard.setattr(worker, "copy_to", reject_write)
                slots = len(inputs["pool"])
                windows = [worker.device_memory(worker_id=i).get_base_addr(memory="global") for i in range(4)]
                pool_views = tuple(base.tensor(shapes=(slots, 320), dtype=DataType.UINT8) for base in windows)
                for bad in (
                    dict(pool=inputs["pool"][:, :1]),
                    dict(q=inputs["q"][..., :-1]),
                    dict(window=inputs["window"][:, :-1]),
                    dict(visible=inputs["visible"][:, :-1]),
                    dict(visible=np.full((8, 128), 256, "<i4")),
                    dict(sink=inputs["sink"][:32]),
                    dict(ids=[[-1]] * 8),
                    dict(ids=[[128 * len(inputs["table"])]] * 8),
                    dict(pool_binding=pool_views, pool_slots=slots),
                    dict(pool_binding=pool_views[::-1], pool_slots=slots),
                ):
                    with pytest.raises(ValueError):
                        deploy(worker, dict(inputs, **bad), device_ids=devices)

            deployment = deploy(worker, inputs, device_ids=devices)
            handles = program.register(worker, deployment)
            evidence = []
            previous = None
            cleared = []
            for generation in range(2):
                if generation:
                    # Region observations accumulate reads, each generation has an independent measurement.
                    plan = deployment.selection
                    clear = bytes(4 * len(plan.region_binding.regions) * OBSERVATION_BYTES)
                    observations = {
                        (child, core): obs
                        for group in plan.gathers
                        for child, batch in group.items()
                        for _, _, _, _, obs, core in batch
                    }
                    for address, child, rank, spans in plan.region_observations:
                        tensor = observations[child, rank % 30]
                        assert tensor == address.tensor(shapes=(len(clear),), dtype=DataType.UINT8)
                        pool = deployment.fetch_args[child].tensor(7)
                        assert tensor.byte_offset >= pool.byte_offset + int(np.prod(pool.shapes))
                        before = read(worker, address, (len(clear),), "u1")
                        assert bool(np.any(before)) == bool(spans)
                        upload(worker, address, clear)
                        assert not np.any(read(worker, address, (len(clear),), "u1"))
                        cleared.append((rank, tensor.byte_offset, len(clear)))
                config = CallConfig()
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    deployment.launch(orch, handles, config)

                worker.submit(launch).wait(timeout=1800)
                evidence.append(deployment.verify(worker))
                routes = evidence[-1]["selection_routes"]
                receivers = {owner for group in FA_GROUPS for owner in group}
                members = max(receivers) + 1
                assert routes["members"] == routes["receivers"] == members
                assert routes["zero_incoming_members"] == sorted(set(range(members)) - receivers)
                assert routes["local_bytes"] == routes["measured_bytes"] == len(receivers) * 513 * 4
                assert routes["copy_ranges"] == len(receivers) * 4
                attention = {}
                for i, group in enumerate(FA_GROUPS):
                    token, half = divmod(i, 2)
                    bits = read(worker, deployment.output_addresses[token, half], (32, 512), "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                actual = np.stack([attention[group[0]] for group in FA_GROUPS])
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence, cleared_observations=cleared), indent=2)
                + "\n"
            )
            return dict(attention=actual)

        def compare(actual, expected=None, *, atol=0, rtol=0, max_nrms=None, final_check=None):
            if final_check is not None:
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)
                return
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, b in zip(actual, expected, strict=True):
                    delta = np.linalg.norm(a.astype("f8") - b)
                    norm = np.linalg.norm(b.astype("f8"))
                    assert delta <= max_nrms * norm

        application.example(case, run, compare)
    finally:
        worker.close()
