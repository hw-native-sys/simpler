# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check C2 projection records and request columns on their physical cores."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16_bytes as encode_bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.context import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_cache import golden as cache_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_qkv import golden
from tests.st.wse.host_build_graph.dsv41.operators.lm_head.program import read_bytes
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program as cache_program
from tests.st.wse.host_build_graph.dsv41.operators.window_cache.program import cache_gamma, cache_inputs
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.program import (
    bf16_rotation,
    bind_window_fields,
    capture_projection_inputs,
    window_plan,
)

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

QUERY = (0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17)
KV = (21, 22, 24, 25, 27, 28, 26, 29, 20, 23)


def test_c2_fields(tmp_path, monkeypatch, st_platform, st_device_ids):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = vars(make_inputs(2, "l2_c2_full"))
    rows = (QUERY,) * 4, (KV,) * 4
    model, workspace = window_plan(inputs, *rows)
    options = inputs["options"]
    q, kv, rotation = capture_projection_inputs(options)
    gamma = encode_bf16(inputs["front"][1])
    cache = cache_inputs(options)
    scales = cache_gamma(options)
    assert len(model) == 120 and workspace == dict.fromkeys(model, 24576)
    for rank in range(80):
        core = 30 * (rank % 4) + rank // 4
        lane = rank % 10
        assert model[core][:256] == gamma[256 * lane : 256 * (lane + 1)]
        if rank // 4 not in QUERY:
            assert len(model[core]) == 256
    for rank in range(64):
        core = 30 * (rank % 4) + QUERY[rank // 4]
        weight = q["wq"][16 * rank : 16 * (rank + 1)].transpose(1, 0, 2)
        scale = q["sq"][:, 512 * rank : 512 * (rank + 1)].transpose(1, 0, 2)
        assert model[core][256:] == weight.tobytes() + scale.tobytes()
    for rank in range(40):
        core = 30 * (rank % 4) + KV[rank // 4]
        weight = kv["wkv"][:, 128 * rank : 128 * (rank + 1)].transpose(1, 0, 2)
        scale = kv["skv"][:, 4 * rank : 4 * (rank + 1)]
        tail = scales[rank % 4].tobytes() if rank < 32 else b""
        assert model[core] == weight.tobytes() + scale.tobytes() + tail

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with SramBinding(worker) as batch:
            roots = bind_window_fields(batch, inputs, *rows)
        try:
            receivers = [30 * r + j for r in range(4) for j in range(30) if j % 3 != 2]
            replicas = [30 * r + j for r in range(4) for j in sorted(QUERY + KV[:8])]
            masks = [30 * r + j for r in range(4) for j in range(2, 30, 3)]
            for name, cores, payload in (
                ("Window", receivers, cache["window"].tobytes()),
                ("slot_storage", receivers, cache["slots"].tobytes()),
                ("rotation", replicas, bf16_rotation(rotation).tobytes()),
                ("K221.gather_mask", masks, bytes(4)),
            ):
                for ep, core in zip(roots[name], cores, strict=True):
                    assert ep.core == core and read_bytes(worker, ep.address, ep.nbytes) == payload
        finally:
            batch.close()


SHAPES = {
    "query": ((8, 512), "bf16"),
    "kv_sum": ((8, 512), "f4"),
    "kv_codes": ((8, 128), "u1"),
    "kv_scales": ((8, 4), "u1"),
}


@pytest.mark.parametrize(
    ("case", "compensated"),
    [
        *(pytest.param(case, True, id=case) for case in ("synthetic", "fixed_batch")),
        pytest.param("synthetic", False, id="synthetic-uncompensated"),
    ],
)
def test_window_qkv(case, compensated, tmp_path, st_platform, st_device_ids, monkeypatch):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    monkeypatch.setenv("DSV41_FIXTURES", str(fixtures))
    inputs = golden.make_inputs(case, fixture_dir=fixtures)
    core_ids = [physical_core_id(owner) for owner in range(CORES)]
    core_ids[0], core_ids[119] = core_ids[119], core_ids[0]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs, core_ids=core_ids, compensated=compensated)
        handle = worker.register(program.build(build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        run = program.launch(worker, handle, binding, config)
        handoff = case == "synthetic" and compensated
        if handoff:
            run.wait(timeout=180)
        else:
            binding["batch"].wait(run, timeout=180)
        values = {
            name: {
                rank: read(worker, endpoint, dtype, shape) for rank, endpoint in binding.output_endpoints[name].items()
            }
            for name, (shape, dtype) in SHAPES.items()
        }
        errors, checked = golden.check_precision(case, values)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        cores = {
            task: {i for i, row in enumerate(calendar["cores"]) if any(job["task"] == task for job in row)}
            for task in (0, 1)
        }
        assert len(cores[0]) == 64 and len(cores[1]) == 40
        assert cores[0].isdisjoint(cores[1]) and 0 in cores[1] and 119 in cores[0]
        if handoff:
            resident = {
                name: dict(binding["outputs"][source], completion=run)
                for name, source in (("kv_sum", "kv_sum"), ("rotation", "kv_rotation"))
            }
            replica = binding["rotations"][0]
            coefficient = resident["rotation"]["coefficients"]
            with pytest.raises(ValueError, match="stale rotation"):
                replica.source(binding["batch"], coefficient[:-1] + bytes([coefficient[-1] ^ 1]))
            cache = cache_program.prepare(
                worker, cache_golden.make_inputs("fixed_batch"), cores=core_ids, upstream=binding, resident=resident
            )
            cache["batch"].close()
            with pytest.raises(ValueError, match="generation"):
                replica.source(cache["batch"], coefficient)
        else:
            binding["batch"].close()
        worker.unregister(handle)
