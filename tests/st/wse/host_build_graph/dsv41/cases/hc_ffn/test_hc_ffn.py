# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native execution adapter for the original HC_FFN fixed_batch case."""
import json
import hashlib

import numpy as np
import pytest
from ...operators.hc_ffn import program
from ...operators.hc_ffn.kernels.orchestration import deploy
from . import application
from .fixtures import hc_ffn_weights

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


def read(worker, address, size):
    buffer = worker.create_buffer(size)
    try:
        worker.copy_from(buffer, address)
        return bytes(buffer.shm.buf)
    finally:
        worker.release_buffer(buffer)


def collect(worker, bases):
    views = {name: {} for name in ("post_z", "xffn", "ffn_coeff")}
    for rank in range(deploy.OWNER_COUNT):
        d, c = deploy.placement(rank)
        raw = read(worker, bases[d][c], deploy.ARENA_BYTES)
        for name, field, dtype, shape in (
            ("post_z", "PostZ", "<u2", (32, 64)),
            ("xffn", "Norm", "<u2", (8, 64)),
            ("ffn_coeff", "Coefficients", "<f4", (8, 24)),
        ):
            value = np.frombuffer(raw, dtype=dtype, offset=deploy.OFFSETS[field],
                                  count=int(np.prod(shape))).reshape(shape).copy()
            if dtype == "<u2":
                value = (value.astype("<u4") << 16).view("<f4")
            views[name][rank] = value
    return views


@pytest.mark.parametrize("case", application.cases)
def test_hc_ffn(hc_ffn_workspace, st_platform, st_device_ids, case):
    from simpler import Worker  # noqa: PLC0415 -- Native ABI loads only for device execution.
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    root = hc_ffn_workspace / "hc_ffn"
    root.mkdir(parents=True, exist_ok=True)
    callable_ = program.build(root / "build")
    worker = Worker(level=3, transport="local", platform=st_platform, runtime="host_build_graph",
                    device_ids=list(st_device_ids), num_sub_workers=0)
    handle = worker.register(callable_)
    views = {}

    configs = []
    for stage, name in enumerate(program.STAGES):
        for part, _ in enumerate(program.phases(stage)):
            cfg = CallConfig()
            cfg.enable_chip_swimlane = 2
            cfg.output_prefix = str(root / "results" / case / name / f"phase{part}")
            configs.append(cfg)

    def run(inputs):
        program.upload_inputs(worker, bindings, dict(inputs, **hc_ffn_weights(inputs["native_root"])))
        (root / "inputs.json").write_text(json.dumps(
            {name: hashlib.sha256(inputs[name].tobytes()).hexdigest()
             for name in ("attention", "residual", "coeff")}, indent=2))
        program.launch(worker, handle, bindings, configs=configs)
        return {name: (name, value) for name, value in collect(worker, bindings["local"]).items()}

    def compare(output, *, final_check):
        assert final_check == "operator_precision"
        name, value = output
        views[name] = value

    try:
        worker.init()
        memory = [worker.device_memory(worker_id=d) for d in range(4)]
        bindings = program.bind(memory, st_device_ids)
        application.example(case, run, compare)
        np.savez(root / "actual.npz", **{name: application.golden.gather(value) for name, value in views.items()})
        errors, elements = application.final_checks["operator_precision"](case, views)
        (root / "result.json").write_text(json.dumps(
            dict(case=case, passed=not errors, elements=elements, errors=errors), indent=2))
        assert not errors, errors
    finally:
        worker.close()
