# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import json
import os
import struct
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...common.exchange.native import upload
from ...operators.wo_projection import program
from ...operators.wo_projection.kernels.orchestration import layout
from ..common.golden.numerics import bf16
from . import application


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, size in views:
            raw = _read(deployment.worker, address, size)
            if name in ("codes", "scales"):
                value = np.frombuffer(raw, "u1").reshape(8, -1)
            elif name == "ffn_coeff":
                value = np.frombuffer(raw, "<f4").reshape(8, 24)
            else:
                value = (
                    (np.frombuffer(raw, "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(32 if name == "post_z" else 8, 64)
                )
            values.append(value)
        result[name] = np.stack(values)
    return result


def _invalidate_previous_result(deployment):
    """Poison each reused producer and final shard before resubmission."""
    partial = np.full((8, 5120), np.nan, dtype="<f4").tobytes()
    for rank in range(64):
        upload(deployment.worker, deployment.addresses[rank] + layout.PARTIAL, partial)
    for address, size in deployment.output_bindings()["attention_out"]:
        upload(deployment.worker, address, b"\xff" * size)


def _check_reduce_scatter(deployment, shards):
    """Check the full FP32 producer order and the two 32-column slices of every owner."""
    assert np.isfinite(shards).all(), "WO output was not refreshed"
    assert shards.shape == (80, 8, 64)
    binding = deployment.bindings[0]
    assert binding.publications == (None,) * 64
    total = np.zeros((8, 5120), dtype="<f4")
    # Check every consumer's actual peer table, including the direct SRAM bit.
    for rank in range(64):
        child, core = deployment.placement[rank]
        source = deployment.addresses[rank] + layout.PARTIAL
        for table in binding.payloads:
            entry = struct.unpack_from("<QQQIIII", table, rank * struct.calcsize("<QQQIIII"))
            assert entry == (source.base, 0, total.nbytes, deployment.device_ids[child], core, 1, 0)
        payload = _read(deployment.worker, source, total.nbytes)
        partial = np.frombuffer(payload, dtype="<f4").reshape(total.shape)
        assert np.isfinite(partial).all(), f"WO partial {rank} was not refreshed"
        total += partial
    expected = bf16(total).reshape(8, 80, 64).transpose(1, 0, 2)
    np.testing.assert_array_equal(shards, expected)


def run_case(case, work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        worker.init()

        def run(inputs):
            deployment = program.prepare(
                worker,
                inputs,
                build_dir=work / "communication-build",
                pto_isa_root=None,
                device_ids=device_ids,
            )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            if repetition:
                _invalidate_previous_result(deployment)
            entry = deployment.register(worker, compiled)
            deployment.launch(entry, config=config).wait(timeout=600)
            worker.unregister(entry.handle)
            values = _outputs(deployment)
            _check_reduce_scatter(deployment, values["attention_out"])
            return values

        def compare(actual, expected=None, *, final_check=None):
            if final_check is None:
                np.testing.assert_array_equal(actual, expected)
            else:
                views = {name: {rank: shard for rank, shard in enumerate(array)} for name, array in outputs.items()}
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)

        # The same SRAM/GM region is reused only after all consumers complete.
        for repetition in range(2):
            outputs = {}

            def collect(inputs):
                nonlocal outputs
                outputs = run(inputs)
                return outputs

            application.example(case, collect, compare)
        return dict(case=case, status="PASS", repetitions=2)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
