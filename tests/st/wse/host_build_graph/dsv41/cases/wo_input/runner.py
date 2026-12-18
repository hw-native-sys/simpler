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
from pathlib import Path

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...operators.wo_input import program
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


def run_case(case, work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=platform,
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        entry = compiled.register(worker)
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
            deployment.launch(entry, config=config).wait(timeout=600)
            return _outputs(deployment)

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
