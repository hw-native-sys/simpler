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
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...common.exchange.native import upload
from ...common.fixed_global_regions import native_span
from ...common.host_binding import tensor_endpoint
from ...operators.hc_ffn import program
from ...operators.hc_ffn.kernels.orchestration import layout as L
from . import golden


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    result = {}
    for name, views in program.output_bindings(worker, deployment).items():
        values = []
        for endpoint in views:
            raw = _read(worker, endpoint.address, endpoint.nbytes)
            if name == "ffn_coeff":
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

        deployment = None

        def run(inputs, owners):
            nonlocal deployment
            if deployment is None:
                deployment = program.prepare(worker, inputs, device_ids=device_ids, owners=owners)
            else:
                payload = program.encode(inputs)
                base, extent = native_span(deployment["weights"])
                assert len(payload) == extent
                home = worker.device_memory(worker_id=0).get_base_addr(memory="global")
                upload(worker, home + (base - home.base), payload)
                frames = dict(zip(deployment["placement"], deployment["rank_frames"], strict=True))
                worker.release_buffer(deployment["routing"])
                deployment = program.prepare(
                    worker,
                    dict(inputs, weights=deployment["weights"]),
                    device_ids=device_ids,
                    owners=owners,
                    frames=tuple(
                        frames[child, owner // 4] for child in range(4) for owner in owners if owner % 4 == child
                    ),
                )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            run_handle, registrations = program.launch(worker, compiled, deployment, config=config, group_id=0)
            try:
                run_handle.wait(timeout=600)
            finally:
                for registration in reversed(registrations):
                    worker.unregister(registration)
            replicas = []
            for (child, core), tensor in zip(deployment["placement"], deployment["rank_frames"], strict=True):
                frame = tensor_endpoint(
                    tensor,
                    worker.device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=device_ids[child],
                )
                replicas.append(_read(worker, frame.address + L.STATISTICS, 1024))
            assert all(value == replicas[0] for value in replicas)
            assert deployment["placement"] == tuple((owner % 4, owner // 4) for owner in owners)
            return _outputs(worker, deployment)

        inputs = golden.make_inputs(case)
        for owners, amplitude in ((tuple(range(80)), 1.0), (tuple(range(1, 80)) + (0,), -(2.0**-13))):
            # Reuse the same SRAM/GM ranges with different payloads and a different rank-to-Core mapping.
            run_inputs = dict(inputs)
            for name in ("attention", "residual"):
                value = (inputs[name].astype("<u4") << 16).view("<f4")
                run_inputs[name] = ((value * np.float32(amplitude)).view("<u4") >> 16).astype("<u2")
            outputs = run(run_inputs, owners)
            errors, _ = golden.check_precision(case, run_inputs, outputs)
            assert not errors, "\n".join(errors)
        return dict(case=case, status="PASS", repetitions=2)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
