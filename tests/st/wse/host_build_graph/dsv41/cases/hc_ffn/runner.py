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

from ...operators.hc_ffn import program
from ...operators.hc_ffn.kernels.orchestration import layout as L
from . import golden


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, size in views:
            raw = _read(deployment.worker, address, size)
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


def _routes(deployment):
    phases = {phase: dict(local=0, foreign=0) for phase in ("reduce", "gather")}
    for rank in range(80):
        child, _ = deployment.placement[rank]
        binding = deployment.bindings[0]
        table = binding.payloads[child]
        count = len(table) // 32
        records = np.frombuffer(
            _read(deployment.worker, deployment.addresses[rank] + L.OBS, 4 * count * 56),
            dtype=np.dtype(
                [
                    ("base", "<u8"),
                    ("extent", "<u8"),
                    ("relative", "<u8"),
                    ("address", "<u8"),
                    ("bytes", "<u8"),
                    ("device", "<u4"),
                    ("core", "<u4"),
                    ("consumer", "<u4"),
                    ("foreign", "<u4"),
                ]
            ),
        ).reshape(4, count)
        for pe, row in enumerate(records):
            for source, record in enumerate(row):
                # Each PE reduces two 128-byte rows on logical owners 0 and 1.
                # Their reads of one another are overwritten by the later gather.
                if source < 2 and source != rank:
                    phase, chunk = "gather", source
                elif rank < 2:
                    phase, chunk = "reduce", rank
                else:
                    assert record["bytes"] == 0
                    continue
                endpoint = np.frombuffer(
                    table[source * 32 : (source + 1) * 32],
                    dtype=np.dtype(
                        [("sram", "<u8"), ("published", "<u8"), ("extent", "<u8"), ("device", "<u4"), ("core", "<u4")]
                    ),
                )[0]
                source_child, source_core = deployment.placement[source]
                assert (endpoint["device"], endpoint["core"]) == (deployment.device_ids[source_child], source_core)
                remote = int(endpoint["device"]) != deployment.device_ids[child]
                assert (
                    record["base"],
                    record["extent"],
                    record["device"],
                    record["core"],
                    record["consumer"],
                    bool(record["foreign"]),
                ) == (
                    endpoint["sram"],
                    endpoint["extent"],
                    endpoint["device"],
                    endpoint["core"],
                    deployment.device_ids[child],
                    remote,
                )
                relative = int(record["relative"])
                size = int(record["bytes"])
                assert (relative, size) == (256 * pe + 128 * chunk, 128)
                assert relative + size <= int(endpoint["extent"])
                assert record["address"] == int(endpoint["published"] if remote else endpoint["sram"]) + relative
                phases[phase]["foreign" if remote else "local"] += 1
    for result in phases.values():
        assert result["local"] and result["foreign"]
    return dict(
        **{route: sum(result[route] for result in phases.values()) for route in ("local", "foreign")},
        **phases,
    )


def run_case(case, work, *, platform="wsesim", capture=False, device_ids=(0, 1, 2, 3)):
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
        entry = compiled.register(worker)
        worker.init()
        evidence = []

        def run(inputs, owners):
            deployment = program.prepare(
                worker,
                inputs,
                build_dir=work / "communication-build",
                pto_isa_root=None,
                device_ids=device_ids,
                owners=owners,
            )
            config = CallConfig()
            config.enable_chip_swimlane = 2 if capture else 0
            config.output_prefix = str(work / "capture")
            deployment.launch(entry, config=config).wait(timeout=600)
            if deployment.transfers:
                deployment.transfers.verify(worker)
            replicas = [_read(worker, address + L.STATISTICS, 1024) for address in deployment.addresses]
            assert all(value == replicas[0] for value in replicas)
            assert deployment.placement == tuple((owner % 4, owner // 4) for owner in owners)
            evidence.append(dict(owners=owners, **_routes(deployment)))
            return _outputs(deployment)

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
        (work / "routes.json").write_text(json.dumps(evidence, indent=2))
        return dict(case=case, status="PASS", repetitions=2, routes=evidence)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
