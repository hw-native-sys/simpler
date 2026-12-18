# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole source cases only; imports and collection never initialize a Worker."""

import json
import os
import struct
from pathlib import Path

from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP, balanced_expert_placement
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import ENDPOINT_BYTES
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.deploy import DOWN_GROUPS

from . import application, golden


def collect(worker, binding):
    fields, cap = binding.fields, binding.capacity
    views = {}

    for slot, producers in enumerate(EXPERT_UP):
        for suffix, width in (("q", 2304), ("s", 72)):
            views[f"slot{slot}_expert_full_{suffix}"] = {
                rank: read(worker, fields[f"{slot}_{suffix}"][rank], "u1", (cap, width)) for rank in producers[:20]
            }
        root = DOWN_GROUPS[slot][0]
        views[f"slot{slot}_result"] = {root: read(worker, fields[f"{slot}_output"][root], "bf16", (cap, 5120))}
    return views


def run_case(case, work, *, repeats=2, chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    assert profile["config_sha256"] == digest(L25_CONFIG)
    assert profile["hardware"]["core_count"] == 30 and profile["hardware"]["pe_per_core"] == 4
    for path, sha in profile["binaries"].items():
        assert digest(path) == sha
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    )
    try:
        compiled = program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        inputs = golden.make_inputs(case)
        binding = program.prepare(worker, inputs, device_ids=device_ids)
        roots = [binding.arenas[rank] for rank in (0, 30, 60, 90)]
        assert len({endpoint.device_id for endpoint in roots}) == 4
        assert [sum(endpoint.child == child for endpoint in binding.arenas[:80]) for child in range(4)] == [20] * 4
        normal = balanced_expert_placement(device_ids)
        if inputs["options"].get("remapped"):
            assert [endpoint.core for endpoint in roots] == [29] * 4
            assert [(endpoint.child, endpoint.core, endpoint.device_id) for endpoint in binding.arenas] == [
                (3 - child, 29 - core, device_ids[3 - child]) for child, core, _device in normal
            ]
        else:
            assert [endpoint.core for endpoint in roots] == [0] * 4
        for slot, consumers in enumerate(DOWN_GROUPS):
            root_device = binding.arenas[consumers[0]].device_id
            table = binding.publish_peers[slot].payloads[0]
            for source in range(len(consumers)):
                _sram, published, _extent, device, _core, direct, _reserved = struct.unpack_from(
                    "<QQQIIII", table, source * ENDPOINT_BYTES
                )
                assert direct and not published, (slot, source, device, root_device, published)
        handles = binding.register(worker, compiled)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        evidence = []
        for repeat in range(repeats):

            def submit(orch, _args, _config):
                binding.launch(orch, handles, config)

            worker.submit(submit).wait(timeout=600)
            views = collect(worker, binding)
            errors = []
            for check in application.final_checks.values():
                failure, _ = check(case, views)
                errors.extend(failure)
            if errors:
                raise AssertionError("\n".join(errors))
            evidence.append(
                dict(
                    repeat=repeat,
                    placement=[
                        list((endpoint.child, endpoint.core, endpoint.device_id)) for endpoint in binding.arenas
                    ],
                )
            )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2))
        return evidence
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
