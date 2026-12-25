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
from pathlib import Path
from unittest.mock import patch

from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.gate.audit import audit
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.operators.gate import program

from . import application, golden


def collect(worker, binding):
    fields = program.output_bindings(worker, binding, observe_dispatch=True)
    cap = binding["capacity"]
    views = {
        "selected": {rank: read(worker, endpoint, "u1", (1, 24)) for rank, endpoint in enumerate(fields["selected"])},
        "weights": {rank: read(worker, endpoint, "<f4", (1, 6)) for rank, endpoint in enumerate(fields["weights"])},
    }
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        views[prefix + "slot_count"] = {
            rank: read(worker, endpoint, "u1", (1, 8))
            for rank, endpoint in zip(members, fields[prefix + "count"], strict=True)
        }
        for suffix, width in (("q", 5120), ("s", 160)):
            views[prefix + "expert_input_" + suffix] = {
                rank: read(worker, endpoint, "u1", (cap, width))
                for rank, endpoint in zip(members, fields[prefix + "expert_input_" + suffix], strict=True)
            }
        if slot < 3:
            rank = members[0]
            views[prefix + "map"] = {rank: read(worker, fields[prefix + "map"][0], "u1", (cap, 8))}
            for row in range(cap):
                views[prefix + f"index_{row}"] = {rank: read(worker, fields[prefix + f"index_{row}"][0], "u1", (1, 4))}
                views[prefix + f"weight_{row}"] = {
                    rank: read(worker, fields[prefix + f"weight_{row}"][0], "<f4", (1, 1))
                }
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
        arenas = tuple(
            tensor_endpoint(
                binding["frames"][owner],
                worker.device_memory(worker_id=owner // 30),
                child=owner // 30,
                core=owner % 30,
                device_id=device_ids[owner // 30],
            )
            for owner in binding["owners"]
        )
        roots = [arenas[rank] for rank in (0, 30, 60, 90)]
        assert len({endpoint.device_id for endpoint in roots}) == 4
        assert [sum(endpoint.child == child for endpoint in arenas[:80]) for child in range(4)] == [20] * 4
        assert [endpoint.core for endpoint in roots] == [0] * 4
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        evidence = []
        calls = []
        arguments = program.arguments

        def capture(*args, **kwargs):
            call = arguments(*args, **kwargs)
            calls.append(call)
            return call

        previous_views = None
        for repeat in range(repeats):
            calls.clear()
            with patch.object(program, "arguments", capture):
                run_handle, registrations = program.launch(worker, compiled, binding, config=config, group_ids=(0, 1))
            try:
                run_handle.wait(timeout=600)
            finally:
                for registration in reversed(registrations):
                    worker.unregister(registration)
            report = audit(binding, calls)
            views = collect(worker, binding)
            snapshot = {name: {rank: v.tobytes() for rank, v in rows.items()} for name, rows in views.items()}
            if previous_views is not None:
                assert snapshot == previous_views
            previous_views = snapshot
            errors = []
            for check in application.final_checks.values():
                failure, _ = check(case, views)
                errors.extend(failure)
            if errors:
                raise AssertionError("\n".join(errors))
            evidence.append(
                dict(
                    repeat=repeat,
                    audit=report,
                    placement=[list((endpoint.child, endpoint.core, endpoint.device_id)) for endpoint in arenas],
                )
            )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2))
        binding["batch"].close()
        return evidence
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
