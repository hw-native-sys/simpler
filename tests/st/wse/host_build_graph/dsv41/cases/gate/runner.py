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

from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.operators.gate import program

from . import application, golden


def collect(worker, binding):
    fields, cap = binding.fields, binding.capacity
    views = {}
    views["selected"] = {rank: read(worker, fields["selection"][rank].slice(0, 24), "u1", (1, 24)) for rank in range(8)}
    views["weights"] = {rank: read(worker, fields["selection"][rank].slice(24, 24), "<f4", (1, 6)) for rank in range(8)}
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        views[prefix + "slot_count"] = {rank: read(worker, fields["count"][rank], "u1", (1, 8)) for rank in members}
        for suffix, width in (("q", 5120), ("s", 160)):
            views[prefix + "expert_input_" + suffix] = {
                rank: read(worker, fields["input_" + suffix][rank], "u1", (cap, width)) for rank in members
            }
        if slot < 3:
            rank = members[0]
            views[prefix + "map"] = {rank: read(worker, fields["map"][rank], "u1", (cap, 8))}
            for row in range(cap):
                views[prefix + f"index_{row}"] = {
                    rank: read(worker, fields["pair"][rank].slice(8 * row, 4), "u1", (1, 4))
                }
                views[prefix + f"weight_{row}"] = {
                    rank: read(worker, fields["pair"][rank].slice(8 * row + 4, 4), "<f4", (1, 1))
                }
    return views


def run_case(case, work, *, repeats=2, capture=False, device_ids=(0, 1, 2, 3)):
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
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        compiled = program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        inputs = golden.make_inputs(case)
        binding = program.prepare(worker, inputs, device_ids=device_ids)
        roots = [binding.arenas[rank] for rank in (0, 30, 60, 90)]
        assert len({endpoint.device_id for endpoint in roots}) == 4
        assert [sum(endpoint.child == child for endpoint in binding.arenas[:80]) for child in range(4)] == [20] * 4
        assert [endpoint.core for endpoint in roots] == [0] * 4
        assert len(binding.to_roots.observations) == 91
        assert {record[2] for record in binding.to_roots.observations} == {91}
        assert len(binding.dispatch.observations) == 120
        assert {record[2] for record in binding.dispatch.observations} == {120}
        handles = binding.register(worker, compiled)
        config = CallConfig()
        config.enable_chip_swimlane = 2 if capture else 0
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
            routes = binding.verify(worker)
            evidence.append(
                dict(
                    repeat=repeat,
                    routes=routes,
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
