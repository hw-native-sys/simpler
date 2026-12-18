# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full native L0 execution and original complete output observation."""

import json
import os
from pathlib import Path

from simpler.task_interface import CallConfig, DataType
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.layout import FIELDS

from ...engram.runner import verify_handoff
from .. import context
from . import golden


def _check_attention_sources(front, attention):
    for group, owners in enumerate(FA_GROUPS):
        child, local_group = divmod(group, 4)
        task = attention.task_args_by_device[child]
        for lane, owner in enumerate(owners):
            field_start = (local_group * len(owners) + lane) * len(FIELDS)
            for name, shape, dtype in (
                ("query", (32, 512), DataType.BFLOAT16),
                ("window", (256, 544), DataType.UINT8),
            ):
                expected = front.outputs[name][owner].tensor(shapes=shape, dtype=dtype)
                actual = task.tensor(field_start + FIELDS.index(name))
                assert actual.buffer == expected.buffer and actual.byte_offset == expected.byte_offset
                assert (actual.shapes, actual.strides, actual.dtype) == (
                    expected.shapes,
                    expected.strides,
                    expected.dtype,
                )


def run_case(case, work, *, chip_level=0, stage_placements=None, device_ids=(0, 1, 2, 3)):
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
        inputs = context.make_inputs(0, case)
        expected = context.reference(inputs)
        built = program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
        binding = program.deploy(
            worker,
            inputs,
            built=built,
            stage_placements=stage_placements,
            build_dir=work / "build",
            config=config,
            pto_isa_root=None,
            device_ids=device_ids,
        )
        actual = collect(worker, binding, expected)
        checks = golden.check(actual, expected)
        stages = binding.stages
        _check_attention_sources(stages["front"], stages["swa"])
        for name, rows in (stage_placements or {}).items():
            stage = stages[name]
            slots = [(e.child, e.core) for e in stage.arenas] if name in ("gate", "ffn") else stage.placement
            for child, row in enumerate(rows):
                assert tuple(core for c, core in slots if c == child) == row
        for name in ("gate", "ffn"):
            roots = [stages[name].arenas[r] for r in (0, 30, 60, 90)]
            assert len({e.device_id for e in roots}) == 4
        functional = dict(attention_sources=True, gate_ffn_devices=True)
        if "engram_y" in expected:
            functional["engram"] = verify_handoff(worker, binding, inputs)
        evidence = dict(
            layer=inputs.options["layer"],
            case=case,
            checks=checks,
            functional=functional,
            output_names=sorted(actual),
            next_global_offset=binding.next_global_offset,
            runs=len(binding.runs),
            chip_swimlane_level=int(config.enable_chip_swimlane),
            capture_requested=bool(config.enable_chip_swimlane),
            runtime_config=profile["config"],
            runtime_sha256=profile["config_sha256"],
        )
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        failures = {name: value for name, value in checks.items() if not value["passed"]}
        if failures:
            raise AssertionError(json.dumps(failures, indent=2))
        return evidence
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
