# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native compilation and public deployment of the source L0 SWA layer."""

from pathlib import Path

from ...operators.engram import program as engram_program
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from ...operators.hc_ffn import program as hc_program
from ...operators.mla_prolog import program as mla_program
from ...operators.swa import program as swa_program
from ...operators.wo_input import program as input_program
from ...operators.wo_projection import program as projection_program
from .kernels.orchestration.deploy import create_binding, deploy, input_window, output_ffn

__all__ = ["build", "prepare", "launch", "create_binding", "deploy", "input_window", "output_ffn"]


def build(
    platform="wsesim",
    *,
    build_dir,
    pto_isa_root=None,
    publish_layer_output=False,
    recipes_dispatch=False,
    recipes_bf16=False,
    compensated_projection=False,
    wq_b_compensated=False,
):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    programs = {}
    for name, module, flags in (
        ("engram", engram_program, {}),
        ("front", mla_program, {"wq_b_compensated": wq_b_compensated}),
        ("wo_input", input_program, {}),
        ("wo_projection", projection_program, {}),
        ("hc_ffn", hc_program, {}),
        ("gate", gate_program, {"recipes_dispatch": recipes_dispatch}),
        ("ffn", ffn_program, {"recipes_bf16": recipes_bf16, "compensated_projection": compensated_projection}),
    ):
        programs[name] = module.build(platform, build_dir=root / name, pto_isa_root=pto_isa_root, **flags)
    programs["swa"] = swa_program.build_program(root / "swa", pto_isa_root=pto_isa_root)
    if publish_layer_output:
        programs["combine"] = ffn_program.build_combine(platform, build_dir=root / "combine", pto_isa_root=pto_isa_root)
    return programs


def prepare(worker, inputs, *, build_dir, device_ids=(0, 1, 2, 3), built=None):
    """Bind base-L0 inputs without launching any operator."""
    from . import single_submission  # noqa: PLC0415

    return single_submission.prepare(worker, inputs, build_dir=build_dir, device_ids=device_ids, built=built)


def launch(worker, binding, config):
    """Submit the complete native L0 graph once; return its run and registered handle."""
    from . import single_submission  # noqa: PLC0415

    return single_submission.launch(worker, binding, config)
