# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reusable compilation/registration interface; Worker ownership stays with the caller."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, launch_registered, preparation
from ...common.orchestration.native_arguments import StageViews
from ...common.role_frames import root_arguments
from ...common.topology import device_id, placement_override
from .kernels.orchestration.deploy import DOWN_GROUPS, HIDDEN_OWNERS, LOCAL_TOKENS, WIDTH, bind_combine
from .kernels.orchestration.deploy import prepare as bind


def encode_weight(weight, slot):
    transposed = weight.T.copy()
    if slot < 3:
        return (transposed[:, ::2] | (transposed[:, 1::2] << 4)).tobytes()
    return transposed.tobytes()


def down_partition(revised):
    import numpy as np  # noqa: PLC0415

    tiles = np.arange(37)
    if revised:
        return (160 * np.minimum(tiles, 32)).astype("<u4")
    return (16 * (320 * tiles // 36)).astype("<u4")


class Compiler(KernelCompiler):
    def __init__(self, platform, *, recipes_bf16):
        super().__init__(platform)
        self.recipes_bf16 = recipes_bf16

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            *(["-DDSV41_FFN_RECIPES_BF16"] if self.recipes_bf16 else []),
        ]


@dataclass
class Program:
    compute: object

    orchestration: bytes | None = None

    def register(self, worker, args=None):
        signature = [D.INOUT] * 120 + [D.SCALAR] * 63
        if args is not None:
            signature = [D.INOUT] * 120 + [D.IN] * (args.tensor_count() - 120) + [D.SCALAR] * args.scalar_count()
        return worker.register(
            ChipCallable.build(
                signature=signature,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )

    @property
    def children(self):
        return [(244, self.compute)]


def build(
    platform="wsesim", *, build_dir, pto_isa_root=None, recipes_bf16=True, compensated_projection=False, standalone=True
):
    """Build the selected arithmetic mode and the shared FFN deployment."""
    compiler = Compiler(platform, recipes_bf16=recipes_bf16)
    root = Path(__file__).parent / "kernels"
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    def core(name, signature):
        target = build_dir / name
        target.mkdir(parents=True, exist_ok=True)
        return CoreCallable.build(
            signature=signature,
            binary=compiler.compile_incore(
                str(root / "incore" / f"{name}.cpp"),
                core_type="",
                build_dir=target,
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )

    program = Program(core("compensated" if compensated_projection else "standard", [D.INOUT] + [D.SCALAR] * 4))
    if standalone:
        source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
        program.orchestration = compiler.compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return program


def encode_weights(inputs):
    """Encode six complete logical matrices per source expert slot."""
    import numpy as np  # noqa: PLC0415

    weights = inputs["expert_weights"]
    seed = inputs.get("options", {}).get("seed", 41112)
    parts = []
    for slot in range(4):
        for part in range(2):
            if slot == 3 and "shared_weights" in inputs:
                matrix, scales = inputs["shared_weights"]
                full = np.asarray(matrix)[:, 2304 * part : 2304 * (part + 1)].T
                scale = np.asarray(scales)[:, 2304 * part : 2304 * (part + 1)].transpose(1, 0, 2).reshape(2304, 160)
            else:
                panels = [weights(seed, slot, panel, part, 64, 5120) for panel in range(36)]
                full = np.concatenate([panel[0] for panel in panels])
                scale = np.concatenate([panel[1] for panel in panels])
            parts.extend((encode_weight(full, slot), np.asarray(scale, "u1").tobytes()))
        boundaries = down_partition(False)
        panels = [
            weights(seed, slot, panel, 2, int(last - first), 2304)
            for panel, (first, last) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True))
        ]
        parts.extend(
            (
                encode_weight(np.concatenate([panel[0] for panel in panels]), slot),
                np.concatenate([panel[1] for panel in panels]).astype("u1", copy=False).tobytes(),
            )
        )
    return b"".join(parts)


def prepare(worker, inputs, *, capacity=None, device_ids=None, placement=None, batch=None):
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    gate = inputs.get("gate")
    if gate is not None:
        capacity = gate["capacity"]
    elif capacity is None:
        capacity = inputs.get("capacity") or 8 * ((max(1, *(len(q) for q, _ in inputs["shards"])) + 7) // 8)
    with preparation(worker, batch, gate) as active:
        result = bind(active, inputs, encode_weights(inputs), capacity, device, placement, batch is not None)
        return result


def stage_views(binding, *, group_ids):
    """Build one flat L2 stage view blueprint matching the standalone FFN Root."""
    if len(group_ids) != 1 or group_ids[0] not in range(8):
        raise ValueError("FFN requires one group")
    from simpler.task_interface import TensorArgType  # noqa: PLC0415

    args = StageViews()
    for frame in binding["frames"]:
        args.add_tensor(frame, TensorArgType.INOUT)
    args.add_scalar(group_ids[0], binding["capacity"], int(binding["keep_down_shards"]))
    words = binding["words"]
    if len(words) != 120 or any(type(word) is not int or not 0 <= word < (1 << 32) for word in words):
        raise ValueError("FFN rank words must use the single 32-bit encoding")
    for lo, hi in zip(words[::2], words[1::2], strict=True):
        args.add_scalar(lo | (hi << 32))
    return args


def arguments(binding, *, group_ids):
    if len(group_ids) != 1 or group_ids[0] not in range(8):
        raise ValueError("FFN requires one group")
    sources = tuple(view for row in binding["sources"] for view in row.values())
    header = (group_ids[0], binding["capacity"], int(binding["keep_down_shards"]))
    return root_arguments(binding, header, sources)


def launch(worker, program, binding, *, group_ids, config=None):
    args = arguments(binding, group_ids=group_ids)
    return launch_registered(worker, binding["batch"], lambda: program.register(worker, args), args, config)


def _root_outputs(worker, binding):
    if worker is not binding["worker"]:
        raise ValueError("FFN outputs belong to another Worker")
    return {
        f"slot{slot}_result": (_field(binding, members[0], f"{slot}_output"),)
        for slot, members in enumerate(DOWN_GROUPS)
    }


def output_bindings(worker, binding):
    """Expose complete roots and the standalone numerical checks' hidden views."""
    from ...common.deployment import EXPERT_UP  # noqa: PLC0415

    result = _root_outputs(worker, binding)
    for slot, members in enumerate(EXPERT_UP):
        for suffix in ("q", "s"):
            result[f"slot{slot}_expert_full_{suffix}"] = tuple(
                _field(binding, rank, f"{slot}_{suffix}") for rank in members[:20]
            )
    return result


def _field(binding, rank, name):
    return binding["plans"][rank].endpoint(name)


def _down_shards(binding, field):
    return {
        f"slot{slot}_result": tuple(_field(binding, rank, f"{slot}_{field}") for rank in sorted(members))
        for slot, members in enumerate(DOWN_GROUPS)
    }


def combine_inputs(binding):
    """Return the eight local tokens in ascending logical column order."""
    if not binding["keep_down_shards"]:
        raise ValueError("FFN combine requires keep_down_shards and canonical Gate origins")
    return _down_shards(binding, "packed")


def resident_outputs(binding):
    """Expose all capacity rows as logical Down shards or as four complete roots."""
    if binding["keep_down_shards"]:
        return _down_shards(binding, "local")
    return _root_outputs(binding["worker"], binding)


def build_combine_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Build the residual kernel for the layer's ordered FFN tail."""
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.SCALAR, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(root / "incore/combine.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def prepare_combine(batch, experts, routes, mixed, remote, *, device_ids, group_id):
    """Use the layer's pending Down, Gate and HC fields and the caller's EP returns."""
    if isinstance(remote, np.ndarray):
        if remote.shape != (LOCAL_TOKENS, 3, HIDDEN_OWNERS * WIDTH):
            raise ValueError("Combine requires remote expert outputs [8,3,5120]")
        remote = tuple(encode_bf16(remote[:, :, col : col + WIDTH]) for col in range(0, remote.shape[2], WIDTH))
    return bind_combine(batch, experts, routes, mixed, remote, device_ids, group_id)
