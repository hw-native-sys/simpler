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
from ...common.role_frames import root_arguments
from ...common.topology import device_id, placement_override
from .kernels.orchestration.deploy import DOWN_GROUPS, HIDDEN_OWNERS, LOCAL_TOKENS, WIDTH, bind_combine, weight_matrices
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


@dataclass
class Program:
    compute: object

    orchestration: bytes
    platform: str = "wsesim"

    def register(self, worker, args=None):
        signature = [D.INOUT] * 120 + [D.SCALAR] * 123
        if args is not None:
            blocks = args.scalar_count() - 3
            signature = [D.INOUT] * blocks + [D.IN] * (args.tensor_count() - blocks) + [D.SCALAR] * args.scalar_count()
        return worker.register(
            ChipCallable.build(
                platform=self.platform,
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


def draft_weight_shards(inputs):
    """Partition routed FP4 and shared FP8 weights in logical rank order."""
    slots = (0, 3)
    matrices = weight_matrices(encode_weights(inputs, slots=slots), slots=slots)
    result = []
    for rank in range(80):
        up = bytes(64)
        if rank < 60:
            if rank < 24:
                matrix, pack, start, width = matrices[0], 2, rank * 96, 96
            else:
                matrix, pack, start, width = matrices[1], 1, (rank - 24) * 64, 64
            up = b"".join(
                matrix[i][:, start // pack : (start + width) // pack].tobytes()
                + matrix[i + 1][start : start + width].tobytes()
                for i in (0, 2)
            )
        down = b"".join(
            matrix[4][:, rank * 64 // pack : (rank + 1) * 64 // pack].tobytes()
            + matrix[5][rank * 64 : (rank + 1) * 64].tobytes()
            for matrix, pack in zip(matrices, (2, 1), strict=True)
        )
        result.append((up, down))
    return result


def draft_children(*, build_dir):
    """Build the Draft ffn variant with its own block signature."""
    compiler = KernelCompiler("wsesim")
    root = Path(__file__).parent / "kernels/incore"
    children = []
    for kernel, source, signature in (
        (244, "draft.cpp", [D.IN] * 4 + [D.OUT] * 2 + [D.INOUT]),
        (136, "draft_combine.cpp", [D.IN] * 7 + [D.OUT] * 2 + [D.SCALAR]),
    ):
        target = Path(build_dir) / str(kernel)
        target.mkdir(parents=True, exist_ok=True)
        core = CoreCallable.build(
            signature=signature,
            binary=compiler.compile_incore(
                str(root / source),
                core_type="",
                build_dir=target,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
        children.append((kernel, core))
    return children


def draft_orchestration(*, build_dir):
    return KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/draft.cpp"), build_dir=build_dir
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None, compensated_projection=False):
    """Build the selected arithmetic mode and the shared FFN deployment."""
    compiler = KernelCompiler(platform)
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

    compute = core("compensated" if compensated_projection else "standard", [D.INOUT, D.IN] + [D.SCALAR] * 14)
    source = root / "orchestration/orchestration.cpp"
    orchestration = compiler.compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(compute, orchestration, platform)


def encode_weights(inputs, *, slots=range(4)):
    """Encode six complete logical matrices per source expert slot."""
    import numpy as np  # noqa: PLC0415

    weights = inputs["expert_weights"]
    seed = inputs.get("options", {}).get("seed", 41112)
    parts = []
    for slot in slots:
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


def _header(binding, *, group_ids):
    if len(group_ids) != 1 or group_ids[0] not in range(8):
        raise ValueError("FFN requires one group")
    packing = int(binding["keep_down_shards"]) | (int(binding.get("ep2", False)) << 1)
    return (group_ids[0], binding["capacity"], packing)


def stage_views(binding, *, group_ids):
    return root_arguments(binding, _header(binding, group_ids=group_ids), (), ranks=len(binding["words"]))


def arguments(binding, *, group_ids):
    header = _header(binding, group_ids=group_ids)
    sources = tuple(view for row in binding["sources"] for view in row.values())
    return root_arguments(binding, header, sources, ranks=len(binding["words"]))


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
    """Return local tokens followed by EP2 peer tokens, in logical column order."""
    if not binding["keep_down_shards"]:
        raise ValueError("FFN combine requires keep_down_shards and canonical Gate origins")

    def packed(rank, slot):
        if binding["ep2"] and slot < 3:
            # Gate dispatches both origins in canonical order, even when capacity exceeds 16.
            return _field(binding, rank, f"{slot}_local").slice(0, 2 * LOCAL_TOKENS * WIDTH * 2)
        return _field(binding, rank, f"{slot}_packed")

    return {
        f"slot{slot}_result": tuple(packed(rank, slot) for rank in sorted(members))
        for slot, members in enumerate(DOWN_GROUPS)
    }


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
        signature=[D.INOUT, D.IN] + [D.SCALAR] * 16,
        binary=compiler.compile_incore(
            str(root / "incore/combine.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def prepare_combine(batch, experts, routes, mixed, remote, *, device_ids, group_id):
    """Use precomputed EP returns or exchange them with an Ep2Config."""
    if isinstance(remote, np.ndarray):
        if remote.shape != (LOCAL_TOKENS, 3, HIDDEN_OWNERS * WIDTH):
            raise ValueError("Combine requires remote expert outputs [8,3,5120]")
        remote = tuple(encode_bf16(remote[:, :, col : col + WIDTH]) for col in range(0, remote.shape[2], WIDTH))
    return bind_combine(batch, experts, routes, mixed, remote, device_ids, group_id)
