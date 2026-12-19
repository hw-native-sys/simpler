# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reusable compilation/registration interface; Worker ownership stays with the caller."""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, pack_core_list, require_die
from ...common.exchange import native
from ...common.host_binding import encode_bf16, preparation
from .kernels.orchestration.deploy import (
    DOWN_GROUPS,
    DOWN_WIDTHS,
    HIDDEN_OWNERS,
    SLOTS,
    TOKENS,
    WIDTH,
    CombineBinding,
    combine_destinations,
    combine_layout,
    combine_sources,
)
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
    orchestration: bytes
    compute: object

    @property
    def children(self):
        return [(244, self.compute)]

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 30 + [D.SCALAR] * 128,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )


def build(platform="wsesim", *, build_dir, pto_isa_root=None, recipes_bf16=True, compensated_projection=False):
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

    return Program(
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        core("compensated" if compensated_projection else "standard", [D.INOUT] + [D.SCALAR] * 4),
    )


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


def prepare(worker, inputs, *, capacity=None, device_ids=(0, 1, 2, 3), placement=None, batch=None):
    gate = inputs.get("gate")
    if gate is not None:
        capacity = gate["capacity"]
    elif capacity is None:
        capacity = inputs.get("capacity") or 8 * ((max(1, *(len(q) for q, _ in inputs["shards"])) + 7) // 8)
    with preparation(worker, batch, gate) as active:
        return bind(active, inputs, encode_weights(inputs), capacity, device_ids, placement, batch is not None)


def arguments(binding, child, *, group_ids):
    if len(group_ids) != 1 or group_ids[0] not in range(8):
        raise ValueError("FFN requires one group")
    args = TaskArgs()
    for frame in binding["frames"][30 * child : 30 * child + 30]:
        args.add_tensor(frame, TensorArgType.INOUT)
    for value in (
        child,
        *binding["device_ids"],
        group_ids[0],
        binding["capacity"],
        int(binding["keep_down_shards"]),
        *binding["words"],
    ):
        args.add_scalar(value)
    return args


def launch(worker, program, binding, *, group_ids, config=None):
    """Submit four concurrently admitted native FFN calls in one root invocation."""
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    handles = program.register(worker)
    calls = [arguments(binding, child, group_ids=group_ids) for child in range(4)]
    config = CallConfig() if config is None else config

    def root(orch, _args, _config):
        orch.submit_next_level_group(handles, calls, config, workers=list(range(4)))

    return binding["batch"].launch(worker, root), (handles,)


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


@dataclass
class CombineProgram:
    core: object
    orchestration: bytes
    exchange: object

    def register(self, worker, counts):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=[direction for _ in range(count) for direction in (D.INOUT, D.IN, D.IN)]
                    + [D.IN]
                    + [D.SCALAR] * (5 + CORE_LIST_WORDS),
                    func_name="aicpu_combine_entry",
                    config_name="aicpu_combine_config",
                    binary=self.orchestration,
                    children=[(136, self.core)],
                )
            )
            for count in sorted(set(counts))
        }


def build_combine(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Compile the existing independent residual-combine operation."""
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    compute = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.IN] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(root / "incore/combine.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return CombineProgram(
        compute,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        native.build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def prepare_combine(
    worker, experts, routes, mixed, remote, *, sram_offset, global_offset, device_ids=(0, 1, 2, 3), placement=None
):
    memories = require_die(worker, device_ids)
    outputs = [experts[f"slot{slot}_result"] for slot in range(SLOTS)]
    if isinstance(remote, np.ndarray) and remote.shape != (TOKENS, 3, HIDDEN_OWNERS * WIDTH):
        raise ValueError("combine requires remote expert outputs [8,3,5120]")
    sizes, offsets, total = combine_layout()
    sources, indices = combine_sources(outputs, routes, mixed, remote)
    arenas, metadata, receivers = [], [], []
    result = {"x": [], "pre_mix": []}
    frames = combine_destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote, placement)
    for block, frame in enumerate(frames):
        arena = frame.slice(0, total)
        fields = {name: arena.slice(offsets[name], size) for name, size in sizes.items()}
        _upload_combine(worker, arena, bytes(total))
        addresses, spans = [], []
        for slot, stride in enumerate(DOWN_WIDTHS):
            shard, column = divmod(block * WIDTH, stride)
            rows = f"rows_{slot}"
            source = indices[rows] + shard
            if stride == WIDTH:
                spans.append((source, 0, offsets[rows], sizes[rows]))
            else:
                for row in range(TOKENS):
                    spans.append((source, 2 * (row * stride + column), offsets[rows] + 2 * row * WIDTH, 2 * WIDTH))
            addresses.append(fields[rows].address.base)
        _upload_combine(worker, fields["sources"], struct.pack("<4Q", *addresses))
        selections = []
        for token in range(TOKENS):
            spans.append((indices["selection"] + token, 0, offsets["selection_rows"] + 48 * token, 48))
            selections.append(fields["selection_rows"].address.base + 48 * token)
        _upload_combine(worker, fields["selection"], struct.pack("<8Q", *selections))
        if isinstance(remote, np.ndarray):
            _upload_combine(worker, fields["remote"], encode_bf16(remote[:, :, block * WIDTH : (block + 1) * WIDTH]))
        else:
            spans.append((indices["remote"] + block, 0, offsets["remote"], sizes["remote"]))
        spans.append((indices["post_z"] + block, 0, offsets["post_z"], sizes["post_z"]))
        spans.append((indices["ffn_coeff"] + block, 0, offsets["coefficients"], sizes["coefficients"]))
        receivers.append((block, arena, arena, spans))
        meta = frame.slice(total, 7 * 8)
        _upload_combine(
            worker,
            meta,
            struct.pack(
                "<7Q",
                *[
                    offsets[name]
                    for name in ("sources", "selection", "remote", "post_z", "coefficients", "x", "pre_mix")
                ],
            ),
        )
        arenas.append(arena)
        metadata.append(meta)
        for name, values in result.items():
            values.append(fields[name])
    transfers = native.prepare(
        worker,
        [dict(kind="segments", sources=sources, receivers=receivers)],
        memories,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    return CombineBinding(
        TOKENS,
        tuple(arenas),
        tuple(metadata),
        {name: tuple(values) for name, values in result.items()},
        transfers,
        transfers.next_global_offset,
    )


def _upload_combine(worker, endpoint, payload):
    if len(payload) > endpoint.nbytes:
        raise ValueError("payload exceeds its source-declared resident allocation")
    native.upload(worker, endpoint.address, payload)


def _launch_combine(  # noqa: PLR0913 -- the native launch has four concrete Tensor bindings.
    binding,
    orch,
    handles,
    entry,
    members,
    config,
    dependencies,
    *,
    slot=0,
    barriers=False,
    peers=None,
):
    grouped = {}
    for logical in members:
        endpoint = binding.arenas[logical]
        grouped.setdefault(endpoint.child, []).append(logical)
    by_width = {}
    for child, logicals in grouped.items():
        by_width.setdefault(len(logicals), {})[child] = logicals
    complete = []
    for count, children in by_width.items():
        arguments = []
        for child, logicals in children.items():
            args = TaskArgs()
            packed = pack_core_list(binding.arenas[logical].core for logical in logicals)
            for logical in logicals:
                arena, metadata = binding.arenas[logical], binding.metadata[logical]
                endpoints = (
                    (metadata.address + metadata.nbytes).tensor(shapes=(32,), dtype=DataType.UINT8)
                    if peers is None
                    else peers.endpoints[child]
                )
                for tensor, direction in (
                    (arena.tensor(), TensorArgType.INOUT),
                    (metadata.tensor(), TensorArgType.INPUT),
                    (endpoints, TensorArgType.INPUT),
                ):
                    args.add_tensor(tensor, direction)
            # Gather/publish consume an immutable publication. The aggregate is
            # one shared input in this Chip task, not a repeated per-Core writer.
            first_metadata = binding.metadata[logicals[0]]
            transport = (
                (first_metadata.address + first_metadata.nbytes + 64).tensor(shapes=(32,), dtype=DataType.UINT8)
                if peers is None or peers.transport[child] is None
                else peers.transport[child]
            )
            args.add_tensor(transport, TensorArgType.INPUT)
            for scalar in (count, entry, slot, binding.capacity, int(barriers), *packed):
                args.add_scalar(scalar)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        complete.append(orch.submit_next_level_group(handles[count], arguments, config, workers=list(children)))
    return tuple(complete)


def register_combine(worker, program, binding):
    return dict(
        core=program.register(worker, range(1, 31)),
        exchange=program.exchange.register(worker, binding.transfers.counts),
    )


def launch_combine(binding, orch, handles, config, *, dependencies=()):
    ready = binding.transfers.launch(orch, handles["exchange"], config, dependencies=dependencies)
    return _launch_combine(binding, orch, handles["core"], 136, range(80), config, ready)
