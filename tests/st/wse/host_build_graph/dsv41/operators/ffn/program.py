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

from ...common.deployment import CORE_LIST_WORDS, balanced_expert_placement, pack_core_list, require_die
from ...common.exchange import native
from ...common.host_binding import encode_bf16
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
    directory: object

    @property
    def children(self):
        return [(244, self.compute), (219, self.directory)]

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 120 + [D.IN] * 121 + [D.INOUT] + [D.SCALAR] * 12,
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

    from ...common.orchestration.transport import build_directory  # noqa: PLC0415

    return Program(
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        core("compensated" if compensated_projection else "standard", [D.INOUT] + [D.IN] * 22 + [D.SCALAR] * 8),
        build_directory(platform, build_dir=build_dir / "directory", pto_isa_root=pto_isa_root),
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


def prepare(
    worker,
    inputs,
    *,
    capacity=None,
    device_ids=(0, 1, 2, 3),
    global_offset=0x100000,
    placement=None,
    frames=None,
):
    """Upload Host weights once, bind pending Gate frames, then reserve FFN outputs."""
    import numpy as np  # noqa: PLC0415
    from simpler.task_interface import DataType, Tensor  # noqa: PLC0415

    from ...common import fixed_global_regions  # noqa: PLC0415
    from ...common.exchange.native import upload  # noqa: PLC0415
    from .kernels.orchestration.deploy import prepare as prepare_binding  # noqa: PLC0415

    memories = [worker.device_memory(worker_id=child) for child in range(4)]
    owners = tuple(
        30 * child + core
        for child, core, _device in balanced_expert_placement(
            device_ids, placement=placement, remapped=inputs.get("options", {}).get("remapped", False)
        )
    )
    if capacity is None:
        capacity = inputs.get("capacity")
    gate_stage = inputs.get("gate")
    cursor = global_offset
    source_upload = None
    if gate_stage is not None:
        if gate_stage["worker"] is not worker or tuple(gate_stage["device_ids"]) != tuple(device_ids):
            raise ValueError("FFN Gate source belongs to another Worker or Device mapping")
        # Logical ranks identify operands even when Gate and FFN use different physical Cores.
        source = tuple(gate_stage["frames"][owner] for owner in gate_stage["owners"])
        capacity = gate_stage["capacity"]
        inputs = dict(inputs, gate_offsets=gate_stage["gate_offsets"])
    else:
        shards = inputs["shards"]
        if capacity is None:
            capacity = 8 * ((max(1, *(len(q) for q, _s in shards)) + 7) // 8)
        rows = []
        for q, scale in shards:
            count = len(q)
            if count > capacity:
                raise ValueError("FFN input exceeds its declared capacity")
            codes = np.zeros((capacity, 5120), "u1")
            scales = np.zeros((capacity, 160), "u1")
            codes[:count], scales[:count] = q, scale
            rows.append(codes.tobytes() + scales.tobytes() + np.asarray([count], "<u8").tobytes() + bytes(capacity * 8))
        payload = b"".join(rows)
        address = memories[0].get_base_addr(memory="global") + cursor
        fixed_global_regions.claim(worker, [("FFN complete input", address.base, len(payload))])
        image = address.tensor((4, capacity * 5288 + 8), DataType.UINT8)
        source_upload = (address, payload)
        source = (image,) * 120
        cursor = (cursor + len(payload) + 63) // 64 * 64
        inputs = dict(inputs, gate_offsets=(0, capacity * 5120, capacity * 5280, capacity * 5280 + 8))

    bound_inputs = dict(inputs)
    # Binding protects all live Gate frames before any new storage is written.
    bound_inputs["gate_frames"] = tuple(
        memories[0].bind_input(value, shape=tuple(value.shapes), dtype=DataType.UINT8) for value in source
    )
    weights = inputs.get("weights")
    if not isinstance(weights, Tensor):
        payload = encode_weights(inputs)
        address = memories[0].get_base_addr(memory="global") + cursor
        if len(payload) > address.nbytes:
            raise ValueError("FFN complete weight image exceeds the selected GM region")
        live = [("Gate pending", *fixed_global_regions.native_span(value)) for value in bound_inputs["gate_frames"]]
        fixed_global_regions.claim(worker, [("FFN complete weights", address.base, len(payload))], live=live)
        upload(worker, address, payload)
        weights = address.tensor((len(payload),), DataType.UINT8)
        cursor += len(payload)
    if source_upload is not None:
        upload(worker, *source_upload)
    bound_inputs["weights"] = weights
    result = prepare_binding(worker, bound_inputs, capacity=capacity, device_ids=device_ids, frames=frames)
    control = np.zeros((4, 256), dtype="<u8")
    control[:, 0] = len(owners)
    control[:, 1:121] = owners
    routing = worker.create_buffer(control.nbytes)
    routing.host_view()[:] = control.tobytes()
    result.update(
        worker=worker,
        owners=owners,
        keep_down_shards=bool(inputs.get("keep_down_shards", False)),
        routing=routing,
        next_global_offset=cursor,
    )
    return result


def arguments(binding, child, *, group_ids):
    """Build one Device's ordinary callable arguments with its collective Group ID."""
    from simpler.task_interface import DataType, TaskArgs, TensorArgType, TensorTransfer  # noqa: PLC0415

    if len(group_ids) != 1 or group_ids[0] not in range(8):
        raise ValueError("FFN needs one Group ID for all 120 owners")
    args = TaskArgs()
    for owner, value in enumerate(binding["frames"]):
        args.add_tensor(value, TensorArgType.INOUT if owner // 30 == child else TensorArgType.INPUT)
    for value in (*binding["gate_frames"], binding["weights"]):
        args.add_tensor(value, TensorArgType.INPUT)
    args.add_tensor(
        binding["routing"].tensor((256,), DataType.UINT64, byte_offset=child * 256 * 8),
        TensorArgType.INOUT,
        transfer=TensorTransfer.NONE,
    )
    for value in (
        binding["capacity"],
        child,
        *binding["device_ids"],
        group_ids[0],
        *binding["gate_offsets"],
        int(binding["keep_down_shards"]),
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

    return worker.submit(root), (handles,)


def collect(worker, binding):
    """Read C++ selected output owners after the caller's single outer wait."""
    import numpy as np  # noqa: PLC0415

    result = {}
    records = np.frombuffer(binding["routing"].host_view(), "<u8", count=16, offset=128 * 8).reshape(4, 4)
    for slot, (child, core, offset, size) in enumerate(records):
        target = worker.create_buffer(int(size))
        try:
            frame = binding["frames"][30 * int(child) + int(core)]
            memory = worker.device_memory(worker_id=int(child))
            from ...common.fixed_global_regions import native_span  # noqa: PLC0415

            address, _ = native_span(frame)
            window = memory.get_base_addr(coreid=int(core))
            worker.copy_from(target, window + (address - window.base) + int(offset))
            result[f"slot{slot}_result"] = bytes(target.host_view())
        finally:
            worker.release_buffer(target)
    return result


def _root_outputs(worker, binding):
    """Expose four actual source-root result allocations after root completion."""
    import numpy as np  # noqa: PLC0415

    from ...common.fixed_global_regions import native_span  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415

    records = np.frombuffer(binding["routing"].host_view(), "<u8", count=16, offset=128 * 8).reshape(4, 4)
    result = {}
    for slot, record in enumerate(records):
        child, core, offset, size = map(int, record)
        if not size:
            raise ValueError("FFN output directory is pending; observe root completion first")
        base, _ = native_span(binding["frames"][30 * child + core])
        window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
        result[f"slot{slot}_result"] = (
            Endpoint(window + (base - window.base) + offset, size, child, core, binding["device_ids"][child]),
        )
    return result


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


def _endpoint(binding, tensor, child, core):
    from ...common.host_binding import tensor_endpoint  # noqa: PLC0415

    return tensor_endpoint(
        tensor,
        binding["worker"].device_memory(worker_id=child),
        child=child,
        core=core,
        device_id=binding["device_ids"][child],
        allow_global=False,
    )


def _field(binding, rank, name):
    from .kernels.orchestration.deploy import layout  # noqa: PLC0415

    offsets, sizes, _total = layout(binding["capacity"])
    owner = binding["owners"][rank]
    return _endpoint(binding, binding["frames"][owner], owner // 30, owner % 30).slice(offsets[name], sizes[name])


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
