# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import physical_core_words, preparation
from ...common.orchestration.native_arguments import NativeBindings, StageViews
from ...common.orchestration.standalone import (
    bind_root,
    build_entry,
    input_carrier,
    pack_scalars,
    require_entry,
    unique_inputs,
)
from ...common.tensor_transfer import Endpoint
from ...common.topology import device_id, placement_override
from .kernels.orchestration.deploy import prepare as prepare_binding

_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
_ENTRY = "dsv41_hc_ffn_frames"
_SOURCE_FIELDS = ("residual", "attention", "coeff")
_CARRIER_FIELDS = (*permutations(range(3), 2), *permutations(range(3)))


@dataclass
class Program:
    core: object

    platform: str
    build_dir: Path

    @property
    def children(self):
        return [(234, self.core)]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, standalone=True):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT] * 2 + [D.IN] * 3 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    program = Program(core, platform, Path(build_dir))
    return program


def encode(inputs):
    """Encode complete operands before slicing rank-local fields."""
    import numpy as np  # noqa: PLC0415

    from ...common.host_binding import encode_bf16  # noqa: PLC0415

    values = dict(inputs)
    if "native_root" in values:
        root = Path(values["native_root"])
        values.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    fn = np.asarray(values["fn"], "<f4").view("<u4")
    rounded = np.where((fn & 0x7F800000) == 0x7F800000, fn, (fn + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(
        "<f4"
    )
    padded = np.zeros((4, 5120, 32), "<f4")
    padded[:, :, :24] = rounded.transpose(1, 2, 0)
    values.update(
        fn=padded,
        scale=np.asarray(values["scale"], "<f4").reshape(3).tobytes(),
        bias=np.asarray(values["bias"], "<f4").reshape(24).tobytes(),
        gamma=np.frombuffer(encode_bf16(values["gamma"]), "<u2").reshape(5120),
    )
    for name in ("residual", "attention", "coeff"):
        value = values[name]
        if isinstance(value, dict):
            value = value["endpoints"]
        if isinstance(value, Endpoint):
            value = (value,) * 80
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint):
            values[name] = tuple(value)
        elif name == "coeff":
            values[name] = np.asarray(value, "<f4").reshape(8, 24).tobytes()
        else:
            shape = (8, 4, 5120) if name == "residual" else (8, 5120)
            values[name] = np.frombuffer(encode_bf16(value), "<u2").reshape(shape)
    return values


def prepare(
    worker, inputs, *, device_ids=None, owners=None, placement=None, front_offsets=None, batch=None, group_id=0
):
    device = device_id(worker, device_ids)
    placement = placement_override(placement)
    values = dict(inputs)
    if "front_frames" in values:
        front = values.pop("front_frames")
        for name, offset, size in (("residual", front_offsets[0], 4096), ("coeff", front_offsets[1], 768)):
            endpoints = []
            for rank in range(80):
                panel, block = rank % 4, rank // 4
                child = 0
                core = front["cores"][panel][block]
                address = front["windows"][panel][core]
                endpoints.append(
                    Endpoint(address, address.nbytes, child, core, front["device_ids"][child]).slice(offset, size)
                )
            values[name] = tuple(endpoints)
    projection = values.pop("projection", None)
    if projection is not None:
        from ..wo_projection import program as wo  # noqa: PLC0415

        values["attention"] = wo.output_bindings(worker, projection)["attention_out"]
    with preparation(worker, batch, projection) as active:
        result = prepare_binding(
            active, encode(values), device_ids=device, owners=owners, placement=placement, pending=batch is not None
        )
        if batch is None:
            _bind_standalone(result, group_id)
        return result


def _group_sources(sources, writers):
    """Group only disjoint ranges that the Chip can slice from one SRAM Input."""
    for indices in range(len(_CARRIER_FIELDS) - 1, -1, -1):
        roles = _CARRIER_FIELDS[indices]
        if not all(field in sources for field in roles):
            continue
        views = tuple(sources[field] for field in roles)
        carrier = input_carrier(views, writers)
        if carrier is not None:
            middle = (views[1].base - views[0].base,) if len(roles) == 3 else ()
            return indices + 1, (carrier, *(v.tensor for f, v in sources.items() if f not in roles)), middle
    return 0, tuple(view.tensor for view in sources.values()), ()


def _standalone_operands(binding, group, *, merge=True):
    frames = binding["rank_frames"]
    writers = dict(zip(binding["owners"], frames, strict=True))
    resident = binding["resident"]
    fields = {field: resident[name] for field, name in enumerate(_SOURCE_FIELDS) if name in resident}
    mask = sum(1 << field for field in fields)
    inputs, roles, middle = [], [], []
    for rank, remote in enumerate(binding["masks"]):
        sources = {field: values[rank] for field, values in fields.items()}
        code, operands, offsets = (
            _group_sources(sources, writers) if merge else (0, tuple(view.tensor for view in sources.values()), ())
        )
        roles.append(remote | code << 3)
        inputs.extend(operands)
        middle.extend(offsets)
    inputs, repeats, reuse = unique_inputs(inputs)
    placement = physical_core_words(binding["owners"])
    offsets = pack_scalars(middle, 32)
    width = 8
    rank_words = pack_scalars(roles, width)
    if len(frames) + len(inputs) + 2 + len(placement) + len(rank_words) + len(offsets) + len(reuse) > 256:
        width = max(1, max(roles).bit_length())
        rank_words = pack_scalars(roles, width)
    flags = mask | width << 8 | repeats << 16 | len(middle) << 24
    scalars = (group, flags, *placement, *rank_words, *offsets, *reuse)
    return frames, inputs, scalars


def _bind_standalone(binding, group):
    if type(group) is not int or group not in range(8):
        raise ValueError("HC FFN requires its 80-owner Group ID")
    frames, inputs, scalars = _standalone_operands(binding, group)
    if len(frames) + len(inputs) + len(scalars) <= 256:
        bind_root(binding, frames, inputs, scalars)
        return
    if len(binding["resident"]) == 2:
        dense = _standalone_operands(binding, group, merge=False)
        if len(dense[0]) + len(dense[1]) + len(dense[2]) <= 256:
            bind_root(binding, *dense)
            return
    if not binding["resident"]:
        raise ValueError("HC FFN direct Root exceeds the Chip ABI")
    # Oversized resident input sets fall back to the same compile-time SRAM views as the enclosing graph.
    batch = binding["batch"]
    writers = tuple(binding["owners"])
    readers = tuple(
        dict.fromkeys(
            view.core for values in binding["resident"].values() for view in values if view.core not in writers
        )
    )
    abi = NativeBindings(batch.worker, binding["device_ids"], core_ids=writers, reader_core_ids=readers)
    abi.add("hc_ffn", stage_views(binding, group_id=group))
    binding["bindings"] = abi
    binding["root_args"] = abi.seal(batch)


def stage_views(binding, *, group_id):
    from simpler.task_interface import TensorArgType as T  # noqa: PLC0415

    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("HC FFN requires its 80-owner Group ID")
    args = StageViews()
    for rank in range(80):
        args.add_tensor(binding["blocks"][rank][0], T.INOUT)
    for slot in binding["placement"]:
        args.add_tensor(binding["workspace"][slot].tensor, T.INOUT)
    for rank in range(80):
        for source in binding["blocks"][rank][1:]:
            args.add_tensor(source, T.INPUT)
    args.add_scalar(group_id)
    for owner, mask, slot in zip(binding["owners"], binding["masks"], binding["placement"], strict=True):
        offset = binding["workspace"][slot].offset
        args.add_scalar(owner | (mask << 8) | (offset << 32))
    return args


def arguments(binding, *, group_id):
    return stage_views(binding, group_id=group_id)


def register_device(compiled, binding, *, build_dir=None):
    directory = build_dir or compiled.build_dir
    if "bindings" in binding:
        abi = binding["bindings"]
        abi.require_live(binding["batch"], binding["root_args"])
        chip = abi.compile_callable(
            compiled.platform,
            _ORCHESTRATION.with_name("bound_orchestration.cpp"),
            directory,
            compiled.children,
        )
    else:
        chip = build_entry(binding, compiled.platform, _ORCHESTRATION, _ENTRY, directory, compiled.children)
    return binding["worker"].register(chip)


def launch_device(worker, handle, binding, config=None):
    if worker is not binding["batch"].worker:
        raise ValueError("expert binding belongs to another Worker")
    if "bindings" in binding:
        abi = binding["bindings"]
        abi.require_live(binding["batch"], binding["root_args"])
        abi.require_callable(handle)
    else:
        require_entry(binding, _ENTRY, handle)
    return binding["batch"].launch(handle, binding["root_args"][0], config)


def output_bindings(worker, binding):
    if binding["worker"] is not worker:
        raise ValueError("HC outputs belong to a different Worker")
    return binding["outputs"]


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
