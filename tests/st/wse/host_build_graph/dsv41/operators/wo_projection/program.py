# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, pack_core_list
from ...common.exchange.native import upload
from ...common.fixed_global_regions import claim, native_span
from ...common.orchestration.transport import build_directory
from ...common.tensor_transfer import Endpoint
from ..wo_input import program as input_program
from .kernels.orchestration import deploy as N
from .kernels.orchestration.deploy import FRAME_BYTES


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 7 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def signature():
    return [D.IN] * 128 + [D.INOUT] * 80 + [D.IN] * 4 + [D.SCALAR] * (6 + 4 * CORE_LIST_WORDS)


def prepare(  # noqa: PLR0912 -- validates complete and resident named operands.
    worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None, global_offset=0, pending=None
):
    """Upload each whole weight encoding once and reserve pending source-layout outputs."""

    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("WO global_offset must be nonnegative and 64-byte aligned")
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor, values, uploads, writes, live = global_offset, {}, [], [], []
    for name, shape in zip(N.FIELDS, N.SHAPES, strict=True):
        value = inputs[name]
        if isinstance(value, Tensor):
            if tuple(value.shapes) != shape or value.dtype != DataType.UINT8.value:
                raise ValueError(f"{name}: expected UINT8{shape}")
            values[name] = value
            live.append((name, *native_span(value)))
            continue
        value = np.asarray(value, dtype="u1")
        if name in ("wa", "sa"):
            value = value.transpose(0, 2, 1, 3).reshape(shape)
        else:
            value = value.transpose(1, 0, 2).reshape(shape)
        address = gm + cursor
        values[name] = address.tensor(shape, DataType.UINT8)
        payload = np.ascontiguousarray(value).tobytes()
        uploads.append((address, payload))
        writes.append((name, address.base, len(payload)))
        cursor = (cursor + len(payload) + 63) // 64 * 64
    if pending is not None:
        if pending["worker"] is not worker or tuple(pending["device_ids"]) != tuple(device_ids):
            raise ValueError("WO input belongs to another Worker or Device mapping")
        sources = input_program.output_bindings(worker, pending)
    else:
        sources = inputs
    codes, scales = sources["codes"], sources["scales"]
    codes = codes.get("endpoints") if isinstance(codes, dict) else codes
    scales = scales.get("endpoints") if isinstance(scales, dict) else scales
    if isinstance(codes, (tuple, list)) and codes and isinstance(codes[0], Endpoint):
        if len(codes) != 64 or len(scales) != 64:
            raise ValueError("WO requires all 64 independent codes and scales source owners")
        source_fields = tuple(value.tensor() for values in (codes, scales) for value in values)
        for value in source_fields:
            live.append(("WO pending field", *native_span(value)))
    else:
        source_fields = []
        for name, shape in (("codes", (8, 64, 512)), ("scales", (8, 64, 16))):
            value = inputs[name]
            if isinstance(value, Tensor):
                source = value
                live.append((name, *native_span(source)))
            else:
                payload = np.asarray(value, dtype="u1").reshape(shape).tobytes()
                address = gm + cursor
                source = address.tensor(shape, DataType.UINT8)
                uploads.append((address, payload))
                writes.append((name, address.base, len(payload)))
                cursor = (cursor + len(payload) + 63) // 64 * 64
            source_fields.append(source)
    pending = dict(worker=worker, device_ids=tuple(device_ids), sources=tuple(source_fields))
    if cursor > gm.nbytes:
        raise ValueError("WO complete weights exceed shared GM")
    claim(worker, writes, live=live)
    binding = N.prepare(worker, values, device_ids=device_ids, pending=pending, placement=placement)
    for address, payload in uploads:
        upload(worker, address, payload)
    binding["next_global_offset"] = cursor
    return binding


def arguments(binding, *, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO projection requires its 80-owner Group ID")
    result = []
    for child in range(4):
        args = TaskArgs()
        sources = binding["pending"]["sources"]
        if len(sources) == 2:
            sources = (*sources, *((sources[0],) * 126))
        for source in sources:
            args.add_tensor(source, TensorArgType.INPUT)
        for owner, row in enumerate(binding["windows"]):
            for address in row:
                direction = TensorArgType.INOUT if owner == child else TensorArgType.INPUT
                args.add_tensor(address.tensor((FRAME_BYTES,), DataType.UINT8), direction)
        for name in ("wa", "sa", "wb", "sb"):
            args.add_tensor(binding["inputs"][child][name], TensorArgType.INPUT)
        for value in (child, *binding["device_ids"], group_id):
            args.add_scalar(value)
        for row in binding["cores"]:
            for word in pack_core_list(row):
                args.add_scalar(word)
        result.append(args)
    return result


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Compile the public callable deployment with the existing source computation."""

    root = Path(build_dir)
    compiler = KernelCompiler(platform)
    core = build_core(platform, build_dir=root / "compute", pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        signature=signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=root,
        ),
        children=[
            (101, core),
            (219, build_directory(platform, build_dir=root / "directory", pto_isa_root=pto_isa_root)),
        ],
    )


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


def output_bindings(worker, binding):
    from simpler.task_interface import DataType  # noqa: PLC0415

    from .kernels.orchestration import layout as L  # noqa: PLC0415

    return {
        "attention_out": tuple(
            _endpoint(
                binding,
                (binding["windows"][rank % 4][rank // 4] + L.OUT).tensor((1024,), DataType.UINT8),
                *binding["placement"][rank],
            )
            for rank in range(80)
        )
    }


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }


def launch(worker, program, binding, config=None, *, group_id):
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    handle = worker.register(program)
    calls = arguments(binding, group_id=group_id)
    config = CallConfig() if config is None else config

    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, calls, config, workers=[0, 1, 2, 3])

    return worker.submit(root), (handle,)
