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

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, pack_core_list


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile the shared arithmetic with the complete-source entry ABI."""
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 17 + [D.SCALAR],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def signature(*, attention_count=1, rotation_count=1):
    """Bind the 64 active head arenas and four placement rows."""
    if attention_count not in (1, 16):
        raise ValueError("attention_count must be 1 or 16")
    scalars = 8 + 4 * CORE_LIST_WORDS
    if rotation_count not in (1, 64):
        raise ValueError("rotation_count must be 1 or 64")
    return [D.INOUT] * 64 + [D.IN] * (attention_count + rotation_count) + [D.SCALAR] * scalars


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None, attention_count=1, rotation_count=1):
    """Build the reusable WO-input standalone adapter."""
    compiler = KernelCompiler(platform)
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        signature=signature(attention_count=attention_count, rotation_count=rotation_count),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=build_dir,
        ),
        children=[(26, core)],
    )


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None, global_offset=0):
    """Upload whole Host attention/rotation fields; retain existing native inputs."""
    import numpy as np  # noqa: PLC0415
    from simpler.task_interface import DataType, Tensor  # noqa: PLC0415

    from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import claim, native_span  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16  # noqa: PLC0415

    from ...common.exchange.native import upload  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415
    from .kernels.orchestration import deploy as binder  # noqa: PLC0415

    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("global_offset must be nonnegative and 64-byte aligned")
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor, values, uploads, writes, live = global_offset, {}, [], [], []
    for name, shape, dtype in (
        ("attention", (16, 32, 512), DataType.BFLOAT16),
        ("rotation", (8, 32, 2), DataType.FLOAT32),
    ):
        value = inputs[name]
        if isinstance(value, dict) and "endpoints" in value:
            value = value["endpoints"]
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint):
            field_shape = (32, 512) if name == "attention" else shape
            value = tuple(endpoint.address.tensor(field_shape, dtype) for endpoint in value)
        if isinstance(value, Tensor) or (isinstance(value, (tuple, list)) and value and isinstance(value[0], Tensor)):
            values[name] = value
            for index, tensor in enumerate((value,) if isinstance(value, Tensor) else value):
                live.append((f"{name}[{index}]", *native_span(tensor)))
            continue
        value = getattr(value, "data", value) if not isinstance(value, np.ndarray) else value
        data = np.asarray(value).reshape(shape)
        payload = encode_bf16(data) if name == "attention" else np.asarray(data, dtype="<f4").tobytes()
        address = gm + cursor
        values[name] = address.tensor(shape, dtype)
        uploads.append((address, payload))
        writes.append((name, address.base, len(payload)))
        cursor = (cursor + len(payload) + 63) // 64 * 64
    if cursor > gm.nbytes:
        raise ValueError("complete WO-input Host fields exceed selected GM")
    claim(worker, writes, live=live)
    binding = binder.prepare(worker, values, device_ids=device_ids, placement=placement)
    for address, payload in uploads:
        upload(worker, address, payload)
    binding["next_global_offset"] = cursor
    return binding


def arguments(binding, *, group_id):
    from simpler.task_interface import DataType, TaskArgs, TensorArgType  # noqa: PLC0415

    from .kernels.orchestration import layout as L  # noqa: PLC0415

    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO input requires its actual 64-owner Group ID")
    result = []
    for child in range(4):
        args = TaskArgs()
        for owner, row in enumerate(binding["windows"]):
            for address in row:
                direction = TensorArgType.INOUT if owner == child else TensorArgType.INPUT
                args.add_tensor(address.tensor((L.ARENA,), DataType.UINT8), direction)
        sources = binding["inputs"][child]["attention"]
        for source in sources:
            args.add_tensor(source, TensorArgType.INPUT)
        for rotation in binding["inputs"][child]["rotation"]:
            args.add_tensor(rotation, TensorArgType.INPUT)
        for value in (child, *binding["device_ids"], group_id, binding["attention_count"], binding["rotation_count"]):
            args.add_scalar(value)
        for row in binding["cores"]:
            for word in pack_core_list(row):
                args.add_scalar(word)
        result.append(args)
    return result


def _endpoint(worker, binding, tensor, child, core):
    from ...common.host_binding import tensor_endpoint  # noqa: PLC0415

    return tensor_endpoint(
        tensor,
        worker.device_memory(worker_id=child),
        child=child,
        core=core,
        device_id=binding["device_ids"][child],
        allow_global=False,
    )


def output_bindings(worker, binding):
    from simpler.task_interface import DataType  # noqa: PLC0415

    from .kernels.orchestration import layout as L  # noqa: PLC0415

    result = {}
    for name, offset, size in (("codes", L.CODES, 32768), ("scales", L.SCALES, 1024)):
        values = []
        for rank, (child, core) in enumerate(binding["placement"][:64]):
            block = (rank // 32) * 8 + rank % 8
            tensor = (binding["windows"][child][block] + offset).tensor((size,), DataType.UINT8)
            values.append(_endpoint(worker, binding, tensor, child, core))
        result[name] = tuple(values)
    return result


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
