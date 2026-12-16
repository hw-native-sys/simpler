# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Complete WO input preparation and one-root native launch interface."""

import struct
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import claim, native_span
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.kernels.orchestration import deploy

CORE_SIGNATURE = [D.IN] * 6 + [D.INOUT, D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 3
CHIP_SIGNATURE = [D.INOUT] * 30 + [D.IN] * 7 + [D.INOUT] + [D.SCALAR] * 2


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile managed-pinned native LINX computation and Host orchestration."""
    directory = Path(__file__).parent
    compiler = KernelCompiler(platform)
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=CORE_SIGNATURE,
        binary=compiler.compile_incore(
            str(directory / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=include,
        ),
    )
    fence = CoreCallable.build(
        signature=[D.INOUT, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(directory.parents[1] / "common/domain_fence.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=include,
        ),
    )
    return ChipCallable.build(
        signature=CHIP_SIGNATURE,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(directory / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        children=[(101, core), (102, fence)],
    )


def upload(worker, address, payload):
    """Upload complete storage through the L3 shared Host-buffer interface."""
    buffer = worker.create_buffer(len(payload))
    try:
        buffer.shm.buf[:] = payload
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def encode_inputs(inputs):
    """Encode complete Host fields; keep independently supplied native Tensors."""
    result = {}
    for field in deploy.FIELDS:
        value = inputs[field]
        if isinstance(value, Tensor):
            result[field] = value
            continue
        value = np.asarray(value, dtype="u1")
        if field == "codes":
            result[field] = value.reshape(8, 8, 4096)
        elif field == "scales":
            result[field] = value.reshape(8, 8, 128)
        elif field == "wa":
            result[field] = value.transpose(0, 2, 1, 3).reshape(8, 4096, 1024)
        elif field == "sa":
            result[field] = value.transpose(0, 2, 1, 3).reshape(8, 1024, 128)
        elif field == "wb":
            result[field] = value.transpose(1, 0, 2).reshape(8192, 5120)
        else:
            result[field] = value.transpose(1, 0, 2).reshape(5120, 256)
    return result


def initialize(binding):
    """Initialize the physical storage directory and reusable control metadata."""
    worker = binding["worker"]
    directory = bytearray()
    for device, row in zip(binding["device_ids"], binding["windows"], strict=True):
        for core, address in enumerate(row):
            directory += struct.pack("<QQII", address.base, deploy.PARTIAL_BYTES, device, core)
            upload(worker, address + deploy.OBSERVATION_OFFSET, bytes(deploy.OBSERVATION_BYTES))
    upload(worker, binding["directory_address"], directory)
    upload(worker, binding["control_address"], bytes(deploy.CONTROL_BYTES))


def prepare(worker, inputs, *, device_ids, global_offset=0):
    """Bind each native field unchanged and upload only complete Host fields."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("global_offset must be a nonnegative 64-byte aligned offset")
    encoded = encode_inputs(inputs)
    gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    cursor = global_offset
    tensors, addresses, writes, live = {}, {}, [], []
    for field in deploy.FIELDS:
        value = encoded[field]
        if isinstance(value, Tensor):
            tensors[field] = value
            live.append((field, *native_span(value)))
            continue
        cursor = (cursor + 63) // 64 * 64
        addresses[field] = gm + cursor
        tensors[field] = addresses[field].tensor(tuple(value.shape), DataType.UINT8)
        writes.append((field, addresses[field].base, value.nbytes))
        cursor += value.nbytes
    if cursor > gm.nbytes:
        raise ValueError("complete WO Host inputs exceed the GM window")
    # Every planned Host upload is admitted against all native input spans together.
    claim(worker, writes, live=live)
    binding = deploy.prepare(worker, tensors, device_ids=device_ids, global_offset=(cursor + 63) // 64 * 64)
    for field, address in addresses.items():
        upload(worker, address, np.ascontiguousarray(encoded[field]).tobytes())
    initialize(binding)
    return binding


def launch(binding, handle, config=None):
    """Submit one root; C++ constructs every computation and fence dependency."""
    prior = binding["in_flight"]
    if prior is not None:
        raise RuntimeError("call complete() after the preceding run before reusing a WO binding")
    generation = binding["generation"] + 1
    arguments = []
    for child in range(4):
        args = TaskArgs()
        for address in binding["windows"][child]:
            args.add_tensor(address.tensor((deploy.PRIVATE_BYTES,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        for field in deploy.FIELDS:
            args.add_tensor(binding["inputs"][child][field], TensorArgType.INPUT)
        args.add_tensor(binding["directory"][child], TensorArgType.INPUT)
        args.add_tensor(binding["control"][child], TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(child)
        args.add_scalar(generation)
        arguments.append(args)

    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, arguments, config, workers=[0, 1, 2, 3])

    binding["generation"] = generation
    binding["in_flight"] = binding["worker"].submit(root)
    return binding["in_flight"]


def complete(binding, *, timeout=600):
    """Observe whole-run completion and cleanup before any binding is reused."""
    handle = binding["in_flight"]
    if handle is None:
        raise RuntimeError("WO binding has no submitted run")
    handle.wait(timeout=timeout)
    binding["in_flight"] = None
