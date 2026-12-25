# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Build and register a single Root of SRAM data operands and scalars."""

from functools import lru_cache
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ..fixed_global_regions import arguments as snapshot
from ..fixed_global_regions import native_span
from ..host_binding import validate_root_budget


def input_carrier(views, writer_frames):
    """Expose the smallest read-only span of ordered same-Core inputs."""
    if any(v.window.identity != views[0].window.identity for v in views[1:]):
        return None
    if any(left.base + left.nbytes > right.base for left, right in zip(views, views[1:])):
        return None
    start, end = views[0].base, views[-1].base + views[-1].nbytes
    frame = writer_frames.get(views[0].core)
    if frame is not None:
        frame_start, size = native_span(frame)
        if start < frame_start + size and frame_start < end:
            return None
    window = views[0].window
    return (window + (start - window.base)).tensor((end - start,), DataType.UINT8)


def unique_inputs(operands):
    """Coalesce equal data operands and encode uncommon repeated references in Root scalars."""
    inputs, indices, repeats = [], {}, []
    for index, tensor in enumerate(operands):
        key = (tensor.buffer.identity, tensor.byte_offset, tensor.dtype, tuple(tensor.shapes), tuple(tensor.strides))
        if key in indices:
            repeats.append(index | indices[key] << 8)
        else:
            indices[key] = len(inputs)
            inputs.append(tensor)
    # One shared Input can be consumed by every rank without individual repeat words.
    if len(inputs) == 1:
        repeats.clear()
    return inputs, len(repeats), pack_scalars(repeats, 16)


def pack_scalars(values, width):
    """Pack bounded unsigned fields directly into the Root scalar arguments."""
    bits, word, words = 0, 0, []
    for value in values:
        word |= value << bits
        bits += width
        if bits >= 64:
            words.append(word & ((1 << 64) - 1))
            word >>= 64
            bits -= 64
    if bits:
        words.append(word)
    return words


def bind_root(binding, frames, inputs, scalars, *, dependencies=()):
    args = TaskArgs()
    for tensor in frames:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for tensor in inputs:
        args.add_tensor(tensor, TensorArgType.INPUT)
    for scalar in scalars:
        args.add_scalar(scalar)
    if dependencies:
        args.add_dep(*dependencies)
    validate_root_budget(args, check_direction_order=True)
    binding["root_args"] = (args,)
    binding["root_snapshot"] = snapshot(args)


@lru_cache(maxsize=32)
def compile_entry(platform, source, build_dir):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)


def signature(binding):
    (args,) = binding["root_args"]
    if snapshot(args) != binding["root_snapshot"]:
        raise ValueError("standalone Root arguments changed after preparation")
    return [D.INOUT if args.tag(i) == TensorArgType.INOUT else D.IN for i in range(args.tensor_count())] + [
        D.SCALAR
    ] * args.scalar_count()


def build_entry(binding, platform, source, entry, build_dir, children):
    return ChipCallable.build(
        signature=signature(binding),
        func_name=entry,
        config_name="aicpu_orchestration_config",
        binary=compile_entry(platform, source, Path(build_dir).resolve()),
        children=children,
    )


def require_entry(binding, entry, handle):
    target = binding["batch"].worker._resolve_handle(handle, expected_namespace="LOCAL_CHIP").target
    expected = signature(binding)
    if (
        target.func_name != entry
        or target.sig_count != len(expected)
        or any(target.sig(i) != direction for i, direction in enumerate(expected))
    ):
        raise ValueError("Chip callable does not match the standalone Root")
