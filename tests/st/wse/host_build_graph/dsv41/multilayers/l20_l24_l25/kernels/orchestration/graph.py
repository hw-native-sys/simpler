# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native invocation over the sealed L20, L24 and L25 window tables."""

from pathlib import Path

from simpler.task_interface import ChipCallable, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from .....layers.l0_swa.program import layer_children
from ....l0_l39.bindings import KERNEL_VARIANTS, Table
from ....l0_l39.program import schedule

LAYERS = (20, 24, 25)


def _shared_root(layers):
    first = layers[20]
    tasks = first.chain_tasks
    sram_windows = len(first.bindings.windows)
    if len(tasks) != 1 or any(args.tensor_count() != sram_windows + 1 or args.scalar_count() for args in tasks):
        raise ValueError("the resident chain requires one SRAM-window root with one GM home")
    for layer in LAYERS:
        binding = layers[layer]
        if binding.batch is not first.batch or binding.device_ids != first.device_ids:
            raise ValueError("resident layers must share one SRAM batch and Device order")
        binding.bindings.require_live(first.batch, binding.chain_tasks)
        if "combine" not in binding.bindings.records or "engram" in binding.bindings.records:
            raise ValueError("the C1 chain requires Combine and no Engram")
        if layer == 20:
            continue
        if binding.stages["front"]["dependencies"]:
            raise ValueError("resident successors require graph-local activation producers")
        # Only L20 writes the pool. Its sealed root covers both read-only aliases.
        for root, args in zip(tasks, binding.chain_tasks, strict=True):
            if args.tensor_count() != root.tensor_count() or args.scalar_count():
                raise ValueError("resident layer root ABI mismatch")
            for slot in range(root.tensor_count()):
                tag = root.tag(slot) if slot < sram_windows else TensorArgType.INPUT
                if (
                    args.tensor(slot) != root.tensor(slot)
                    or args.transfer(slot) != root.transfer(slot)
                    or args.tag(slot) != tag
                ):
                    raise ValueError("resident layers must share the same SRAM windows and GM pool")
    return tasks


def _headers(layers):
    root = layers[20].build_dir / "chain"
    root.mkdir(parents=True, exist_ok=True)
    steps = schedule()
    data = []
    for layer in LAYERS:
        binding = layers[layer]
        front = binding.stages["front"]["bindings"]
        data.append((binding.bindings.records, front.records, None))
    sram_windows = len(layers[20].bindings.windows)
    Table().write(root, [steps[n] for n in LAYERS], layers[20].device_ids, data, sram_windows=sram_windows)
    return root / "bindings.h"


def compile_chain(layers):
    """Return one ChipCallable and its four original writer-root TaskArgs, without registering or launching."""
    if set(layers) != set(LAYERS):
        raise ValueError("the resident chain requires L20, L24 and L25")
    tasks = _shared_root(layers)
    first = layers[20]
    descriptor = first.built["_layer"]
    if not descriptor.options.get("compensated_wo_a"):
        raise ValueError("L20 requires compensated WO-A")
    for layer in (24, 25):
        other = layers[layer].built["_layer"]
        if (other.platform, other.pto_isa_root, other.options) != (
            descriptor.platform,
            descriptor.pto_isa_root,
            dict(descriptor.options, compensated_wo_a=False),
        ):
            raise ValueError("L24 and L25 require the same backbone as L20 with standard WO-A")

    full = first.built["children"]
    wo = layers[25].built["wo"]
    indexed = dict(full)
    if not {60, 132, 101}.issubset(indexed) or wo is indexed[101]:
        raise ValueError("the resident chain requires both L20 cache writers and distinct WO-A variants")
    header = _headers(layers)
    variants = KERNEL_VARIANTS["c1_full"]
    kernels = [(variants.get(key, key), core) for key, core in full]
    kernels.append((101, wo))
    children = layer_children(descriptor, first.bindings, header, kernels)
    binary = KernelCompiler(descriptor.platform).compile_orchestration(
        "host_build_graph",
        str(Path(__file__).with_name("orchestration.cpp")),
        build_dir=str(header.parent),
        extra_include_dirs=[str(header.parent)],
    )
    program = ChipCallable.build(
        platform=descriptor.platform,
        signature=first.bindings.signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )
    return program, tasks
