# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.host_binding import encode_bf16, physical_core_words, preparation
from ...common.topology import CORES, device_id, physical_core_id, placement_override
from .kernels.orchestration import deploy


class Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
        ]


@dataclass
class Program:
    platform: str
    source: Path
    build_dir: Path
    children: tuple

    def register_device(self, binding, build_dir=None):
        chip = ChipCallable.build(
            signature=[D.INOUT, D.IN] * CORES + [D.SCALAR] * 15,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=KernelCompiler(self.platform).compile_orchestration(
                "host_build_graph", str(self.source), build_dir=str(build_dir or self.build_dir)
            ),
            children=self.children,
        )
        return binding.batch.worker.register(chip)


@dataclass(frozen=True)
class Binding:
    batch: object
    arguments: tuple
    fields: dict
    placement: tuple
    images: tuple
    original: tuple
    root_args: TaskArgs | None = None
    original_root: tuple = ()
    widths = deploy.WIDTHS

    def launch(self, handles, config):
        worker = self.batch.worker
        for image in self.images:
            image.require(worker, 0)
        if tuple(storage.arguments(args) for args in self.arguments) != self.original:
            raise ValueError("LM operands changed after preparation")

        if storage.arguments(self.root_args) != self.original_root:
            raise ValueError("LM root arguments changed after preparation")
        self.batch.worker._resolve_handle(handles, expected_namespace="LOCAL_CHIP")
        return self.batch.launch(handles, self.root_args, config)


def prepare(worker, inputs, *, device_ids=None, placement=None):
    device_ids = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    memories, sites = deploy.positions(worker, device_ids, placement)
    source = deploy.weight_source(worker, inputs, sites)
    if np.asarray(inputs["x"]).shape != (8, deploy.HIDDEN):
        raise ValueError("expected X[8,5120]")
    x = encode_bf16(inputs["x"])
    payloads = ()
    if source is None:
        weight = np.asarray(inputs["w"])
        if weight.shape != (deploy.VOCAB, deploy.HIDDEN):
            raise ValueError("expected BF16 [vocab,hidden] weight")
        boundaries = deploy.BOUNDARIES
        payloads = (encode_bf16(weight[a:b]) for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))
    with ExitStack() as pending:
        if source is not None:
            # An initialized but unlaunched batch cannot be replaced implicitly.
            # Retire its temporary frame while transferring just the W allocation.
            weights = source["cleanup"].pop_all()
            try:
                source["batch"].close()
            except BaseException:
                source["cleanup"].callback(weights.close)
                raise
            source["cleanup"] = weights
            pending.callback(weights.close)
        with preparation(worker, None, source) as batch:
            pending.pop_all()
            fields, arguments, images = deploy.prepare(batch, memories, sites, x, payloads, source)
            original = tuple(storage.arguments(args) for args in arguments)
            root_args = TaskArgs()
            for rank in range(CORES):
                source = fields[rank, "source"]
                frame = source.address.tensor((source.address.nbytes,), DataType.UINT8)
                root_args.add_tensor(frame, TensorArgType.INOUT)
                root_args.add_tensor(fields[rank, "w"].tensor(), TensorArgType.INPUT)
            for word in physical_core_words(
                (physical_core_id(owner, placement) for owner in range(CORES)), capacity=CORES
            ):
                root_args.add_scalar(word)
    return Binding(batch, arguments, fields, sites, images, original, root_args, storage.arguments(root_args))


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform)
    binaries = []
    binaries.append(
        CoreCallable.build(
            signature=[D.IN, D.INOUT, D.IN, D.IN] + [D.SCALAR] * 2,
            binary=compiler.compile_incore(
                str(root / "incore/kernel.cpp"),
                core_type="",
                build_dir=str(build_dir),
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
    )
    return Program(platform, root / "orchestration/orchestration.cpp", Path(build_dir), tuple(CHILDREN(binaries)))


def CHILDREN(cores):
    return [(2, cores[0])]


__all__ = ["prepare", "build"]
