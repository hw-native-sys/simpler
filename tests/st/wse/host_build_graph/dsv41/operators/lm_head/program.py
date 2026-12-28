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
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.compiler import compiler_with_flags
from ...common.host_binding import encode_bf16, preparation
from ...common.tensor_transfer import Endpoint
from ...common.topology import CORES, device_id, placement_override
from .kernels.orchestration import deploy


@dataclass
class Program:
    platform: str
    source: Path
    build_dir: Path
    children: tuple

    def register_device(self, binding, build_dir=None):
        chip = ChipCallable.build(
            platform=self.platform,
            signature=[D.IN, D.INOUT, D.IN, D.IN] * CORES + [D.SCALAR] * 15,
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
    root_args: TaskArgs
    fields: dict
    placement: tuple
    images: tuple
    original: tuple
    widths = deploy.WIDTHS

    def launch(self, handles, config):
        worker = self.batch.worker
        for image in self.images:
            image.require(worker, 0)
        if storage.arguments(self.root_args) != self.original:
            raise ValueError("LM operands changed after preparation")
        return self.batch.launch(handles, self.root_args, config)


def weight_payloads(weight):
    weight = np.asarray(weight)
    if weight.shape != (deploy.VOCAB, deploy.HIDDEN):
        raise ValueError("expected BF16 [vocab,hidden] weight")
    edges = deploy.BOUNDARIES
    return (encode_bf16(weight[a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True))


def prepare(worker, inputs, *, device_ids=None, placement=None):
    device_ids = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    memories, sites = deploy.positions(worker, device_ids, placement)
    source = deploy.weight_source(worker, inputs, sites)
    if np.asarray(inputs["x"]).shape != (8, deploy.HIDDEN):
        raise ValueError("expected X[8,5120]")
    x = encode_bf16(inputs["x"])
    payloads = weight_payloads(inputs["w"]) if source is None else ()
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
    return Binding(batch, arguments, fields, sites, images, storage.arguments(arguments))


def prepare_projection(batch, w, cores):
    """Keep the projection weights read-only and bind one full-write score view per owner."""
    worker = batch.worker
    device = device_id(worker)
    memory = worker.device_memory()
    payloads = weight_payloads(w)
    weights, logits = [], []
    for core, width, data in zip(cores, deploy.WIDTHS, payloads, strict=True):
        for name, size in (("w", width * 5120 * 2), ("logits", width * 8 * 2)):
            local = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, local)
            storage.allocated(worker, local)
            ep = Endpoint(local[0], size, 0, core, device)
            if name == "w":
                batch.input(ep.tensor(), address=ep.address, child=0, core=core, data=data)
                weights.append(ep)
            else:
                batch.output(ep.tensor(), address=ep.address, child=0, core=core)
                logits.append(ep)
    return tuple(weights), tuple(logits)


def head_child(build_dir):
    """K255 already places a complete local Z on each projection Core."""
    compiler = compiler_with_flags("wsesim", "-ffp-contract=off", "-DDSV41_LOCAL_HEAD")
    return 2, CoreCallable.build(
        signature=[D.IN, D.OUT, D.IN, D.SCALAR],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=str(build_dir),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = compiler_with_flags(platform, "-ffp-contract=off")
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
