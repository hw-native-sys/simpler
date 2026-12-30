# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read the four HC streams on each producing Core without changing the residual."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..lm_head import program as lm

KERNEL = 230
SHARDS = 80
FEATURE_LAYERS = (36, 37, 38)


# ── Program Build ─────────────────────


def child(build_dir):
    compiler = _Compiler("wsesim")
    path = Path(build_dir)
    path.mkdir(parents=True, exist_ok=True)
    return KERNEL, CoreCallable.build(
        signature=[D.IN, D.OUT],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t230_dspark_target_hidden.cpp"),
            core_type="",
            build_dir=str(path),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(build_dir):
    kernel = child(build_dir)
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN, D.OUT] * SHARDS + [D.SCALAR] * 10,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler("wsesim").compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=str(build_dir),
        ),
        children=[kernel],
    )


# ── Request Preparation ───────────────


def prepare(batch, x, *, placement=None):
    if np.shape(x) != (8, 4, 5120):
        raise ValueError("expected X[8,4,5120]")
    sizes = {"x": 4096, "feature": 1024}
    worker = batch.worker
    _, sites = lm.positions(worker, None, placement)
    cores = tuple(core for _, core, _ in sites[:SHARDS])
    memory = worker.device_memory()
    views = {}
    for name, size in sizes.items():
        addresses = memory.alloc_local(cores, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        parts = []
        for rank, (core, address) in enumerate(zip(cores, addresses, strict=True)):
            ep = Endpoint(address, size, *sites[rank])
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            if name == "x":
                batch.input(ep.tensor(), **binding, data=lm.encode_bf16(x[:, :, rank * 64 : (rank + 1) * 64]))
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)
    return views


# ── Execution ─────────────────────────


def extract(worker, x, *, chip, placement=None):
    args = TaskArgs()
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")
    with SramBinding(worker) as batch:
        views = prepare(batch, x, placement=placement)
        cores = tuple(ep.core for ep in views["x"])
        for rank in range(SHARDS):
            args.add_tensor(views["x"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["feature"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
        for word in lm.physical_core_words(cores):
            args.add_scalar(word)
        # The binding may unwind during upload or submission. Preserve that error if retirement also fails.
        retirement_error = None
        handle = None

        def unregister():
            nonlocal retirement_error
            if handle is None:
                return
            try:
                worker.unregister(handle)
            except BaseException as error:
                lost = getattr(worker, "_dsv41_lost_registration", [])
                lost.append((handle, type(error).__name__, str(error)))
                worker._dsv41_lost_registration = lost
                retirement_error = error

        batch.callback(unregister)
        handle = worker.register(chip)
    completed = False
    try:
        run = batch.launch(handle, args, CallConfig())
        try:
            batch.wait(run, timeout=1200)
        except TimeoutError:
            if run.finalized:
                raise
            batch.wait(run, timeout=1200)
        result = np.concatenate(
            [lm.decode_bf16(lm.read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 64) for ep in views["feature"]],
            axis=1,
        )
        completed = True
    finally:
        try:
            batch.close()
        except BaseException:
            worker._dsv41_pending = (batch, handle)
            if completed:
                raise
    if retirement_error is not None:
        raise retirement_error
    return result


# ── Private Implementation ────────────


class _Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]
