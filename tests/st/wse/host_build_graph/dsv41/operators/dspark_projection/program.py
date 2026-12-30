# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project the accepted Target features and normalize across hidden shards."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..lm_head import program as lm

KERNEL = 236
SHARDS = 80


# ── Program Build ─────────────────────


def child(build_dir):
    compiler = _Compiler("wsesim")
    path = Path(build_dir)
    path.mkdir(parents=True, exist_ok=True)
    return KERNEL, CoreCallable.build(
        signature=[D.IN, D.IN, D.IN, D.OUT, D.INOUT],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t236_dspark_projection.cpp"),
            core_type="",
            build_dir=str(path),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(build_dir):
    kernel = child(build_dir)
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN, D.IN, D.IN, D.OUT, D.INOUT] * SHARDS + [D.SCALAR] * 11,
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


def gamma_payload(gamma, rank):
    return lm.encode_bf16(gamma[rank * 64 : (rank + 1) * 64])


def weight_payload(w, rank):
    return lm.encode_bf16(w[:, rank * 64 : (rank + 1) * 64].T)


def prepare(batch, f, n, w, gamma, *, placement=None):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 8:
        raise ValueError("expected 1 to 8 valid rows")
    if f.shape != (8, 15360) or w.shape != (15360, 5120) or gamma.shape != (5120,):
        raise ValueError("expected F[8,15360], W[15360,5120], gamma[5120]")
    prefix = lm.encode_bf16(f[:n]) + bytes((8 - n) * 15360 * 2)
    sizes = {"f": len(prefix), "w": 64 * 15360 * 2, "gamma": 128, "c": 1024, "workspace": 16384}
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
            if name == "f":
                batch.input(ep.tensor(), **binding, data=prefix)
            elif name == "w":
                batch.input(ep.tensor(), **binding, data=weight_payload(w, rank))
            elif name == "gamma":
                batch.input(ep.tensor(), **binding, data=gamma_payload(gamma, rank))
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)
    return views


# ── Execution ─────────────────────────


def project(worker, f, n, w, gamma, *, chip, placement=None):
    args = TaskArgs()
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")
    with SramBinding(worker) as batch:
        views = prepare(batch, f, n, w, gamma, placement=placement)
        cores = tuple(ep.core for ep in views["f"])
        for rank in range(SHARDS):
            args.add_tensor(views["f"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["w"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["gamma"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["c"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(views["workspace"][rank].tensor(), TensorArgType.INOUT)
        for word in lm.physical_core_words(cores):
            args.add_scalar(word)
        args.add_scalar(int(n))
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
            [lm.decode_bf16(lm.read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 64) for ep in views["c"]], axis=1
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
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off", "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"]
