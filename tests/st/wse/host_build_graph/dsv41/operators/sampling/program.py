# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Greedy Target selection over the LM projection's physical vocabulary owners."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..lm_head import program as lm

KERNELS = Path(__file__).parent / "kernels"
WORKSPACE_BYTES = 10 * 1024


# ── Program Build ─────────────────────


def child(build_dir):
    compiler = KernelCompiler("wsesim")
    return 254, CoreCallable.build(
        signature=[D.IN, D.INOUT, D.OUT],
        binary=compiler.compile_incore(
            str(KERNELS / "incore/t254_sampling.cpp"),
            core_type="",
            build_dir=str(build_dir),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(*, build_dir):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler("wsesim")
    return ChipCallable.build(
        platform=compiler.platform,
        signature=[D.IN] * lm.CORES + [D.INOUT] * lm.CORES + [D.OUT] + [D.SCALAR] * 15,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(KERNELS / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
        ),
        children=[child(build_dir)],
    )


# ── Resource Planning ─────────────────


def workspace(batch, sites):
    """Own the private collective budget until the result's final fence."""
    memory = batch.worker.device_memory()
    cores = tuple(core for _, core, _ in sites)
    addresses = memory.alloc_local(cores, shape=(WORKSPACE_BYTES,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, addresses)
    frames = tuple(Endpoint(a, WORKSPACE_BYTES, *site) for a, site in zip(addresses, sites, strict=True))
    for frame in frames:
        batch.workspace(frame.tensor(), address=frame.address, child=0, core=frame.core, data=0)
    outputs = memory.alloc_local(cores[:1], shape=(9 * 4,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, outputs)
    result = Endpoint(outputs[0], 9 * 4, *sites[0])
    batch.output(result.tensor(), address=result.address, child=0, core=result.core)
    return frames, result


# ── Request Preparation ───────────────


@contextmanager
def prepare(worker, logits, *, chip, placement=None):
    """Pack the standalone fixture into the same BF16 shards produced by K2."""
    logits = np.asarray(logits)
    if logits.shape != (8, lm.VOCAB) or logits.dtype != np.float32:
        raise ValueError("Sampling expects a float32 host array of shape [8,129280]")
    _, sites = lm.positions(worker, None, placement)
    cores = tuple(core for _, core, _ in sites)
    args = TaskArgs()
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")
    with SramBinding(worker) as batch:
        # The binding may unwind during upload or submission. Preserve that error if retirement also fails.
        retirement_error = None
        entry = None

        def unregister():
            nonlocal retirement_error
            if entry is None:
                return
            try:
                worker.unregister(entry)
            except BaseException as error:
                lost = getattr(worker, "_dsv41_lost_registration", [])
                lost.append((entry, type(error).__name__, str(error)))
                worker._dsv41_lost_registration = lost
                retirement_error = error

        batch.callback(unregister)
        entry = worker.register(chip)
        memory = worker.device_memory()
        for rank, core in enumerate(cores):
            start, stop = lm.BOUNDARIES[rank : rank + 2]
            payload = lm.encode_bf16(logits[:, start:stop])
            local = memory.alloc_local((core,), shape=(len(payload),), dtype=DataType.UINT8)
            batch.callback(memory.free_local, local)
            address = local[0]
            scores = Endpoint(address, len(payload), *sites[rank]).tensor()
            batch.input(scores, address=address, child=0, core=core, data=payload)
            args.add_tensor(scores, TensorArgType.INPUT)
        frames, result = workspace(batch, sites)
        for frame in frames:
            args.add_tensor(frame.tensor(), TensorArgType.INOUT)
        args.add_tensor(result.tensor(), TensorArgType.OUTPUT_EXISTING)
        for word in lm.physical_core_words(cores):
            args.add_scalar(word)

    def run(config=None):
        if getattr(worker, "_dsv41_pending", None) is not None:
            raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
        if getattr(worker, "_dsv41_lost_registration", ()):
            raise RuntimeError("unconfirmed registration requires Worker teardown")
        execution = batch.launch(entry, args, config or CallConfig())
        try:
            batch.wait(execution, timeout=1200)
        except TimeoutError:
            if execution.finalized:
                raise
            batch.wait(execution, timeout=1200)
        return read_result(worker, result)

    completed = False
    try:
        yield run, result
        completed = True
    finally:
        try:
            batch.close()
        except BaseException:
            worker._dsv41_pending = (batch, entry)
            if completed:
                raise
    if retirement_error is not None:
        raise retirement_error


# ── Execution ─────────────────────────


def sample(worker, logits, *, chip, placement=None):
    with prepare(worker, logits, chip=chip, placement=placement) as (run, _):
        return run()


# ── Results ───────────────────────────


def read_result(worker, result):
    words = np.frombuffer(lm.read_bytes(worker, result.address, result.nbytes), "<i4").copy()
    ids, status = words[:8], words[8]
    if status == -1:
        raise ValueError("non-finite Target logits")
    if status != 1 or np.any((ids < 0) | (ids >= lm.VOCAB)):
        raise RuntimeError("invalid Target sampling result")
    return ids
