# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Look up one physical token block on the vocabulary owners."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..lm_head import program as lm

KERNEL = 233
SHARDS = 120
ROWS, VOCAB = 8, 129280


# ── Program Build ─────────────────────


def child(build_dir):
    compiler = _Compiler("wsesim")
    path = Path(build_dir)
    path.mkdir(parents=True, exist_ok=True)
    return KERNEL, CoreCallable.build(
        signature=[D.IN, D.INOUT, D.OUT, D.OUT],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t233_embedding.cpp"),
            core_type="",
            build_dir=str(path),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(build_dir):
    kernel = child(build_dir)
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.IN, D.INOUT, D.OUT, D.OUT] * SHARDS + [D.SCALAR] * 24,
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


def require_ids(ids, n=ROWS):
    values = np.asarray(ids)
    if values.shape != (ROWS,) or values.dtype != np.int32:
        raise ValueError("expected int32 Token IDs[8]")
    if np.any(values[:n] < 0) or np.any(values[:n] >= VOCAB):
        raise ValueError("Token ID outside vocabulary")
    return values


def table_payload(table, rank):
    first, end = lm.BOUNDARIES[rank : rank + 2]
    return lm.encode_bf16(table[first:end])


def prepare(batch, table, *, placement=None):
    if table.shape != (VOCAB, 5120) or table.dtype not in (np.float32, np.uint16):
        raise ValueError("expected BF16 embedding table[129280,5120]")
    sizes = {"table": 1088 * 10240, "workspace": 24576, "x": 4096, "mix": 128}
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
            first, end = lm.BOUNDARIES[rank : rank + 2]
            length = (end - first) * 10240 if name == "table" else size
            ep = Endpoint(address, length, *sites[rank])
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            if name == "table":
                batch.input(ep.tensor(), **binding, data=table_payload(table, rank))
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)
    return views


# ── Execution ─────────────────────────


def embed(worker, ids, table, *, valid_rows, chip, placement=None):
    n = valid_rows
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= ROWS:
        raise ValueError("expected 1 to 8 valid rows")
    ids = require_ids(ids, n)
    args = TaskArgs()
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")
    with SramBinding(worker) as batch:
        views = prepare(batch, table, placement=placement)
        cores = tuple(ep.core for ep in views["table"])
        for rank in range(SHARDS):
            args.add_tensor(views["table"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["workspace"][rank].tensor(), TensorArgType.INOUT)
            args.add_tensor(views["x"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(views["mix"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
        for word in lm.physical_core_words(cores):
            args.add_scalar(word)
        args.add_scalar(int(n))
        for row in range(ROWS):
            args.add_scalar(int(ids[row]) if row < n else 0)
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
        x = np.concatenate(
            [lm.decode_bf16(lm.read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 4, 64) for ep in views["x"][:80]],
            axis=2,
        )
        mix = np.frombuffer(lm.read_bytes(worker, views["mix"][0].address, 128), "<f4").reshape(8, 4).copy()
        result = x, mix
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
