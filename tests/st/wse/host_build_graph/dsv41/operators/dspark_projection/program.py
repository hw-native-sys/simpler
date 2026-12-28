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

from ...common import fixed_global_regions as storage
from ...common.compiler import FLASH_NORM_FLAG, compiler_with_flags
from ...common.host_binding import (
    decode_bf16,
    encode_bf16,
    physical_core_words,
    preparation,
    read_bytes,
    rollback_batch,
    validate_root_budget,
)
from ...common.tensor_transfer import Endpoint
from ...common.topology import cores_for, device_id
from ...layers.retirement import Calls

KERNEL = 236
SHARDS = 80


def child(build_dir):
    compiler = compiler_with_flags("wsesim", "-ffp-contract=off", FLASH_NORM_FLAG)
    path = Path(build_dir)
    path.mkdir(parents=True, exist_ok=True)
    return KERNEL, CoreCallable.build(
        signature=[D.IN, D.IN, D.IN, D.OUT, D.INOUT],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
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
        binary=compiler_with_flags().compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=str(build_dir),
        ),
        children=[kernel],
    )


def prepare(batch, f, n, w, gamma, *, placement=None):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 8:
        raise ValueError("expected 1 to 8 valid rows")
    if f.shape != (8, 15360) or w.shape != (15360, 5120) or gamma.shape != (5120,):
        raise ValueError("expected F[8,15360], W[15360,5120], gamma[5120]")
    prefix = encode_bf16(f[:n]) + bytes((8 - n) * 15360 * 2)
    sizes = {"f": len(prefix), "w": 64 * 15360 * 2, "gamma": 128, "c": 1024, "workspace": 16384}
    worker = batch.worker
    device = device_id(worker)
    cores = cores_for(SHARDS, placement)
    memory = worker.device_memory()
    views = {}
    for name, size in sizes.items():
        addresses = memory.alloc_local(cores, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        storage.allocated(worker, addresses)
        parts = []
        for rank, (core, address) in enumerate(zip(cores, addresses, strict=True)):
            length = size
            ep = Endpoint(address, length, 0, core, device)
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            columns = slice(rank * 64, rank * 64 + 64)
            if name == "f":
                batch.input(ep.tensor(), **binding, data=prefix)
            elif name == "w":
                batch.input(ep.tensor(), **binding, data=encode_bf16(w[:, columns].T))
            elif name == "gamma":
                batch.input(ep.tensor(), **binding, data=encode_bf16(gamma[columns]))
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)
    return views


def project(worker, f, n, w, gamma, *, chip, placement=None):
    args = TaskArgs()
    calls = Calls(worker)
    with preparation(worker) as batch:
        views = prepare(batch, f, n, w, gamma, placement=placement)
        cores = tuple(ep.core for ep in views["f"])
        for rank in range(SHARDS):
            args.add_tensor(views["f"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["w"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["gamma"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["c"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(views["workspace"][rank].tensor(), TensorArgType.INOUT)
        for word in physical_core_words(cores):
            args.add_scalar(word)
        args.add_scalar(int(n))
        validate_root_budget(args, physical_windows=cores)
        handle = worker.register(chip)
        calls.batch_registration(batch, handle)
    try:
        run = batch.launch(handle, args, CallConfig())
        calls.complete(run, batch=batch, retry_timeout=True)
        result = np.concatenate(
            [decode_bf16(read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 64) for ep in views["c"]], axis=1
        )
    except BaseException:
        rollback_batch(batch)
        raise
    batch.close()
    if calls.cleanup_error is not None:
        raise calls.cleanup_error
    return result
