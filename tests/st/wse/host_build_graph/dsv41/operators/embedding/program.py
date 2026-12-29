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

from ...common import fixed_global_regions as storage
from ...common.compiler import compiler_with_flags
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
from ..lm_head.kernels.orchestration.deploy import BOUNDARIES

KERNEL = 233
SHARDS = 120
ROWS, VOCAB = 8, 129280


def require_ids(ids, n=ROWS):
    values = np.asarray(ids)
    if values.shape != (ROWS,) or values.dtype != np.int32:
        raise ValueError("expected int32 Token IDs[8]")
    if np.any(values[:n] < 0) or np.any(values[:n] >= VOCAB):
        raise ValueError("Token ID outside vocabulary")
    return values


def child(build_dir):
    compiler = compiler_with_flags("wsesim", "-ffp-contract=off")
    path = Path(build_dir)
    path.mkdir(parents=True, exist_ok=True)
    return KERNEL, CoreCallable.build(
        signature=[D.IN, D.INOUT, D.OUT, D.OUT],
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
        signature=[D.IN, D.INOUT, D.OUT, D.OUT] * SHARDS + [D.SCALAR] * 24,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler_with_flags().compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=str(build_dir),
        ),
        children=[kernel],
    )


def prepare(batch, table, *, placement=None):
    if table.shape != (VOCAB, 5120) or table.dtype not in (np.float32, np.uint16):
        raise ValueError("expected BF16 embedding table[129280,5120]")
    sizes = {"table": 1088 * 10240, "workspace": 24576, "x": 4096, "mix": 128}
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
            first, end = BOUNDARIES[rank : rank + 2]
            length = (end - first) * 10240 if name == "table" else size
            ep = Endpoint(address, length, 0, core, device)
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            if name == "table":
                batch.input(ep.tensor(), **binding, data=encode_bf16(table[first:end]))
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)
    return views


def embed(worker, ids, table, *, valid_rows, chip, placement=None):
    n = valid_rows
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= ROWS:
        raise ValueError("expected 1 to 8 valid rows")
    ids = require_ids(ids, n)
    args = TaskArgs()
    calls = Calls(worker)
    with preparation(worker) as batch:
        views = prepare(batch, table, placement=placement)
        cores = tuple(ep.core for ep in views["table"])
        for rank in range(SHARDS):
            args.add_tensor(views["table"][rank].tensor(), TensorArgType.INPUT)
            args.add_tensor(views["workspace"][rank].tensor(), TensorArgType.INOUT)
            args.add_tensor(views["x"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(views["mix"][rank].tensor(), TensorArgType.OUTPUT_EXISTING)
        for word in physical_core_words(cores):
            args.add_scalar(word)
        args.add_scalar(int(n))
        for row in range(ROWS):
            args.add_scalar(int(ids[row]) if row < n else 0)
        validate_root_budget(args, physical_windows=cores)
        handle = worker.register(chip)
        calls.batch_registration(batch, handle)
    try:
        run = batch.launch(handle, args, CallConfig())
        calls.complete(run, batch=batch, retry_timeout=True)
        x = np.concatenate(
            [decode_bf16(read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 4, 64) for ep in views["x"][:80]], axis=2
        )
        mix = np.frombuffer(read_bytes(worker, views["mix"][0].address, 128), "<f4").reshape(8, 4).copy()
        result = x, mix
    except BaseException:
        rollback_batch(batch)
        raise
    batch.close()
    if calls.cleanup_error is not None:
        raise calls.cleanup_error
    return result
