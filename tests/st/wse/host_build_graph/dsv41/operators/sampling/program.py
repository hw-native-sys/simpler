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

from ...common import fixed_global_regions as storage
from ...common.host_binding import encode_bf16, physical_core_words, read_bytes, rollback_batch, validate_root_budget
from ...common.tensor_transfer import Endpoint
from ...common.topology import CORES, device_id, placement_override
from ...layers.retirement import Calls
from ..lm_head.kernels.orchestration import deploy as lm

KERNELS = Path(__file__).parent / "kernels"
WORKSPACE_BYTES = 10 * 1024


def child(build_dir):
    compiler = KernelCompiler("wsesim")
    return 254, CoreCallable.build(
        signature=[D.IN, D.INOUT, D.OUT],
        binary=compiler.compile_incore(
            str(KERNELS / "incore/kernel.cpp"),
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
        signature=[D.IN] * CORES + [D.INOUT] * CORES + [D.OUT] + [D.SCALAR] * 15,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(KERNELS / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
        ),
        children=[child(build_dir)],
    )


def workspace(batch, sites):
    """Own the private collective budget until the result's final fence."""
    memory = batch.worker.device_memory()
    cores = tuple(core for _, core, _ in sites)
    addresses = memory.alloc_local(cores, shape=(WORKSPACE_BYTES,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, addresses)
    storage.allocated(batch.worker, addresses)
    frames = tuple(Endpoint(a, WORKSPACE_BYTES, *site) for a, site in zip(addresses, sites, strict=True))
    for frame in frames:
        batch.workspace(frame.tensor(), address=frame.address, child=0, core=frame.core, data=0)
    outputs = memory.alloc_local(cores[:1], shape=(9 * 4,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, outputs)
    storage.allocated(batch.worker, outputs)
    result = Endpoint(outputs[0], 9 * 4, *sites[0])
    batch.output(result.tensor(), address=result.address, child=0, core=result.core)
    return frames, result


def read_result(worker, result):
    words = np.frombuffer(read_bytes(worker, result.address, result.nbytes), "<i4").copy()
    ids, status = words[:8], words[8]
    if status == -1:
        raise ValueError("non-finite Target logits")
    if status != 1 or np.any((ids < 0) | (ids >= lm.VOCAB)):
        raise RuntimeError("invalid Target sampling result")
    return ids


@contextmanager
def prepare(worker, logits, *, chip, placement=None):
    """Pack the standalone fixture into the same BF16 shards produced by K2."""
    logits = np.asarray(logits)
    if logits.shape != (8, lm.VOCAB) or logits.dtype != np.float32:
        raise ValueError("Sampling expects a float32 host array of shape [8,129280]")
    _, sites = lm.positions(worker, (device_id(worker),), placement_override(placement))
    cores = tuple(core for _, core, _ in sites)
    calls = Calls(worker)
    args = TaskArgs()
    with SramBinding(worker) as batch:
        entry = worker.register(chip)
        calls.batch_registration(batch, entry)
        memory = worker.device_memory()
        for rank, core in enumerate(cores):
            start, stop = lm.BOUNDARIES[rank : rank + 2]
            payload = encode_bf16(logits[:, start:stop])
            local = memory.alloc_local((core,), shape=(len(payload),), dtype=DataType.UINT8)
            batch.callback(memory.free_local, local)
            storage.allocated(worker, local)
            address = local[0]
            scores = Endpoint(address, len(payload), *sites[rank]).tensor()
            batch.input(scores, address=address, child=0, core=core, data=payload)
            args.add_tensor(scores, TensorArgType.INPUT)
        frames, result = workspace(batch, sites)
        for frame in frames:
            args.add_tensor(frame.tensor(), TensorArgType.INOUT)
        args.add_tensor(result.tensor(), TensorArgType.OUTPUT_EXISTING)
        for word in physical_core_words(cores):
            args.add_scalar(word)
        validate_root_budget(args)

    def run(config=None):
        calls.complete(batch.launch(entry, args, config or CallConfig()), batch=batch, retry_timeout=True)
        return read_result(worker, result)

    try:
        yield run, result
    except BaseException:
        rollback_batch(batch)
        raise
    batch.close()
    if calls.cleanup_error is not None:
        raise calls.cleanup_error


def sample(worker, logits, *, chip, placement=None):
    with prepare(worker, logits, chip=chip, placement=placement) as (run, _):
        return run()
