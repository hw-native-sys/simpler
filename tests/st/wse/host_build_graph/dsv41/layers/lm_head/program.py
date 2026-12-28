# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-vocabulary output heads on one WSE Device."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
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
from ...common.topology import CORES, cores_for, device_id
from ...operators.hc_qa import program as hc
from ...operators.lm_head import program as lm
from ...operators.lm_head.program import build, prepare
from ...operators.sampling import program as sampling
from ..retirement import Calls

__all__ = ["build", "prepare", "build_head", "head_children", "prepare_draft", "read_draft", "run_head"]

SHARDS = 80


def head_children(build_dir, *, target):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    children = [*hc.head_children(build_dir), lm.head_child(build_dir)]
    if target:
        children.append(sampling.child(build_dir))
    return children


def build_head(*, target, build_dir):
    compiler = KernelCompiler("wsesim")
    children = head_children(build_dir, target=target)
    signature = [D.IN] * (3 * SHARDS + CORES) + [D.OUT] * (2 * SHARDS + 2 * CORES) + [D.INOUT] * CORES
    if target:
        signature += [D.INOUT] * CORES + [D.OUT]
    variant = "target" if target else "draft"
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return ChipCallable.build(
        platform=compiler.platform,
        signature=signature + [D.SCALAR] * 15,
        func_name=f"{variant}_entry",
        config_name=f"{variant}_config",
        binary=compiler.compile_orchestration("host_build_graph", str(source), build_dir=str(build_dir)),
        children=children,
    )


def _prepare(batch, gamma, w, *, placement, x=None, pre_mix=None, target=False):
    gamma = np.asarray(gamma)
    if gamma.shape != (5120,):
        raise ValueError("expected gamma[5120]")
    resident = x is None
    if not resident:
        x = np.asarray(x)
        pre_mix = np.asarray(pre_mix, dtype="<f4")
        if x.shape != (8, 4, 5120) or pre_mix.shape != (8, 4):
            raise ValueError("expected X[8,4,5120] and pre_mix[8,4]")
    worker = batch.worker
    device = device_id(worker)
    memory = worker.device_memory()
    cores = cores_for(CORES, placement)
    views = {}
    # Fixed-size HC operands use the first 80 physical vocabulary owners.
    sizes = {"h": 1024, "z": 1024, "workspace": (192 if resident else 96) * 1024, "gamma": 128}
    if not resident:
        sizes.update(x=4096, pre_mix=128, replicas=lm.deploy.X_BYTES)
    for name, size in sizes.items():
        owners = cores if name in ("workspace", "replicas") else cores[:SHARDS]
        addresses = memory.alloc_local(owners, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        storage.allocated(worker, addresses)
        parts = []
        for rank, (core, address) in enumerate(zip(owners, addresses, strict=True)):
            ep = Endpoint(address, size, 0, core, device)
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            columns = slice(rank * 64, (rank + 1) * 64)
            if name == "gamma":
                batch.input(ep.tensor(), **binding, data=encode_bf16(gamma[columns]))
            elif name == "x":
                batch.input(ep.tensor(), **binding, data=encode_bf16(x[:, :, columns]))
            elif name == "pre_mix":
                batch.input(ep.tensor(), **binding, data=pre_mix.tobytes())
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)

    views["w"], views["logits"] = lm.prepare_projection(batch, w, cores)
    if target:
        sites = tuple((0, core, device) for core in cores)
        frames, result = sampling.workspace(batch, sites)
        views.update(sampling=frames, result=(result,))
    return views


def prepare_draft(batch, gamma, w, *, placement=None):
    """Bind one Draft head. The preceding Combine supplies X and pre_mix in SRAM."""
    return _prepare(batch, gamma, w, placement=placement)


def _read_bf16(worker, endpoints):
    parts = [decode_bf16(read_bytes(worker, ep.address, ep.nbytes)).reshape(8, -1) for ep in endpoints]
    return np.concatenate(parts, axis=1)


def read_draft(worker, views, *, debug=False):
    """Read the final U after successful graph completion. Request HC diagnostics explicitly."""
    output = _read_bf16(worker, views["logits"])
    if debug:
        return output, _read_bf16(worker, views["h"]), _read_bf16(worker, views["z"])
    return output, None, None


@contextmanager
def prepare_head(worker, x, pre_mix, gamma, w, *, target, chip, placement=None):
    args = TaskArgs()
    calls = Calls(worker)
    with preparation(worker) as batch:
        views = _prepare(batch, gamma, w, placement=placement, x=x, pre_mix=pre_mix, target=target)
        for name in ("x", "pre_mix", "gamma", "w"):
            for ep in views[name]:
                args.add_tensor(ep.tensor(), TensorArgType.INPUT)
        for name in ("h", "z", "logits", "replicas"):
            for ep in views[name]:
                args.add_tensor(ep.tensor(), TensorArgType.OUTPUT_EXISTING)
        for ep in (*views["workspace"], *views.get("sampling", ())):
            args.add_tensor(ep.tensor(), TensorArgType.INOUT)
        if target:
            args.add_tensor(views["result"][0].tensor(), TensorArgType.OUTPUT_EXISTING)
        cores = tuple(ep.core for ep in views["w"])
        for word in physical_core_words(cores):
            args.add_scalar(word)
        validate_root_budget(args, physical_windows=cores)
        entry = worker.register(chip)
        calls.batch_registration(batch, entry)
    try:
        yield batch, entry, calls, views, args
    except BaseException:
        rollback_batch(batch)
        raise
    batch.close()
    if calls.cleanup_error is not None:
        raise calls.cleanup_error


def run_head(worker, x, pre_mix, gamma, w, *, target, chip, placement=None, debug=False):
    """Launch one HC → LM → optional Sampling graph. Target scores stay in SRAM."""
    with prepare_head(worker, x, pre_mix, gamma, w, target=target, chip=chip, placement=placement) as (
        batch,
        entry,
        calls,
        views,
        args,
    ):
        calls.complete(batch.launch(entry, args, CallConfig()), batch=batch, retry_timeout=True)
        if not target:
            return read_draft(worker, views, debug=debug)
        output = sampling.read_result(worker, views["result"][0])
        if debug:
            return output, _read_bf16(worker, views["h"]), _read_bf16(worker, views["z"])
        return output, None, None
