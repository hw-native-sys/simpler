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
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...operators.hc_qa import program as hc
from ...operators.lm_head import program as lm
from ...operators.sampling import program as sampling

CORES = lm.CORES
SHARDS = 80


# ── Program Build ─────────────────────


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


# ── Request Preparation ───────────────


def gamma_payload(gamma, rank):
    return lm.encode_bf16(gamma[rank * 64 : (rank + 1) * 64])


def _bind_head(batch, x, pre_mix, gamma, w, *, placement, target):
    gamma = np.asarray(gamma)
    if gamma.shape != (5120,):
        raise ValueError("expected gamma[5120]")
    x = np.asarray(x)
    pre_mix = np.asarray(pre_mix, dtype="<f4")
    if x.shape != (8, 4, 5120) or pre_mix.shape != (8, 4):
        raise ValueError("expected X[8,4,5120] and pre_mix[8,4]")
    worker = batch.worker
    memory = worker.device_memory()
    _, sites = lm.positions(worker, None, placement)
    cores = tuple(core for _, core, _ in sites)
    views = {}
    # Fixed-size HC operands use the first 80 physical vocabulary owners.
    sizes = {
        "h": 1024,
        "z": 1024,
        "workspace": 96 * 1024,
        "gamma": 128,
        "x": 4096,
        "pre_mix": 128,
        "replicas": lm.X_BYTES,
    }
    for name, size in sizes.items():
        owners = cores if name in ("workspace", "replicas") else cores[:SHARDS]
        addresses = memory.alloc_local(owners, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        parts = []
        for rank, (core, address) in enumerate(zip(owners, addresses, strict=True)):
            ep = Endpoint(address, size, *sites[rank])
            parts.append(ep)
            binding = dict(address=address, child=0, core=core)
            columns = slice(rank * 64, (rank + 1) * 64)
            if name == "gamma":
                batch.input(ep.tensor(), **binding, data=gamma_payload(gamma, rank))
            elif name == "x":
                batch.input(ep.tensor(), **binding, data=lm.encode_bf16(x[:, :, columns]))
            elif name == "pre_mix":
                batch.input(ep.tensor(), **binding, data=pre_mix.tobytes())
            elif name == "workspace":
                batch.workspace(ep.tensor(), **binding, data=0)
            else:
                batch.output(ep.tensor(), **binding)
        views[name] = tuple(parts)

    views["w"], views["logits"] = lm.prepare_projection(batch, w, cores)
    if target:
        frames, result = sampling.workspace(batch, sites)
        views.update(sampling=frames, result=(result,))
    return views


@contextmanager
def prepare_head(worker, x, pre_mix, gamma, w, *, target, chip, placement=None):
    args = TaskArgs()
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")
    with SramBinding(worker) as batch:
        views = _bind_head(batch, x, pre_mix, gamma, w, placement=placement, target=target)
        # E0..359 hold X, pre_mix and the separate gamma and vocabulary weights.
        for name in ("x", "pre_mix", "gamma", "w"):
            for ep in views[name]:
                args.add_tensor(ep.tensor(), TensorArgType.INPUT)
        for name in ("h", "z", "logits", "replicas"):
            for ep in views[name]:
                args.add_tensor(ep.tensor(), TensorArgType.OUTPUT_EXISTING)
        # E760..879 cover K253/K255 scratch. Only Target needs K254 state and a root result.
        for ep in (*views["workspace"], *views.get("sampling", ())):
            args.add_tensor(ep.tensor(), TensorArgType.INOUT)
        if target:
            args.add_tensor(views["result"][0].tensor(), TensorArgType.OUTPUT_EXISTING)
        cores = tuple(ep.core for ep in views["w"])
        for word in lm.physical_core_words(cores):
            args.add_scalar(word)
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
    completed = False
    try:
        yield batch, entry, views, args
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


def wait_head(batch, run):
    try:
        batch.wait(run, timeout=1200)
    except TimeoutError:
        if run.finalized:
            raise
        batch.wait(run, timeout=1200)


def run_head(worker, x, pre_mix, gamma, w, *, target, chip, placement=None, debug=False):
    """Launch one HC → LM → optional Sampling graph. Target scores stay in SRAM."""
    with prepare_head(worker, x, pre_mix, gamma, w, target=target, chip=chip, placement=placement) as (
        batch,
        entry,
        views,
        args,
    ):
        run = batch.launch(entry, args, CallConfig())
        wait_head(batch, run)
        if not target:
            return read_draft(worker, views, debug=debug)
        output = sampling.read_result(worker, views["result"][0])
        if debug:
            return output, _read_bf16(worker, views["h"]), _read_bf16(worker, views["z"])
        return output, None, None


# ── Results ───────────────────────────


def _read_bf16(worker, endpoints):
    parts = [lm.decode_bf16(lm.read_bytes(worker, ep.address, ep.nbytes)).reshape(8, -1) for ep in endpoints]
    return np.concatenate(parts, axis=1)


def read_draft(worker, views, *, debug=False):
    """Read the final U after successful graph completion. Request HC diagnostics explicitly."""
    output = _read_bf16(worker, views["logits"])
    if debug:
        return output, _read_bf16(worker, views["h"]), _read_bf16(worker, views["z"])
    return output, None, None
