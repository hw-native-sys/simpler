# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native group containing every device's backbone tasks."""

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import TaskArgs
from simpler.wse._arena import build_hbg_callable

from ...common import fixed_global_regions as storage
from ...common.host_binding import window_tensor
from ...layers.l0_swa import program as swa
from ...layers.l2_c2_full.kernels.orchestration import cache_producers
from ...operators.sparse_attn import program as attention
from .bindings import Table, children, compile_root


def _compile(model, batch):
    layers, steps = model.layers, model.steps
    data = []
    taps = {}
    for layer, step in zip(layers, steps, strict=True):
        abi = layer.bindings
        abi.require_live(batch, abi.arguments())
        front = layer.stages["front"]["bindings"]
        sparse = layer.stages["swa"]["bindings"].records if step.family == "swa" else None
        stages = abi.records
        if step.layer in model.features:
            # Use the actual producer's Core and keep both views until the backbone retires.
            taps[step.layer] = []
            for x, y in zip(layer.outputs["x"], model.features[step.layer], strict=True):
                slot = model.core_index[x.core]
                window = model.windows[slot]
                if x.core != y.core or any(
                    ep.address.base < window.base or ep.address.base + ep.nbytes > window.base + window.nbytes
                    for ep in (x, y)
                ):
                    raise ValueError("feature output must reside beside its source")
                taps[step.layer].append((slot, x.core, x.address.base - window.base, y.address.base - window.base))
        data.append((stages, front.records, sparse))
    first = layers[0].bindings
    root_args = TaskArgs()
    base = first.arguments()[0]
    for i in range(120):
        root_args.add_tensor(window_tensor(model.windows[i], reserve=model.receiver_bytes), base.tag(i))
    for step, owner in zip(steps, layers, strict=True):
        if step.layer not in model.caches:
            continue
        args = owner.bindings.arguments()[0]
        root_args.add_tensor(args.tensor(120), args.tag(120))
    Table(len(model.windows), root_args).write(model.root, steps, model.devices, data, features=taps)
    kernels = children(model)
    platform = swa._descriptor(layers[0].built).platform
    binary = compile_root(model.root, platform=platform)
    program = build_hbg_callable(
        pools=[(core, model.receiver_bytes) for core in model.cores],
        signature=first.signature()[:120] + [D.INOUT] * len(model.caches),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )
    return program, root_args


def execute(model, batch):
    worker = model.worker
    program, root_args = _compile(model, batch)
    first = model.layers[0]
    for cache in model.caches.values():
        cache_producers.publish_static(cache)
    for scan in model.scans.values():
        scan.validate()
    for layer in model.layers:
        fa = layer.stages.get("attention")
        if fa is not None:
            if "source" in fa:
                attention.publish_pool(fa)
            fa.validate()
    handle = worker.register(program)
    first.calls.keep(handle)

    def before_submit():
        for scan in model.scans.values():
            writes = scan.writable_writes()
            if writes:
                storage.begin_writes(worker, writes)

    run = None
    try:
        for cache in model.caches.values():
            cache_producers.begin_updates(cache)
        run = batch.launch(handle, root_args, first.config, before_submit=before_submit)
        for cache in model.caches.values():
            cache_producers.submitted(cache, run)
        first.complete(run, retry_timeout=True)
        for cache in model.caches.values():
            cache_producers.finish_updates(cache, run)
    except BaseException as error:
        # Only the native batch can confirm reclamation after a failed submit,
        # including a failure before launch returns its RunHandle.
        try:
            batch.close()
        except BaseException:
            storage.quarantine(worker)
            confirmed = False
        else:
            confirmed = True
        for cache in model.caches.values():
            if cache.phase in ("updating", "submitted"):
                cache_producers.finish_updates(cache, run, error=error, confirmed=confirmed)
        raise
    finally:
        if not storage.reclamation_pending(worker):
            first.calls.retire(handle)
    return run
