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
from simpler.task_interface import ChipCallable, TaskArgs

from ...common import fixed_global_regions as storage
from ...common.host_binding import retire_registrations
from ...layers.l0_swa import program as swa
from ...layers.l2_c2_full.kernels.orchestration import cache_producers
from ...operators.sparse_attn import program as attention
from .bindings import Table, children, compile_root


def _member(model, batch):
    layers, steps = model.layers, model.steps
    data = []
    if len(layers) != len(steps):
        raise ValueError("each scheduled step requires one planned layer")
    for layer, step in zip(layers, steps):
        abi = layer.bindings
        abi.require_live(batch, abi.arguments())
        front = layer.stages["front"]["bindings"]
        sparse = layer.stages["swa"]["bindings"].records if step.family == "swa" else None
        data.append((abi.records, front.records, sparse))
    first = layers[0].bindings
    root_args = TaskArgs()
    base = first.arguments()[0]
    for i in range(120):
        root_args.add_tensor(base.tensor(i), base.tag(i))
    for step, owner in zip(steps, layers):
        if step.layer not in model.caches:
            continue
        args = owner.bindings.arguments()[0]
        root_args.add_tensor(args.tensor(120), args.tag(120))
    return data, root_args, first.signature()[:120] + [D.INOUT] * len(model.caches)


def _compile(model, batch, peer=None):
    data, root_args, signature = _member(model, batch)
    devices = model.devices
    peer_data = None
    args = [root_args]
    if peer is not None:
        peer_data, peer_args, peer_signature = _member(peer, peer.layers[0].batch)
        if signature != peer_signature or model.steps != peer.steps:
            raise ValueError("EP2 ranks must share the root ABI and schedule")
        devices += peer.devices
        args.append(peer_args)
    Table().write(model.root, model.steps, devices, data, peer_layers=peer_data)
    kernels = children(model)
    platform = swa._descriptor(model.layers[0].built).platform
    binary = compile_root(model.root, platform=platform)
    program = ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )
    return program, args


def _publish(model):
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


def _abort(batch, models, caches, run, error):
    # Only the native batch can confirm reclamation after a failed submit,
    # including a failure before launch returns its RunHandle.
    try:
        batch.close()
    except BaseException:
        storage.quarantine(batch.worker)
        for member in models:
            storage.quarantine(member.worker)
        confirmed = False
    else:
        confirmed = True
    for cache in caches:
        if cache.phase in ("updating", "submitted"):
            cache_producers.finish_updates(cache, run, error=error, confirmed=confirmed)


def execute(model, batch, *, peer=None):
    worker = batch.worker
    models = (model,) if peer is None else (model, peer)
    first = model.layers[0]
    program, args = _compile(model, first.batch, peer)
    for member in models:
        _publish(member)
    caches = [cache for member in models for cache in member.caches.values()]
    handle = worker.register(program)
    if peer is None:
        first.calls.keep(handle)

    def before_submit():
        for member in models:
            for scan in member.scans.values():
                if scan.fixed_writes:
                    storage.begin_writes(member.worker, scan.fixed_writes)

    def group(orch, _args, _config):
        orch.submit_next_level_group(handle, args, first.config, workers=[m.worker.child for m in models])

    run = None
    try:
        for cache in caches:
            cache_producers.begin_updates(cache)
        if peer is None:
            run = batch.launch(handle, args[0], first.config, before_submit=before_submit)
        else:
            before_submit()
            run = batch.launch(group)
        for cache in caches:
            cache_producers.submitted(cache, run)
        first.complete(run, retry_timeout=True)
        for cache in caches:
            cache_producers.finish_updates(cache, run)
    except BaseException as error:
        _abort(batch, models, caches, run, error)
        raise
    finally:
        if any(storage.reclamation_pending(member.worker) for member in models):
            storage.quarantine(worker)
        if not storage.reclamation_pending(worker):
            if peer is None:
                first.calls.retire(handle)
            else:
                retire_registrations(worker, (handle,))
    return run
