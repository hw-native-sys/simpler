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
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse._arena import build_hbg_callable

from ...common import fixed_global_regions as storage
from ...common.ep2 import paired_records
from ...common.host_binding import retire_registrations, window_tensor
from ...layers.l0_swa import program as swa
from ...layers.l2_c2_full.kernels.orchestration import cache_producers
from ...operators.sparse_attn import program as attention
from .bindings import Table, children, compile_root


def _member(model, batch, peer=None):
    layers, steps = model.layers, model.steps
    data = []
    taps = {}
    for layer, step in zip(layers, steps, strict=True):
        abi = layer.bindings
        abi.require_live(batch, abi.arguments())
        front = layer.stages["front"]["bindings"]
        sparse = layer.stages["swa"]["bindings"].records if step.family == "swa" else None
        stages = abi.records if peer is None else paired_records(layer, peer.layers[step.layer])
        if step.layer in model.features:
            # Use the actual producer's Core and keep both views until the backbone retires.
            taps[step.layer] = []
            for x, y in zip(layer.outputs["x"], model.features[step.layer], strict=True):
                slot = model.core_index[x.core]
                window = model.windows[slot]
                if x.core != y.core or any(
                    ep.address.base < window.base
                    or ep.address.base + ep.nbytes > window.base + window.nbytes - model.receiver_bytes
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
    return data, root_args, first.signature()[:120] + [D.INOUT] * len(model.caches), taps


def _compile(model, batch, peer=None):
    if peer is not None and (
        model.steps != peer.steps or model.cores != peer.cores or model.receiver_bytes != peer.receiver_bytes
    ):
        raise ValueError("EP2 ranks must share the schedule and receiver pool layout")
    data, root_args, signature, taps = _member(model, batch, peer)
    devices = model.devices
    peer_data = None
    args = [root_args]
    if peer is not None:
        peer_data, peer_args, peer_signature, peer_taps = _member(peer, peer.layers[0].batch, model)
        if signature != peer_signature or taps != peer_taps:
            raise ValueError("EP2 ranks must share the root ABI and feature layout")
        devices += peer.devices
        args.append(peer_args)
    Table(len(model.windows), *args).write(model.root, model.steps, devices, data, peer_layers=peer_data, features=taps)
    kernels = children(model)
    platform = swa._descriptor(model.layers[0].built).platform
    binary = compile_root(model.root, platform=platform)
    program = build_hbg_callable(
        pools=[(core, model.receiver_bytes) for core in model.cores],
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )
    if peer is not None:
        # L3 registers the chip directly. Supply the private slots normally
        # bound by the L2 arena from each rank's reserved window tails.
        for member, root in zip((model, peer), args, strict=True):
            for window in member.windows:
                pool = window + (window.nbytes - member.receiver_bytes)
                root.add_tensor(pool.tensor((member.receiver_bytes,), DataType.UINT8), TensorArgType.INOUT)
        return program.chip, args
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
                writes = scan.writable_writes()
                if writes:
                    storage.begin_writes(member.worker, writes)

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
