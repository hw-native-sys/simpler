# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two independent WSE domains, one SRAM transaction and one grouped backbone Run."""

from contextlib import ExitStack, contextmanager

from simpler.wse import SramBinding

from ...common import fixed_global_regions as storage
from ...common.ep2 import Ep2Config
from .launch import execute
from .program import Backbone, layer_samples


def rank_plans(batch, devices):
    """Return (device, SRAM plan) pairs in caller order, independent of L3 child IDs."""
    worker = batch.worker
    devices = tuple(devices)
    children = worker.topology.workers
    configured = {node.device_id: node for node in children}
    if (
        worker.level != 3
        or len(devices) != 2
        or any(type(d) is not int or d < 0 for d in devices)
        or len(set(devices)) != 2
        or len(children) != 2
        or set(devices) != set(configured)
    ):
        raise ValueError("EP2 requires exactly the two distinct physical devices of a local L3")
    storage.preflight(worker, ())
    plans = [batch.for_child(configured[device]) for device in devices]
    left, right = (plan.worker.device_memory().get_base_addr(memory="global") for plan in plans)
    if left.identity == right.identity:
        raise ValueError("EP2 requires independent GM domains")
    return [(plan.worker, plan) for plan in plans]


@contextmanager
def deploy_ep2(worker, samples, *, device_ids, build_dir, depth=40):
    """Plan one pair per layer in device_ids order; read both models inside the context."""
    if type(depth) is not int or depth not in (1, 4, 40):
        raise ValueError("EP2 depth must be 1, 4 or 40")
    devices = tuple(device_ids)
    batch = None
    owners = ExitStack()
    models = []
    try:
        with SramBinding(worker) as batch:
            plans = rank_plans(batch, devices)
            workspaces = [{}, {}]
            for index, (rank, _) in enumerate(plans):
                model = Backbone(rank, (devices[index],), build_dir)
                owners.callback(model.owners.close)
                model.steps = model.steps[:depth]
                models.append(model)
            left, right = models
            # Only binaries are shared. All native records and allocations remain private.
            right.built = left.built
            for step, (a, b) in layer_samples(left.steps, samples):
                for index, sample in enumerate((a, b)):
                    peer = devices[1 - index]
                    if sample.options.get("ep2_peer") != peer or sample.ep_mx is not None:
                        raise ValueError("EP2 requires the other physical device and no external expert input")
                    remote = Ep2Config(peer, step.layer, workspaces[index], rank=index)
                    models[index].plan(plans[index][1], step, sample, remote)
        left.run = right.run = execute(left, batch, peer=right)
        yield left, right
    finally:
        if any(storage.reclamation_pending(m.worker) for m in models):
            storage.quarantine(worker)
        if batch is not None and not storage.reclamation_pending(worker):
            try:
                batch.close()
            finally:
                owners.close()
