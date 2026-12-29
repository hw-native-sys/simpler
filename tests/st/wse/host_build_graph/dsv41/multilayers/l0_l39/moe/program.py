# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Deploy the layer-zero MoE tail on two WSE devices in one grouped run."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from simpler.wse import SramBinding
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler

from ....common.deployment import allocate_frames
from ....common.ep2 import Ep2Config, paired_records
from ....common.host_binding import encode_bf16, retire_registrations
from ....common.tensor_transfer import Endpoint
from ....common.topology import interleaved_owner, physical_core_id
from ....layers.l0_swa import program as swa
from ....operators.ffn import program as ffn
from ....operators.gate import program as gate
from ..bindings import Table
from ..ep2 import rank_plans
from ..program import schedule


def _mixed(batch, device, sample):
    cores = tuple(physical_core_id(interleaved_owner(i)) for i in range(80))

    def upload(payloads):
        if len(payloads) != len(cores):
            raise ValueError("expected one payload per Combine owner")
        size = len(payloads[0])
        addresses, _ = allocate_frames(batch, cores, size)
        if len(addresses) != len(cores):
            raise ValueError("expected one frame per Combine owner")
        result = []
        for i, core in enumerate(cores):
            ep = Endpoint(addresses[i], size, 0, core, device)
            view = batch.view(ep.tensor(), address=ep.address, child=0, core=core)
            batch.input(view, data=payloads[i])
            result.append(ep)
        return tuple(result)

    return dict(
        post_z=upload([encode_bf16(x) for x in np.split(sample["residual"], len(cores), axis=-1)]),
        ffn_coeff=upload([sample["coeff"].astype("<f4").tobytes()] * len(cores)),
    )


def _plan(batch, device, peer, sample, root, rank):
    worker = batch.worker
    layer = swa.create_binding(worker, device_ids=(device,), built=swa.build(build_dir=root), build_dir=root)
    layer.batch = batch
    config = Ep2Config(peer, 0, {}, rank=rank)
    options = dict(sample["gate"]["options"], ep2_peer=peer, layer=0)
    inputs = dict(sample["gate"], options=options, ep2_config=config)
    routed = layer.stages["gate"] = gate.prepare(worker, inputs, batch=batch)
    outputs = layer.stages["ffn"] = ffn.prepare(
        worker, dict(sample["expert"], gate=routed, keep_down_shards=True), batch=batch
    )
    routes = gate.resident_outputs(routed)
    routes["selection_replicas"] = tuple(routed["plans"][i].endpoint("selected") for i in (0, 30, 60))
    packed = ffn.combine_inputs(outputs)
    combined = ffn.prepare_combine(
        batch, packed, routes, _mixed(batch, device, sample), config, device_ids=(device,), group_id=2
    )
    combined.validate()
    layer.bindings.add("gate", gate.stage_views(routed, group_ids=(3, 4)))
    layer.bindings.add("ffn", ffn.stage_views(outputs, group_ids=(4,)))
    layer.bindings.add("combine", combined.arguments)
    layer.bindings.seal(batch)
    layer.outputs.update(combined.outputs)
    swa.output_bindings(layer, observe_dispatch=True)
    layer.outputs.update(packed=packed, rx=config.workspace["rx"])
    return layer


def _launch(batch, layers, devices, root):
    left, right = layers
    args = []
    signature = left.bindings.signature()
    for layer in layers:
        tasks = layer.bindings.arguments()
        layer.bindings.require_live(layer.batch, tasks)
        if layer.bindings.signature() != signature:
            raise ValueError("EP2 MoE ranks must share the root ABI")
        args.append(tasks[0])
    Table(len(left.bindings.windows), *args).write(
        root,
        schedule()[:1],
        devices,
        [(paired_records(left, right), None, None)],
        peer_layers=[(paired_records(right, left), None, None)],
    )
    children = [*gate.build(build_dir=root / "gate").children, *ffn.build(build_dir=root / "ffn").children]
    kernels = swa.layer_children(left.built, left.bindings, root / "bindings.h", children)
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph",
        str(Path(__file__).with_name("moe_ep2.cpp")),
        build_dir=str(root),
        extra_include_dirs=[str(root)],
    )
    # Gate and Combine use ordinary paired SRAM spans, not receiver pools.
    program = build_hbg_callable(
        pools=(),
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )
    handle = batch.worker.register(program.chip)

    def group(orch, _args, _config):
        orch.submit_next_level_group(handle, args, left.config, workers=[layer.worker.child for layer in layers])

    try:
        run = batch.launch(group)
        left.complete(run, retry_timeout=True)
        if not run.finalized:
            raise RuntimeError("EP2 MoE run did not finalize")
    except BaseException:
        batch.close()
        raise
    finally:
        retire_registrations(batch.worker, (handle,))


@contextmanager
def deploy_moe_ep2(worker, samples, *, device_ids, build_dir):
    """Yield completed layers in device order; their SRAM views are live inside the context."""
    devices = tuple(device_ids)
    samples = tuple(samples)
    if len(devices) != 2 or len(samples) != len(devices):
        raise ValueError("EP2 MoE requires one sample for each of two devices")
    root = Path(build_dir)
    batch = SramBinding(worker)
    try:
        with batch:
            plans = rank_plans(batch, devices)
            if len(plans) != len(devices):
                raise ValueError("expected one rank plan per device")
            layers = [
                _plan(active, devices[i], devices[1 - i], samples[i], root, i) for i, (_, active) in enumerate(plans)
            ]
        _launch(batch, layers, devices, root)
        yield layers
    finally:
        batch.close()
