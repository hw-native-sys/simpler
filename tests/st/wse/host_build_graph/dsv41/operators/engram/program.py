# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the Engram entry and join a layer batch or launch a standalone Run."""

from dataclasses import dataclass, replace
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import host_binding
from ...common.tensor_transfer import Endpoint
from ...common.topology import device_id, placement_override
from .kernels.orchestration import deploy as stages
from .kernels.orchestration import layout as L

__all__ = ["build", "build_core", "deploy", "prepare"]


@dataclass(frozen=True)
class Deployment:
    worker: object
    arenas: tuple
    residual: tuple
    outputs: dict
    peers: object
    next_global_offset: int
    write_lookup: bool
    batch: object = None
    arguments: object = None
    original: tuple = ()
    dependencies: tuple = ()
    upstream: object = None
    frames: tuple = ()

    @property
    def all_masked(self):
        return self.peers is None

    def launch(self, entry, *, config=None):
        if self.all_masked:
            return self.upstream
        if storage.arguments(self.arguments) != self.original:
            raise ValueError("Engram operands changed after preparation")
        args = host_binding.invocation_args(self.arguments, self.dependencies)
        return self.batch.launch(entry, args, config)

    def resident_output(self, completion):
        result = dict(endpoints=self.outputs["y"], completion=completion)
        if self.all_masked and completion is None:
            result["host_initialized"] = True
        return result


def active(inputs):
    return not stages.image_mask(inputs).all()


def prepare_layer(batch, inputs, hc, *, group_id, abi=None):
    """Write the residual directly into the HC input already declared by the enclosing root."""
    devices = hc["device_ids"]
    sites = tuple((0, hc["cores"][r % 4][r // 4], devices[0]) for r in range(80))
    targets = tuple(Endpoint(address, L.SHARD, *site) for address, site in zip(hc.arenas, sites, strict=True))
    if not active(inputs):
        x = inputs["x"]
        endpoints = x["endpoints"] if isinstance(x, dict) else targets
        return Deployment(batch.worker, endpoints, endpoints, {"y": endpoints}, None, 0, False, batch)
    return prepare(batch, inputs, sites=sites, device_ids=devices, targets=targets, group_id=group_id, abi=abi)


def _passthrough(worker, x, sites, devices, offset, global_offset, live):
    memories = (worker.device_memory(),)
    residual, initial = stages.bind_residual(sites, x)
    if initial:
        residual = tuple(Endpoint(memories[c].get_base_addr(coreid=k) + offset, L.SHARD, c, k, d) for c, k, d in sites)
    named = [(f"x[{i}]", e) for i, e in enumerate(residual)]
    host_binding.validate(memories, devices, live=[*live, *([] if initial else named)], writes=named if initial else ())
    if initial:
        with host_binding.preparation(worker) as batch:
            storage.begin_writes(worker, (storage.region(n, e.address, e.nbytes) for n, e in named))
            for e, data in zip(residual, initial, strict=True):
                batch.input(stages.view(batch, e), data=data)
        batch.close()
    return Deployment(
        worker,
        residual,
        residual,
        {"y": residual},
        None,
        global_offset,
        False,
        upstream=None if initial else x["completion"],
    )


def prepare(  # noqa: PLR0913
    batch,
    inputs,
    *,
    sites,
    device_ids,
    group_id=0,
    targets=None,
    offset=None,
    observe=False,
    global_offset=0,
    live=(),
    abi=None,
):
    frames, arenas, residual, outputs, peers, arguments = stages.prepare(
        batch,
        inputs,
        sites,
        device_ids,
        offset=offset,
        observe=observe,
        live=live,
        targets=targets,
        group_id=group_id,
        abi=abi,
    )
    return Deployment(
        batch.worker,
        arenas,
        residual,
        outputs,
        peers,
        global_offset,
        observe,
        batch,
        arguments,
        storage.arguments(arguments),
        frames=frames,
    )


def deploy(
    worker,
    inputs,
    *,
    owners=None,
    device_ids=None,
    placement=None,
    arena_offset=0,
    global_offset=0,
    live=(),
    lookup_outputs=False,
):
    dependencies = host_binding.resident_dependencies(stages.producer_inputs(inputs))
    device_ids = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    if arena_offset < 0 or arena_offset % 64:
        raise ValueError("Engram arena must be 64-byte aligned")
    sites = stages.positions(owners, placement, device_ids)
    if not active(inputs):
        return _passthrough(worker, inputs["x"], sites, device_ids, arena_offset, global_offset, live)
    with host_binding.preparation(worker) as batch:
        stage = prepare(
            batch,
            inputs,
            sites=sites,
            device_ids=device_ids,
            offset=arena_offset,
            observe=lookup_outputs,
            global_offset=global_offset,
            live=live,
        )
        return replace(stage, dependencies=dependencies)


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.INOUT] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        platform=platform,
        signature=[D.INOUT, D.IN, D.IN, D.INOUT] * stages.OWNERS + [D.SCALAR] * (2 + stages.OWNERS // 8),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir),
        children=[(104, core)],
    )
