# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare source operator bindings for one native L0 orchestration invocation."""

import ctypes
import hashlib
import json
from functools import partial
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable

from simpler_setup import scene_test_cache
from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import EXPERT_UP, require_die
from ...common.orchestration.native_arguments import NativeBindings
from ...common.orchestration.sram_reservation import Reservations
from ...operators.ffn.kernels.orchestration import deploy as ffn_deploy
from ...operators.gate.kernels.orchestration import deploy as gate_deploy
from ...operators.swa import program as swa
from . import program
from .kernels.orchestration import deploy as source

CORE_IDS = tuple(range(30))
TRANSFER_KERNEL = 1800
GATHER_KERNEL = 1801
FENCE_KERNEL = 1802


def prepare(worker, inputs, *, build_dir, device_ids=(0, 1, 2, 3), built=None):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    if inputs["options"].get("layer") != 0 or inputs.get("publish_layer_output", False):
        raise ValueError("single-submission L0 currently requires layer0 and the four original expert-slot outputs")
    built = built or program.build(build_dir=build_dir)
    binding = source.create_binding(worker, built=built, build_dir=build_dir, device_ids=device_ids)
    memories = require_die(worker, device_ids)
    reservations = Reservations(memories, tuple(device_ids), global_offset=binding.next_global_offset)
    binding.stage_offsets = {}
    front = source.mla_prolog.prepare_resident(
        worker,
        inputs,
        built=built["front"],
        device_ids=device_ids,
        reservations=reservations,
        rms_epsilon=1e-20,
    )
    binding.stages["front"] = front.native
    binding.next_global_offset = reservations.global_offset
    slots, sink = inputs["sliding"]
    attention = swa.prepare(
        worker,
        dict(query=front.outputs["query"], window=front.outputs["window"], visible=slots, sink=sink),
        device_ids=device_ids,
        reservations=reservations,
    )
    binding.stages["swa"] = attention.native

    encoded = source.wo_input.prepare(
        worker,
        dict(attention=attention.outputs["attention"], rotation=front.outputs["rotation"]),
        device_ids=device_ids,
        reservations=reservations,
        build_dir=Path(build_dir) / "wo_input",
    )
    projected = source.wo_projection.prepare(
        worker,
        dict(encoded.outputs, **source.wo_weights(inputs["options"]["capture_root"])),
        device_ids=device_ids,
        reservations=reservations,
        build_dir=Path(build_dir) / "wo_projection",
    )
    mixed = source.hc_ffn.prepare(
        worker,
        dict(
            x=front.outputs["x"],
            attention_out=projected.outputs["attention_out"],
            coefficients=front.outputs["coefficients"],
            native_root=inputs["options"]["native_root"],
        ),
        device_ids=device_ids,
        reservations=reservations,
        build_dir=Path(build_dir) / "hc_ffn",
    )
    routed = source.gate.prepare(
        worker,
        dict(weights=inputs["gate"][0], bias=inputs["gate"][1], external_mx=inputs["ep_mx"], options=inputs["options"]),
        device_ids=device_ids,
        reservations=reservations,
        resident=dict(xffn=mixed.outputs["xffn"]),
    )
    expert = source.ffn.prepare(
        worker,
        dict(
            options=dict(seed=inputs["options"].get("expert_seed", 41112)),
            expert_weights=inputs["expert_weights"],
            keep_down_shards=False,
        ),
        device_ids=device_ids,
        reservations=reservations,
        resident=routed.outputs,
    )
    binding.stages.update(
        wo_input=encoded.native,
        wo_projection=projected.native,
        hc_ffn=mixed.native,
        gate=routed.native,
        ffn=expert.native,
    )
    binding.next_global_offset = reservations.global_offset
    binding.outputs.update(expert.outputs)
    binding.outputs.update(routed.outputs["routing"])
    binding.outputs["window"] = front.outputs["window_replicas"]
    binding.reservations = reservations.report()
    return binding


def collect_arguments(worker, binding):
    table = NativeBindings(require_die(worker, binding.device_ids), CORE_IDS, tuple(binding.device_ids))
    config = CallConfig()
    front = binding.stages["front"]

    def move(name, plan):
        table.declare(name + ".pub", name + ".get")
        if plan is None:
            return
        handles = {count: "prepared-arguments" for count in plan.counts}
        table.capture(name + ".pub", plan._launch_groups, handles, plan.publications, config, 0, ())
        table.capture(name + ".get", plan._launch_groups, handles, plan.consumptions, config, 1, ())

    def gather(name, plan):
        table.declare(name + ".pub", name + ".get")
        if plan is None:
            return
        handles = {count: "prepared-arguments" for count in plan.counts}
        table.capture(name + ".pub", plan._launch, handles, plan.publications, config, 0, ())
        table.capture(name + ".get", plan._launch, handles, plan.gathers, config, 1, ())

    if front.front.resident_transfer is not None:
        raise ValueError("single-submission L0 initial inputs must be Host initialized")
    for phase in range(6):
        table.capture(f"hc{phase}", front.front._launch, "hc_qa", config, phase, ())
    gather("hidden", front.hidden)
    move("qa_input", front.qa_input)
    table.capture("qa", front.qa.launch, "qa_norm", config)
    gather("qr_codes", front.qr_input[0])
    gather("qr_scales", front.qr_input[1])
    table.capture("query", front.qkv._launch, {17: "qkv"}, config, 17, 0, ())
    for phase in range(3):
        table.capture(f"kv{phase}", front.qkv._launch, {18: "qkv"}, config, 18, phase, ())
    move("cache_input", front.cache_input)
    table.capture("cache", front.cache.launch_prepare, "window_cache", config)
    gather("query_views", front.gathered_q)
    gather("windows", front.cache.replicas)
    table.capture("swa", binding.stages["swa"].launch, "swa", config)
    for name, phases, prefix in [
        ("wo_input", (27, 28), "wo"),
        ("wo_projection", (101, 1101), "wo"),
        ("hc_ffn", (34, 35, 135, 36), "hc"),
    ]:
        stage = binding.stages[name]
        move(name + "_move", stage.transfers)
        gather(name + "_gather", stage.gather)
        for phase in phases:
            table.capture(f"{prefix}{phase}", stage._phase, name, config, phase, ())
    routed = binding.stages["gate"]
    gate_launch = partial(gate_deploy._launch, routed)
    handles = {count: "gate" for count in range(1, 31)}
    move("gate_move", routed.relocation)
    table.capture("gate38", gate_launch, handles, 38, range(80), config, ())
    gather("gate_publish", routed.publication)
    for entry in (39, 139):
        table.capture(
            f"gate{entry}",
            gate_launch,
            handles,
            entry,
            range(80),
            config,
            (),
            barriers=True,
            peers=routed.peers,
            observations=routed.observations,
        )
    table.capture("gate40", gate_launch, handles, 40, range(8), config, ())
    gather("gate_roots", routed.to_roots)
    for entry in (41, 42):
        table.capture(f"gate{entry}", gate_launch, handles, entry, range(120), config, ())
    gather("gate_dispatch", routed.dispatch)
    table.capture("gate43", gate_launch, handles, 43, range(120), config, ())
    expert = binding.stages["ffn"]
    ffn_launch = partial(ffn_deploy._launch, expert)
    handles = {count: "ffn" for count in range(1, 31)}
    move("ffn_move", expert.relocation)
    move("ffn_counts", expert.counts)
    for name, entry, barriers in [("ffn_clear_up", 144, True), ("ffn44", 44, False), ("ffn_up_ready", 144, True)]:
        table.capture(name, ffn_launch, handles, entry, range(120), config, (), barriers=barriers)
    for slot, (producers, consumers) in enumerate(zip(EXPERT_UP, ffn_deploy.DOWN_GROUPS, strict=True)):
        members = producers + tuple(rank for rank in consumers if rank not in producers)
        gather(f"ffn_hidden{slot}", expert.gathers[slot])
        table.capture(
            f"ffn46_{slot}",
            ffn_launch,
            handles,
            46,
            members,
            config,
            (),
            slot=slot,
            barriers=True,
            peers=expert.gather_peers[slot],
            observations=expert.gather_observations[slot],
        )
    for name, entry in [("ffn_down_ready", 144), ("ffn47", 47), ("ffn_publish_ready", 144)]:
        table.capture(name, ffn_launch, handles, entry, range(120), config, (), barriers=entry == 144)
    for slot, consumers in enumerate(ffn_deploy.DOWN_GROUPS):
        gather(f"ffn_publish{slot}", expert.publications[slot])
        table.capture(
            f"ffn48_{slot}",
            ffn_launch,
            handles,
            48,
            consumers,
            config,
            (),
            slot=slot,
            barriers=True,
            peers=expert.publish_peers[slot],
            observations=expert.publish_observations[slot],
        )
    return table


def build(binding, arguments):
    built = binding.built
    children = {}

    def adopt(callable_):
        for index in range(callable_.child_count):
            identifier = callable_.child_func_id(index)
            children[identifier] = callable_.child(index)

    adopt(built["front"]["hc_qa"])
    adopt(built["front"]["qa_norm"])
    adopt(built["front"]["window_cache"])
    for callable_ in built["front"]["window_qkv"].values():
        adopt(callable_)
    adopt(built["swa"])
    for name, entries in [("wo_input", (27, 28)), ("wo_projection", (101, 1101)), ("hc_ffn", (34, 35, 135, 36))]:
        for entry in entries:
            children[entry] = built[name].core
    for name in ("gate", "ffn"):
        for entry in built[name].entries:
            children[entry] = built[name].core
    children[TRANSFER_KERNEL] = built["front"]["transfers"].core
    children[GATHER_KERNEL] = built["front"]["exchange"].core
    compiler = KernelCompiler("wsesim")
    root = Path(__file__).parent / "kernels"
    build_dir = str(binding.build_dir / "single")
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    children[FENCE_KERNEL] = CoreCallable.build(
        signature=[D.SCALAR],
        binary=compiler.compile_incore(
            str(Path(__file__).parents[2] / "common/orchestration/counter_fence.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
        ),
    )
    families = {
        "ffn_hidden_pub": [f"ffn_hidden{slot}.pub" for slot in range(4)],
        "ffn_hidden_get": [f"ffn_hidden{slot}.get" for slot in range(4)],
        "ffn_publish_pub": [f"ffn_publish{slot}.pub" for slot in range(4)],
        "ffn_publish_get": [f"ffn_publish{slot}.get" for slot in range(4)],
        "ffn46": [f"ffn46_{slot}" for slot in range(4)],
        "ffn48": [f"ffn48_{slot}" for slot in range(4)],
    }
    generated, digest = arguments.generate(
        binding.build_dir / "single", families=families, namespace="l0::bindings", header="l0_bindings.h"
    )
    include_dirs, sources = compiler.get_orchestration_cache_inputs("host_build_graph")
    include_dirs = [*include_dirs, str(generated)]
    key = scene_test_cache.compile_artifact_key(
        dict(
            kind="l0_direct_args",
            bindings=digest,
            core_ids=CORE_IDS,
            signature=[D.INOUT.value] * (len(CORE_IDS) + 1) + [D.SCALAR.value],
            compiler=compiler.compile_cache_token("host_build_graph", [""]),
            children={
                identifier: hashlib.sha256(ctypes.string_at(child.buffer_ptr(), child.buffer_size())).hexdigest()
                for identifier, child in sorted(children.items())
            },
        ),
        [(root / "orchestration/orchestration.cpp", include_dirs), *[(p, include_dirs) for p in sources]],
    )
    binding.native_codegen = dict(bindings_sha256=digest, cache_key=key, directory=str(generated))
    return scene_test_cache.get_or_compile(
        key,
        lambda: ChipCallable.build(
            signature=[D.INOUT] * (len(CORE_IDS) + 1) + [D.SCALAR],
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=compiler.compile_orchestration(
                "host_build_graph",
                str(root / "orchestration/orchestration.cpp"),
                extra_include_dirs=[str(generated)],
                build_dir=str(generated),
            ),
            children=sorted(children.items()),
        ),
    )


def launch(worker, binding, config):
    arguments = collect_arguments(worker, binding)
    handle = worker.register(build(binding, arguments))
    (binding.build_dir / "reservations.json").write_text(json.dumps(binding.reservations, indent=2) + "\n")
    root_arguments = arguments.root_arguments(
        gm_extent=binding.next_global_offset, scalar=sum(1 << device for device in binding.device_ids)
    )

    def submit(orch, _args, _config):
        orch.submit_next_level_group(handle, root_arguments, config, workers=[0, 1, 2, 3])

    run = worker.submit(submit)
    binding.runs.append(run)
    return run, handle
