# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and launch the shared L0 input and output deployment subgraphs."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from ...common.deployment import require_die
from ...common.host_binding import preparation, resident_dependencies, validate
from ...common.orchestration.native_arguments import NativeBindings
from ...common.tensor_transfer import Endpoint
from ...operators.engram import program as engram_program
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from ...operators.hc_ffn import program as hc_program
from ...operators.mla_prolog import program as mla_program
from ...operators.sparse_attn import program as attention
from ...operators.wo_input import program as input_program
from ...operators.wo_projection import program as projection_program
from ..sources import ENGRAM_LAYERS
from .kernels.orchestration import deploy as binding_api
from .kernels.orchestration.deploy import (
    FRONT_GROUPS,
    OFFSETS,
    output_bindings,
    validate_stage_placements,
)

HERE = Path(__file__).parent
__all__ = [
    "build",
    "build_backbone",
    "create_binding",
    "prepare",
    "compile",
    "launch",
    "deploy",
    "input_window",
    "output_ffn",
]


@dataclass
class Binding:
    worker: object
    device_ids: tuple
    config: object
    built: object
    build_dir: Path
    pto_isa_root: object
    bindings: object
    batch: object = None
    stages: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    capture_prefix: str = ""
    stage_placements: dict = field(default_factory=dict)

    def config_for(self, name):
        return stage_config(self, name)

    def complete(self, run, *, registrations=()):
        return complete(self, run, registrations=registrations)

    @property
    def completion(self):
        return self.runs[-1]


@dataclass(kw_only=True)
class MixedBinding(Binding):
    """External Engram, cache and Combine operations also use fixed GM and SRAM offsets."""

    next_global_offset: int
    stage_offsets: dict = field(default_factory=lambda: dict(OFFSETS))

    def offset(self, name, default=None):
        value = self.stage_offsets.get(name, default)
        if type(value) is not int or value < 0 or value % 512:
            raise ValueError(f"{name}: stage base must be a nonnegative 512-byte SRAM offset")
        return value


def create_binding(
    worker,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=None,
    config=None,
    pto_isa_root=None,
    stage_offsets=None,
    stage_placements=None,
):
    devices = tuple(device_ids)
    config = config or CallConfig()
    placements = validate_stage_placements(stage_placements)
    fields = dict(
        worker=worker,
        device_ids=devices,
        config=config,
        built=built,
        build_dir=Path(build_dir),
        pto_isa_root=pto_isa_root,
        bindings=NativeBindings(worker, devices),
        capture_prefix=config.output_prefix,
        stage_placements=placements,
    )
    if global_offset is None:
        return Binding(**fields)
    offsets = dict(OFFSETS, **({} if stage_offsets is None else stage_offsets))
    if any(type(value) is not int or value < 0 or value % 512 for value in offsets.values()):
        raise ValueError("stage bases must be nonnegative 512-byte SRAM offsets")
    return MixedBinding(**fields, next_global_offset=global_offset, stage_offsets=offsets)


@dataclass(frozen=True)
class Build:
    platform: str
    build_dir: Path
    pto_isa_root: object = None
    options: dict = field(default_factory=dict)


def build(platform="wsesim", *, build_dir, pto_isa_root=None, **kwargs):
    return Build(platform, Path(build_dir), pto_isa_root, dict(kwargs))


def build_backbone(
    platform="wsesim",
    *,
    build_dir,
    pto_isa_root=None,
    publish_layer_output=False,
    recipes_dispatch=False,
    recipes_bf16=False,
    compensated_projection=False,
):
    """Describe shared subgraphs and compile the independent Engram/Combine operations."""
    descriptor = build(
        platform,
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        recipes_dispatch=recipes_dispatch,
        recipes_bf16=recipes_bf16,
        compensated_projection=compensated_projection,
    )
    programs = {
        "_layer": descriptor,
        "engram": engram_program.build(platform, build_dir=Path(build_dir) / "engram", pto_isa_root=pto_isa_root),
    }
    if publish_layer_output:
        programs["combine"] = ffn_program.build_combine(
            platform, build_dir=Path(build_dir) / "combine", pto_isa_root=pto_isa_root
        )
    return programs


def _descriptor(built):
    if isinstance(built, Build):
        return built
    return built["_layer"]


def wo_weights(root):
    root = Path(root)
    return dict(
        wa=np.memmap(root / "D99/w_nz.bin", mode="r", dtype="u1", shape=(8, 32, 4096, 32)),
        sa=np.memmap(root / "D99/w_scale.bin", mode="r", dtype="u1", shape=(8, 64, 1024, 2)),
        wb=np.memmap(root / "D102/w_nz.bin", mode="r", dtype="u1", shape=(160, 8192, 32)),
        sb=np.memmap(root / "D102/w_scale.bin", mode="r", dtype="u1", shape=(128, 5120, 2)),
    )


def prepare_input_window(binding, inputs, *, window_rms_epsilon=1e-20):
    if inputs["options"].get("input_layout", "sharded") != "sharded":
        raise ValueError("hc_qa supports only the sharded input layout on the 120-core runtime")
    front = mla_program.prepare(
        binding.worker,
        inputs,
        device_ids=binding.device_ids,
        batch=binding.batch,
        group_ids=FRONT_GROUPS,
        rms_epsilon=1e-20,
        window_rms_epsilon=window_rms_epsilon,
    )
    binding.stages["front"] = front
    return front


def prepare_output_ffn(binding, inputs, front, attention):
    """Reserve the shared output chain from pending or completed native inputs."""
    worker, devices, stages = binding.worker, binding.device_ids, binding.stages
    options = inputs["options"]
    rotation = front["outputs"]["rotation"]
    packed = stages["wo_input"] = input_program.prepare(
        worker,
        dict(attention=attention, rotation=rotation),
        placement=binding.stage_placements.get("wo_input"),
        device_ids=devices,
        batch=binding.batch,
    )
    projected = stages["wo_projection"] = projection_program.prepare(
        worker,
        wo_weights(options["capture_root"]),
        placement=binding.stage_placements.get("wo_projection"),
        device_ids=devices,
        batch=binding.batch,
        pending=packed,
    )
    mixed = stages["hc_ffn"] = hc_program.prepare(
        worker,
        dict(
            front_frames=dict(front["hc_frames"], windows=front["hc"]["allocations"]),
            projection=projected,
            native_root=options["native_root"],
        ),
        placement=binding.stage_placements.get("hc_ffn"),
        device_ids=devices,
        batch=binding.batch,
        front_offsets=(front["front_offsets"]["residual"], front["front_offsets"]["coefficients"]),
    )
    routed = stages["gate"] = gate_program.prepare(
        worker,
        dict(
            hc_binding=mixed,
            weights=inputs["gate"][0],
            bias=inputs["gate"][1],
            external_mx=inputs["ep_mx"],
            options=options,
        ),
        placement=binding.stage_placements.get("gate"),
        device_ids=devices,
        batch=binding.batch,
    )
    outputs = stages["ffn"] = ffn_program.prepare(
        worker,
        dict(
            gate=routed,
            expert_weights=inputs["expert_weights"],
            keep_down_shards=inputs.get("publish_layer_output", False),
            options=dict(seed=options.get("expert_seed", 41112)),
        ),
        capacity=routed["capacity"],
        placement=binding.stage_placements.get("ffn"),
        device_ids=devices,
        batch=binding.batch,
    )
    return outputs


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    built=None,
    build_dir=".",
    config=None,
    pto_isa_root=None,
    stage_placements=None,
):
    """Encode Host inputs and prepare every child through its shared native binding."""
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        config=config,
        pto_isa_root=pto_isa_root,
        stage_placements=stage_placements,
    )
    return _prepare_graph(binding, inputs)


def _prepare_graph(binding, inputs):
    with preparation(binding.worker) as batch:
        binding.batch = batch
        return _bind_graph(binding, inputs)


def _bind_graph(binding, inputs):
    front = prepare_input_window(binding, inputs)
    visible, sink = inputs["sliding"]
    attended = attention.prepare(
        binding.worker,
        dict(query=front["outputs"]["query"], window=front["outputs"]["window"], visible=visible, sink=sink),
        device_ids=binding.device_ids,
        batch=binding.batch,
        group_id=1,
    )
    binding.stages["swa"] = attended
    prepare_output_ffn(binding, inputs, front, attended.output_endpoints)
    return binding_api.prepare(binding)


def _children(built, *, include_front):
    options = dict(platform=built.platform, pto_isa_root=built.pto_isa_root)
    root, children = built.build_dir, []
    if include_front:
        for name, module in (("front", mla_program), ("swa", attention)):
            children.extend(module.children(build_dir=root / name, **options))
    children.append((26, input_program.build_core(build_dir=root / "wo_input", **options)))
    children.append((101, projection_program.build_core(build_dir=root / "wo_projection", **options)))
    for name, module, flags in (
        ("hc_ffn", hc_program, {}),
        ("gate", gate_program, {"recipes_dispatch": built.options.get("recipes_dispatch", False)}),
        (
            "ffn",
            ffn_program,
            {
                "recipes_bf16": built.options.get("recipes_bf16", False),
                "compensated_projection": built.options.get("compensated_projection", False),
            },
        ),
    ):
        children.extend(module.build(build_dir=root / name, **options, **flags).children)
    return children


def _compile(built, bindings, *, front_headers=()):
    import ctypes  # noqa: PLC0415

    from simpler.task_interface import ChipCallable  # noqa: PLC0415

    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    root = built.build_dir
    root.mkdir(parents=True, exist_ok=True)
    children = _children(built, include_front=bool(front_headers))
    unique = {}
    fingerprints = {}
    signatures = {}
    for child_id, child in children:
        if child.sig_count > 32:
            raise ValueError(f"native child ID {child_id} exceeds the Core argument limit")
        image = ctypes.string_at(child.buffer_ptr(), child.buffer_size())
        signature = tuple(child.sig(i) for i in range(child.sig_count))
        if child_id in unique and (fingerprints[child_id] != image or signatures[child_id] != signature):
            raise ValueError(f"native child ID {child_id} has different ABI or binary")
        unique.setdefault(child_id, child)
        fingerprints[child_id] = image
        signatures[child_id] = signature
    header = bindings.generate(root, namespace="l0_bindings")
    includes = [str(header.parent)]
    if front_headers:
        includes.extend(str(path.parent) for path in front_headers)
        source = HERE / "kernels/orchestration/orchestration.cpp"
    else:
        source = root / "output_ffn.cpp"
        source.write_text(
            f'#include "{HERE / "kernels/orchestration/output.h"}"\n'
            'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) '
            "{ return {.expected_arg_count=args.tensor_count()}; }\n"
            'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) '
            "{ dsv41::orchestration::Composition graph; dsv41::l0_swa::deploy_output_ffn(graph,args); }\n"
        )
    layer_dir = root / "layer"
    layer_dir.mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(built.platform).compile_orchestration(
        "host_build_graph",
        str(source),
        build_dir=layer_dir,
        extra_include_dirs=includes,
    )
    return ChipCallable.build(
        signature=bindings.signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=sorted(unique.items()),
    )


def compile(built, bindings, stages):
    descriptor = _descriptor(built)
    headers = (
        mla_program.binding_header(stages["front"], descriptor.build_dir / "front_bindings"),
        attention.binding_header(stages["swa"], descriptor.build_dir / "attention_bindings"),
    )
    return _compile(descriptor, bindings, front_headers=headers)


def compile_output_ffn(built, bindings):
    return _compile(_descriptor(built), bindings)


def launch(worker, handle, binding, config=None):
    arguments = binding.bindings.arguments()
    config = binding.config if config is None else config
    if "swa" in binding.stages:
        for dependency in binding.stages["front"]["dependencies"]:
            for args in arguments:
                args.add_dep(dependency)
    return binding.batch.launch(
        worker,
        lambda orch, _args, _config: orch.submit_next_level_group(
            handle, arguments, config, workers=list(range(len(binding.device_ids)))
        ),
    )


def complete(binding, run, *, registrations=()):
    binding.runs.append(run)
    run.wait(timeout=1200)
    for handle in registrations:
        binding.worker.unregister(handle)
    return run


def stage_config(binding, name):
    config = binding.config
    if binding.capture_prefix:
        config.output_prefix = binding.capture_prefix if name is None else f"{binding.capture_prefix}-{name}"
    return config


def _submit(binding, callable_, name=None):
    handle = binding.worker.register(callable_)
    run = launch(binding.worker, handle, binding, stage_config(binding, name))
    return complete(binding, run, registrations=(handle,))


def _engram(binding, inputs):
    options = inputs["options"]
    if options.get("layer") not in ENGRAM_LAYERS:
        return inputs
    operands, qr_gamma = inputs["front"]
    resident = dict(inputs.get("resident") or {})
    x = resident.pop("x", operands[0])
    pre_mix = resident.get("pre_mix", operands[1])
    resident_dependencies(dict(x=x, pre_mix=pre_mix))
    stage = engram_program.deploy(
        binding.worker,
        dict(inputs["engram"], x=x),
        device_ids=binding.device_ids,
        arena_offset=binding.offset("engram"),
        global_offset=binding.next_global_offset,
        live=[
            (f"pre_mix[{rank}]", ep)
            for rank, ep in enumerate(pre_mix["endpoints"] if isinstance(pre_mix, dict) else ())
        ],
    )
    binding.stages["engram"] = stage
    binding.next_global_offset = stage.next_global_offset
    completion = stage.upstream
    if stage.peers is not None:
        built = (
            binding.built["engram"]
            if isinstance(binding.built, dict)
            else engram_program.build(
                binding.built.platform, build_dir=binding.build_dir / "engram", pto_isa_root=binding.pto_isa_root
            )
        )
        handle = binding.worker.register(built)
        completion = complete(
            binding, stage.launch(handle, config=stage_config(binding, "engram")), registrations=(handle,)
        )
    residual = stage.resident_output(completion)
    binding.outputs["engram_y"] = residual["endpoints"]
    return dict(inputs, front=((residual, *operands[1:]), qr_gamma), resident=resident)


def _validate_attention_residual(binding, inputs, outputs, attention_frames):
    if attention_frames is None:
        return
    memories = require_die(binding.worker, binding.device_ids)
    residual = outputs["x"]
    writes = []
    for endpoint in residual.values():
        child, core = endpoint.child, endpoint.core
        window = memories[child].get_base_addr(coreid=core)
        writes.extend(
            (name, Endpoint(window + offset, size, child, core, binding.device_ids[child]))
            for name, offset, size in attention_frames(binding, inputs, child, core)
        )
    validate(
        memories,
        binding.device_ids,
        live=[(f"residual[{rank}]", endpoint) for rank, endpoint in residual.items()],
        writes=writes,
    )


def input_window(binding, inputs, *, attention_frames=None, window_rms_epsilon=1e-20):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    descriptor = _descriptor(binding.built)
    front = prepare_input_window(binding, _engram(binding, inputs), window_rms_epsilon=window_rms_epsilon)
    binding.batch = front["batch"]
    _validate_attention_residual(binding, inputs, front.outputs, attention_frames)
    callable_ = mla_program.build(
        front, descriptor.platform, build_dir=binding.build_dir / "front", pto_isa_root=binding.pto_isa_root
    )
    handle = mla_program.register(binding.worker, callable_)
    run = mla_program.launch(binding.worker, handle, front, stage_config(binding, "front"))
    complete(binding, run, registrations=(handle,))
    return front


def output_ffn(binding, inputs, *, observe_dispatch=False):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    front = inputs["front"]
    with preparation(binding.worker, None, front) as batch:
        binding.batch = batch
        prepare_output_ffn(binding, inputs, front, inputs["attention"])
        binding_api.bind_output_ffn(binding)
    _submit(binding, compile_output_ffn(binding.built, binding.bindings), "output_ffn")
    output_bindings(binding, observe_dispatch=observe_dispatch)
    _combine(binding, inputs)
    return binding.outputs


def _combine(binding, inputs):
    if inputs.get("publish_layer_output", False):
        combined = ffn_program.prepare_combine(
            binding.worker,
            ffn_program.combine_inputs(binding.stages["ffn"]),
            gate_program.resident_outputs(binding.stages["gate"]),
            hc_program.output_bindings(binding.worker, binding.stages["hc_ffn"]),
            inputs["remote_expert_outputs"],
            sram_offset=binding.offset("combine"),
            global_offset=binding.next_global_offset,
            device_ids=binding.device_ids,
        )
        binding.stages["combine"] = combined
        binding.next_global_offset = combined.next_global_offset
        built = (
            binding.built["combine"]
            if isinstance(binding.built, dict)
            else ffn_program.build_combine(
                binding.built.platform, build_dir=binding.build_dir / "combine", pto_isa_root=binding.pto_isa_root
            )
        )
        handles = ffn_program.register_combine(binding.worker, built, combined)
        config = stage_config(binding, "combine")
        complete(
            binding,
            binding.worker.submit(
                lambda orch, _args, _config: ffn_program.launch_combine(combined, orch, handles, config)
            ),
            registrations=tuple(handle for group in handles.values() for handle in group.values()),
        )
        binding.outputs.update(combined.outputs)


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir=None,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * 1024 * 1024,
    config=None,
    pto_isa_root=None,
    stage_offsets=None,
    stage_placements=None,
):
    descriptor = _descriptor(built)
    values = vars(inputs) if not isinstance(inputs, dict) else inputs
    mixed = values["options"].get("layer") in ENGRAM_LAYERS or values.get("publish_layer_output", False)
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir or descriptor.build_dir,
        device_ids=device_ids,
        global_offset=global_offset if mixed else None,
        config=config,
        pto_isa_root=pto_isa_root or descriptor.pto_isa_root,
        stage_offsets=stage_offsets,
        stage_placements=stage_placements,
    )
    values = _engram(binding, values)
    _prepare_graph(binding, values)
    _submit(binding, compile(descriptor, binding.bindings, binding.stages))
    output_bindings(binding)
    _combine(binding, values)
    return binding
