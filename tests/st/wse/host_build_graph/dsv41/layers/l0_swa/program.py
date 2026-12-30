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

from ...common.ep2 import Ep2Config
from ...common.host_binding import preparation, validate
from ...common.orchestration.native_arguments import NativeBindings
from ...common.tensor_transfer import Endpoint
from ...common.topology import CORES, device_id, physical_core_id
from ...operators.engram import program as engram_program
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from ...operators.hc_ffn import program as hc_program
from ...operators.mla_prolog import program as mla_program
from ...operators.sparse_attn import program as attention
from ...operators.wo_input import program as input_program
from ...operators.wo_projection import program as projection_program
from ..retirement import Calls, deployment
from ..sources import ENGRAM_LAYERS
from .kernels.orchestration import deploy as binding_api
from .kernels.orchestration.deploy import (
    FRONT_GROUPS,
    output_bindings,
    validate_stage_placements,
)

HERE = Path(__file__).parent
__all__ = [
    "build",
    "build_backbone",
    "create_binding",
    "compile_children",
    "checked_children",
    "prepare",
    "compile",
    "launch",
    "input_window",
    "output_ffn",
    "deploy",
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
    workspace_bytes_per_stage: int | None = None

    calls: Calls = field(init=False, repr=False)

    def __post_init__(self):
        self.calls = Calls(self.worker)

    def config_for(self, name):
        return stage_config(self, name)

    def complete(self, run, *, registrations=(), retry_timeout=False):
        return complete(self, run, registrations=registrations, retry_timeout=retry_timeout)

    @property
    def completion(self):
        return self.runs[-1]


@dataclass(kw_only=True)
class MixedBinding(Binding):
    """Track the next GM offset alongside Worker-allocated SRAM."""

    next_global_offset: int
    tail_groups: tuple = (6, 5)


def create_binding(
    worker,
    *,
    built,
    build_dir,
    device_ids=None,
    global_offset=None,
    config=None,
    pto_isa_root=None,
    stage_placements=None,
    extra_placements=(),
):
    config = config or CallConfig()
    devices = (device_id(worker, device_ids),)
    placements = validate_stage_placements(stage_placements)
    default_cores = tuple(physical_core_id(o) for o in range(CORES))
    overrides = (core for row in (*placements.values(), *extra_placements) if row is not None for core in row)
    bindings = NativeBindings(worker, devices, core_ids=tuple(dict.fromkeys((*default_cores, *overrides))))
    fields = dict(
        worker=worker,
        device_ids=devices,
        config=config,
        built=built,
        build_dir=Path(build_dir),
        pto_isa_root=pto_isa_root,
        bindings=bindings,
        capture_prefix=config.output_prefix,
        stage_placements=placements,
    )
    if global_offset is None:
        return Binding(**fields)
    return MixedBinding(**fields, next_global_offset=global_offset)


@dataclass(frozen=True)
class Build:
    platform: str
    build_dir: Path
    pto_isa_root: object = None
    options: dict = field(default_factory=dict)


_DEFAULT_BUILD_OPTIONS = {
    "flash_norm": True,
    "c2_reuse_mla": False,
    "compensated_wo_a": False,
    "compensated_projection": False,
    "publish_layer_output": False,
}


def build(platform="wsesim", *, build_dir, pto_isa_root=None, **kwargs):
    options = {**_DEFAULT_BUILD_OPTIONS, **kwargs}
    return Build(platform, Path(build_dir), pto_isa_root, options)


def build_backbone(
    platform="wsesim",
    *,
    build_dir,
    pto_isa_root=None,
    publish_layer_output=False,
    flash_norm=False,
    c2_reuse_mla=False,
    compensated_wo_a=False,
    compensated_projection=False,
):
    """Describe the shared subgraphs and prepare the optional Combine program."""
    descriptor = build(
        platform,
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        flash_norm=flash_norm,
        c2_reuse_mla=c2_reuse_mla,
        compensated_wo_a=compensated_wo_a,
        compensated_projection=compensated_projection,
    )
    return {"_layer": descriptor}


def _descriptor(built):
    if isinstance(built, Build):
        return built
    return built["_layer"]


def _build_options(built):
    # Use the same effective configuration as compile_children, including future options.
    descriptor = (
        _descriptor(built) if built is not None else Build("wsesim", Path("."), options=dict(_DEFAULT_BUILD_OPTIONS))
    )
    return (descriptor.platform, str(descriptor.pto_isa_root), dict(descriptor.options))


def wo_weights(root):
    root = Path(root)
    return dict(
        wa=np.memmap(root / "D99/w_nz.bin", mode="r", dtype="u1", shape=(8, 32, 4096, 32)),
        sa=np.memmap(root / "D99/w_scale.bin", mode="r", dtype="u1", shape=(8, 64, 1024, 2)),
        wb=np.memmap(root / "D102/w_nz.bin", mode="r", dtype="u1", shape=(160, 8192, 32)),
        sb=np.memmap(root / "D102/w_scale.bin", mode="r", dtype="u1", shape=(128, 5120, 2)),
    )


def prepare_input_window(
    binding, inputs, *, window_rms_epsilon=1e-20, group_ids=FRONT_GROUPS, query_cores=None, kv_cores=None
):
    if inputs["options"].get("input_layout", "sharded") != "sharded":
        raise ValueError("hc_qa supports only the sharded input layout on the 120-core runtime")
    has_engram = inputs["options"].get("layer") in ENGRAM_LAYERS
    active = has_engram and engram_program.active(inputs["engram"])
    front = mla_program.prepare(
        binding.worker,
        inputs,
        device_ids=binding.device_ids,
        batch=binding.batch,
        pending_x=active,
        group_ids=group_ids,
        query_cores=query_cores,
        kv_cores=kv_cores,
        rms_epsilon=1e-20,
        window_rms_epsilon=window_rms_epsilon,
    )
    if has_engram:
        x = (inputs.get("resident") or {}).get("x", inputs["front"][0][0])
        stage = engram_program.prepare_layer(
            binding.batch,
            dict(inputs["engram"], x=x),
            front["hc"],
            group_id=group_ids[0],
            abi=(binding.bindings),
        )
        binding.stages["engram"] = stage
        binding.outputs["engram_y"] = stage.outputs["y"]
        if active:
            binding.bindings.add("engram", stage.arguments)
    binding.stages["front"] = front
    return front


def prepare_output_ffn(binding, inputs, front, attention, *, wo_input_placement=None, hc_inputs=None):
    """Reserve the shared output chain from pending or completed native inputs."""
    worker, devices, stages = binding.worker, binding.device_ids, binding.stages
    options = inputs["options"]
    rotation = front["outputs"]["rotation"]
    packed = stages["wo_input"] = input_program.prepare(
        worker,
        dict(attention=attention, rotation=rotation),
        placement=binding.stage_placements.get("wo_input", wo_input_placement),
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
    if hc_inputs is None:
        hc_inputs = dict(front_frames=dict(front["hc_frames"], windows=front["hc"]["allocations"]))
    mixed = stages["hc_ffn"] = hc_program.prepare(
        worker,
        dict(hc_inputs, projection=projected, native_root=options["native_root"]),
        placement=binding.stage_placements.get("hc_ffn"),
        device_ids=devices,
        batch=binding.batch,
        front_offsets=(front["front_offsets"]["residual"], front["front_offsets"]["coefficients"]),
    )
    remote = inputs.get("remote_expert_outputs")
    routed = stages["gate"] = gate_program.prepare(
        worker,
        dict(
            hc_binding=mixed,
            weights=inputs["gate"][0],
            bias=inputs["gate"][1],
            external_mx=inputs["ep_mx"],
            ep2_config=remote if isinstance(remote, Ep2Config) else None,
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
    if inputs.get("publish_layer_output", False):
        routes = gate_program.resident_outputs(routed)
        routes["selection_replicas"] = tuple(routed["plans"][rank].endpoint("selected") for rank in (0, 30, 60))
        combined = stages["combine"] = ffn_program.prepare_combine(
            binding.batch,
            ffn_program.combine_inputs(outputs),
            routes,
            hc_program.output_bindings(worker, mixed),
            inputs["remote_expert_outputs"],
            device_ids=devices,
            group_id=front["hc"]["group_id"],
        )
        combined.validate()
        binding.bindings.add("combine", combined.arguments)
        binding.outputs.update(combined.outputs)
    return outputs


def prepare(
    worker,
    inputs,
    *,
    device_ids=None,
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


def compile_children(built, *, include_front):
    options = dict(platform=built.platform, pto_isa_root=built.pto_isa_root)
    root, children = built.build_dir, []
    if include_front:
        children.extend(
            mla_program.children(build_dir=root / "front", flash_norm=built.options.get("flash_norm", False), **options)
        )
        children.extend(
            attention.children(build_dir=root / "swa", c2_reuse_mla=built.options.get("c2_reuse_mla", False), **options)
        )
    children.append((26, input_program.build_core(build_dir=root / "wo_input", **options)))
    children.append(
        (
            101,
            projection_program.build_core(
                build_dir=root / "wo_projection",
                compensated_wo_a=built.options.get("compensated_wo_a", False),
                **options,
            ),
        )
    )
    for name, module, flags in (
        ("hc_ffn", hc_program, {}),
        ("gate", gate_program, {}),
        (
            "ffn",
            ffn_program,
            {
                "compensated_projection": built.options.get("compensated_projection", False),
            },
        ),
    ):
        children.extend(module.build(build_dir=root / name, **options, **flags).children)
    return children


def checked_children(children):
    """Deduplicate the actual Core ABI and binary by submitted function ID."""
    import ctypes  # noqa: PLC0415

    from simpler.task_interface import ArgDirection  # noqa: PLC0415

    unique = {}
    fingerprints = {}
    signatures = {}
    for child_id, child in children:
        if type(child_id) is not int or not 0 <= child_id < 2048:
            raise ValueError("native child ID outside the Chip callable range")
        if not 0 <= child.sig_count <= 32:
            raise ValueError(f"native child ID {child_id} exceeds the Core argument limit")
        signature = tuple(child.sig(i) for i in range(child.sig_count))
        scalars = signature.count(ArgDirection.SCALAR)
        if scalars > 16:
            raise ValueError(f"native child ID {child_id} exceeds the Core scalar limit")
        if ArgDirection.SCALAR in signature[: child.sig_count - scalars]:
            raise ValueError(f"native child ID {child_id} requires Tensor arguments before scalars")
        image = ctypes.string_at(child.buffer_ptr(), child.buffer_size())
        if child_id in unique and (fingerprints[child_id] != image or signatures[child_id] != signature):
            raise ValueError(f"native child ID {child_id} has different ABI or binary")
        unique.setdefault(child_id, child)
        fingerprints[child_id] = image
        signatures[child_id] = signature
    return sorted(unique.items())


def layer_children(built, bindings, header, children):
    """Specialize the root for the actual Engram and Combine branches."""
    active = "engram" in bindings.records
    publish = "combine" in bindings.records
    (header.parent / "layer_features.h").write_text(
        f"#pragma once\n#define DSV41_ENGRAM {int(active)}\n#define DSV41_COMBINE {int(publish)}\n"
    )
    if publish:
        core = ffn_program.build_combine_core(
            built.platform, build_dir=header.parent / "combine", pto_isa_root=built.pto_isa_root
        )
        children = [*children, (136, core)]
    if active:
        child = engram_program.build_core(
            built.platform, build_dir=header.parent / "engram", pto_isa_root=built.pto_isa_root
        )
        children = [*children, (104, child)]
    return checked_children(children)


def _compile(built, bindings, *, front_headers=(), front_only=False):
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    root = built.build_dir
    root.mkdir(parents=True, exist_ok=True)
    header = bindings.generate(root, namespace="l0_bindings")
    if front_only:
        children = mla_program.children(built.platform, build_dir=root / "front", pto_isa_root=built.pto_isa_root)
    else:
        children = compile_children(built, include_front=bool(front_headers))
    children = layer_children(built, bindings, header, children)
    includes = [str(header.parent), *(str(path.parent) for path in front_headers)]
    kernels = HERE / "kernels/orchestration"
    if front_headers and not front_only:
        source = kernels / "orchestration.cpp"
    else:
        stage = "input_window" if front_only else "output_ffn"
        header_name = "deploy.h" if front_only else "output.h"
        deploy_stage = "deploy_input_window" if front_only else "deploy_output_ffn"
        args = "graph, args" if front_only else "graph, args, {}"
        source = header.parent / (stage + ".cpp")
        source.write_text(
            ("#define DSV41_L0_FRONT_ONLY 1\n" if front_only else "") + f'#include "{kernels / header_name}"\n'
            'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) '
            "{ return {.expected_arg_count=args.tensor_count() + args.scalar_count()}; }\n"
            'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) '
            f"{{ dsv41::orchestration::Composition graph; dsv41::l0_swa::{deploy_stage}({args}); }}\n"
        )
    layer_dir = root / "layer"
    layer_dir.mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(built.platform).compile_orchestration(
        "host_build_graph",
        str(source),
        build_dir=layer_dir,
        extra_include_dirs=includes,
    )
    target = bindings.build_callable(binary, children, platform=built.platform)
    bindings._l0_build_options = _build_options(built)
    return target


def compile(built, bindings, stages):
    descriptor = _descriptor(built)
    headers = (
        mla_program.binding_header(stages["front"], descriptor.build_dir / "front_bindings"),
        attention.binding_header(stages["swa"], descriptor.build_dir / "attention_bindings"),
    )
    return _compile(descriptor, bindings, front_headers=headers)


def compile_output_ffn(built, bindings):
    return _compile(_descriptor(built), bindings)


def launch(worker, handle, binding, config=None, *, compiled_for=None):
    if worker is not binding.batch.worker:
        raise ValueError("L0 submission requires the binding Worker")
    arguments = binding.bindings.arguments()
    config = binding.config if config is None else config
    binding.bindings.require_live(binding.batch, arguments)
    source = binding.bindings if compiled_for is None else compiled_for.bindings
    binding.bindings.require_callable(handle, compiled_for=source)
    if _build_options(binding.built) != source._l0_build_options:
        raise ValueError("L0 build options differ from the compiled callable")
    return binding.batch.launch(handle, arguments[0], config)


def complete(binding, run, *, registrations=(), retry_timeout=False):
    binding.runs.append(run)
    binding.calls.complete(run, retry_timeout=retry_timeout, batch=binding.batch)
    binding.calls.retire(*registrations)
    return run


def stage_config(binding, name):
    # Native CallConfig exposes writable properties but has no Python copy constructor.
    config = CallConfig()
    for attribute, prop in vars(CallConfig).items():
        if isinstance(prop, property) and prop.fset is not None:
            setattr(config, attribute, getattr(binding.config, attribute))
    if binding.capture_prefix:
        config.output_prefix = binding.capture_prefix if name is None else f"{binding.capture_prefix}-{name}"
    return config


def _submit(binding, callable_, name=None):
    handle = binding.worker.register(callable_)
    # Registration follows preparation. The public deployment owns rollback through batch.close().
    binding.calls.keep(handle)
    run = launch(binding.worker, handle, binding, stage_config(binding, name))
    return complete(binding, run, registrations=(handle,), retry_timeout=True)


def _validate_attention_residual(binding, inputs, outputs, attention_frames):
    if attention_frames is None:
        return
    memories = (binding.bindings.memory,)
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
    values = vars(inputs) if not isinstance(inputs, dict) else inputs
    descriptor = _descriptor(binding.built)
    with deployment(binding):
        with preparation(binding.worker) as batch:
            binding.batch = batch
            front = prepare_input_window(binding, values, window_rms_epsilon=window_rms_epsilon)
            _validate_attention_residual(binding, values, front.outputs, attention_frames)
            active_engram = "engram" in binding.bindings.records
            if active_engram:
                binding.bindings.add("front", front["bindings"])
                binding.bindings.seal(batch, dependencies=front["dependencies"])
        for replica in front["outputs"]["rotation"]["endpoints"]:
            replica.retain_initialized(front["cleanup"])
        directory = descriptor.build_dir / "front_bindings"
        if active_engram:
            header = mla_program.binding_header(front, directory)
            chip = _compile(descriptor, binding.bindings, front_headers=(header,), front_only=True)
            _submit(binding, chip, "front")
        else:
            chip = mla_program.build(
                front, descriptor.platform, build_dir=directory, pto_isa_root=descriptor.pto_isa_root
            )
            handle = mla_program.register(binding.worker, chip)
            binding.calls.keep(handle)
            run = mla_program.launch(binding.worker, handle, front, stage_config(binding, "front"))
            complete(binding, run, registrations=(handle,))
        return front


def output_ffn(binding, inputs, *, observe_dispatch=False):
    values = vars(inputs) if not isinstance(inputs, dict) else inputs
    front = values["front"]
    with deployment(binding):
        with preparation(binding.worker, None, front) as batch:
            binding.batch = batch
            # A staged caller can reuse its layer object after the front is complete.
            binding.bindings = NativeBindings(
                binding.worker,
                binding.device_ids,
                core_ids=tuple(
                    dict.fromkeys(
                        (*front["physical_cores"], *(core for row in binding.stage_placements.values() for core in row))
                    )
                ),
            )
            prepare_output_ffn(binding, values, front, values["attention"])
            binding_api.bind_output_ffn(binding)
            binding.bindings.seal(batch)
        _submit(binding, compile_output_ffn(binding.built, binding.bindings), "output_ffn")
        return output_bindings(binding, observe_dispatch=observe_dispatch)


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir=None,
    device_ids=None,
    global_offset=160 * 1024 * 1024,
    config=None,
    pto_isa_root=None,
    stage_placements=None,
):
    descriptor = _descriptor(built)
    values = vars(inputs) if not isinstance(inputs, dict) else inputs
    mixed = values.get("publish_layer_output", False)
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir or descriptor.build_dir,
        device_ids=device_ids,
        global_offset=global_offset if mixed else None,
        config=config,
        pto_isa_root=pto_isa_root or descriptor.pto_isa_root,
        stage_placements=stage_placements,
    )
    with deployment(binding):
        _prepare_graph(binding, values)
        _submit(binding, compile(descriptor, binding.bindings, binding.stages))
        output_bindings(binding)
        return binding
