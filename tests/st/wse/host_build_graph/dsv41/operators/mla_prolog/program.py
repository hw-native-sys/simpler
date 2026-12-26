# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the independent native operators used by the original MLA composition."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, preparation
from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import norm_source, output_bindings, qr_source


def prepare(worker, inputs, *, batch=None, pending_x=False, **kwargs):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    operands, gamma = inputs["front"]
    front = dict(zip(hc_qa.deployment.OPERANDS, operands, strict=True))
    front.update(inputs.get("resident") or {})
    if pending_x and batch is None:
        raise ValueError("pending HC residual requires a layer batch")
    previous = inputs.get("previous_layer")
    if previous is None:
        _, deps = hc_qa.bind_resident_inputs(front)
    else:
        if batch is None or previous.batch is not batch or previous.worker is not worker:
            raise ValueError("pending residual must come from the same layer batch")
        for name in ("x", "pre_mix"):
            if front[name]["completion"] is not previous or any(
                a is not b for a, b in zip(front[name]["endpoints"], previous.outputs[name], strict=True)
            ):
                raise ValueError("pending HC inputs differ from the preceding layer")
        deps = ()
    front = hc_qa.encode_inputs(front, pending_x=pending_x)
    options = inputs["options"]
    q, kv, rotation = window_qkv.capture_projection_inputs(options)
    qkv = window_qkv.encode_inputs(dict(q, **kv, rotation=rotation))
    capture = options.get("rotated_cache_by_layer", {}).get(str(options.get("layer")), options["cache_capture"])
    cache = window_cache.cache_inputs(dict(options, cache_capture=capture))
    cache["gamma"] = window_cache.cache_gamma(options).reshape(512)
    fields = dict(
        hc=front,
        pending_x=pending_x,
        qa_gamma=encode_bf16(gamma),
        qkv=qkv,
        cache=cache,
        compensated_wq_b=inputs.get("compensated_wq_b", False),
        dependencies=deps,
    )
    with preparation(worker, batch) as active:
        binding = deployment.prepare(active, fields, **kwargs)
    if batch is None:
        for replica in binding["outputs"]["rotation"]["endpoints"]:
            replica.retain_initialized(binding["cleanup"])
    return binding


def arguments(binding, child):
    args = binding["bindings"].arguments()[child]
    for dependency in binding.get("dependencies", ()):
        args.add_dep(dependency)
    return args


def binding_header(binding, build_dir):
    """Emit direct native argument reconstruction for this prepared invocation."""
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    header = binding["bindings"].generate(root, namespace="dsv41::mla_prolog::bindings")
    output = root / "mla_bindings.h"
    output.write_text(
        header.read_text()
        + "\nnamespace dsv41::mla_prolog::bindings { inline constexpr unsigned SignatureSize = "
        + str(len(binding["bindings"].signature()))
        + "; }\n"
    )
    return output


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None, flash_norm=False):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    children = []
    for name, program in (("hc", hc_qa), ("qa", qa_norm), ("qkv", window_qkv), ("cache", window_cache)):
        directory = None if build_dir is None else str(Path(build_dir) / name)
        flags = {"flash_norm": flash_norm} if program is qa_norm else {}
        children += program.children(platform, build_dir=directory, pto_isa_root=pto_isa_root, **flags)
    for kernel_id, source, signature in (
        (229, "hidden.cpp", [D.INOUT, D.IN, D.SCALAR]),
        (226, "qr.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 2),
        (216, "query.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 2),
    ):
        children.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(root / "incore" / source),
                        core_type="",
                        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
                        build_dir=build_dir,
                        pto_isa_root=pto_isa_root,
                    ),
                ),
            )
        )
    return children


def build(binding, platform="wsesim", *, build_dir, pto_isa_root=None):
    binding_header(binding, build_dir)
    compiled_children = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph",
        str(source),
        extra_include_dirs=[str(Path(build_dir))],
        build_dir=build_dir,
    )
    return ChipCallable.build(
        platform=platform,
        signature=binding["bindings"].signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=compiled_children,
    )


def invoke(orch, handle, binding, config, *, dependencies=()):
    """Dispatch prepared native operands inside the caller's Host graph."""
    calls = []
    for child in range(4):
        args = arguments(binding, child)
        for dependency in dependencies:
            args.add_dep(dependency)
        calls.append(args)
    return orch.submit_next_level_group(handle, calls, config, workers=list(range(4)))


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(lambda orch, _args, _config: invoke(orch, handle, binding, config))


def register(worker, built):
    return worker.register(built)


def deploy(worker, inputs, *, rms_epsilon=1e-6, **kwargs):
    return prepare(worker, inputs, rms_epsilon=rms_epsilon, **kwargs)


__all__ = [
    "invoke",
    "prepare",
    "arguments",
    "binding_header",
    "children",
    "build",
    "output_bindings",
    "launch",
    "register",
    "deploy",
    "norm_source",
    "qr_source",
]
