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

from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import norm_source, output_bindings, qr_source


def encode_upload(worker, inputs, *, global_offset=0):
    """Encode whole MLA operands once before reserving child graph storage."""
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    operands, gamma = inputs["front"]
    front = dict(zip(hc_qa.deployment.OPERANDS, operands, strict=True))
    front.update(inputs.get("resident") or {})
    hc, cursor, dependencies = hc_qa.encode_upload(worker, front, global_offset=global_offset)
    # Gamma is a complete Host operand; the QA payload is produced by HC.
    qa_inputs, cursor = qa_norm.encode_upload(worker, dict(gamma=gamma), global_offset=cursor)
    q, kv, rotation = window_qkv.capture_projection_inputs(inputs["options"])
    qkv, cursor = window_qkv.encode_upload(worker, dict(q, **kv, rotation=rotation), global_offset=cursor)
    options = inputs["options"]
    capture = options.get("rotated_cache_by_layer", {}).get(str(options.get("layer")), options["cache_capture"])
    cache, cursor, cache_dependencies = window_cache.encode_upload(
        worker,
        dict(window_cache.cache_inputs(dict(options, cache_capture=capture)), gamma=window_cache.cache_gamma(options)),
        global_offset=cursor,
    )
    return dict(
        hc=hc,
        qa_gamma=qa_inputs["gamma"],
        qkv=qkv,
        cache=cache,
        compensated_wq_b=bool(inputs.get("compensated_wq_b", False)),
        dependencies=(*dependencies, *cache_dependencies),
    ), cursor


def prepare(worker, inputs, *, global_offset=0, **kwargs):
    native, cursor = encode_upload(worker, inputs, global_offset=global_offset)
    return deployment.prepare(worker, native, global_offset=cursor, **kwargs)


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


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    children = []
    for name, program in (("hc", hc_qa), ("qa", qa_norm), ("qkv", window_qkv), ("cache", window_cache)):
        directory = None if build_dir is None else str(Path(build_dir) / name)
        children += program.children(platform, build_dir=directory, pto_isa_root=pto_isa_root)
    for kernel_id, source, signature in (
        (229, "hidden.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 2),
        (226, "qr.cpp", [D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 2),
        (216, "query.cpp", [D.INOUT, D.INOUT] + [D.SCALAR] * 3),
    ):
        children.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(root / "orchestration" / source),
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
    return worker.submit(lambda orch, _args, _config: invoke(orch, handle, binding, config))


def register(worker, built):
    return worker.register(built)


def deploy(worker, inputs, *, rms_epsilon=1e-6, **kwargs):
    return prepare(worker, inputs, rms_epsilon=rms_epsilon, **kwargs)


__all__ = [
    "invoke",
    "encode_upload",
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
