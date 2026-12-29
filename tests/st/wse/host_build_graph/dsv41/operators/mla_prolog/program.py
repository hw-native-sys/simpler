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

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, preparation
from ...common.topology import device_id, placement_override
from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.deploy import norm_source, output_bindings, qr_source


def _cache_inputs(cache):
    gamma = np.frombuffer(encode_bf16(cache["gamma"]), "<u2").reshape(512)
    window = np.asarray(cache["window"])
    if window.shape != (256, 544) or window.dtype != np.uint8:
        raise ValueError("expected a UINT8 window [256,544]")
    return dict(cache, gamma=gamma, window=window, slots=np.asarray(cache["slots"]))


def prepare(worker, inputs, *, batch=None, pending_x=False, seal=True, **kwargs):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    operands, gamma = inputs["front"]
    front = dict(zip(hc_qa.deployment.OPERANDS, operands, strict=True))
    front.update(inputs.get("resident") or {})
    if pending_x and batch is None:
        raise ValueError("pending HC residual requires a layer batch")
    previous = inputs.get("previous_layer")
    if inputs.get("resident_batch") is not None:
        if batch is None or inputs["resident_batch"] is not batch or batch.worker is not worker:
            raise ValueError("incoming activations must belong to the same SRAM batch")
        hc_qa.resident_endpoints(front)
        deps = ()
    elif previous is None:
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
    if "qkv" in inputs:
        qkv = window_qkv.encode_inputs(inputs["qkv"])
        cache = _cache_inputs(inputs["cache"])
    else:
        options = inputs["options"]
        q, kv, rotation = window_qkv.capture_projection_inputs(options)
        qkv = window_qkv.encode_inputs(dict(q, **kv, rotation=rotation))
        capture = options.get("rotated_cache_by_layer", {}).get(str(options.get("layer")), options["cache_capture"])
        cache = window_cache.cache_inputs(dict(options, cache_capture=capture))
        cache["gamma"] = window_cache.cache_gamma(options).reshape(512)
    fields = dict(
        hc=front,
        pending_x=pending_x,
        graph_inputs=inputs.get("graph_inputs", False),
        qa_gamma=encode_bf16(gamma),
        qkv=qkv,
        cache=cache,
        delivery_tables=inputs.get("delivery_tables"),
        valid_rows=inputs.get("valid_rows", 8),
        compensated_wq_b=inputs.get("compensated_wq_b", False),
        dependencies=deps,
    )
    kwargs["device_ids"] = (device_id(worker, kwargs.get("device_ids")),)
    kwargs["core_ids"] = placement_override(kwargs.get("core_ids"))
    with preparation(worker, batch) as active:
        binding = deployment.prepare(active, fields, **kwargs)
        abi = binding["bindings"]
        if seal:
            binding["root_args"] = abi.seal(active, dependencies=deps)
        elif batch is None or deps:
            raise ValueError("deferred MLA binding requires a single resident batch")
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
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return binding["bindings"].compile_callable(
        platform,
        source,
        build_dir,
        children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def launch(worker, handle, binding, config, *, compiled_for=None):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    abi, batch, args = binding["bindings"], binding["batch"], binding["root_args"]
    abi.require_live(batch, args)
    abi.require_callable(handle, compiled_for=None if compiled_for is None else compiled_for["bindings"])
    return batch.launch(handle, args[0], config)


def register(worker, built):
    return worker.register(built)


def deploy(worker, inputs, *, rms_epsilon=1e-6, **kwargs):
    return prepare(worker, inputs, rms_epsilon=rms_epsilon, **kwargs)


__all__ = [
    "prepare",
    "prepare_context_kv",
    "history_children",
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


def prepare_context_kv(batch, qkv, cache, *, valid_rows, core_ids=None):
    """Bind the layer-private KV weights and the shared history/query window."""
    window_cache.deployment.check_valid_rows(valid_rows)
    return deployment.prepare_context_kv(
        batch,
        window_qkv.encode_inputs(qkv, kv_only=True),
        _cache_inputs(cache),
        device=device_id(batch.worker, None),
        cores=placement_override(core_ids),
        valid_rows=valid_rows,
    )


def history_children(platform, build_dir):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    hidden = CoreCallable.build(
        signature=[D.IN, D.OUT, D.INOUT],
        binary=compiler.compile_incore(
            str(root / "incore/history.cpp"),
            core_type="",
            build_dir=build_dir,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(231, hidden)]
