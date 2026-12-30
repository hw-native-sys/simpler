# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""CANN package adapters shared by DSv4.1 A5 replay entry points."""

import argparse
import ctypes as ct
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from .index_projection import fp4_pack
from .numerics import F4, decode_fp8

RECIPES_REVISION = "2239704f489094605cf6db9bf9d5837841754c1c"


def cann_installation():
    """Check the selected CANN package and read its component versions."""
    root = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    if Path(os.environ["ASCEND_OPP_PATH"]).resolve() != (root / "opp").resolve():
        raise RuntimeError("ASCEND_OPP_PATH must point to the selected CANN package")
    versions = {}
    for component in ("runtime", "ops_transformer"):
        manifest = root / "share/info" / component / "version.info"
        for line in manifest.read_text().splitlines():
            key, separator, value = line.partition("=")
            if key.strip() == "Version" and separator and value.strip():
                versions[component] = value.strip()
                break
        else:
            raise RuntimeError(f"missing Version in {manifest}")
    return root, versions


def cann_environment():
    if os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        raise RuntimeError("clear ASCEND_CUSTOM_OPP_PATH before replaying with the package operators")
    return cann_installation()


def revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def source_status(directory):
    return subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=directory,
        text=True,
    ).splitlines()


def _unused_indexer_metadata(*args, **kwargs):
    raise RuntimeError("unexpected Indexer metadata generation in a single-operator Recipes replay")


def optional_imports(stack):
    """Allow the single-card image to import classes for unused indexer paths."""
    import torch_npu  # noqa: F401 -- registers operators before the vendor module loads.
    from cann_ops_transformer.ops import ds41

    if importlib.util.find_spec("cann_ops_transformer_experimental") is None:
        module = ModuleType("cann_ops_transformer_experimental")
        stack.enter_context(patch.dict(sys.modules, {module.__name__: module}))
    if not hasattr(ds41, "quant_lightning_indexer_metadata"):
        stack.enter_context(
            patch.object(ds41, "quant_lightning_indexer_metadata", _unused_indexer_metadata, create=True)
        )


@contextmanager
def recipes_model_namespace():
    """Temporarily free the top-level models namespace for the Recipes checkout."""

    def model_names():
        return [name for name in sys.modules if name == "models" or name.startswith("models.")]

    original = {name: sys.modules.pop(name) for name in model_names()}
    try:
        yield
    finally:
        for name in model_names():
            del sys.modules[name]
        sys.modules.update(original)


def input_sha256(inputs):
    """Hash names, logical shapes, dtypes and bytes in canonical sorted order."""
    digest = hashlib.sha256()
    for name, array in sorted(inputs.items()):
        array = np.ascontiguousarray(array)
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


class Aclnn:
    def __init__(self, torch, root):
        self.torch = torch
        libraries = root / "lib64"
        self.opapi = ct.CDLL(str(libraries / "libopapi.so"))
        nnopbase = ct.CDLL(str(libraries / "libnnopbase.so"))
        ascendcl = ct.CDLL(str(libraries / "libascendcl.so"))
        pointer, size, integer = ct.c_void_p, ct.c_uint64, ct.c_int64
        self.create = nnopbase.aclCreateTensor
        self.create.argtypes = [pointer, size, ct.c_int, pointer, integer, ct.c_int, pointer, size, pointer]
        self.create.restype = pointer
        self.destroy = nnopbase.aclDestroyTensor
        self.destroy.argtypes = [pointer]
        self.destroy.restype = ct.c_int
        self.last_error = ascendcl.aclGetRecentErrMsg
        self.last_error.argtypes = []
        self.last_error.restype = ct.c_char_p
        self.dtypes = {torch.float32: 0, torch.int32: 3, torch.bfloat16: 27}
        self.int_array = nnopbase.aclCreateIntArray
        self.int_array.argtypes = [pointer, size]
        self.int_array.restype = pointer
        self.destroy_int_array = nnopbase.aclDestroyIntArray
        self.destroy_int_array.argtypes = [pointer]
        self.destroy_int_array.restype = ct.c_int

    def run(self, name, inputs, attribute_types, attributes, outputs):
        pointer, size = ct.c_void_p, ct.c_uint64
        workspace_fn = getattr(self.opapi, name + "GetWorkspaceSize")
        workspace_fn.argtypes = (
            [pointer] * len(inputs)
            + list(attribute_types)
            + [pointer] * len(outputs)
            + [
                ct.POINTER(size),
                ct.POINTER(pointer),
            ]
        )
        workspace_fn.restype = ct.c_int
        kernel = getattr(self.opapi, name)
        kernel.argtypes = [pointer, size, pointer, pointer]
        kernel.restype = ct.c_int
        descriptors = []

        def describe(tensor):
            if tensor is None:
                return None
            if tensor.device.type != "npu" or not tensor.is_contiguous():
                raise ValueError("aclnn expects contiguous NPU tensors")
            shape = (ct.c_int64 * tensor.ndim)(*tensor.shape)
            strides = (ct.c_int64 * tensor.ndim)(*tensor.stride())
            handle = self.create(
                shape, tensor.ndim, self.dtypes[tensor.dtype], strides, 0, 2, shape, tensor.ndim, tensor.data_ptr()
            )
            if not handle:
                raise RuntimeError("aclCreateTensor failed")
            descriptors.append(handle)
            return handle

        try:
            workspace_size, executor = size(), pointer()
            code = workspace_fn(
                *map(describe, inputs),
                *attributes,
                *map(describe, outputs),
                ct.byref(workspace_size),
                ct.byref(executor),
            )
            if code:
                raise RuntimeError(f"{name} GetWorkspaceSize failed ({code}): {self.last_error()}")
            workspace = self.torch.empty(workspace_size.value, dtype=self.torch.uint8, device="npu")
            stream = self.torch.npu.current_stream()
            code = kernel(workspace.data_ptr(), workspace_size.value, executor, stream.npu_stream)
            if code:
                raise RuntimeError(f"{name} failed ({code}): {self.last_error()}")
            stream.synchronize()
        finally:
            for handle in reversed(descriptors):
                self.destroy(handle)

    def sparse_attention(  # noqa: PLR0913 -- match the paired ACLNN sparse attention descriptors.
        self,
        query,
        ori_kv,
        cmp_kv,
        ori_indices,
        cmp_indices,
        ori_table,
        cmp_table,
        cu,
        ori_span,
        cmp_span,
        ori_lengths,
        cmp_lengths,
        sinks,
    ):
        torch = self.torch
        tokens, heads, width = query.shape
        metadata = torch.empty((1024,), dtype=torch.int32, device=query.device)
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        layouts = (b"TND", b"PA_BBND")
        # Both pools supply explicit sparse IDs. Mask mode 0 needs no window bounds.
        has_compressed = cmp_kv is not None
        cmp_size = int(cmp_span.max().item()) if has_compressed else 0
        cmp_topk = cmp_indices.shape[-1] if has_compressed else 0
        masks = (1, 0, 0, -1, -1)  # compression ratio, original/compressed masks and window bounds
        self.run(
            "aclnnSparseFlashMlaMetadata",
            (cu, None, None, None, ori_span, cmp_span, None, ori_lengths, cmp_lengths),
            (ct.c_int64,) * 14 + (ct.c_char_p, ct.c_char_p, ct.c_bool, ct.c_bool),
            (
                heads,
                1,
                width,
                tokens,
                1,
                int(ori_span.max().item()),
                cmp_size,
                ori_indices.shape[-1],
                cmp_topk,
                *masks,
                *layouts,
                True,
                has_compressed,
            ),
            (metadata,),
        )
        self.run(
            "aclnnSparseFlashMla",
            (
                query,
                ori_kv,
                cmp_kv,
                ori_indices,
                cmp_indices,
                ori_table,
                cmp_table,
                cu,
                None,
                None,
                None,
                ori_span,
                cmp_span,
                None,
                ori_lengths,
                cmp_lengths,
                sinks,
                metadata,
            ),
            (ct.c_double,) + (ct.c_int64,) * 5 + (ct.c_char_p, ct.c_char_p, ct.c_int64, ct.c_bool),
            (width**-0.5, *masks, *layouts, 1, False),
            (output, None),
        )
        return output


class PackageReplay:
    def __init__(self):
        import torch
        import torch_npu

        self.root, self.versions = cann_environment()
        if torch.npu.device_count() != 1:
            raise RuntimeError("bind exactly one physical device before running this command")
        torch.npu.set_device(0)
        self.torch = torch
        self.npu = torch_npu
        self.aclnn = Aclnn(torch, self.root)

    def tensor(self, array, dtype=None):
        return self.torch.from_numpy(np.array(array, copy=True, order="C")).to("npu:0", dtype=dtype)

    @staticmethod
    def host(tensor):
        return tensor.float().cpu().numpy()

    def provenance(self, repository):
        return dict(
            cann_root=str(self.root),
            cann_version=self.versions["ops_transformer"],
            cann_runtime_version=self.versions["runtime"],
            golden_revision=revision(repository),
            torch=self.torch.__version__,
            torch_npu=self.npu.__version__,
            numpy=np.__version__,
            device=self.torch.npu.get_device_name(0),
        )

    def rms(self, values, gamma):
        return self.npu.npu_rms_norm(values, self.tensor(gamma, values.dtype), epsilon=1e-20)[0]

    def rope(self, values, cos, sin):
        shape = (len(cos), 1, 1, -1)
        cos, sin = (self.tensor(part.reshape(shape), values.dtype) for part in (cos, sin))
        width = values.shape[-1]
        bounds = (ct.c_int64 * 2)(width - cos.shape[-1], width)
        partial_slice = self.aclnn.int_array(bounds, len(bounds))
        if not partial_slice:
            raise RuntimeError("aclCreateIntArray failed for partial RoPE slice")
        try:
            self.aclnn.run(
                "aclnnInplacePartialRotaryMul",
                (values.unsqueeze(2), cos, sin),
                (ct.c_int64, ct.c_void_p),
                (1, partial_slice),
                (),
            )
        finally:
            self.aclnn.destroy_int_array(partial_slice)
        return values

    def mx_matmul(self, values, values_scale, weight, weight_scale, *, dtype):
        torch = self.torch
        x = self.tensor(values).view(torch.float8_e4m3fn)
        w = self.tensor(weight).view(torch.float8_e4m3fn)
        w = self.npu.npu_format_cast(w.T.contiguous(), 29)
        xs = self.tensor(values_scale).unflatten(-1, (-1, 2))
        ws = self.tensor(weight_scale).unflatten(-1, (-1, 2)).transpose(0, 1).contiguous()
        return self.npu.npu_quant_matmul(
            x,
            w,
            ws,
            pertoken_scale=xs,
            output_dtype=dtype,
            scale_dtype=self.npu.float8_e8m0fnu,
            pertoken_scale_dtype=self.npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )

    def index_query(self, logical):
        torch = self.torch
        weights, scales = (np.concatenate(parts) for parts in zip(*logical["qweights"]))
        x = self.tensor(logical["x"], torch.bfloat16)
        ww = self.tensor(logical["ww"], torch.bfloat16)
        score_weights = self.npu.npu_fused_matmul(x, ww.T, fused_op_type="16cast32") / 64.0
        projected = self.mx_matmul(logical["qr"], logical["qs"], weights, scales, dtype=torch.float32)
        projected = projected.reshape(len(x), -1, 128)
        tail = projected[..., 64:]
        # Q/W uses a split-half partner with adjacent repeated angles.
        partner = torch.cat((-tail[..., 32:], tail[..., :32]), dim=-1)
        cos, sin = (self.tensor(np.repeat(logical["cs"][:, None, :, i], 2, axis=-1)) for i in (0, 1))
        rotated = torch.addcmul(tail * cos, partner, sin)
        values = torch.cat((projected[..., :64], rotated), dim=-1)
        return fp4_pack(self.host(values), "q"), self.host(score_weights)

    def attention(self, query, window, visible, sinks, pool=None, table=None, selected=None, lengths=None):
        # Decode the fixture cache records for the package BF16 paged MLA ABI.
        torch = self.torch
        tokens = len(query)
        window_scale = (window[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4")
        window_values = decode_fp8(window[:, :512]).reshape(-1, 16, 32) * window_scale[:, :, None]
        window = self.tensor(window_values.reshape(-1, 128, 1, 512), torch.bfloat16)
        original = np.full_like(visible, -1)
        for row, compact in zip(visible, original, strict=True):
            valid = row[row >= 0]
            compact[: len(valid)] = valid

        cmp_kv = cmp_table = cmp_span = cmp_lengths = None
        if pool is not None:
            packed = pool[:, :256]
            scales = (pool[:, 256:].copy().view("<u2").astype("<u4") << 16).view("<f4")
            values = F4[np.stack((packed & 15, packed >> 4), axis=-1)].reshape(-1, 32, 16) * scales[:, :, None]
            cmp_kv = self.tensor(values.reshape(-1, 128, 1, 512), torch.bfloat16)
            cmp_table = self.tensor(np.broadcast_to(table, (tokens, len(table))), torch.int32)
            if lengths is None:
                lengths = (selected.amax(dim=(1, 2)) + 1).clamp_min(1)
            cmp_span = lengths if torch.is_tensor(lengths) else self.tensor(lengths, torch.int32)
            cmp_lengths = (selected >= 0).sum(dim=-1).to(torch.int32)
        return self.aclnn.sparse_attention(
            self.tensor(query, torch.bfloat16),
            window,
            cmp_kv,
            self.tensor(original[:, None, :], torch.int32),
            selected,
            self.tensor(np.broadcast_to(np.arange(len(window)), (tokens, len(window))), torch.int32),
            cmp_table,
            self.tensor(np.arange(tokens + 1), torch.int32),
            self.tensor(np.maximum(visible.max(axis=1) + 1, 1), torch.int32),
            cmp_span,
            self.tensor((original[:, None, :] >= 0).sum(axis=-1), torch.int32),
            cmp_lengths,
            self.tensor(sinks, torch.float32),
        )


BLOCK = 128


def decoder_revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def decoder_source_status(directory):
    return subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=directory,
        text=True,
    ).splitlines()


def expert_input_digests(inputs):
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn.golden import checkpoint_weight  # noqa: PLC0415

    return {
        f"slot{slot}_{name}": input_sha256(dict(zip(("codes", "scales"), checkpoint_weight(inputs, slot, part))))
        for slot in range(4)
        for part, name in enumerate(("w1", "w3", "w2"))
    }


def checkpoint_projections(inputs):
    """Pass logical E4M3/E8M0 checkpoint values to Recipes' own NZ converter."""
    for name, module in (("wqa", "wq_a"), ("wqb", "wq_b"), ("wkv", "wkv"), ("wo_a", "wo_a"), ("wo_b", "wo_b")):
        weight, scale = inputs[name], inputs[f"{name}_scale"]
        yield module, weight.reshape(-1, weight.shape[-1]), scale.reshape(-1, scale.shape[-1])


def run_layer(inputs, sample, *, reindex=None):
    import custom_ops  # noqa: F401
    import torch  # noqa: I001 -- register custom operators after torch_npu
    import torch_npu
    from executor.core.config import CommManager
    from models.deepseek_v4_1.models.modeling_deepseek import (
        DeepseekV41DecoderLayer,
        DeepseekV41ForCausalLM,
        KVCache,
        OpKernel,
    )

    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn.golden import production_config  # noqa: PLC0415

    if torch.npu.device_count() != 1:
        raise RuntimeError("set ASCEND_RT_VISIBLE_DEVICES to the assigned physical card")
    torch.npu.set_device(0)
    print("runtime", torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0), flush=True)
    device = torch.device("npu:0")

    def npu(array, dtype=None):
        return torch.from_numpy(np.array(array, copy=True, order="C")).to(device=device, dtype=dtype)

    def parameter(module, name, array, dtype=None):
        value = npu(array, dtype or getattr(module, name).dtype)
        template = getattr(module, name)
        if value.shape != template.shape:
            raise ValueError(f"{name}: fixture {value.shape} != Recipes {template.shape}")
        setattr(module, name, torch.nn.Parameter(value, requires_grad=False))

    layer_id = sample.options["layer"]
    config, quant, infer = production_config(len(inputs["hidden_states"]), rms_norm_eps=RMS_NORM_EPS)
    kernels = ["hc_pre", "hc_post", "gate_topk"]
    if reindex is not None:
        reindex.configure(config, infer)
        kernels.append("indexer_prolog_qw")
    comm = CommManager(infer.parallel_config, infer.model_config.platform_version)
    owner = torch.nn.Module()
    owner.config, owner.infer_config, owner.comm_manager = config, infer, comm
    owner.low_latency_tp, owner.enable_mega_moe, owner.moe_ep_size = False, False, 1
    owner.megamoe_backend, owner.selected_op_kernels = None, {}
    DeepseekV41ForCausalLM.update_op_kernel_dict(owner, kernels)
    print("selected kernels", owner.selected_op_kernels, flush=True)

    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            layer = DeepseekV41DecoderLayer(
                config, infer, comm, layer_idx=layer_id, global_rank=0, prefix=f"layers.{layer_id}"
            )
    finally:
        torch.set_default_dtype(old_dtype)
    print(f"L{layer_id} DecoderLayer constructed", flush=True)
    owner.layers = torch.nn.ModuleDict({str(layer_id): layer})
    owner.eval()

    for stage in ("attn", "ffn"):
        for suffix in ("fn", "scale", "base"):
            name = f"hc_{stage}_{suffix}"
            array = inputs[name]
            parameter(layer, name, array.reshape(24, -1) if suffix == "fn" else array)
        parameter(getattr(layer, f"{stage}_norm"), "weight", inputs[f"{stage}_gamma"])
    parameter(layer.attn.q_norm, "weight", inputs["qr_gamma"])
    parameter(layer.attn.kv_norm, "weight", inputs["kv_gamma"])
    parameter(layer.attn, "attn_sink", inputs["sink"])
    parameter(layer.ffn.gate, "weight", inputs["gate_weight"])
    parameter(layer.ffn.gate, "e_score_correction_bias", inputs["gate_bias"])

    projections = [(getattr(layer.attn, name), codes, scales) for name, codes, scales in checkpoint_projections(inputs)]
    if reindex is not None:
        indexer = layer.attn.indexer
        parameter(indexer.weights_proj, "weight", inputs["index_ww"])
        projections.append((indexer.wq_b, inputs["index_q_weight"], inputs["index_q_scale"]))

    for module, codes, scales in projections:
        # The checkpoint already contains E4M3 bytes, including signed zero.
        parameter(module, "weight", codes, torch.uint8)
        module.weight = torch.nn.Parameter(module.weight.view(torch.float8_e4m3fn), requires_grad=False)
        parameter(module, "weight_scale", scales)

    # Keep the production postprocessing for loaded projections. MoE weights
    # remain on meta because the replay loads experts separately for the MC2 boundary.
    print("running Recipes weight postprocessing", flush=True)
    with ExitStack() as stack:
        for expert in (layer.ffn.experts, layer.ffn.shared_experts):
            for module in expert.modules():
                if getattr(module, "quant_method", None) is not None:
                    stack.enter_context(patch.object(module, "quant_method", None))
        DeepseekV41ForCausalLM.process_weights_after_loading(owner)

    print("running Recipes Decode forward", flush=True)
    dispatch = moe_dispatcher(npu, torch, torch_npu, config, quant, infer, sample)
    return observe_forward(layer, OpKernel, KVCache, inputs, npu, torch, dispatch, reindex=reindex)


def dispatch_experts(engine, inputs, ids, hidden, loaded):
    """Run the production routing and the experts of one dispatch.

    ``engine`` provides ``torch``, ``npu`` and ``tensor``. ``ids`` are the
    expert IDs of the routing, [token, 6]. ``loaded`` is what ``load_experts``
    returns: the routed experts module and the shared expert module. The
    routing operator quantizes the rows of this rank from ``hidden`` and the
    rows other ranks request from their BF16 values. The result holds the
    fields of ``production_dispatch`` and, for each slot, the output of the
    FFN operator replay.
    """
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import expert_inputs  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn.golden import replay  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import production_dispatch  # noqa: PLC0415

    requested = [[tuple(key) for key in route] for route in inputs.options["slot_rows"]]
    remote = engine.tensor(inputs.tensors["ep"].data, engine.torch.bfloat16)
    fields = production_dispatch(engine, hidden, ids, remote, requested)
    shards = [(fields[f"slot{slot}_codes"], fields[f"slot{slot}_scales"]) for slot in range(4)]
    return fields, replay(dict(expert_inputs(inputs), shards=shards), *loaded)


HC_POST_SAME_INPUT = "hc_post_same_input"


def hc_post_same_input(actual):
    """The final HC Post of the NPU against the HC Post of the Golden on the same operands.

    ``ffn_output``, ``attn_residual`` and ``ffn_coefficients`` are what the NPU
    handed to its final HC Post and ``layer_output`` is what it returned, all
    from one production replay. With the operands fixed, the rule is the strict
    HC Post check ``HC_POST_SAME_INPUT`` of the shared table: no value may be
    outside the tolerance. A missing observation, a shape or dtype mismatch and
    a non-finite value fail.
    """
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances as rules  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_post  # noqa: PLC0415

    rule = rules.HC_POST_SAME_INPUT

    def result(ok, **fields):
        return {"pass_": bool(ok), "pass": bool(ok), **fields}

    value = actual.get("layer_output")
    if value is None or any(actual.get(key) is None for key in ("ffn_output", "attn_residual", "ffn_coefficients")):
        return result(False, reason="missing observation")
    expected = hc_post(actual["ffn_output"], actual["attn_residual"], actual["ffn_coefficients"])
    if value.shape != expected.shape or value.dtype != expected.dtype:
        return result(False, reason="shape/dtype mismatch")
    if not (np.isfinite(value).all() and np.isfinite(expected).all()):
        return result(False, reason="non-finite values")
    delta = np.abs(value - expected)
    bad = delta > rule.atol + rule.rtol * np.abs(expected)
    failures = np.flatnonzero(bad)
    allowed = round(rule.max_error_ratio * value.size)
    if failures.size:
        index = np.unravel_index(failures[0], value.shape)
        first = dict(index=[int(i) for i in index], actual=float(value[index]), expected=float(expected[index]))
    else:
        first = None
    return result(
        len(failures) <= allowed,
        method="allclose",
        atol=rule.atol,
        rtol=rule.rtol,
        max_error_ratio=rule.max_error_ratio,
        source=rule.source,
        elements=int(value.size),
        different_elements=int(np.count_nonzero(value != expected)),
        out_of_tolerance=int(len(failures)),
        allowed_out_of_tolerance=allowed,
        max_abs=float(delta.max()),
        first_out_of_tolerance=first,
    )


def passed(stages, *, diagnostic=()):
    """True when every check of every formal stage passes.

    ``stages`` maps a stage name to its checks. A check passes with ``pass_``
    or with ``pass``. The stages named in ``diagnostic`` are reported with
    the others but never decide the outcome.
    """
    return all(
        result["pass_"] if "pass_" in result else result["pass"]
        for stage, checks in stages.items()
        if stage not in diagnostic
        for result in checks.values()
    )


def routed_rows(ids, local_rows, rows_by_source, remote_rows):
    """Pack the rows of the six routed experts for one combine.

    ``ids`` are the expert IDs of the routing, [token, 6]. ``local_rows`` holds
    the output rows of the local routed slots and ``rows_by_source`` maps
    (slot, token) to a row of this rank in them. ``remote_rows`` are the
    unweighted rows of the experts of the other ranks,
    [token, expert - 3, hidden]. Returns the packed rows and, for every
    (token, route position), the index of the row of its expert. Every
    position of the routing names an expert, so every index is assigned.
    """
    remote_rows = np.asarray(remote_rows)
    per_rank, hidden = remote_rows.shape[-2:]
    offset = sum(len(chunk) for chunk in local_rows)
    values = np.concatenate([*local_rows, remote_rows.reshape(-1, hidden)])
    row_index = np.empty(ids.shape, "i4")
    for token, route in enumerate(ids):
        for position, slot in enumerate(route):
            if slot < 3:
                row_index[token, position] = rows_by_source[slot, token]
            else:
                row_index[token, position] = offset + token * per_rank + slot - 3
    return values, row_index


def moe_dispatcher(npu, torch, torch_npu, config, quant, infer, sample):
    """Use the production single-card operators at the MC2 boundary."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden import experts as remote_experts  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import expert_inputs  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn.golden import load_experts  # noqa: PLC0415

    loaded = load_experts(expert_inputs(sample), config, quant, infer)
    engine = types.SimpleNamespace(torch=torch, npu=torch_npu, tensor=npu)

    def dispatch(x, topk_ids, topk_weights, capture):
        fields, outputs = dispatch_experts(engine, sample, topk_ids.to(torch.int32), x, loaded)
        for name, value in fields.items():
            capture(name, npu(value))

        all_rows = []
        rows_by_source = {}
        for slot in range(4):
            rows = fields[f"slot{slot}_rows"]
            hq, hs, value = outputs.get(
                slot, (np.empty((0, 2304), "u1"), np.empty((0, 72), "u1"), np.empty((0, 5120), "f4"))
            )
            for key, array in (("hidden_codes", hq), ("hidden_scales", hs), ("output", value)):
                capture(f"slot{slot}_{key}", npu(array))
            if slot < 3:
                offset = sum(len(chunk) for chunk in all_rows)
                rows_by_source.update({(slot, token): offset + i for i, (rank, token) in enumerate(rows) if rank == 0})
                all_rows.append(value)
            else:
                ordered_shared = np.empty_like(value)
                ordered_shared[rows[:, 1]] = value

        ids = topk_ids.cpu().numpy()
        # The rows of the experts of the other ranks come from the CPU model of the
        # reference. They take part in the same combine as the local rows.
        remote_rows = remote_experts.expert_outputs(
            x.float().cpu().numpy(), ids, expert_inputs(sample)["options"]["seed"]
        )
        # Not an output of the NPU: the unweighted rows of the experts of the
        # other ranks that entered its combine. The same-input diagnostics of
        # the replay read them instead of computing them again.
        capture("remote_rows", npu(remote_rows))
        values, row_index = routed_rows(ids, all_rows, rows_by_source, remote_rows)

        # vLLM-Ascend 59ce1e18, TokenDispatcherWithAllGather.token_combine: pack
        # by expert row, then map each flattened (token, top-k) to its packed row.
        flat_rows = row_index.ravel()
        order = np.argsort(flat_rows, kind="stable")
        restore = np.empty_like(flat_rows)
        restore[order] = np.arange(len(order), dtype=restore.dtype)
        routed = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=npu(values[flat_rows[order]], torch.bfloat16),
            sorted_indices=npu(restore),
            probs=topk_weights.float(),
        )
        capture("routed_output", routed)
        return routed + npu(ordered_shared, torch.bfloat16)

    return dispatch


def decode_cache_lengths(inputs):
    """Resolve per-request lengths for this short-history, ratio-one fixture."""
    window = inputs["window_visible"]
    selected = inputs["selected_positions"]
    lengths = (window >= 0).sum(axis=1, dtype=np.int32)
    if np.any(lengths >= window.shape[1]):
        raise ValueError("a full window requires the original request sequence lengths")
    if not np.array_equal((selected >= 0).sum(axis=1), inputs["selected_counts"]):
        raise ValueError("compressed index padding disagrees with the fixture counts")
    if np.any(selected >= lengths[:, None]):
        raise ValueError("compressed index lies outside the ratio-one history")
    if np.any(lengths == 0) or np.any(lengths > len(inputs["compressed_pages"]) * BLOCK):
        raise ValueError("invalid short-history length for the compressed page table")
    return lengths


def observe_forward(layer, op_kernel, kv_type, inputs, npu, torch, dispatch, *, reindex):
    n = inputs["hidden_states"].shape[0]
    cache = kv_type(layer_idx=layer.attn.layer_idx, source_layer=20)
    cache.win_kv = npu(inputs["window"].reshape(-1, BLOCK, 1, 544)).view(torch.float8_e4m3fn)
    cache.cmp_cache = npu(inputs["compressed_pool"].reshape(-1, BLOCK, 1, 320))
    win_idx = inputs["window_visible"]
    if reindex is None:
        cache.shared_idx = npu(inputs["selected_positions"], torch.int32)
        seq_len = decode_cache_lengths(inputs)
        counts = inputs["selected_counts"]
    else:
        seq_len = inputs["index_visible"]
        counts = reindex.cmp_lengths(inputs)

    win_length = npu((win_idx >= 0).sum(axis=1, dtype=np.int32)[:, None], torch.int32)
    cmp_length = npu(counts.reshape(n, 1), torch.int32)
    cu = npu(np.arange(n + 1), torch.int32)
    cos = npu(np.repeat(inputs["rope_cos"], 2, axis=1).reshape(n, 1, 1, -1), torch.bfloat16)
    sin = npu(np.repeat(inputs["rope_sin"], 2, axis=1).reshape(n, 1, 1, -1), torch.bfloat16)

    tables = torch.ops.cann_ops_transformer.ds41
    kernel_metadata = tables.mixed_quant_sparse_flash_mla_metadata(
        ori_topk_length=win_length,
        cmp_topk_length=cmp_length,
        cu_seqlens_q=cu,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    ).to(cache.win_kv.device)

    win_pages = cache.win_kv.shape[0]
    cmp_pages = inputs["compressed_pages"]
    meta = {
        "is_prefill": False,
        "block_table": {
            "win_kv": npu(np.broadcast_to(np.arange(win_pages), (n, win_pages)).copy(), torch.int32),
            "c1a_cmp_kv": npu(np.broadcast_to(cmp_pages, (n, len(cmp_pages))).copy(), torch.int32),
        },
        "cache_slot_mapping": {"win_kv": npu(inputs["window_slots"].astype(np.int32))},
        "cos_sin": {"comp": (cos, sin), "comp_neg_sin": -sin},
        "win_sparse_indices": npu(win_idx[:, None, :]),
        "win_topk_length": win_length,
        "actual_seq_k": npu(seq_len, torch.int32),
        "cu_seq_lens_q": cu,
        "compressed_seq_lens": {"1": npu(seq_len, torch.int32)},
        "cmp_topk_length_by_ratio": {"1": cmp_length},
        "kernel_metadata": {"c1a_metadata": kernel_metadata},
    }

    if reindex is not None:
        reindex.bind(cache, meta, inputs, npu, torch)

    actual = {}

    def capture(key, value):
        actual[key] = value.detach().clone()
        print(f"observed {key}: {tuple(value.shape)} {value.dtype}", flush=True)

    def tap(module, key):
        return module.register_forward_hook(lambda _module, _args, value: capture(key, value))

    def wrap(stack, obj, attribute, observer):
        original = getattr(obj, attribute)

        def observed(*args, **kwargs):
            value = original(*args, **kwargs)
            observer(value, kwargs)
            return value

        stack.enter_context(patch.object(obj, attribute, observed))

    def hc_pre(value, _):
        _, post, comb, pre = value
        key = "attn_coefficients" if "attn_coefficients" not in actual else "ffn_coefficients"
        capture(key, torch.cat((pre.reshape(n, 4), post.reshape(n, 4), comb.reshape(n, 16)), dim=1))
        if key == "ffn_coefficients":
            capture("ffn_pre", pre.reshape(n, 4))

    def hc_post(value, _):
        key = "attn_residual" if "attn_residual" not in actual else "layer_output"
        capture(key, value)

    def gate(value, _):
        capture("selected", value[0].to(torch.int32))
        capture("weights", value[1])

    def observe_dispatch(x, topk_ids, topk_weights, *_args, **_kwargs):
        if not torch.equal(topk_ids, actual["selected"]) or not torch.equal(topk_weights, actual["weights"]):
            raise RuntimeError("MC2 entry arguments differ from the observed router output")
        capture("dispatch_input", x)
        combined = dispatch(x, topk_ids, topk_weights, capture)
        capture("ffn_output", combined)
        return combined

    with ExitStack() as stack:
        for module, key in (
            (layer.attn_norm, "attn_norm"),
            (layer.attn.wq_a, "qa"),
            (layer.attn.q_norm, "qr"),
            (layer.attn, "attention"),
            (layer.ffn_norm, "ffn_norm"),
        ):
            stack.callback(tap(module, key).remove)
        if reindex is not None:
            reindex.observe(stack, wrap, capture, layer, op_kernel, torch)
        wrap(stack, op_kernel, "hc_pre", hc_pre)
        wrap(stack, op_kernel, "hc_post", hc_post)
        wrap(stack, op_kernel, "gate_topk", gate)
        stack.enter_context(patch.object(layer.ffn, "moe_infer_dispatch_combine", observe_dispatch))
        layer(
            npu(inputs["hidden_states"], torch.bfloat16),
            npu(inputs["pre_mix"]),
            attn_metadata=meta,
            is_prefill=False,
            kv_cache=cache,
        )
        if "layer_output" not in actual or "ffn_output" not in actual:
            raise RuntimeError("Decode did not observe dispatch, combine and final hc_post")

    capture("window", cache.win_kv.view(torch.uint8).reshape(-1, 544))
    torch.npu.synchronize()
    observed = {
        key: (value.float() if value.is_floating_point() else value).cpu().numpy() for key, value in actual.items()
    }
    # Record the normalisation epsilon the production layer ran with.
    observed["rms_norm_eps"] = float(layer.attn_norm.variance_epsilon)
    return observed


# Standalone package-backed replay defaults to CANN 9.3.0. The layer replay
# still uses the pinned Recipes mHC pre-mix, packed QLI/QSLI and expert FFN
# entry points and their registered operators. Use the matching Recipes environment.


def layer_engine():
    from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_qa import golden as hc  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.window_qkv import golden as qkv  # noqa: PLC0415

    class Recipes(qkv.Recipes):
        rms_norm_eps = hc.Recipes.rms_norm_eps
        rms = hc.Recipes.rms
        hc_pre = hc.Recipes.hc_pre

        def rotate_tail(self, values, cs):
            shape = (len(cs), 1, 1, -1)
            cos, sin = (
                self.tensor(np.repeat(cs[:, :, i], 2, axis=-1).reshape(shape), self.torch.bfloat16) for i in (0, 1)
            )
            options = SimpleNamespace(attention_type="c1a", partial_slice=[values.shape[-1] - 64, values.shape[-1]])
            return self.model.Attention.apply_rope(options, values, {"cos_sin": {"comp": (cos, sin)}})

        def encode_fp4(self, values):
            """Pack the fixture's unsaturated MXFP4 groups with nearest-even code ties."""
            torch = self.torch
            grouped = values.float().reshape(*values.shape[:-1], -1, 32)
            peak = torch.amax(torch.abs(grouped), dim=-1).clamp_min(6 * np.finfo("f4").tiny)
            base = torch.floor(torch.log2(peak))
            above_midpoint = peak > 1.5 * torch.exp2(base)
            exponent = base.to(torch.int32) - 2 + above_midpoint.to(torch.int32)
            reduced = torch.ldexp(grouped, -exponent.unsqueeze(-1))
            # argmin's first match wins, so put all even codes before the odd ones.
            order = np.array([0, 2, 4, 6, 1, 3, 5, 7], "u1")
            levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], "f4")
            distances = torch.abs(torch.abs(reduced).unsqueeze(-1) - self.tensor(levels[order]))
            codes = self.tensor(order)[distances.argmin(dim=-1)]
            codes = (codes | (torch.signbit(reduced).to(torch.uint8) << 3)).reshape(values.shape)
            packed = codes[..., ::2] | (codes[..., 1::2] << 4)
            return packed.cpu().numpy(), (exponent + 127).to(torch.uint8).cpu().numpy()

    return Recipes()


def update_index(engine, inputs, latent, basis):
    torch = engine.torch
    cfg = inputs.options
    split, combined, wk, gamma, cs, history, scales = inputs.index["history"]
    start, ratio = cfg["index_start"], cfg["index_ratio"]
    positions = np.arange(start // ratio, start // ratio + len(latent))
    w = engine.tensor(wk, torch.bfloat16)
    key = engine.rms((latent @ w.T).to(torch.bfloat16), gamma)
    key = engine.rotate_tail(key.unsqueeze(1), cs[: len(latent)]).squeeze(1)
    if basis is not None:
        key = (key.float() @ basis.T / np.sqrt(128.0)).to(torch.bfloat16)
    new_codes, new_scales = engine.encode_fp4(key)
    split_k = np.full((len(split) * 128, 64), 0xA5, "u1")
    split_s = np.full((len(split) * 128, 4), 0xA5, "u1")
    combined_k = np.full((len(combined) * 16, 544), 0xA5, "u1")
    rows = np.concatenate((np.arange(len(history)), positions))
    codes = np.concatenate((history, new_codes))
    scales = np.concatenate((scales, new_scales))
    slots = 128 * split[rows // 128] + rows % 128
    split_k[slots], split_s[slots] = codes, scales
    slots = 128 * combined[rows // 128] + rows % 128
    group, offset = np.divmod(slots, 8)
    combined_k[group[:, None], 64 * offset[:, None] + np.arange(64)] = codes
    combined_k[group[:, None], 512 + 4 * offset[:, None] + np.arange(4)] = scales
    return dict(split_k=split_k, split_s=split_s, combined_k=combined_k)


def select_and_attend(engine, inputs, qr, hidden, query, window):
    from models.deepseek_v4_1.models.modules.compressor import write_compressed_kv

    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import decode  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (  # noqa: PLC0415
        k_sylvester as sylvester,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_reindex_fa import recipes as reindex  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden as retrieval  # noqa: PLC0415

    torch = engine.torch
    cfg = inputs.options
    ratio, start = cfg["index_ratio"], cfg["index_start"]
    _, _, ww, wk, _, gamma, _, cs = inputs.index["operands"]
    weights, scales = (np.concatenate(parts) for parts in zip(*inputs.index["qweights"]))
    q = engine.linear(qr, weights, scales).reshape(len(qr), 32, 128)
    q = engine.rotate_tail(q, cs)
    weight = engine.npu.npu_fused_matmul(hidden, engine.tensor(ww.T, torch.bfloat16), fused_op_type="16cast32") / 64.0
    cache = {}
    basis = None
    if "li_hadamard_transpose" in cfg or cfg.get("index_transform") == "hadamard":
        matrix = decode(cfg["li_hadamard_transpose"]) if "li_hadamard_transpose" in cfg else sylvester().T
        basis = engine.tensor(matrix, torch.float32)
        q = (q.float() @ basis.T / np.sqrt(128.0)).to(torch.bfloat16)
    if cfg["layer"] == 20:
        latent = engine.npu.npu_fused_matmul(hidden, engine.tensor(wk.T, torch.bfloat16), fused_op_type="16cast32").to(
            torch.bfloat16
        )
        latent = engine.rms(latent, gamma)
        cache.update(update_index(engine, inputs, latent, basis))
        pos = np.arange(start // ratio, start // ratio + len(latent))
        table = inputs.attention["table"]
        pool = engine.tensor(inputs.attention["pool"])
        kv = engine.rotate_tail(latent.unsqueeze(1), inputs.index["history"][4][: len(latent)])
        write_compressed_kv(kv, engine.tensor(128 * table[pos // 128] + pos % 128, torch.int32), pool)
        cache["pool"] = pool.cpu().numpy()
    codes, scales = engine.encode_fp4(q)
    packet = np.concatenate((codes.reshape(len(qr), 32, 64), scales), axis=-1)
    shared = dict(
        q=query,
        window=window,
        visible=inputs.attention["visible"],
        sink=inputs.attention["sink"],
        table=inputs.attention["table"],
        start=start,
        ratio=ratio,
    )
    if cfg["layer"] == 20:
        # QLI consumes split physical pages; L24 receives the separately packed pages.
        split = inputs.index["history"][0]
        actual = replay_layer_index(
            engine,
            dict(shared, **cache, split_pages=split, query_codes=packet, scan_weights=engine.host(weight)),
        )
        lengths = actual["candidate_lengths"].reshape(len(qr))
        candidates = actual["candidate_blocks"].reshape(len(qr), -1)
        cache["candidates"] = [np.sort(row[:count]) for row, count in zip(candidates, lengths, strict=True)]
    else:
        incoming = inputs.incoming
        actual, _ = reindex.execute(
            engine,
            dict(
                shared,
                pool=incoming["pool"],
                combined=incoming["combined"][0],
                combined_pages=incoming["combined_pages"],
                query=packet,
                weight=engine.host(weight),
                blocks=[row[:n] for row, n in zip(incoming["candidates"], incoming["lengths"], strict=True)],
            ),
        )
    cache["ids"] = retrieval.selected_ids(actual["selected_ids"], len(qr))
    return cache, actual["attention"]


def execute(engine, inputs, *, index_stage=select_and_attend, observations=None):
    from models.deepseek_v4_1.models.modules.op_impls.gate_topk import gate_topk_ascendc
    from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_post_ascendc

    from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import expert_inputs  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden as ffn  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.window_qkv import golden as qkv  # noqa: PLC0415

    torch = engine.torch
    cfg = inputs.options
    x, pre, fn, gamma, scale, bias, weight, weight_scale = inputs.front[0]
    x = engine.tensor(x, torch.bfloat16)
    y, coeff = engine.hc_pre(x, engine.tensor(pre), fn, scale, bias)
    hidden = engine.rms(y, gamma)
    qr = engine.rms(engine.linear(hidden, weight, weight_scale), inputs.front[1])
    logical = qkv.logical_inputs(dict(qr=None, hidden=None, options=cfg))
    q = engine.linear(qr, logical["wqb"], logical["wqb_scale"]).reshape(len(x), 64, 512)
    kv = engine.linear(hidden, logical["wkv"], logical["wkv_scale"])
    cos, sin = logical["cos"], logical["sin"]
    q = engine.rope(q, cos, sin)
    gamma = layer_math.read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512)
    kv = engine.rope(engine.rms(kv, gamma).unsqueeze(1), cos, sin)
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(cfg["layer"]), cfg["cache_capture"]))
    initial = np.fromfile(cache_dir / "initial.bin", "u1").reshape(256, 544)
    window = engine.tensor(initial).view(torch.float8_e4m3fn)
    slots = np.fromfile(cache_dir / "slots.bin", "<u4")
    engine.model.Attention.update_win_kv(SimpleNamespace(head_dim=512), kv, engine.tensor(slots, torch.int32), window)
    window = window.view(torch.uint8).cpu().numpy()
    data, fa = index_stage(engine, inputs, qr, hidden, engine.host(q), window)

    out = output_projection(engine, fa, cos, sin, attention_type=f"c{cfg['index_ratio']}a")
    if observations is not None:
        observations["attention_out"] = engine.host(out)
    z = hc_post_ascendc(out, x, coeff[:, 4:8].contiguous(), coeff[:, 8:].reshape(-1, 4, 4).contiguous())
    native = Path(cfg["native_root"])
    pre_dir = native / "ffn-hc-950"
    y, _ = engine.hc_pre(
        z,
        coeff[:, :4].contiguous(),
        np.fromfile(pre_dir / "fn.bin", "<f4").reshape(24, 4, 5120),
        np.fromfile(pre_dir / "scales.bin", "<f4"),
        np.fromfile(pre_dir / "base.bin", "<f4"),
    )
    hidden = engine.rms(y, layer_math.read_bf16(native / "norm-a3-D105/gamma.bin", 5120))
    gw, bias = inputs.gate
    logits = engine.npu.npu_fused_matmul(hidden, engine.tensor(gw.T, torch.bfloat16), fused_op_type="16cast32")
    router = SimpleNamespace(
        gate=SimpleNamespace(e_score_correction_bias=engine.tensor(bias)),
        topk_method="noaux_tc",
        top_k=6,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
    )
    ids, weights, _ = gate_topk_ascendc(router, logits, None)
    ids, weights = ids.to(torch.int32).cpu().numpy(), engine.host(weights)
    loaded = ffn.load_experts(expert_inputs(inputs), *ffn.production_config(len(hidden), rms_norm_eps=RMS_NORM_EPS))
    fields, outputs = dispatch_experts(engine, inputs, engine.tensor(ids, torch.int32), hidden, loaded)
    mapping = [[(int(rank), int(token)) for rank, token in fields[f"slot{slot}_rows"]] for slot in range(4)]
    expert = [outputs[slot][2] if mapping[slot] else np.empty((0, 5120), "f4") for slot in range(4)]
    data.update(window=window, choices=ids, weights=weights, mapping=mapping, expert=expert)
    return layer_math.layer_outputs(inputs, data)


def output_projection(engine, fa, cos, sin, *, attention_type="c1a"):
    """Run the pinned model's inverse RoPE and output projection for the layer."""
    from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection import golden as wo  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection.golden import attn_post  # noqa: PLC0415

    torch = engine.torch
    weights = wo.logical_inputs(wo.make_inputs("fixed_batch"))
    cos, sin = (
        engine.tensor(np.repeat(angle, 2, axis=-1).reshape(len(fa), 1, 1, -1), torch.bfloat16) for angle in (cos, sin)
    )
    metadata = {"cos_sin": {"comp": (cos, sin), "comp_neg_sin": -sin}}
    return attn_post(
        engine, engine.tensor(fa, torch.bfloat16), weights, attention_type=attention_type, metadata=metadata
    )


HANDOFF_OUTPUTS = ("compressed_pool", "compressed_pages", "candidate_blocks", "combined_k", "combined_pages")


def read_predecessor(directory):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_bytes())
    if (report["layer"], report["recipes_revision"], report["passed"]) != ("l20_c1_full", RECIPES_REVISION, True):
        raise ValueError(f"expected a passing L20 A5 report at {report_path}")
    path = directory / "handoff.npz"
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != report["handoff_sha256"]:
        raise ValueError(f"L20 A5 handoff digest mismatch: {path}")
    with np.load(io.BytesIO(data), allow_pickle=False) as values:
        rows = values["candidate_blocks"].view("<i4").reshape(8, 2049)
        return dict(
            pool=values["compressed_pool"][0],
            table=values["compressed_pages"].view("<u4").ravel(),
            candidates=rows[:, 1:],
            lengths=rows[:, 0],
            combined=values["combined_k"],
            combined_pages=values["combined_pages"].view("<u4").ravel(),
            provenance=[dict(layer=20, path=str(path.resolve()), sha256=sha256)],
        )


def c1_main(case_name, golden):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math  # noqa: PLC0415

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", nargs="?", choices=[case_name], default=case_name)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    if case_name == "l24_c1_reindex":
        cli.add_argument("--predecessor", type=Path, help="passing L20 A5 replay output directory")
    args = cli.parse_args()
    checkout = Path.cwd().resolve()
    if revision(checkout) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[8]
    wanted = checkout / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        layer=case_name,
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        production_source=str(wanted),
        passed=False,
    )
    try:
        if getattr(args, "predecessor", None) is None:
            inputs = golden.make_inputs(args.case)
        else:
            inputs = golden.make_inputs(args.case, incoming=read_predecessor(args.predecessor))
        expected = golden.reference(inputs)
        digest = hashlib.sha256()
        for name, value in sorted(expected.items()):
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode("ascii") + b"\n")
            digest.update(array.tobytes())
        report["reference_sha256"] = digest.hexdigest()
        report["predecessor_outputs"] = inputs.incoming.get("provenance", [])
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
            stack.enter_context(recipes_model_namespace())
            if args.compat_unused_indexer_imports:
                optional_imports(stack)
            engine = layer_engine()
            if Path(engine.model.__file__).resolve() != wanted:
                raise RuntimeError(f"production module resolved outside the pin: {engine.model.__file__}")
            report.update(
                device=engine.torch.npu.get_device_name(0),
                torch=engine.torch.__version__,
                torch_npu=engine.npu.__version__,
            )
            with engine.torch.inference_mode():
                actual = execute(engine, inputs)
        views = {name: dict(enumerate(values)) for name, values in actual.items()}
        results = layer_math.measure_layer_outputs(inputs, views, expected)
        passed = all(result["passed"] for result in results.values())
        if case_name == "l20_c1_full" and passed:
            handoff = args.out / "handoff.npz"
            np.savez(handoff, **{name: actual[name] for name in HANDOFF_OUTPUTS})
            report["handoff_sha256"] = hashlib.sha256(handoff.read_bytes()).hexdigest()
        report.update(results=results, passed=passed)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        text = json.dumps(report, indent=2) + "\n"
        (args.out / "report.json").write_text(text, encoding="utf-8")
    return 0 if report["passed"] else 1


def replay_layer_index(engine, inputs):
    """Run the pinned source-layer QLI and mixed-quant MLA on the layer's packed split cache."""
    from cann_ops_transformer.ops.ds41 import quant_lightning_indexer  # noqa: PLC0415

    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import (  # noqa: PLC0415
        run_mixed_quant_sparse_mla,
    )

    torch = engine.torch
    tokens = len(inputs["q"])
    split_pages = inputs["split_pages"]
    blocks = len(split_pages)
    k_cache = engine.tensor(inputs["split_k"].reshape(blocks, 128, 1, 64))
    s_cache = engine.tensor(inputs["split_s"].reshape(blocks, 128, 1, 4))
    q_pkt = inputs["query_codes"].reshape(tokens, 32, 68)
    q_u8 = engine.tensor(q_pkt[..., :64])
    q_descale = engine.tensor(q_pkt[..., 64:].reshape(tokens, 32, 2, 2))
    k_descale = s_cache.view(blocks, 128, 1, 2, 2)
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    ratio = inputs["ratio"]
    visible_k = np.arange(inputs["start"] + 1, inputs["start"] + tokens + 1)
    seqused_k = engine.tensor(visible_k // ratio, torch.int32)
    residual_k = engine.tensor(visible_k % ratio, torch.int32) if ratio != 1 else None
    candidate_options = (
        dict(candidate_topk_blocks=2048, candidate_block_size=8)
        if ratio == 1
        else dict(candidate_topk_blocks=-1, candidate_block_size=-1)
    )
    bt_k = engine.tensor(np.broadcast_to(split_pages, (tokens, len(split_pages))), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    qli_meta = tables.quant_lightning_indexer_metadata(
        cu_seqlens_q=cu,
        seqused_k=seqused_k,
        cmp_residual_k=residual_k,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=512,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        **candidate_options,
    ).to(k_cache.device)
    cmp_ids, _, candidates, lengths = quant_lightning_indexer(
        q=q_u8,
        k=k_cache,
        w=engine.tensor(inputs["scan_weights"], torch.float32),
        descale_q=q_descale,
        descale_k=k_descale,
        cu_seqlens_q=cu,
        seqused_q=None,
        seqused_k=seqused_k,
        cmp_residual_k=residual_k,
        block_table=bt_k,
        topk=512,
        quant_mode=1,
        max_seqlen_q=-1,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=False,
        metadata=qli_meta,
        **candidate_options,
    )

    ori = inputs["visible"].reshape(tokens, 1, -1)
    # Standalone retrieval validates QLI separately and feeds the CPU selection
    # to MLA so a legal tie substitution cannot change its reference.
    selected = engine.tensor(inputs["fixed_ids"], torch.int32) if "fixed_ids" in inputs else cmp_ids
    ori_span = engine.tensor(np.maximum(ori.max(axis=(1, 2)) + 1, 1), torch.int32)
    attention = run_mixed_quant_sparse_mla(
        engine,
        inputs,
        ori_indices=ori,
        cmp_indices=selected,
        seqused_ori_kv=ori_span,
        seqused_cmp_kv=seqused_k,
        pass_seqused_to_metadata=True,
    )
    result = dict(attention=attention, selected_ids=cmp_ids.to(torch.int32).cpu().numpy())
    if ratio == 1:
        result.update(
            candidate_blocks=candidates.to(torch.int32).cpu().numpy(),
            candidate_lengths=lengths.to(torch.int32).cpu().numpy(),
        )
    return result


def measure_candidate_blocks(rows, lengths, scored):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk  # noqa: PLC0415

    capacity = 2048
    block_size = 8
    tokens = len(scored)
    if rows.shape not in ((tokens, capacity), (tokens, 1, capacity)) or lengths.size != tokens:
        return dict(passed=False, reason="unexpected candidate output shape")
    rows = rows.reshape(tokens, capacity)
    lengths = lengths.reshape(tokens)
    candidate_scores = []
    padded = np.full_like(rows, -1)
    for token, (scores, _) in enumerate(scored):
        maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), block_size))
        if len(scores) % block_size:
            maxima[-1] = np.inf
        count = min(capacity, len(maxima))
        if lengths[token] != count:
            return dict(passed=False, reason="wrong candidate count", first=token)
        padded[token, :count] = rows[token, :count]
        candidate_scores.append((maxima, np.arange(len(maxima))))
    return measure_topk(padded, candidate_scores, cap=capacity, source="CANN BF16 candidate block maxima")


def measure_tensor(actual, expected, *, state=False):
    """Match the elementwise and per-owner NRMS limits of the C2 examples."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import layer_outputs  # noqa: PLC0415

    atol, rtol = (1e-5, 1e-4) if state else (0.002, 0.016)
    rule = layer_math.LayerTolerance(atol, rtol, 0.0, "C2 application.example")
    result = layer_math._measure_layer_tensor(actual, expected, rule)
    if result["passed"]:
        result["max_nrms"] = 0.008
        for owner, (value, ref) in enumerate(zip(actual, expected)):
            check = layer_outputs.measure_owner(value, ref, atol=atol, rtol=rtol, max_nrms=0.008)
            if not check["passed"]:
                result.update(passed=False, reason="per-owner NRMS exceeded", first_owner=owner)
                break
    return result


def c2_main(name, cases, prepare, execute, measure):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS  # noqa: PLC0415

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=cases, nargs="?", default=cases[0])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    if name in ("c2_compressor", "l2_c2_full"):
        cli.add_argument(
            "--decompose-compressor",
            action="store_true",
            help="Use NPU primitives instead of the fused CompressorV2 for BS8 replay",
        )
    args = cli.parse_args()
    checkout = Path.cwd().resolve()
    if revision(checkout) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    source = checkout / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        operator=name,
        case=args.case,
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        production_source=str(source),
        numpy=np.__version__,
        passed=False,
    )
    try:
        inputs, expected = prepare(args.case)
        incoming = getattr(inputs, "incoming", None)
        if isinstance(incoming, dict) and "provenance" in incoming:
            report["predecessor_outputs"] = incoming["provenance"]
        digest = hashlib.sha256()
        for key, value in sorted(expected.items()):
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([key, array.dtype.str, array.shape]).encode())
            digest.update(array.tobytes())
        report["reference_sha256"] = digest.hexdigest()
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
            stack.enter_context(recipes_model_namespace())
            if args.compat_unused_indexer_imports:
                optional_imports(stack)
            engine = layer_engine()
            if name in ("l2_c2_full", "l3_c2_reuse"):
                engine.rms_norm_eps = RMS_NORM_EPS
                report["rms_norm_eps"] = engine.rms_norm_eps
            if hasattr(args, "decompose_compressor"):
                engine.decompose_compressor = args.decompose_compressor
                report["compressor_backend"] = "npu_primitives" if args.decompose_compressor else "CompressorV2"

            if Path(engine.model.__file__).resolve() != source:
                raise RuntimeError(f"unexpected Recipes module: {engine.model.__file__}")
            report.update(
                device=engine.torch.npu.get_device_name(0),
                torch=engine.torch.__version__,
                torch_npu=engine.npu.__version__,
            )
            with engine.torch.inference_mode():
                actual = execute(engine, inputs)
        np.savez_compressed(args.out / "observations.npz", **actual, **{"golden_" + k: v for k, v in expected.items()})
        results = measure(inputs, actual, expected)
        report.update(results=results, passed=bool(results) and all(r["passed"] for r in results.values()))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        text = json.dumps(report, indent=2) + "\n"
        (args.out / "report.json").write_text(text, encoding="utf-8")
        print(text, end="")
    return 0 if report["passed"] else 1
