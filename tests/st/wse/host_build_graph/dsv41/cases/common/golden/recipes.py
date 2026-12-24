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

import ctypes as ct
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import F4, decode_fp8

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
