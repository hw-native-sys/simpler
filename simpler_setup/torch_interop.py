# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLW0603, PLC0415
"""Torch integration helpers.

Canonical home for torch-aware helpers that convert ``torch.Tensor`` and
``torch.dtype`` values into the runtime's ``Tensor`` / ``ChipTensor`` / ``DataType``
types. These helpers live in ``simpler_setup`` (not ``simpler``) so that the
stable ``simpler`` runtime API can remain torch-free; torch integration is a
setup-time/test-framework concern.

Callers:
    from simpler_setup.torch_interop import make_chip_tensor_arg, torch_dtype_to_datatype

torch is imported lazily inside ``_ensure_torch_map`` so that importing this
module does not force torch onto users who only touch ``simpler_setup`` for
other reasons (e.g. ``RuntimeBuilder``). ``simpler.task_interface`` is also
imported lazily because ``simpler_setup/__init__.py`` is executed during
``pip install`` (via ``build_runtimes.py``), before the ``_task_interface``
nanobind extension is built.

Requires torch >= 2.3 (for ``torch.uint16`` / ``torch.uint32``).
"""

from __future__ import annotations

import math
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from simpler.task_interface import ChipTensor, DataType

_TORCH_DTYPE_MAP = None


def _ensure_torch_map():
    global _TORCH_DTYPE_MAP
    if _TORCH_DTYPE_MAP is not None:
        return
    import torch  # pyright: ignore[reportMissingImports]
    from simpler.task_interface import DataType

    _TORCH_DTYPE_MAP = {
        torch.float32: DataType.FLOAT32,
        torch.float16: DataType.FLOAT16,
        torch.int32: DataType.INT32,
        torch.int16: DataType.INT16,
        torch.int8: DataType.INT8,
        torch.uint8: DataType.UINT8,
        torch.bfloat16: DataType.BFLOAT16,
        torch.int64: DataType.INT64,
        torch.uint16: DataType.UINT16,
        torch.uint32: DataType.UINT32,
    }
    # MX low-precision dtypes — A5 only (consumed by the A5-only pto.tquant.mx /
    # tmatmul.mx ops). float8_e4m3fn and float8_e5m2 need torch >= 2.1;
    # float8_e8m0fnu needs >= 2.7; float4_e2m1fn_x2 needs a recent torch.
    # Guard with getattr so an older torch silently skips the ones it lacks.
    for _torch_dt_name, _sim_dt in (
        ("float8_e4m3fn", DataType.FP8E4M3FN),  # A5 only
        ("float8_e5m2", DataType.FP8E5M2),  # A5 only
        ("float8_e8m0fnu", DataType.FP8E8M0),  # A5 only
        ("float4_e2m1fn_x2", DataType.FP4E2M1),  # A5 only
    ):
        _torch_dt = getattr(torch, _torch_dt_name, None)
        if _torch_dt is not None:
            _TORCH_DTYPE_MAP[_torch_dt] = _sim_dt


def torch_dtype_to_datatype(dt) -> DataType:
    """Convert a ``torch.dtype`` to a ``DataType`` enum value.

    Raises ``KeyError`` for unsupported dtypes.
    """
    _ensure_torch_map()
    return _TORCH_DTYPE_MAP[dt]  # pyright: ignore[reportOptionalSubscript]


def make_chip_tensor_arg(tensor) -> ChipTensor:
    """Create a ``ChipTensor`` — the materialized chip POD — from a torch.Tensor.

    Distinct from ``Worker.make_tensor_arg``, which names a wire ``Tensor`` (identity, no
    address) for the ordinary dispatch path. This one carries a raw address and is only for
    the direct ``ChipWorker`` API.

    The result is always contiguous (row-major strides, ``start_offset == 0``) —
    the unified ``ChipTensor`` can express strided views, but this construction path
    is constrained to contiguous memory. The input torch tensor MUST therefore be
    contiguous; a non-contiguous tensor raises ``ValueError`` (call
    ``.contiguous()`` first). It must also be a CPU tensor: a device tensor's
    ``data_ptr()`` is a device pointer that requires ``child_memory=True``, which
    this helper does not set, so a non-CPU tensor raises ``ValueError``. Its
    ``data_ptr()``, shape, and dtype are read and stored in the returned
    ``ChipTensor``.
    """
    from simpler.task_interface import ChipTensor

    _ensure_torch_map()
    dt = _TORCH_DTYPE_MAP.get(tensor.dtype)  # pyright: ignore[reportOptionalMemberAccess]
    if dt is None:
        raise ValueError(f"Unsupported tensor dtype for ChipTensor: {tensor.dtype}")
    if tensor.device.type != "cpu":
        raise ValueError(
            f"make_chip_tensor_arg requires a CPU tensor, got device={tensor.device}. "
            "A device pointer must be wrapped explicitly via "
            "ChipTensor.make(..., child_memory=True)."
        )
    if not tensor.is_contiguous():
        raise ValueError(
            "make_chip_tensor_arg requires a contiguous tensor (TaskArgs ChipTensors are constructed "
            "contiguous); call tensor.contiguous() before passing it."
        )
    shapes = tuple(int(s) for s in tensor.shape)
    return ChipTensor.make(tensor.data_ptr(), shapes, dt)


def empty_shared_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate shared CPU Torch storage that a local fork Worker can retain.

    With the file_system sharing strategy, use a shared temporary file. Registering
    this file mapping with a Worker requires PyTorch 2.5+ or readable Linux /proc/self/maps.
    """
    import torch

    if torch.multiprocessing.get_sharing_strategy() == "file_descriptor":
        return torch.empty(shape, dtype=dtype, device="cpu").share_memory_()
    with tempfile.NamedTemporaryFile() as backing:
        return torch.from_file(backing.name, shared=True, size=math.prod(shape), dtype=dtype, device="cpu").view(shape)


def make_tensor_arg(worker, tensor):
    """Borrow a contiguous CPU tensor for a direct L2 worker, inferring shape and dtype."""
    _ensure_torch_map()
    dt = _TORCH_DTYPE_MAP.get(tensor.dtype)  # pyright: ignore[reportOptionalMemberAccess]
    if dt is None:
        raise ValueError(f"Unsupported tensor dtype: {tensor.dtype}")
    if tensor.device.type != "cpu":
        raise ValueError(f"make_tensor_arg requires a CPU tensor, got device={tensor.device}.")
    if not tensor.is_contiguous():
        raise ValueError("make_tensor_arg requires a contiguous tensor; call tensor.contiguous() first.")
    shapes = tuple(int(s) for s in tensor.shape)
    return worker.make_tensor_arg(tensor, shapes=shapes, dtype=int(dt.value))
