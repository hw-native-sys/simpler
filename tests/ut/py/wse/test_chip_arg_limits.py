# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE fixed entry limits and the cross-process callable representation."""

import ctypes

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable
from simpler.wse import chip_arg_limits as limits
from simpler.wse._arena import build_hbg_callable


def _build(signature, **kwargs):
    child = CoreCallable.build(signature=[D.IN], binary=b"child")
    return ChipCallable.build(signature=signature, func_name="entry", binary=b"orch", children=[(1, child)], **kwargs)


def _full_signature():
    return [D.IN] * (limits.MAX_TENSOR_ARGS - 2) + [D.INOUT, D.OUT] + [D.SCALAR] * limits.MAX_SCALAR_ARGS


def test_wse_signature_round_trip():
    signature = _full_signature()
    chip = _build(signature, platform="wsesim")
    raw = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
    restored = ChipCallable.from_bytes(raw)
    assert restored.sig_count == limits.MAX_SIGNATURE_ARGS
    assert restored.scalar_count == limits.MAX_SCALAR_ARGS
    assert [restored.sig(i) for i in range(restored.sig_count)] == signature
    assert restored.binary_size == 4
    assert restored.child(0).binary_size == 5
    with pytest.raises(ValueError):
        ChipCallable.from_bytes(raw[:-1])


def test_wse_limits_do_not_change_default_capacity():
    assert (limits.MAX_TENSOR_ARGS, limits.MAX_SCALAR_ARGS, limits.MAX_SIGNATURE_ARGS) == (4096, 512, 4608)
    assert _build([D.IN] * 4096, platform="wsesim").sig_count == 4096
    assert _build([D.SCALAR] * 512, platform="wsesim").scalar_count == 512
    assert _build([D.IN] * 513 + [D.SCALAR] * 512, platform="wsesim").sig_count == 1025
    assert _build([D.IN] * 256 + [D.SCALAR] * 128).sig_count == 384


@pytest.mark.parametrize(
    ("tensors", "scalars", "error"),
    [(4097, 0, "tensor"), (0, 513, "scalar"), (4097, 511, "tensor"), (4095, 513, "scalar")],
)
def test_wse_signature_rejects_excess_arguments_by_kind(tensors, scalars, error):
    with pytest.raises(ValueError, match=f"{error} capacity"):
        _build([D.IN] * tensors + [D.SCALAR] * scalars, platform="wsesim")


def test_wse_rejects_truncated_or_invalid_signature():
    full = _build(_full_signature(), platform="wsesim")
    raw = bytearray(ctypes.string_at(full.buffer_ptr(), full.buffer_size()))
    # The orchestration binary starts immediately after the last fixed slot.
    slot_size = ctypes.sizeof(ctypes.c_int32)
    last = raw.index(b"orch") - slot_size
    with pytest.raises(ValueError):
        ChipCallable.from_bytes(bytes(raw[:last]))
    ctypes.c_int32.from_buffer(raw, last).value = -1
    with pytest.raises(ValueError, match="direction"):
        ChipCallable.from_bytes(bytes(raw))


@pytest.mark.parametrize(("delta", "direction", "error"), [(0, D.IN, "tensor"), (-1, D.SCALAR, "scalar")])
def test_wse_from_bytes_rejects_excess_arguments_by_kind(delta, direction, error):
    full = _build(_full_signature(), platform="wsesim")
    raw = bytearray(ctypes.string_at(full.buffer_ptr(), full.buffer_size()))
    # Reclassify one argument at the Tensor/Scalar boundary without changing the total count.
    slot_size = ctypes.sizeof(ctypes.c_int32)
    first_scalar = raw.index(b"orch") - limits.MAX_SCALAR_ARGS * slot_size
    ctypes.c_int32.from_buffer(raw, first_scalar + delta * slot_size).value = direction.value
    with pytest.raises(ValueError, match=f"{error} capacity"):
        ChipCallable.from_bytes(bytes(raw))


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim", "a2a3", "a5", "a6"])
def test_other_platforms_keep_the_default_callable_image(platform):
    signature = [D.IN] * 256 + [D.SCALAR] * 128
    usual = _build(signature)
    explicit = _build(signature, platform=platform)
    assert ctypes.string_at(explicit.buffer_ptr(), explicit.buffer_size()) == ctypes.string_at(
        usual.buffer_ptr(), usual.buffer_size()
    )
    with pytest.raises(ValueError, match="tensor capacity 256"):
        _build([D.IN] * 257, platform=platform)
    with pytest.raises(ValueError, match="scalar capacity 128"):
        _build([D.SCALAR] * 129, platform=platform)


@pytest.mark.parametrize("pool_count", [1, 120])
def test_wse_pool_slots_count_toward_tensor_capacity(pool_count):
    external = limits.MAX_TENSOR_ARGS - pool_count
    program = dict(
        pools=[(core, 4) for core in range(pool_count)],
        func_name="entry",
        binary=b"orch",
        children=[],
    )
    signature = [D.IN] * external + [D.SCALAR] * limits.MAX_SCALAR_ARGS
    chip = build_hbg_callable(signature=signature, **program).chip
    assert chip.sig_count == limits.MAX_SIGNATURE_ARGS
    assert chip.sig(external - 1) == D.IN
    assert all(chip.sig(i) == D.INOUT for i in range(external, limits.MAX_TENSOR_ARGS))
    assert chip.sig(limits.MAX_TENSOR_ARGS) == D.SCALAR
    with pytest.raises(ValueError, match="tensor capacity"):
        build_hbg_callable(signature=[D.IN] * (external + 1), **program)
    with pytest.raises(ValueError, match="scalar capacity"):
        build_hbg_callable(signature=signature[1:] + [D.SCALAR], **program)
