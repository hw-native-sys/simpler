# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DSv4.1 reference conversions for BF16, E4M3 and MX32."""

import numpy as np

F4 = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_codes = np.arange(127, dtype=np.uint32)
_exponents = _codes >> 3
_mantissas = _codes & 7
F8_POSITIVE = np.where(
    _exponents == 0, _mantissas * (2.0**-9), (1 + _mantissas / 8) * np.exp2(_exponents.astype(np.int32) - 7)
).astype(np.float32)


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    rounded = np.where((bits & 0x7F800000) == 0x7F800000, bits, rounded)
    return (rounded & np.uint32(0xFFFF0000)).astype(np.uint32).view(np.float32)


def round_fp64_to_bf16(value, residual=0.0):
    """Return BF16-grid values with direct RNE, including BF16 subnormals."""
    _, exponent = np.frexp(value)
    step = np.maximum(exponent - 8, -133)
    scaled = np.ldexp(value, -step)
    lower = np.floor(scaled)
    rounded = np.rint(scaled)
    # An exact halfway FP64 sum may hide a smaller, signed addition error.
    halfway = (scaled - lower == 0.5) & (residual != 0)
    rounded = np.where(halfway, lower + (residual > 0), rounded)
    return np.ldexp(rounded, step).astype(np.float32)


def bf16_fma(lhs, rhs, acc):
    """Fuse BF16 operands, with just one rounding to the BF16 destination."""
    product = np.asarray(lhs, np.float64) * np.asarray(rhs, np.float64)
    addend = np.asarray(acc, np.float64)
    total = product + addend
    # TwoSum recovers the low bits of the FP64 addition. The product is exact.
    recovered = total - product
    residual = (product - (total - recovered)) + (addend - recovered)
    return round_fp64_to_bf16(total, residual)


def bf16_bytes(x):
    return (bf16(x).view(np.uint32) >> 16).astype("<u2").tobytes()


def rms_norm(x, gamma, eps=1e-6):
    """Normalize the last dimension with FP32 accumulation and BF16 output."""
    x = bf16(x)
    mean_square = (x * x).mean(axis=-1, keepdims=True)
    return bf16(x / np.sqrt(mean_square + np.float32(eps)) * gamma)


def decode_fp8(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    magnitude = codes & 127
    table = np.append(F8_POSITIVE, np.float32(np.nan))
    value = table[magnitude]
    return np.where(codes & 128, -value, value).astype(np.float32)


def encode_fp8(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("fixtures require finite FP8 input")
    magnitude = np.clip(np.abs(x), 0, 448)
    high = np.minimum(np.searchsorted(F8_POSITIVE, magnitude), 126)
    low = np.maximum(high - 1, 0)
    dl = magnitude - F8_POSITIVE[low]
    dh = F8_POSITIVE[high] - magnitude
    choose_high = (dh < dl) | ((dh == dl) & ((high & 1) == 0))
    code = np.where(choose_high, high, low).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def mx_quantize(x, *, round_input=True):
    """Input -> per-row, per-32 FP8/E8M0, matching fast_round_scale / swiglu_group_quant."""
    x = bf16(x) if round_input else np.asarray(x, dtype=np.float32)
    if x.shape[-1] % 32:
        raise ValueError("MX quantization requires K divisible by 32")
    grouped = x.reshape(*x.shape[:-1], -1, 32)
    maximum = np.maximum(np.max(np.abs(grouped), axis=-1), np.float32(1e-4))
    raw_scale = (maximum * np.float32(1 / 448)).astype(np.float32)
    bits = raw_scale.view(np.uint32)
    exponents = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)
    scale = (exponents.astype(np.uint32) << 23).view(np.float32)
    codes = encode_fp8(grouped / scale[..., None]).reshape(x.shape)
    return codes, exponents.astype(np.uint8)


def mx_decode(codes, scales):
    value = decode_fp8(codes)
    power = np.exp2(np.asarray(scales, dtype=np.int32) - 127).astype(np.float32)
    return (value.reshape(*value.shape[:-1], -1, 32) * power[..., None]).reshape(value.shape)


def pack_fp4(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[-1] % 2:
        raise ValueError("FP4 packing requires an even inner dimension")
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).tobytes()


def quantize(x, mode):
    if mode != "ocp_e4m3":
        return mx_quantize(x)
    x = bf16(x)
    if x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("the standard MX reference requires finite BF16 groups of 32")
    grouped = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.max(np.abs(grouped), axis=-1)
    fields = (peak.view("<u4") >> 23).astype("i4")
    scale = np.maximum(fields - 8, 0).astype("u1")
    reciprocal = np.where(scale > 0, np.exp2(127 - scale.astype("i4")), 0).astype("f4")
    return encode_fp8(grouped * reciprocal[..., None]).reshape(x.shape), scale


def mode(scene, key="mx_mode"):
    return scene.get("application_meta", {}).get(key, scene["config"].get(key))
