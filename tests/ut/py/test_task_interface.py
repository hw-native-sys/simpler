# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Tests for the _task_interface nanobind extension and task_interface wrapper."""

import ctypes
import enum
import gc
import itertools
import struct
import sys
import weakref
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import pytest
import simpler.task_interface as task_interface_module
from _task_interface import (  # pyright: ignore[reportMissingImports]
    MAX_TENSOR_DIMS,
    ArgDirection,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipTensor,
    CoreCallable,
    DataType,
    TaskArgs,
    TaskHandle,
    TaskState,
    TensorArgType,
    arg_direction_name,
    get_dtype_name,
    get_element_size,
)
from simpler import Worker, WorkerSpec
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    Tensor,
    create_host_shared_buffer,
    mint_owner_instance_id,
    remote_sidecar_tensor,
    wrap_device_malloc,
    wrap_fork_inherited,
    wrap_vmm_window,
)
from simpler.callable_identity import CallableHandle
from simpler.comm_domain import CommDomainRef, DomainConfig
from simpler.global_comm_domain import GlobalDomainMember
from simpler.orchestrator import Orchestrator
from simpler.task_interface import (
    PROV_DESCRIPTOR_MISMATCH,
    PROV_NOT_LIVE,
    ChipDomainContext,
    CommDomainHandle,
    GroupTaskArgs,
    ProvenanceTable,
    RemoteAddressSpace,
    RemoteBufferExport,
    RemoteBufferHandle,
    RemoteTensorRef,
    TensorTransfer,
    _remote_sidecar_for,
)

_REF_BID = itertools.count(1)


def _dev_ref(addr, shapes, dtype, tag=None):
    """A DEVICE_MALLOC ``Tensor`` at ``addr`` for wire-``TaskArgs`` container tests.

    Each call mints a fresh identity, so refs added to one TaskArgs stay distinct. The backend body
    carries ``addr`` (u64 LE), the container-test counterpart of the old ``ChipTensor.make(addr, ...)``.
    """
    nbytes = get_element_size(dtype)
    for s in shapes:
        nbytes *= int(s)
    return wrap_device_malloc(addr, nbytes, mint_owner_instance_id(), next(_REF_BID), "L2").tensor(
        tuple(shapes), int(dtype.value)
    )


def _fork_ref(addr, shapes, dtype):
    """A host-backed (FORK_SHM) ``Tensor``: names memory the owner allocation table does not hold."""
    nbytes = get_element_size(dtype)
    for s in shapes:
        nbytes *= int(s)
    return wrap_fork_inherited(
        addr,
        nbytes,
        mint_owner_instance_id(),
        next(_REF_BID),
        "L2",
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.FORK_SHM,
    ).tensor(tuple(shapes), int(dtype.value))


def _ref_addr(ref: Tensor) -> int:
    """The device pointer carried in a DEVICE_MALLOC ref's backend body."""
    return int.from_bytes(bytes(ref.buffer.body)[:8], "little")


def _remote_arg_tensor(
    shapes, nbytes, owner_worker_id=2, buffer_id=9, generation=1, byte_offset=0, address_space=AddressSpace.HOST
):
    """The per-argument record a remote L3 TASK carries: the submitter's REMOTE_SIDECAR placeholder."""
    return remote_sidecar_tensor(
        shapes=tuple(shapes),
        dtype=int(DataType.UINT8.value),
        nbytes=int(nbytes),
        owner_worker_id=owner_worker_id,
        buffer_id=buffer_id,
        generation=generation,
        address_space=address_space,
        byte_offset=int(byte_offset),
    )


def _session_buffer_minter():
    """A stand-in for the remote runner's session buffer minter: one nonce, a fresh buffer_id each."""
    owner_instance_id = mint_owner_instance_id()
    buffer_ids = itertools.count(1)

    def mint(nbytes: int):
        return create_host_shared_buffer(int(nbytes), owner_instance_id, buffer_id=next(buffer_ids))

    return mint


# ============================================================================
# DataType enum
# ============================================================================


class TestDataType:
    def test_enum_values_exist(self):
        assert DataType.FLOAT32 is not None
        assert DataType.FLOAT16 is not None
        assert DataType.INT32 is not None
        assert DataType.INT16 is not None
        assert DataType.INT8 is not None
        assert DataType.UINT8 is not None
        assert DataType.BFLOAT16 is not None
        assert DataType.INT64 is not None
        assert DataType.UINT64 is not None
        assert DataType.UINT16 is not None
        assert DataType.UINT32 is not None
        # A5-only MX block-scale dtypes.
        assert DataType.FP8E4M3FN is not None  # A5 only
        assert DataType.FP8E8M0 is not None  # A5 only
        assert DataType.FP4E2M1 is not None  # A5 only
        assert DataType.FP8E5M2 is not None  # A5 only

    def test_enum_int_values(self):
        assert DataType.FLOAT32.value == 0
        assert DataType.FLOAT16.value == 1
        assert DataType.INT32.value == 2
        assert DataType.INT16.value == 3
        assert DataType.INT8.value == 4
        assert DataType.UINT8.value == 5
        assert DataType.BFLOAT16.value == 6
        assert DataType.INT64.value == 7
        assert DataType.UINT64.value == 8
        assert DataType.UINT16.value == 9
        assert DataType.UINT32.value == 10
        assert DataType.FP8E4M3FN.value == 12  # A5 only (11 is BOOL)
        assert DataType.FP8E8M0.value == 13  # A5 only
        assert DataType.FP4E2M1.value == 14  # A5 only
        assert DataType.FP8E5M2.value == 15  # A5 only


class TestTaskState:
    def test_failed_state_is_bound(self):
        assert TaskState.FAILED is not None
        assert TaskState.FAILED.value == 5
        assert TaskState.CONSUMED.value == 6


class TestGetElementSize:
    @pytest.mark.parametrize(
        "dtype,expected",
        [
            (DataType.FLOAT32, 4),
            (DataType.FLOAT16, 2),
            (DataType.INT32, 4),
            (DataType.INT16, 2),
            (DataType.INT8, 1),
            (DataType.UINT8, 1),
            (DataType.BFLOAT16, 2),
            (DataType.INT64, 8),
            (DataType.UINT64, 8),
            (DataType.UINT16, 2),
            (DataType.UINT32, 4),
            (DataType.FP8E4M3FN, 1),  # A5 only
            (DataType.FP8E8M0, 1),  # A5 only
            (DataType.FP4E2M1, 1),  # A5 only
            (DataType.FP8E5M2, 1),  # A5 only
        ],
    )
    def test_element_sizes(self, dtype, expected):
        assert get_element_size(dtype) == expected


class TestGetDtypeName:
    @pytest.mark.parametrize(
        "dtype,expected",
        [
            (DataType.FLOAT32, "FLOAT32"),
            (DataType.FLOAT16, "FLOAT16"),
            (DataType.INT32, "INT32"),
            (DataType.INT16, "INT16"),
            (DataType.INT8, "INT8"),
            (DataType.UINT8, "UINT8"),
            (DataType.BFLOAT16, "BFLOAT16"),
            (DataType.INT64, "INT64"),
            (DataType.UINT64, "UINT64"),
            (DataType.UINT16, "UINT16"),
            (DataType.UINT32, "UINT32"),
            (DataType.FP8E4M3FN, "FP8E4M3FN"),  # A5 only
            (DataType.FP8E8M0, "FP8E8M0"),  # A5 only
            (DataType.FP4E2M1, "FP4E2M1"),  # A5 only
            (DataType.FP8E5M2, "FP8E5M2"),  # A5 only
        ],
    )
    def test_dtype_names(self, dtype, expected):
        assert get_dtype_name(dtype) == expected


class TestCcuCallableModules:
    def test_exact_module_bytes_round_trip_through_callable_image(self):
        modules = [b"\x7fELF\x00native-a", b"\x00\xffnative-b"]
        callable_obj = ChipCallable.build(
            signature=[], func_name="orch", binary=b"orchestration", children=[], ccu_modules=modules
        )

        assert callable_obj.ccu_module_count == 2
        assert callable_obj.ccu_modules == modules

        raw = ctypes.string_at(callable_obj.buffer_ptr(), callable_obj.buffer_size())
        restored = ChipCallable.from_bytes(raw)
        assert restored.ccu_modules == modules
        assert ctypes.string_at(restored.buffer_ptr(), restored.buffer_size()) == raw

    def test_from_bytes_rejects_unknown_wire_version(self):
        callable_obj = ChipCallable.build(signature=[], func_name="orch", binary=b"x", children=[])
        raw = bytearray(ctypes.string_at(callable_obj.buffer_ptr(), callable_obj.buffer_size()))
        struct.pack_into("<I", raw, 0, 3)

        with pytest.raises(ValueError, match="wire version"):
            ChipCallable.from_bytes(bytes(raw))

    def test_from_bytes_rejects_corrupt_module_range(self):
        callable_obj = ChipCallable.build(
            signature=[], func_name="orch", binary=b"x", children=[], ccu_modules=[b"module"]
        )
        raw = bytearray(ctypes.string_at(callable_obj.buffer_ptr(), callable_obj.buffer_size()))
        offset_field = 16540
        module_offset = struct.unpack_from("<I", raw, offset_field)[0]
        struct.pack_into("<I", raw, offset_field, module_offset + 1)

        with pytest.raises(ValueError, match="CCU module range"):
            ChipCallable.from_bytes(bytes(raw))


# ============================================================================
# torch_interop (canonical torch-aware helpers) + scalar_to_uint64
# ============================================================================


class TestTorchInterop:
    def test_torch_dtype_to_datatype(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup.torch_interop import torch_dtype_to_datatype

        assert torch_dtype_to_datatype(torch.float32) == DataType.FLOAT32
        assert torch_dtype_to_datatype(torch.int8) == DataType.INT8
        assert torch_dtype_to_datatype(torch.bfloat16) == DataType.BFLOAT16

    def test_torch_dtype_uint32(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup.torch_interop import torch_dtype_to_datatype

        assert torch_dtype_to_datatype(torch.uint16) == DataType.UINT16
        assert torch_dtype_to_datatype(torch.uint32) == DataType.UINT32

    def test_torch_dtype_unsupported(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup.torch_interop import torch_dtype_to_datatype

        with pytest.raises(KeyError):
            torch_dtype_to_datatype(torch.complex64)

    def test_make_chip_tensor_arg(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup.torch_interop import make_chip_tensor_arg

        t = torch.zeros(4, 8, dtype=torch.float32)
        arg = make_chip_tensor_arg(t)
        assert isinstance(arg, ChipTensor)
        assert arg.data == t.data_ptr()
        assert arg.shapes == (4, 8)
        assert arg.dtype == DataType.FLOAT32
        assert arg.nbytes() == 4 * 8 * 4

    def test_torch_dtype_fp8_fp4_and_make_chip_tensor_arg(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup.torch_interop import make_chip_tensor_arg, torch_dtype_to_datatype

        # A5-only MX dtypes. float8_e4m3fn and float8_e5m2 need torch >= 2.1;
        # float8_e8m0fnu >= 2.7; float4_e2m1fn_x2 (MXFP4 packed) needs a recent
        # torch too. Collect available attrs; skip the whole test if none exist
        # so a silent empty pass cannot hide missing coverage.
        cases = [
            ("float8_e4m3fn", DataType.FP8E4M3FN),  # A5 only
            ("float8_e5m2", DataType.FP8E5M2),  # A5 only
            ("float8_e8m0fnu", DataType.FP8E8M0),  # A5 only
            ("float4_e2m1fn_x2", DataType.FP4E2M1),  # A5 only
        ]
        available = [
            (attr, expected, getattr(torch, attr)) for attr, expected in cases if getattr(torch, attr, None) is not None
        ]
        if not available:
            pytest.skip(
                "torch lacks float8_e4m3fn / float8_e5m2 / float8_e8m0fnu / float4_e2m1fn_x2 "
                "(need a recent torch, ideally >= 2.7 for E8M0/FP4)"
            )
        for attr, expected, torch_dt in available:
            assert torch_dtype_to_datatype(torch_dt) == expected
            # Regression: make_chip_tensor_arg used to raise
            # "Unsupported tensor dtype for Tensor: torch.<attr>".
            t = torch.zeros(2, 4, dtype=torch_dt)
            arg = make_chip_tensor_arg(t)
            assert arg.dtype == expected
            # Each of these dtypes is 1 byte per torch element (FP4 packs 2
            # E2M1 values per byte), so a [2, 4] tensor is 8 bytes.
            assert arg.nbytes() == 2 * 4

    def test_make_tensor_arg_torch_size_single_read_and_validation(self):
        from types import SimpleNamespace

        import torch  # pyright: ignore[reportMissingImports]
        from simpler.worker import Worker

        from simpler_setup.torch_interop import make_tensor_arg

        class _IntLike:
            def __init__(self, v: int):
                self._v = v

            def __int__(self) -> int:
                return self._v

        worker = Worker(WorkerSpec(3))
        t = torch.zeros(2, 3, 4, dtype=torch.bfloat16)
        assert isinstance(t.shape, torch.Size)
        arg = make_tensor_arg(worker, t)
        assert arg.shapes == (2, 3, 4)
        assert arg.dtype == int(DataType.BFLOAT16.value)
        assert arg.byte_offset == 0

        # Passing torch.Size must normalize to an exact tuple before reaching worker.make_tensor_arg.
        seen_shapes = []

        class _RecordingWorker:
            def make_tensor_arg(self, tensor, *, shapes, dtype):
                seen_shapes.append((shapes, type(shapes), dtype))
                return worker.make_tensor_arg(tensor, shapes=shapes, dtype=dtype)

        make_tensor_arg(_RecordingWorker(), t)
        assert seen_shapes == [((2, 3, 4), tuple, int(DataType.BFLOAT16.value))]

        real = torch.zeros(2, 4, dtype=torch.float32)

        class _CountingTensor:
            def __init__(self, shape_obj):
                self._shape_obj = shape_obj
                self.shape_reads = 0
                self.dtype = real.dtype
                self.device = real.device

            def is_contiguous(self) -> bool:
                return True

            def is_shared(self) -> bool:
                return False

            def untyped_storage(self):
                return real.untyped_storage()

            def data_ptr(self) -> int:
                return real.data_ptr()

            def numel(self) -> int:
                return real.numel()

            def element_size(self) -> int:
                return real.element_size()

            @property
            def shape(self):
                self.shape_reads += 1
                return self._shape_obj

        for shape_factory in (
            lambda: torch.Size([2, 4]),
            lambda: [2, 4],
            lambda: (_IntLike(2), _IntLike(4)),
            lambda: (x for x in (2, 4)),
        ):
            fake_wire = _CountingTensor(shape_factory())
            wire_arg = make_tensor_arg(worker, fake_wire)
            assert fake_wire.shape_reads == 1
            assert wire_arg.shapes == (2, 4)
            assert wire_arg.dtype == int(DataType.FLOAT32.value)

        with pytest.raises(ValueError, match="Unsupported tensor dtype"):
            make_tensor_arg(worker, torch.zeros(2, dtype=torch.complex64))

        non_cpu = SimpleNamespace(
            dtype=torch.float32,
            device=SimpleNamespace(type="npu"),
            is_contiguous=lambda: True,
            shape=torch.Size([2, 3]),
        )
        with pytest.raises(ValueError, match="CPU tensor"):
            make_tensor_arg(worker, non_cpu)

        with pytest.raises(ValueError, match="contiguous"):
            make_tensor_arg(worker, torch.zeros(3, 4, dtype=torch.float32).t())

    def test_ensure_torch_map_mid_init_failure_leaves_maps_unset(self):
        import torch  # pyright: ignore[reportMissingImports]

        from simpler_setup import torch_interop

        class _FailingTorch:
            float32 = torch.float32
            float16 = torch.float16
            int32 = torch.int32
            int16 = torch.int16
            int8 = torch.int8
            uint8 = torch.uint8
            bfloat16 = torch.bfloat16
            int64 = torch.int64
            uint16 = torch.uint16
            uint32 = torch.uint32

            @property
            def Size(self):
                raise RuntimeError("injected torch.Size failure")

        saved = (
            torch_interop._TORCH_DTYPE_MAP,  # noqa: SLF001
            torch_interop._TORCH_DTYPE_INT_MAP,  # noqa: SLF001
            torch_interop._TORCH_SIZE_TYPE,  # noqa: SLF001
            sys.modules["torch"],
        )
        try:
            torch_interop._TORCH_DTYPE_MAP = None  # noqa: SLF001
            torch_interop._TORCH_DTYPE_INT_MAP = None  # noqa: SLF001
            torch_interop._TORCH_SIZE_TYPE = None  # noqa: SLF001
            sys.modules["torch"] = _FailingTorch()  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="injected torch.Size failure"):
                torch_interop._ensure_torch_map()  # noqa: SLF001
            assert torch_interop._TORCH_DTYPE_MAP is None  # noqa: SLF001
            assert torch_interop._TORCH_DTYPE_INT_MAP is None  # noqa: SLF001
            assert torch_interop._TORCH_SIZE_TYPE is None  # noqa: SLF001
            sys.modules["torch"] = saved[3]
            torch_interop._ensure_torch_map()  # noqa: SLF001
            assert torch_interop._TORCH_DTYPE_INT_MAP is not None  # noqa: SLF001
            assert torch_interop._TORCH_DTYPE_INT_MAP[torch.float32] == int(DataType.FLOAT32.value)  # noqa: SLF001
        finally:
            (
                torch_interop._TORCH_DTYPE_MAP,  # noqa: SLF001
                torch_interop._TORCH_DTYPE_INT_MAP,  # noqa: SLF001
                torch_interop._TORCH_SIZE_TYPE,  # noqa: SLF001
                sys.modules["torch"],
            ) = saved


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _struct_pack_f_raises(value):
    """Whether the pre-binding Python encoder refused this float.

    `scalar_to_uint64` used `struct.pack("<f", ...)`, so these tests assert the C++ encoder
    accepts and refuses the same set rather than hardcoding a range next to it.
    """
    try:
        struct.pack("<f", value)
    except OverflowError:
        return True
    return False


def _HOST_ORDER(ctype):  # noqa: N802
    """The byte-order-qualified variant naming the host's own order."""
    return ctype.__ctype_le__ if sys.byteorder == "little" else ctype.__ctype_be__


def _FOREIGN_ORDER(ctype):  # noqa: N802
    """The byte-order-qualified variant naming the order the host does not use."""
    return ctype.__ctype_be__ if sys.byteorder == "little" else ctype.__ctype_le__


def _f64_bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


class _Opcode(enum.IntEnum):
    IDLE = 0
    RUN = 7


class _MyDouble(ctypes.c_double):
    """A c_double subclass — must still encode at double precision."""


# Every encoding scalar_to_uint64 must produce, as (value, expected bits). These are the
# same bits C++ to_u64() produces for the same value, which is what lets a slot written
# from Python and one written from orchestration read back identically.
#
# The ctypes rows are the load-bearing ones: a ctypes scalar is read at its own width and
# ZERO-extended, so c_int8(-1) is 0xFF, matching to_u64(int8_t{-1}). Sign-extending it to
# 0xFF..FF — which reading `.value` would do — is the divergence these rows exist to catch.
_ENCODING_CASES = [
    ("int_zero", 0, 0),
    ("int_small", 999, 999),
    ("int_negative_one", -1, 0xFFFFFFFFFFFFFFFF),
    ("int_int64_min", -(2**63), 0x8000000000000000),
    ("int_int64_max", 2**63 - 1, 0x7FFFFFFFFFFFFFFF),
    ("int_uint64_max", 2**64 - 1, 0xFFFFFFFFFFFFFFFF),
    ("bool_true", True, 1),
    ("bool_false", False, 0),
    ("intenum", _Opcode.RUN, 7),
    ("c_int8_negative", ctypes.c_int8(-1), 0xFF),
    ("c_int16_negative", ctypes.c_int16(-1), 0xFFFF),
    ("c_int32_negative", ctypes.c_int32(-1), 0xFFFFFFFF),
    ("c_int64_negative", ctypes.c_int64(-1), 0xFFFFFFFFFFFFFFFF),
    ("c_int64_positive", ctypes.c_int64(42), 42),
    ("c_uint8_max", ctypes.c_uint8(255), 0xFF),
    ("c_uint64_max", ctypes.c_uint64(2**64 - 1), 0xFFFFFFFFFFFFFFFF),
    ("c_bool_true", ctypes.c_bool(True), 1),
    ("c_bool_false", ctypes.c_bool(False), 0),
    ("c_float", ctypes.c_float(1.5), _f32_bits(1.5)),
    ("c_double", ctypes.c_double(1.5), _f64_bits(1.5)),
    # A subclass is still that ctypes type. Dispatching on the type's __name__ would miss
    # this one and narrow it to single precision.
    ("c_double_subclass", _MyDouble(1.5), _f64_bits(1.5)),
    # A bare Python float carries no width, so it narrows. This is the one encoding that
    # cannot align with its C++ counterpart, where to_u64(1.5) is a double.
    ("python_float", 1.5, _f32_bits(1.5)),
    ("python_float_negative", -2.25, _f32_bits(-2.25)),
]

_ENCODING_IDS = [case[0] for case in _ENCODING_CASES]
_ENCODING_PARAMS = [(case[1], case[2]) for case in _ENCODING_CASES]


class TestScalarToUint64:
    @pytest.mark.parametrize(("value", "expected"), _ENCODING_PARAMS, ids=_ENCODING_IDS)
    def test_encoding(self, value, expected):
        from simpler.task_interface import scalar_to_uint64

        assert scalar_to_uint64(value) == expected

    def test_python_float_loses_precision_where_c_double_does_not(self):
        from simpler.task_interface import scalar_to_uint64

        value = 0.1
        assert scalar_to_uint64(value) == _f32_bits(value)
        assert scalar_to_uint64(ctypes.c_double(value)) == _f64_bits(value)
        assert scalar_to_uint64(value) != scalar_to_uint64(ctypes.c_double(value))

    def test_numpy_integer_is_accepted(self):
        np = pytest.importorskip("numpy")
        from simpler.task_interface import scalar_to_uint64

        assert scalar_to_uint64(np.int64(-1)) == 0xFFFFFFFFFFFFFFFF
        assert scalar_to_uint64(np.uint32(7)) == 7

    def test_numpy_float64_is_a_python_float_subclass(self):
        np = pytest.importorskip("numpy")
        from simpler.task_interface import scalar_to_uint64

        assert scalar_to_uint64(np.float64(1.5)) == _f32_bits(1.5)

    def test_rejects_narrower_numpy_float(self):
        np = pytest.importorskip("numpy")
        from simpler.task_interface import scalar_to_uint64

        # np.float32 defines neither __index__ nor float inheritance, so it is refused
        # rather than silently coerced through int().
        with pytest.raises((TypeError, ValueError)):
            scalar_to_uint64(np.float32(1.5))

    def test_rejects_non_scalar(self):
        from simpler.task_interface import scalar_to_uint64

        with pytest.raises((TypeError, ValueError)):
            scalar_to_uint64("7")

    @pytest.mark.parametrize(
        "value",
        [
            ctypes.c_void_p(0x1234),
            ctypes.c_char_p(b"seven"),
            ctypes.c_char(b"7"),
            ctypes.c_wchar("7"),
        ],
        ids=["c_void_p", "c_char_p", "c_char", "c_wchar"],
    )
    def test_rejects_non_numeric_ctypes(self, value):
        from simpler.task_interface import scalar_to_uint64

        # These are _SimpleCData subclasses whose buffer holds an address or a character,
        # not a number. Encoding one would put a host pointer into a device-bound slot.
        with pytest.raises((TypeError, ValueError)):
            scalar_to_uint64(value)

    def test_accepts_a_subclass_of_an_admitted_ctypes_type(self):
        from simpler.task_interface import scalar_to_uint64

        # Admission reads the buffer's format, which a subclass inherits from its base, so it
        # is not decided by the type's own name.
        class _MyInt8(ctypes.c_int8):
            pass

        assert scalar_to_uint64(_MyInt8(-1)) == 0xFF

    @pytest.mark.parametrize(
        ("foreign", "native"),
        [
            (_FOREIGN_ORDER(ctypes.c_uint32)(1), ctypes.c_uint32(1)),
            (_FOREIGN_ORDER(ctypes.c_double)(1.5), ctypes.c_double(1.5)),
        ],
        ids=["c_uint32", "c_double"],
    )
    def test_rejects_a_foreign_byte_order_ctypes_scalar(self, foreign, native):
        from simpler.task_interface import scalar_to_uint64

        # A byte-order-qualified variant carries the *same* `_type_` as its native counterpart
        # and differs only in the buffer format's prefix, so `_type_` alone cannot tell them
        # apart. Its bytes are reversed, so copying them would encode c_uint32.__ctype_be__(1)
        # as 0x01000000 where to_u64(uint32_t{1}) is 0x1 — a different number for the same
        # value, which is exactly the bit-for-bit contract this encoder claims.
        assert type(foreign)._type_ == type(native)._type_
        assert bytes(memoryview(foreign)) == bytes(reversed(bytes(memoryview(native))))
        with pytest.raises((TypeError, ValueError)):
            scalar_to_uint64(foreign)

    def test_accepts_the_host_byte_order_qualified_variant(self):
        from simpler.task_interface import scalar_to_uint64

        # The qualifier naming the host's own order is not foreign, so it encodes like the
        # unqualified type rather than being refused along with its sibling.
        assert scalar_to_uint64(_HOST_ORDER(ctypes.c_uint32)(1)) == 1

    @pytest.mark.parametrize(
        "value",
        [1e100, -1e100, 3.402823806667635e38, 1e308],
        ids=["1e100", "-1e100", "just_above_flt_max", "1e308"],
    )
    def test_rejects_float_out_of_single_precision_range(self, value):
        from simpler.task_interface import scalar_to_uint64

        # struct.pack("<f", ...) raised OverflowError for these, and storing the infinity a
        # narrowing conversion produces would silently be a different number.
        assert _struct_pack_f_raises(value)
        with pytest.raises((OverflowError, ValueError)):
            scalar_to_uint64(value)

    def test_float_range_boundary(self):
        from simpler.task_interface import scalar_to_uint64

        # FLT_MAX itself is in range; the smallest double above it that does not round back
        # down to it is not.
        flt_max = 3.4028234663852886e38
        assert scalar_to_uint64(flt_max) == _f32_bits(flt_max)
        assert not _struct_pack_f_raises(flt_max)

    @pytest.mark.parametrize("value", [float("inf"), float("-inf")], ids=["inf", "-inf"])
    def test_non_finite_float_passes_through(self, value):
        from simpler.task_interface import scalar_to_uint64

        # An input that is already infinite is not a value that went out of range on the way
        # in, so it encodes as itself rather than raising.
        assert scalar_to_uint64(value) == _f32_bits(value)

    def test_nan_float_passes_through(self):
        from simpler.task_interface import scalar_to_uint64

        bits = scalar_to_uint64(float("nan"))
        # Exponent all ones with a non-zero mantissa — the payload is not pinned down.
        assert bits & 0x7F800000 == 0x7F800000
        assert bits & 0x007FFFFF != 0

    @pytest.mark.parametrize("value", [2**64, -(2**63) - 1, 2**70], ids=["above_u64", "below_i64", "far_above"])
    def test_rejects_out_of_range_integer(self, value):
        from simpler.task_interface import scalar_to_uint64

        # Truncating to the low 64 bits would silently store a different number.
        with pytest.raises((OverflowError, ValueError)):
            scalar_to_uint64(value)

    def test_propagates_an_exception_raised_by_index(self):
        from simpler.task_interface import scalar_to_uint64

        # __index__ answering with an exception leaves PyNumber_Index at nullptr with that
        # exception pending. The caller sees its own error, not a crash and not a substitute.
        class BrokenIndex:
            def __index__(self):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            scalar_to_uint64(BrokenIndex())

        args = TaskArgs()
        with pytest.raises(RuntimeError, match="boom"):
            args.add_scalar(BrokenIndex())
        assert args.scalar_count() == 0


class TestAddScalarEncoding:
    """add_scalar takes the value itself and encodes it exactly as scalar_to_uint64 does."""

    @pytest.mark.parametrize(("value", "expected"), _ENCODING_PARAMS, ids=_ENCODING_IDS)
    def test_task_args(self, value, expected):
        args = TaskArgs()
        args.add_scalar(value)
        assert args.scalar(0) == expected

    @pytest.mark.parametrize(("value", "expected"), _ENCODING_PARAMS, ids=_ENCODING_IDS)
    def test_chip_storage_task_args(self, value, expected):
        args = ChipStorageTaskArgs()
        args.add_scalar(value)
        assert args.scalar(0) == expected

    def test_pre_encoded_uint64_still_round_trips(self):
        from simpler.task_interface import scalar_to_uint64

        # The pre-encoding spelling stays valid: its result is an int, which passes through.
        args = TaskArgs()
        args.add_scalar(scalar_to_uint64(ctypes.c_float(1.5)))
        assert args.scalar(0) == _f32_bits(1.5)

    def test_rejects_non_scalar(self):
        args = TaskArgs()
        with pytest.raises((TypeError, ValueError)):
            args.add_scalar("7")
        assert args.scalar_count() == 0


# ============================================================================
# ChipTensor
# ============================================================================


class TestTensor:
    def test_default_constructor(self):
        arg = ChipTensor()
        assert arg is not None

    def test_max_dims_constant(self):
        assert MAX_TENSOR_DIMS == 5

    def test_make(self):
        arg = ChipTensor.make(0xDEAD, (4, 8), DataType.FLOAT32)
        assert arg.data == 0xDEAD
        assert arg.shapes == (4, 8)
        assert arg.ndims == 2
        assert arg.dtype == DataType.FLOAT32

    def test_nbytes(self):
        arg = ChipTensor.make(0, (10, 20), DataType.FLOAT32)
        assert arg.nbytes() == 10 * 20 * 4

    def test_nbytes_int8(self):
        arg = ChipTensor.make(0, (256,), DataType.INT8)
        assert arg.nbytes() == 256

    def test_shapes_setter(self):
        arg = ChipTensor()
        arg.shapes = (3, 5, 7)
        assert arg.ndims == 3
        assert arg.shapes == (3, 5, 7)

    def test_max_dims(self):
        arg = ChipTensor.make(0, (1, 2, 3, 4, 5), DataType.INT32)
        assert arg.ndims == 5

    def test_exceed_max_dims(self):
        with pytest.raises((ValueError, RuntimeError)):
            ChipTensor.make(0, (1, 2, 3, 4, 5, 6), DataType.INT32)

    def test_dtype_readwrite(self):
        arg = ChipTensor.make(0, (1,), DataType.FLOAT32)
        arg.dtype = DataType.INT64
        assert arg.dtype == DataType.INT64

    def test_data_readwrite(self):
        arg = ChipTensor.make(0x1000, (1,), DataType.FLOAT32)
        assert arg.data == 0x1000
        arg.data = 0x2000
        assert arg.data == 0x2000

    def test_repr(self):
        arg = ChipTensor.make(0x1000, (4, 8), DataType.FLOAT16)
        r = repr(arg)
        assert "Tensor" in r
        assert "4" in r
        assert "8" in r
        assert "FLOAT16" in r


# ============================================================================
# ChipStorageTaskArgs
# ============================================================================


class TestChipStorageTaskArgs:
    def test_empty(self):
        args = ChipStorageTaskArgs()
        assert len(args) == 0
        assert args.tensor_count() == 0
        assert args.scalar_count() == 0

    def test_add_tensor(self):
        args = ChipStorageTaskArgs()
        t = ChipTensor.make(0xBEEF, (4, 8), DataType.FLOAT32)
        args.add_tensor(t)
        assert args.tensor_count() == 1
        assert args.scalar_count() == 0
        assert len(args) == 1

    def test_add_scalar(self):
        args = ChipStorageTaskArgs()
        args.add_scalar(42)
        assert args.scalar_count() == 1
        assert args.tensor_count() == 0
        assert len(args) == 1

    def test_mixed(self):
        args = ChipStorageTaskArgs()
        args.add_tensor(ChipTensor.make(0x1, (2,), DataType.INT32))
        args.add_tensor(ChipTensor.make(0x2, (3,), DataType.FLOAT16))
        args.add_scalar(99)
        args.add_scalar(100)
        assert args.tensor_count() == 2
        assert args.scalar_count() == 2
        assert len(args) == 4

    def test_tensor_before_scalar_enforced(self):
        args = ChipStorageTaskArgs()
        args.add_scalar(42)
        with pytest.raises(RuntimeError):
            args.add_tensor(ChipTensor.make(0x1, (2,), DataType.INT32))

    def test_tensor_access(self):
        args = ChipStorageTaskArgs()
        args.add_tensor(ChipTensor.make(0xA, (4,), DataType.FLOAT32))
        args.add_tensor(ChipTensor.make(0xB, (8,), DataType.INT32))
        assert args.tensor(0).data == 0xA
        assert args.tensor(1).data == 0xB
        assert args.tensor(0).shapes == (4,)
        assert args.tensor(1).shapes == (8,)

    def test_scalar_access(self):
        args = ChipStorageTaskArgs()
        args.add_scalar(111)
        args.add_scalar(222)
        assert args.scalar(0) == 111
        assert args.scalar(1) == 222

    def test_tensor_out_of_range(self):
        args = ChipStorageTaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.tensor(0)

    def test_scalar_out_of_range(self):
        args = ChipStorageTaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.scalar(0)

    def test_clear(self):
        args = ChipStorageTaskArgs()
        args.add_tensor(ChipTensor.make(0, (1,), DataType.INT8))
        args.add_scalar(42)
        args.clear()
        assert len(args) == 0
        assert args.tensor_count() == 0
        assert args.scalar_count() == 0


# ============================================================================
# TensorArgType
# ============================================================================


class TestTensorArgType:
    def test_enum_values(self):
        assert TensorArgType.INPUT.value == 0
        assert TensorArgType.OUTPUT.value == 1
        assert TensorArgType.INOUT.value == 2

    def test_enum_identity(self):
        assert TensorArgType.INPUT is not None
        assert TensorArgType.OUTPUT is not None
        assert TensorArgType.INOUT is not None


# ============================================================================
# TaskArgs (unified vector-backed builder with per-tensor TensorArgType tags)
# ============================================================================


class _GroupSink:
    """Observe complete group records at the mailbox-facing API boundary."""

    def __init__(self):
        self.groups = []

    def submit_next_level_group(
        self,
        _digest,
        _kind,
        _namespace,
        args_list,
        _config,
        workers,
        _eligible,
        sidecars,
        _completion,
        _worker_owner=None,
    ):
        self.sidecars = sidecars
        self.groups.append((workers, args_list))
        return workers, args_list


def test_host_group_column_stride_and_nested_view_bounds():
    from simpler.group import array_element, view_fields  # noqa: PLC0415

    workers = [2, 0, 6, 4]
    # The first slice drops the batch axis. The second selects columns,
    # preserving the actual row pitch and the first slice's byte displacement.
    source = SimpleNamespace(shapes=(5, 128, 256), strides=(65536, 512, 1), byte_offset=48)
    rows = ((1, 128, 256), (4, 0, 0), (-1, 0, 0), (0,))
    cols = ((128, 64), (0, 0), (0, 64), ())
    fields = view_fields(source, workers, "x", 32, (rows, cols), False)
    assert fields == {
        "shape": (128, 64),
        "strides": (512, 1),
        "offset_bytes": 4 * 4 * 65536,
        "rank_stride_bytes": 4 * (64 - 65536),
    }
    source.strides = (32768, 256, 1)
    assert view_fields(source, workers, "x", 32, (rows, cols), False)["strides"] == (256, 1)
    with pytest.raises(ValueError, match="out of bounds on axis 1"):
        view_fields(source, [*workers, 1], "x", 32, (rows, cols), False)
    with pytest.raises(IndexError, match="out of bounds"):
        array_element([source], -1, "x")


@pytest.mark.parametrize("container", [list, tuple])
def test_host_group_array_slice_uses_local_coordinates(container):
    from simpler.group import view_fields  # noqa: PLC0415

    row = SimpleNamespace(shapes=(8, 16), strides=(32, 1))
    other = SimpleNamespace(shapes=(8, 16), strides=(32, 1))
    weights = container((row, other))
    columns = ((8, 4), (0, 1), (0, 4), ())
    assert view_fields(weights, [1, 0], "w", 16, (columns,), True) == {
        "shape": (8, 4),
        "strides": (32, 1),
        "offset_bytes": 2,
        "rank_stride_bytes": 8,
    }
    other.strides = (16, 1)
    assert view_fields(weights, [1, 0], "w", 16, (), True) == {}
    with pytest.raises(ValueError, match="same local layout"):
        view_fields(weights, [1, 0], "w", 16, (columns,), True)


@pytest.mark.parametrize("short_axis", range(5))
def test_host_group_rejects_mismatched_view_dimensions(short_axis):
    from simpler.group import view_fields  # noqa: PLC0415

    axes = [(8, 16), (32, 1), (8, 4), (0, 1), (0, 4)]
    axes[short_axis] = axes[short_axis][:1]
    tensor = SimpleNamespace(shapes=axes[0], strides=axes[1])
    with pytest.raises(ValueError, match="dimensions"):
        view_fields(tensor, [1, 0], "w", 16, ((axes[2], axes[3], axes[4], ()),), False)


def test_window_members_reuses_views_only_for_matching_live_domain():
    from simpler.group import window_members  # noqa: PLC0415

    contexts = {
        w: ChipDomainContext(
            name="views",
            domain_rank=rank,
            domain_size=2,
            device_ctx=0x2000,
            local_window_base=0x1000,
            actual_window_size=128,
            buffers={"x": wrap_device_malloc(0x1000, 128, mint_owner_instance_id(), 1, owner_worker_id=w)},
        )
        for rank, w in enumerate((1, 3))
    }
    domain = CommDomainHandle(name="views", workers=(1, 3), contexts=contexts, buffers=(), _release_fn=lambda _: None)
    first = window_members(domain, [3, 1], "x", (4,), DataType.FLOAT32)
    assert first is window_members(domain, [3, 1], "x", (4,), DataType.FLOAT32)
    assert window_members(domain, [1, 3], "x", (4,), DataType.FLOAT32) == first[::-1]
    assert window_members(domain, [3, 1], "x", (8,), DataType.INT32)[0].shapes == (8,)
    assert window_members(domain, [3, 1], "x", (4,), DataType.UINT8)[0].dtype == DataType.UINT8.value
    domain.release()
    with pytest.raises(RuntimeError, match="released"):
        window_members(domain, [3, 1], "x", (4,), DataType.UINT8)


class TestGroupTaskArgs:
    handle = CallableHandle("sha256:" + "00" * 32, "CHIP_CALLABLE", "LOCAL_CHIP")

    @pytest.mark.parametrize("container", [list, tuple])
    def test_leading_selection_uses_bound_rows_and_independent_shard_strides(self, container):
        from simpler.group import require_host  # noqa: PLC0415

        workers = [2, 0]
        orch = Orchestrator(_GroupSink())
        storage = _fork_ref(0x1000, (20,), DataType.FLOAT32).buffer
        data = storage.tensor((2, 4), DataType.FLOAT32, strides=(8, 1), byte_offset=12)
        shard = _dev_ref(0x2000, (16,), DataType.FLOAT32).buffer
        descriptors = container(shard.tensor((4,), DataType.FLOAT32, strides=(s,)) for s in (1, 3))
        plan = GroupTaskArgs()
        require_host(data, "chip", 0)
        plan.add_tensor(
            data,
            TensorArgType.INPUT,
            name="x",
            shape=data.shapes[1:],
            strides=data.strides[1:],
            rank_stride_bytes=data.strides[0] * 4,
        )
        plan.add_tensor(descriptors, TensorArgType.INPUT, name="w")
        _, members = orch.submit_next_level_group(self.handle, plan, workers=workers)
        for rank, member in enumerate(members):
            assert member.tensor(0) == data[rank]
            assert member.tensor(1) == descriptors[rank]
        with pytest.raises(ValueError, match="requires a HOST Tensor"):
            require_host(descriptors, "chip", 1)

    def test_rank_selects_5d_chip_view_from_6d_host_tensor(self):
        source = _fork_ref(0x1000, (2, 2, 1, 1, 16, 16), DataType.FLOAT32)
        plan = GroupTaskArgs()
        plan.add_tensor(
            source, shape=source.shapes[1:], strides=source.strides[1:], rank_stride_bytes=source.strides[0] * 4
        )
        _, members = Orchestrator(_GroupSink()).submit_next_level_group(self.handle, plan, workers=[1, 0])
        assert [member.tensor(0) for member in members] == [source[0], source[1]]

    def test_group_matches_explicit_rank_arguments(self):
        orch = Orchestrator(_GroupSink())
        workers = [2, 0, 6, 4]
        storage = _fork_ref(0x1000, (17,), DataType.FLOAT32).buffer
        source = storage.tensor((4, 4), DataType.FLOAT32, byte_offset=4)
        outputs = [_dev_ref(0x2000, (4,), DataType.FLOAT32) for _ in workers]
        expected = []
        for rank, output in enumerate(outputs):
            args = TaskArgs()
            args.add_tensor(storage.tensor((4,), DataType.FLOAT32, byte_offset=52 - 16 * rank))
            args.add_tensor(output, TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(ctypes.c_int8(-1))
            args.add_scalar(rank)
            args.add_scalar(1.25)
            expected.append(args)

        template = GroupTaskArgs()
        template.add_tensor(source, shape=(4,), strides=(1,), offset_bytes=48, rank_stride_bytes=-16)
        template.add_tensor(outputs, TensorArgType.OUTPUT_EXISTING)
        template.add_scalar(ctypes.c_int8(-1))
        template.add_scalar(list(range(len(workers))))
        template.add_scalar(1.25)
        outputs.reverse()
        targets, actual = orch.submit_next_level_group(self.handle, args_list=template, workers=workers)
        assert targets == workers
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert a.tensor_count() == b.tensor_count() == 2
            for i in range(2):
                assert (a.tensor(i), a.tag(i), a.transfer(i)) == (b.tensor(i), b.tag(i), b.transfer(i))
            assert [a.scalar(i) for i in range(a.scalar_count())] == [b.scalar(i) for i in range(3)]

    def test_tensor_snapshots_outlive_builder_and_each_other(self):
        from _task_interface import _GroupArgsExpander

        ranks = [_dev_ref(addr, (160, 1), DataType.INT32) for addr in (0x1000, 0x2000)]
        template = GroupTaskArgs()
        for index in range(160):
            template.add_tensor([rank[index] for rank in ranks], name=f"distributed_weight_column_{index}")
        first = template._snapshot()
        extra = _fork_ref(0x3000, (4,), DataType.INT32)
        template.add_tensor(extra, name="additional_shared_input")
        second = template._snapshot()
        del template

        expander = _GroupArgsExpander()

        def check_snapshot(snapshot, tail):
            members = expander.expand(snapshot, [2, 0], [])
            assert len(members) == len(ranks)
            for rank, member in zip(ranks, members):
                actual = [member.tensor(i) for i in range(member.tensor_count())]
                assert actual == [rank[i] for i in range(160)] + tail
            assert snapshot._tensor_name(159) == "distributed_weight_column_159"

        check_snapshot(first, [])
        del first
        check_snapshot(second, [extra])
        assert second._tensor_name(160) == "additional_shared_input"

    @pytest.mark.parametrize("container", [list, tuple])
    def test_bad_member_does_not_append_partial_column(self, container):
        template = GroupTaskArgs()
        source = _dev_ref(0x1000, (4,), DataType.INT32)
        template.add_tensor(source)
        with pytest.raises(TypeError, match="sequence of Tensor views"):
            template.add_tensor(container((source, None)), name="invalid_per_rank_input")
        uninitialized = Tensor.__new__(Tensor)
        with pytest.raises(TypeError, match="sequence of Tensor views"):
            template.add_tensor(container((source, uninitialized)), name="invalid_uninitialized_column")
        with pytest.raises(TypeError, match="expects a Tensor"):
            template.add_tensor(uninitialized)
        valid = _dev_ref(0x2000, (4,), DataType.INT32)
        template.add_tensor([valid, valid])
        _, members = Orchestrator(_GroupSink()).submit_next_level_group(self.handle, template, workers=[1, 0])
        assert len(members) == 2
        for member in members:
            assert member.tensor_count() == 2
            assert (member.tensor(0), member.tensor(1)) == (source, valid)

    @pytest.mark.parametrize("container", [list, tuple])
    def test_scalar_sequences_snapshot_one_slot_in_worker_order(self, container):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        values = container((ctypes.c_int8(-1), -1, 1.25, ctypes.c_double(1.25)))
        tags = [7, 3, 7, 3]
        expected = []
        for value, tag in zip(values, tags):
            args = TaskArgs()
            args.add_scalar(value)
            args.add_scalar(len(values))
            args.add_scalar(tag)
            expected.append([args.scalar(i) for i in range(3)])

        template = GroupTaskArgs()
        template.add_scalar(values)
        template.add_scalar(len(values))
        template.add_scalar(tags)
        values[0].value = 0
        tags.clear()
        with pytest.raises(ValueError, match="scalar 0.*length 4.*worker count 3"):
            orch.submit_next_level_group(self.handle, template, workers=[2, 0, 6])
        assert not sink.groups
        for workers in ([2, 0, 6, 4], [4, 6, 0, 2]):
            targets, members = orch.submit_next_level_group(self.handle, template, workers=workers)
            assert targets == workers
            assert [[m.scalar(i) for i in range(m.scalar_count())] for m in members] == expected

    def test_domain_lookup_cannot_change_the_in_flight_plan(self, monkeypatch):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        contexts = {w: ChipDomainContext("d", w, 2, 100 + w, 0, 0, {}) for w in (0, 1)}
        domain = CommDomainHandle(
            name="d",
            workers=(0, 1),
            contexts=contexts,
            ref=CommDomainRef(mint_owner_instance_id(), 1, 1),
            _release_fn=None,
        )
        template = GroupTaskArgs()
        template.add_scalar([7, 8])
        template.add_domain_context(domain)
        lookups = []

        def lookup(ref, _context_domains):
            lookups.append(ref)
            if len(lookups) == 1:
                # Interleave edits deterministically between lookup and native expansion.
                template.add_domain_context(domain)
                template.add_scalar([9, 10])
            return domain

        monkeypatch.setattr(orch, "_lookup_domain", lookup)
        for expected in ([[7, 101], [8, 100]], [[7, 101, 101, 9], [8, 100, 100, 10]]):
            _, members = orch.submit_next_level_group(self.handle, template, workers=[1, 0])
            assert [[m.scalar(i) for i in range(m.scalar_count())] for m in members] == expected
        assert lookups == [domain.ref, domain.ref]
        monkeypatch.setattr(orch, "_lookup_domain", lambda _ref, _domains: None)
        with pytest.raises(ValueError, match="stale or foreign"):
            orch.submit_next_level_group(self.handle, template, workers=[1, 0])
        assert len(sink.groups) == 2

    def _mpi_group(self, monkeypatch, *, nested):
        from simpler.mpi_direct_runtime import _create_rank_worker
        from simpler.worker import _Lifecycle

        devices = [WorkerSpec(2, device_id=i) for i in (5, 7, 8)]
        if nested:
            stage = WorkerSpec(3, children=[*devices, WorkerSpec(kind="sub")])
            other = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(4)])
            root = Worker(WorkerSpec(4, children=[stage, other]), platform="a2a3sim", transport="mpi")
            topology = root._mpi_direct_session.topology
            node = topology.children_of(0)[0]
            worker = _create_rank_worker(topology, node)
            worker._configure_mpi_direct(topology, 1, None, parent_rank=node.rank, start_progress=lambda: None)
        else:
            worker = Worker(WorkerSpec(3, children=devices), platform="a2a3sim", transport="mpi")
        monkeypatch.setattr(worker, "_lifecycle", _Lifecycle.READY)
        state = SimpleNamespace(
            target_namespace="LOCAL_CHIP",
            kind="CHIP_CALLABLE",
            digest=bytes(32),
            eligible_worker_ids=(0, 1, 2),
            target=ChipCallable.build(signature=[], func_name="group", binary=b"host", children=[]),
        )
        resolve = worker._resolve_handle_locked

        def resolve_handle(handle, **kwargs):
            if handle is self.handle:
                return state
            return resolve(handle, **kwargs)

        monkeypatch.setattr(worker, "_resolve_handle_locked", resolve_handle)
        sink = _GroupSink()
        return worker, sink, Orchestrator(sink, worker)

    @staticmethod
    def _mpi_domain(worker):
        domain = CommDomainHandle(
            name="tp",
            workers=(2, 0),
            members=(GlobalDomainMember(2, 0, 8, 0), GlobalDomainMember(0, 0, 5, 1)),
            domain_id=71,
            generation=3,
            retain_after_run=True,
            ref=CommDomainRef(worker._owner_instance_id, 71, 3),
            _release_fn=lambda _: None,
        )
        domain._config = DomainConfig.capture(domain.workers, 64, (), True, ())
        worker._live_global_domains[domain.name] = domain
        return domain

    @pytest.mark.parametrize("submission", ["single", "explicit", "template"])
    def test_direct_mpi_domain_rejection_releases_only_new_host_views(self, monkeypatch, submission):
        from unittest.mock import Mock, patch

        worker, _, _ = self._mpi_group(monkeypatch, nested=False)
        domain = self._mpi_domain(worker)
        native = Mock()
        native._begin_run.return_value = SimpleNamespace(id=1)
        monkeypatch.setattr(worker, "_worker", native)
        monkeypatch.setattr(worker, "_orch", Orchestrator(native, worker))
        active = worker.create_buffer(8)
        unused = worker.create_buffer(8)

        def reject_after_pin(domains):
            assert domain in domains
            with pytest.raises(BufferError, match="live CPU exports"):
                unused.close()
            raise RuntimeError("domain rejected after Host pin")

        def graph(orch, _args, cfg):
            accepted = TaskArgs()
            accepted.add_tensor(active.tensor((8,), DataType.UINT8))
            orch.submit_next_level(self.handle, accepted, cfg, worker=0)

            with (
                patch.object(worker, "_use_domains", reject_after_pin),
                pytest.raises(RuntimeError, match="domain rejected after Host pin"),
            ):
                if submission == "template":
                    template = GroupTaskArgs()
                    template.add_tensor(unused.tensor((8,), DataType.UINT8))
                    template.add_domain_context(domain)
                    orch.submit_next_level_group(self.handle, template, cfg, workers=[2, 0])
                else:
                    first = TaskArgs()
                    first.add_tensor(unused.tensor((8,), DataType.UINT8))
                    first.add_domain_context(domain, 0)
                    if submission == "single":
                        orch.submit_next_level(self.handle, first, cfg, worker=2)
                    else:
                        orch.submit_next_level_group(self.handle, [first, accepted], cfg, workers=[2, 0])

        run = worker.submit(worker.register(graph, kind="orch"))
        try:
            native.submit_next_level.assert_called_once()
            native.submit_next_level_group.assert_not_called()
            with pytest.raises(BufferError, match="live CPU exports"):
                active.close()
            worker.release_buffer(unused)
        finally:
            run.result()
            worker._release_all_buffers()

    @pytest.mark.parametrize("nested", [False, True])
    def test_direct_mpi_template_binds_domain_by_target_and_scalars_by_position(self, monkeypatch, nested):
        worker, sink, orch = self._mpi_group(monkeypatch, nested=nested)
        domain = self._mpi_domain(worker)
        template = GroupTaskArgs()
        template.add_scalar([7, 9])
        template.add_domain_context(domain)
        template.add_scalar(0)
        template.add_domain_context(domain)
        for targets, ranks in [([0, 2], [1, 0]), ([2, 0], [0, 1])]:
            _, args = orch.submit_next_level_group(self.handle, template, workers=targets)
            assert [[m.scalar(i) for i in range(m.scalar_count())] for m in args] == [[7, 0, 0, 0], [9, 0, 0, 0]]
            for sidecar, rank in zip(sink.sidecars, ranks):
                assert [(b.domain_rank, b.scalar_index) for b in sidecar.domain_contexts] == [(rank, 1), (rank, 3)]
                for binding in sidecar.domain_contexts:
                    assert binding.owner_instance_id == domain.ref.owner_instance_id
                    assert binding.domain_id == 71
                    assert binding.generation == 3
        with pytest.raises(ValueError, match="rank 1, worker 1"):
            orch.submit_next_level_group(self.handle, template, workers=[0, 1])
        with pytest.raises(ValueError, match="unknown NEXT_LEVEL Worker ID 3"):
            orch.submit_next_level_group(self.handle, template, workers=[0, 3])
        domain._initializing = True
        with pytest.raises(RuntimeError, match="initializing"):
            orch.submit_next_level_group(self.handle, template, workers=[0, 2])
        assert len(sink.groups) == 2

    def test_nested_mpi_template_reuses_configured_chip_ids(self, monkeypatch):
        from simpler.mpi_direct_topology import MpiDirectTopology

        _, sink, orch = self._mpi_group(monkeypatch, nested=True)

        def unexpected_lookup(*_args):
            pytest.fail("Group argument expansion must not rescan the MPI topology")

        monkeypatch.setattr(MpiDirectTopology, "children_of", unexpected_lookup)
        template = GroupTaskArgs()
        template.add_scalar([17, 23])
        for targets in ([2, 0], [0, 2]):
            orch.submit_next_level_group(self.handle, template, workers=targets)
        assert len(sink.groups) == 2

    def test_nested_mpi_template_only_targets_direct_chips(self, monkeypatch):
        worker, sink, orch = self._mpi_group(monkeypatch, nested=True)
        template = GroupTaskArgs()
        template.add_scalar([17, 23])
        targets, members = orch.submit_next_level_group(self.handle, template, workers=[2, 0])
        assert targets == [2, 0] and [member.scalar(0) for member in members] == [17, 23]
        # A SubWorker slot and a chip owned by another L3 are both outside this scope.
        for targets in ([3], [0, 8]):
            with pytest.raises(ValueError, match="unknown NEXT_LEVEL Worker ID"):
                orch.submit_next_level_group(self.handle, template, workers=targets)
        assert len(sink.groups) == 1

    def test_template_rejects_remote_dispatcher(self):
        sink = _GroupSink()
        dispatcher = CallableHandle("sha256:" + "00" * 32, "PYTHON_IMPORT", "REMOTE_TASK_DISPATCHER")
        with pytest.raises(ValueError, match="L3-to-L2 CHIP"):
            Orchestrator(sink).submit_next_level_group(dispatcher, GroupTaskArgs(), workers=[0])
        assert not sink.groups

    def test_nested_mpi_template_uses_only_granted_global_ranks(self, monkeypatch):
        from dataclasses import replace

        from simpler.global_comm_domain import GlobalDomainCommand, GlobalDomainPhase
        from simpler.task_interface import GlobalCommDomainView
        from simpler.worker import _GlobalNodeDomainState

        worker, sink, orch = self._mpi_group(monkeypatch, nested=True)
        ref = CommDomainRef(mint_owner_instance_id(), 71, 3)
        command = GlobalDomainCommand(
            phase=GlobalDomainPhase.COMMIT,
            domain_id=ref.domain_id,
            generation=ref.generation,
            owner_instance_id=ref.owner_instance_id,
            name="tp",
            profile="sim",
            window_size=4096,
            members=(GlobalDomainMember(1, 0, 0, 0), GlobalDomainMember(0, 2, 8, 1), GlobalDomainMember(0, 0, 5, 2)),
            buffers=(),
        )
        contexts = {w: ChipDomainContext("tp", r, 3, 100 + w, 0, 4096, {}) for w, r in [(2, 1), (0, 2)]}
        view = GlobalCommDomainView(
            name=command.name,
            members=command.members,
            contexts=contexts,
            domain_id=ref.domain_id,
            generation=ref.generation,
            mapping_size=command.window_size,
        )
        view._committed = True
        grant = _GlobalNodeDomainState(command, contexts=contexts, phase=command.phase, view=view)
        worker._global_node_domains[ref.domain_id] = grant
        template = GroupTaskArgs()
        template.add_domain_context(orch.get_domain(ref))
        orch.submit_next_level_group(self.handle, template, workers=[0, 2])
        assert [s.domain_contexts[0].domain_rank for s in sink.sidecars] == [2, 1]
        with pytest.raises(ValueError, match="rank 1, worker 1"):
            orch.submit_next_level_group(self.handle, template, workers=[0, 1])
        for changed in (replace(command, generation=4), replace(command, owner_instance_id=mint_owner_instance_id())):
            grant.command = changed
            with pytest.raises(KeyError, match="no live grant"):
                orch.submit_next_level_group(self.handle, template, workers=[0, 2])
        assert len(sink.groups) == 1

    def test_scalar_conversion_can_mutate_source_list(self):
        class First:
            def __index__(self):
                values.clear()
                return 4

        values = [First(), 9]
        template = GroupTaskArgs()
        template.add_scalar(values)
        assert not values
        _, members = Orchestrator(_GroupSink()).submit_next_level_group(self.handle, template, workers=[1, 0])
        assert [member.scalar(0) for member in members] == [4, 9]

    @pytest.mark.parametrize("values", [[], (1,), [1, 2, 3]])
    def test_scalar_sequence_requires_exact_worker_count(self, values):
        sink = _GroupSink()
        template = GroupTaskArgs()
        template.add_scalar(7)
        template.add_scalar(values)
        with pytest.raises(ValueError, match=rf"scalar 1.*length {len(values)}.*worker count 2"):
            Orchestrator(sink).submit_next_level_group(self.handle, template, workers=[2, 0])
        assert not sink.groups

    @pytest.mark.parametrize(("bad", "error"), [([2], ValueError), (1 << 64, OverflowError)])
    def test_bad_last_scalar_leaves_template_unchanged(self, bad, error):
        template = GroupTaskArgs()
        template.add_scalar(7)
        with pytest.raises(error, match="add_scalar"):
            template.add_scalar([1, bad])
        template.add_scalar([2, 3])
        _, members = Orchestrator(_GroupSink()).submit_next_level_group(self.handle, template, workers=[1, 0])
        assert [[m.scalar(i) for i in range(m.scalar_count())] for m in members] == [[7, 2], [7, 3]]

    @pytest.mark.parametrize(
        ("offset", "stride", "message"),
        [(0, -4, "outside uint64"), (0, 1, "dtype size"), (0, 16, "past the backing")],
    )
    @pytest.mark.parametrize("workers", [[2, 0], [2, 0, 6, 4]], ids=["inline", "pool"])
    def test_invalid_member_does_not_publish(self, offset, stride, message, workers):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        source = _fork_ref(0x1000, (4,), DataType.FLOAT32)
        template = GroupTaskArgs()
        template.add_tensor(
            source, shape=(1,), strides=(1,), offset_bytes=offset, rank_stride_bytes=stride, name="weights"
        )
        with pytest.raises(ValueError, match=rf"rank 1, worker 0, arg 0 .*weights.*{message}"):
            orch.submit_next_level_group(self.handle, template, workers=workers)
        assert sink.groups == []
        # A failed expansion leaves the pool usable even as group size changes.
        for count in (1, 8, 2, 12):
            valid = GroupTaskArgs()
            valid.add_scalar(list(range(count)))
            _, members = orch.submit_next_level_group(self.handle, valid, workers=list(reversed(range(count))))
            assert [member.scalar(0) for member in members] == list(range(count))

    def test_transfer_and_layout(self):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        source = _fork_ref(0x1000, (2, 8), DataType.FLOAT32)
        template = GroupTaskArgs()
        for key in ("shape", "strides"):
            with pytest.raises(ValueError, match="shape and strides"):
                template.add_tensor(source, **{key: (2, 4)})
        template.add_tensor(source, shape=(2, 4), strides=(8, 1), rank_stride_bytes=16)
        with pytest.raises(ValueError, match="HOST/H2D requires a contiguous view"):
            orch.submit_next_level_group(self.handle, template, workers=[1, 0])
        assert sink.groups == []

        template = GroupTaskArgs()
        template.add_tensor(source, shape=(2, 4), strides=(8, 1), rank_stride_bytes=16, transfer=TensorTransfer.NONE)
        template.add_tensor(
            (_dev_ref(0x1000, (8,), DataType.INT32), _dev_ref(0x1000, (8,), DataType.INT32)),
            shape=(2,),
            strides=(2,),
            offset_bytes=4,
            rank_stride_bytes=8,
        )
        _, members = orch.submit_next_level_group(self.handle, template, workers=[1, 0])
        assert members[1].tensor(0).strides == (8, 1)
        assert members[1].tensor(0).byte_offset == 16
        assert members[1].transfer(0) == TensorTransfer.NONE
        assert members[1].tensor(1).strides == (2,)
        assert members[1].tensor(1).byte_offset == 12
        assert members[1].transfer(1) == TensorTransfer.NONE

    def test_invalid_template(self):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        source = _fork_ref(0x1000, (4,), DataType.FLOAT32)
        template = GroupTaskArgs()
        template.add_tensor([source])
        with pytest.raises(ValueError, match="length"):
            orch.submit_next_level_group(self.handle, template, workers=[0, 1])
        with pytest.raises(ValueError, match="duplicate"):
            orch.submit_next_level_group(self.handle, template, workers=[1, 1])
        with pytest.raises(ValueError, match="at least one worker"):
            orch.submit_next_level_group(self.handle, template, workers=[])
        with pytest.raises(TypeError, match="Tensor"):
            template.add_tensor([0x1000])
        with pytest.raises(TypeError, match="CommDomainHandle"):
            template.add_domain_context(source)
        for add in (template.add_dep, template.add_dep_wait):
            with pytest.raises(ValueError, match="TaskHandle"):
                add()
            with pytest.raises(TypeError, match="TaskHandle"):
                add(1)
        template.add_scalar([0])
        with pytest.raises(RuntimeError, match="tensor after scalar"):
            template.add_tensor(source)
        assert not sink.groups

    def test_grants_and_homogeneous_element_types(self):
        sink = _GroupSink()
        orch = Orchestrator(sink)
        template = GroupTaskArgs()
        a = _fork_ref(0x1000, (4,), DataType.FLOAT32)
        b = _fork_ref(0x2000, (4,), DataType.INT32)
        template.add_tensor([a, b])
        with pytest.raises(ValueError, match="shape and dtype"):
            orch.submit_next_level_group(self.handle, template, workers=[1, 0])

        template = GroupTaskArgs()
        read_only = wrap_fork_inherited(0x1000, 16, mint_owner_instance_id(), next(_REF_BID), access=AccessMode.READ)
        template.add_tensor([a, read_only.tensor((4,), DataType.FLOAT32)], TensorArgType.OUTPUT_EXISTING)
        with pytest.raises(ValueError, match="rank 1.*access not granted"):
            orch.submit_next_level_group(self.handle, template, workers=[1, 0])
        assert not sink.groups


def _replay_consume(_orch, args, config):
    from pathlib import Path

    assert args.tensor(0).byte_offset == 4
    assert args.transfer(0) == TensorTransfer.NONE
    with (Path(config.output_prefix).parent / "observed").open("ab") as stream:
        stream.write(bytes((args.scalar(0),)))


class TestTaskArgs:
    def test_empty(self):
        args = TaskArgs()
        assert len(args) == 0
        assert args.tensor_count() == 0
        assert args.scalar_count() == 0

    def test_add_tensor_default_tag(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0xBEEF, (4, 8), DataType.FLOAT32))
        assert args.tensor_count() == 1
        assert args.tag(0) == TensorArgType.INPUT

    def test_add_tensor_with_tag(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0xBEEF, (4, 8), DataType.FLOAT32), TensorArgType.OUTPUT)
        assert args.tag(0) == TensorArgType.OUTPUT

    def test_identities_are_in_argument_order_and_keep_duplicates(self):
        # The run's touched set is built from this; two views of one backing share an identity, and
        # dropping the repeat here would make the list disagree with tensor_count().
        one = _dev_ref(0x1, (4,), DataType.INT32)
        args = TaskArgs()
        args.add_tensor(one)
        args.add_tensor(_dev_ref(0x2, (4,), DataType.INT32))
        args.add_tensor(one)

        identities = args.identities()
        assert len(identities) == args.tensor_count() == 3
        assert identities[0] == one.buffer.identity
        assert identities[2] == one.buffer.identity
        assert identities[1] != one.buffer.identity

    def test_has_device_backed_tensor_sees_only_memory_behind_a_chip(self):
        empty = TaskArgs()
        assert not empty.has_device_backed_tensor()

        host = TaskArgs()
        host.add_tensor(_fork_ref(0x1000, (4,), DataType.INT32))
        assert not host.has_device_backed_tensor()

        # Any one device-backed arg is enough: the whole list then has to be authorized.
        mixed = TaskArgs()
        mixed.add_tensor(_fork_ref(0x2000, (4,), DataType.INT32))
        mixed.add_tensor(_dev_ref(0x3, (4,), DataType.INT32))
        assert mixed.has_device_backed_tensor()

    def test_multiple_refs_with_tags(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0x1, (2,), DataType.INT32), TensorArgType.INPUT)
        args.add_tensor(_dev_ref(0x2, (3,), DataType.FLOAT16), TensorArgType.OUTPUT)
        args.add_tensor(_dev_ref(0x3, (4,), DataType.INT8), TensorArgType.INOUT)
        args.add_tensor(_dev_ref(0x4, (5,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(_dev_ref(0x5, (6,), DataType.INT32), TensorArgType.INOUT, no_dep=True)
        assert args.tensor_count() == 5
        assert args.tag(0) == TensorArgType.INPUT
        assert args.tag(1) == TensorArgType.OUTPUT
        assert args.tag(2) == TensorArgType.INOUT
        assert args.tag(3) == TensorArgType.OUTPUT_EXISTING
        assert args.tag(4) == TensorArgType.INOUT
        assert args.direction(4) == ArgDirection.INOUT
        assert args.no_dep(4)
        assert not args.no_dep(2)

    def test_set_tag(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0x1, (2,), DataType.INT32))
        assert args.tag(0) == TensorArgType.INPUT
        args.set_tag(0, TensorArgType.INOUT)
        assert args.tag(0) == TensorArgType.INOUT

    def test_add_scalar(self):
        args = TaskArgs()
        args.add_scalar(42)
        assert args.scalar_count() == 1
        assert args.tensor_count() == 0
        assert len(args) == 1

    def test_dispatch_slots_preserve_mixed_argument_indices(self):
        args = TaskArgs()
        host = _fork_ref(0x2000, (4,), DataType.INT32)
        args.add_tensor(host, transfer=TensorTransfer.H2D)
        args.add_tensor(host, transfer=TensorTransfer.NONE)
        args.add_tensor(_remote_arg_tensor((4,), 4, address_space=AddressSpace.DEVICE))
        args.add_tensor(host, transfer=TensorTransfer.MAP)
        assert args._host_control_slots() == [1, 3]
        assert args._device_reference_slots() == [2]
        args.clear()
        assert args._host_control_slots() == []
        assert args._device_reference_slots() == []

    def test_replay_snapshot_is_independent_of_builder(self):
        backing = wrap_device_malloc(0x1000, 32, mint_owner_instance_id(), next(_REF_BID), "L2")
        view = backing.tensor((3,), DataType.INT32, strides=(2,), byte_offset=4)
        host = _fork_ref(0x2000, (4,), DataType.INT32)
        args = TaskArgs()
        args.add_tensor(view, TensorArgType.INOUT)
        args.add_tensor(host, TensorArgType.INPUT)
        args.add_scalar(42)
        snapshot = args.snapshot_for_replay()
        args.clear()

        assert isinstance(snapshot, TaskArgs)
        assert len(snapshot) == 3
        assert [snapshot.tensor(i) for i in range(2)] == [view, host]
        assert [snapshot.tag(i) for i in range(2)] == [TensorArgType.INOUT, TensorArgType.INPUT]
        assert [snapshot.transfer(i) for i in range(2)] == [TensorTransfer.NONE, TensorTransfer.H2D]
        assert snapshot.scalar(0) == 42

    def test_replay_snapshot_rejects_run_bound_arguments(self):
        args = TaskArgs()
        assert args.with_ccu_bindings([(1, 2, 0)]).snapshot_for_replay() is None

        args.add_tensor(_fork_ref(0x1000, (4,), DataType.INT32), transfer=TensorTransfer.MAP)
        assert args.snapshot_for_replay() is None

        args.clear()
        args.add_tensor(_remote_arg_tensor((4,), 4))
        assert args.snapshot_for_replay() is None

        args.clear()
        descriptor = BufferDescriptor(
            identity=CanonicalIdentity(mint_owner_instance_id(), 1, 1),
            address_space=AddressSpace.HOST,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.SHARED_FD_SLICE,
            nbytes=4,
            body=struct.pack("<IIQ", 1, 3, 0),
        )
        args.add_tensor(descriptor.tensor((4,), DataType.UINT8))
        assert args.snapshot_for_replay() is None

    def test_replay_snapshot_distinguishes_vmm_window_from_shareable_handle(self):
        window = wrap_vmm_window(0x1000, 64, mint_owner_instance_id(), next(_REF_BID))
        args = TaskArgs()
        args.add_tensor(window.tensor((4,), DataType.INT32))
        assert isinstance(args.snapshot_for_replay(), TaskArgs)

        shareable = BufferDescriptor(
            identity=CanonicalIdentity(mint_owner_instance_id(), next(_REF_BID), 1),
            address_space=AddressSpace.DEVICE,
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.VMM_SHAREABLE,
            nbytes=64,
            body=struct.pack("<iIQQ", 0, 0, 1, 64),
        )
        args.add_tensor(shareable.tensor((4,), DataType.INT32))
        assert args.snapshot_for_replay() is None

    def test_replay_snapshot_rejects_domain_context(self):
        domain = CommDomainHandle(
            name="replay-domain",
            members=(GlobalDomainMember(0, 0, 0, 0),),
            ref=CommDomainRef(mint_owner_instance_id(), 1, 1),
            _release_fn=None,
        )
        args = TaskArgs()
        args.add_domain_context(domain, 0)
        assert args.snapshot_for_replay() is None
        args.clear()
        assert isinstance(args.snapshot_for_replay(), TaskArgs)

    @pytest.mark.parametrize("worker_count", [1, 2], ids=["single", "group"])
    def test_replay_snapshot_submits_across_runs(self, tmp_path, worker_count):
        output = tmp_path / "observed"

        worker = Worker(WorkerSpec(4, children=[WorkerSpec(3) for _ in range(worker_count)]))
        try:
            handle = worker.register(_replay_consume, kind="orch", level=3)
            targets = list(range(worker_count))
            worker.init()
            backing = worker.create_buffer(8)
            args = TaskArgs()
            args.add_tensor(backing.tensor((1,), DataType.INT32, byte_offset=4), transfer=TensorTransfer.NONE)
            args.add_scalar(42)
            snapshot = args.snapshot_for_replay()
            assert isinstance(snapshot, TaskArgs)
            args.clear()

            def replay(orch, _args, config):
                config.output_prefix = str(tmp_path)
                if worker_count == 1:
                    task = orch.submit_next_level(handle, snapshot, config, worker=targets[0])
                else:
                    task = orch.submit_next_level_group(handle, [snapshot] * worker_count, config, workers=targets)
                for add_dependency in (args.add_dep, args.add_dep_wait):
                    args.clear()
                    add_dependency(task)
                    assert args.snapshot_for_replay() is None

            replay_entry = worker.register(replay, kind="orch")
            for run_count in (1, 2):
                worker.run(replay_entry)
                assert output.read_bytes() == b"*" * (worker_count * run_count)
        finally:
            worker.close()

    def test_task_handle_is_opaque_and_dependency_methods_require_one(self):
        with pytest.raises(TypeError):
            TaskHandle()

        args = TaskArgs()
        for method_name in ("add_dep", "add_dep_wait"):
            method = getattr(args, method_name)
            with pytest.raises(ValueError, match="at least one"):
                method()
            with pytest.raises(TypeError):
                method(object())

    def test_mixed_with_tags(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0x1, (2,), DataType.INT32), TensorArgType.INPUT)
        args.add_tensor(_dev_ref(0x2, (3,), DataType.FLOAT16), TensorArgType.OUTPUT)
        args.add_scalar(99)
        args.add_scalar(100)
        assert args.tensor_count() == 2
        assert args.scalar_count() == 2
        assert len(args) == 4
        assert _ref_addr(args.tensor(0)) == 0x1
        assert _ref_addr(args.tensor(1)) == 0x2
        assert args.scalar(0) == 99
        assert args.scalar(1) == 100

    def test_tensor_before_scalar_enforced(self):
        args = TaskArgs()
        args.add_scalar(42)
        with pytest.raises(RuntimeError):
            args.add_tensor(_dev_ref(0x1, (2,), DataType.INT32))

    def test_ref_access(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0xA, (4,), DataType.FLOAT32))
        args.add_tensor(_dev_ref(0xB, (8,), DataType.INT32))
        assert _ref_addr(args.tensor(0)) == 0xA
        assert _ref_addr(args.tensor(1)) == 0xB
        assert tuple(args.tensor(0).shapes) == (4,)
        assert tuple(args.tensor(1).shapes) == (8,)

    def test_scalar_access(self):
        args = TaskArgs()
        args.add_scalar(111)
        args.add_scalar(222)
        assert args.scalar(0) == 111
        assert args.scalar(1) == 222

    def test_tensor_out_of_range(self):
        args = TaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.tensor(0)

    def test_scalar_out_of_range(self):
        args = TaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.scalar(0)

    def test_tag_out_of_range(self):
        args = TaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.tag(0)

    def test_set_tag_out_of_range(self):
        args = TaskArgs()
        with pytest.raises((IndexError, RuntimeError)):
            args.set_tag(0, TensorArgType.INPUT)

    def test_clear(self):
        args = TaskArgs()
        args.add_tensor(_dev_ref(0x100, (1,), DataType.INT8), TensorArgType.OUTPUT)
        args.add_scalar(42)
        args.clear()
        assert len(args) == 0
        assert args.tensor_count() == 0
        assert args.scalar_count() == 0

    def test_no_capacity_limit_tensors(self):
        """TaskArgs is vector-backed — no per-class capacity limit on refs."""
        args = TaskArgs()
        for i in range(20):
            args.add_tensor(_dev_ref(i + 1, (1,), DataType.INT8))
        assert args.tensor_count() == 20

    def test_no_capacity_limit_scalars(self):
        args = TaskArgs()
        for i in range(200):
            args.add_scalar(i)
        assert args.scalar_count() == 200


class TestProvenanceTable:
    """The dispatch-path device-allocation table.

    `Worker._child_prov_check_dispatch_locked` turns the reported failure into the ValueError a
    caller sees; these cover what the table itself decides.
    """

    @staticmethod
    def _registered(table, addr=0x1000, owner_worker_id=0):
        buffer = wrap_device_malloc(addr, 64, mint_owner_instance_id(), next(_REF_BID), "L3")
        table.insert(buffer.to_descriptor(), owner_worker_id)
        return buffer

    def test_a_live_allocation_on_its_own_worker_passes(self):
        table = ProvenanceTable()
        buffer = self._registered(table, owner_worker_id=2)
        args = TaskArgs()
        args.add_tensor(buffer.tensor((16,), int(DataType.FLOAT32.value)))

        assert table.check_dispatch(args, 2) is None

    def test_an_allocation_on_another_worker_is_not_live_here(self):
        table = ProvenanceTable()
        buffer = self._registered(table, owner_worker_id=0)
        args = TaskArgs()
        args.add_tensor(buffer.tensor((16,), int(DataType.FLOAT32.value)))

        assert table.check_dispatch(args, 1) == (0, PROV_NOT_LIVE)

    def test_an_unregistered_identity_is_not_live(self):
        table = ProvenanceTable()
        stray = wrap_device_malloc(0x2000, 64, mint_owner_instance_id(), next(_REF_BID), "L3")
        args = TaskArgs()
        args.add_tensor(stray.tensor((16,), int(DataType.FLOAT32.value)))

        assert table.check_dispatch(args, 0) == (0, PROV_NOT_LIVE)

    def test_a_same_identity_descriptor_that_changed_is_rejected(self):
        table = ProvenanceTable()
        buffer = self._registered(table)
        # The identity still resolves; the extent reaching native does not match the registered one.
        buffer.nbytes = 32
        args = TaskArgs()
        args.add_tensor(buffer.tensor((8,), int(DataType.FLOAT32.value)))

        assert table.check_dispatch(args, 0) == (0, PROV_DESCRIPTOR_MISMATCH)

    def test_the_first_failing_argument_is_the_one_reported(self):
        table = ProvenanceTable()
        good = self._registered(table)
        stray = wrap_device_malloc(0x3000, 64, mint_owner_instance_id(), next(_REF_BID), "L3")
        args = TaskArgs()
        args.add_tensor(good.tensor((16,), int(DataType.FLOAT32.value)))
        args.add_tensor(_fork_ref(0x4000, (4,), DataType.INT32))
        args.add_tensor(stray.tensor((16,), int(DataType.FLOAT32.value)))

        assert table.check_dispatch(args, 0) == (2, PROV_NOT_LIVE)

    def test_host_backed_args_name_nothing_the_table_holds(self):
        table = ProvenanceTable()
        args = TaskArgs()
        args.add_tensor(_fork_ref(0x5000, (4,), DataType.INT32))

        assert table.check_dispatch(args, 0) is None

    def test_group_identities_returns_all_distinct_backings_on_each_call(self):
        table = ProvenanceTable()
        first = self._registered(table)
        second = self._registered(table, 0x2000)
        members = [TaskArgs(), TaskArgs()]
        for member in members:
            member.add_tensor(first.tensor((16,), DataType.FLOAT32))
        original = table.group_identities(members)
        members[1].add_tensor(second.tensor((16,), DataType.FLOAT32))
        assert table.group_identities(members) == {first.identity, second.identity}
        assert isinstance(original, frozenset)
        assert original == {first.identity}

    def test_erase_revokes_and_clear_empties(self):
        table = ProvenanceTable()
        buffer = self._registered(table)
        args = TaskArgs()
        args.add_tensor(buffer.tensor((16,), int(DataType.FLOAT32.value)))
        assert buffer.identity in table
        assert len(table) == 1

        table.erase(buffer.identity)
        assert buffer.identity not in table
        assert table.check_dispatch(args, 0) == (0, PROV_NOT_LIVE)

        table.erase(buffer.identity)  # revoking twice is not an error
        self._registered(table)
        table.clear()
        assert len(table) == 0


class TestRemoteTaskArgsSidecar:
    def test_remote_task_args_is_not_public_api(self):
        assert not hasattr(task_interface_module, "RemoteTaskArgs")
        assert "RemoteTaskArgs" not in task_interface_module.__all__

    @pytest.mark.parametrize(
        ("request_transfer", "expected"),
        [
            (None, TensorTransfer.H2D),
            (TensorTransfer.H2D, TensorTransfer.H2D),
            (TensorTransfer.NONE, TensorTransfer.NONE),
        ],
    )
    def test_remote_buffer_ref_uses_whole_backing_and_sidecar_view(self, request_transfer, expected):
        handle = RemoteBufferHandle._from_remote_allocation(
            worker_id=3,
            buffer_id=11,
            generation=2,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=64,
            remote_addr=0xCAFE,
            rkey_or_token=0xBEEF,
        )
        ref = RemoteTensorRef(handle=handle, offset=8, shape=(4,), dtype=DataType.UINT8)

        args = TaskArgs()
        args.add_tensor(ref, TensorArgType.OUTPUT, transfer=request_transfer)
        args.add_scalar(9)

        assert args.tensor_count() == 1
        # An arg destined for a remote worker carries a REMOTE_SIDECAR placeholder ref (no local backing).
        assert args.tensor(0).buffer.backend_kind == BackendKind.REMOTE_SIDECAR
        assert args.tensor(0).buffer.address_space == AddressSpace.HOST
        assert args.transfer(0) == expected
        assert args.snapshot_for_replay() is None
        assert args.tensor(0).buffer.nbytes == 64
        assert args.tensor(0).byte_offset == 8
        assert args.tag(0) == TensorArgType.OUTPUT
        assert args.scalar(0) == 9

        sidecar = _remote_sidecar_for(args)
        assert sidecar is not None
        assert len(sidecar.tensors) == 1
        assert sidecar.tensors[0] is not None
        assert sidecar.tensors[0].present
        desc = sidecar.tensors[0].desc
        assert desc.address_space == RemoteAddressSpace.REMOTE_DEVICE
        assert desc.owner_worker_id == 3
        assert desc.buffer_id == 11
        assert desc.generation == 2
        assert desc.offset == 8
        assert desc.nbytes == 4
        assert desc.remote_addr == 0xCAFE
        assert desc.rkey_or_token == 0xBEEF

    def test_local_tensor_after_remote_ref_keeps_sidecar_indices_aligned(self):
        # A sidecar list is indexed by tensor position, so a local arg added after a remote one
        # occupies a slot of its own. Without it, the trailing remote ref would be read as the
        # descriptor for the local arg.
        handle = RemoteBufferHandle._from_remote_allocation(
            worker_id=3,
            buffer_id=11,
            generation=2,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=64,
            remote_addr=0xCAFE,
            rkey_or_token=0xBEEF,
        )

        args = TaskArgs()
        args.add_tensor(_dev_ref(0x1000, (4,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(RemoteTensorRef(handle=handle, shape=(4,), dtype=DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(_dev_ref(0x2000, (4,), DataType.UINT8), TensorArgType.INPUT)

        sidecar = _remote_sidecar_for(args)
        assert sidecar is not None
        assert len(sidecar.tensors) == args.tensor_count() == 3
        assert sidecar.tensors[0] is None
        assert sidecar.tensors[1] is not None and sidecar.tensors[1].present
        assert sidecar.tensors[2] is None

    def test_remote_sidecar_storage_is_bound_to_task_args_lifetime(self):
        gc.collect()
        before_count = len(task_interface_module._REMOTE_TASK_ARGS_STORAGE)  # noqa: SLF001

        def make_remote_args_ref():
            handle = RemoteBufferHandle._from_remote_allocation(
                worker_id=3,
                buffer_id=11,
                generation=2,
                address_space=RemoteAddressSpace.REMOTE_DEVICE,
                nbytes=64,
            )
            args = TaskArgs()
            args.add_tensor(RemoteTensorRef(handle=handle, shape=(4,), dtype=DataType.UINT8))
            assert args in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001
            assert _remote_sidecar_for(args) is not None
            return weakref.ref(args)

        ref = make_remote_args_ref()
        for _ in range(3):
            gc.collect()

        assert ref() is None
        assert len(task_interface_module._REMOTE_TASK_ARGS_STORAGE) == before_count  # noqa: SLF001

    def test_remote_buffer_handle_is_opaque_to_public_constructor(self):
        with pytest.raises(TypeError, match="Worker.remote_malloc"):
            RemoteBufferHandle(
                worker_id=3,
                buffer_id=11,
                generation=2,
                address_space=RemoteAddressSpace.REMOTE_DEVICE,
                nbytes=64,
                remote_addr=0xCAFE,
                rkey_or_token=0xBEEF,
            )
        with pytest.raises(TypeError, match="Worker.remote_malloc"):
            RemoteBufferHandle(
                worker_id=0,
                buffer_id=0,
                generation=0,
                address_space=RemoteAddressSpace.HOST_INLINE,
                nbytes=4,
            )

        handle = RemoteBufferHandle._from_remote_allocation(
            worker_id=3,
            buffer_id=11,
            generation=2,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=64,
            remote_addr=0xCAFE,
            rkey_or_token=0xBEEF,
        )
        assert handle.worker_id == 3
        assert handle.nbytes == 64
        assert not handle.released
        assert not hasattr(handle, "rkey_or_token")

    def test_host_inline_ref_uses_inline_payload_arena(self):
        args = TaskArgs()
        args.add_tensor(
            RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8),
            TensorArgType.INPUT,
        )

        sidecar = _remote_sidecar_for(args)
        assert sidecar is not None
        assert sidecar.inline_payload == b"abcd"
        assert sidecar.tensors[0] is not None
        desc = sidecar.tensors[0].desc
        assert desc.address_space == RemoteAddressSpace.HOST_INLINE
        assert desc.inline_payload_offset == 0
        assert desc.inline_payload_len == 4
        assert desc.buffer_id == 0
        assert desc.generation == 0

    def test_host_inline_ref_rejects_payload_shape_mismatch(self):
        with pytest.raises(ValueError, match="HOST_INLINE payload length"):
            RemoteTensorRef.host_inline(b"abcd", shape=(2,), dtype=DataType.UINT8)

    def test_remote_ref_rejects_out_of_bounds_range(self):
        handle = RemoteBufferHandle._from_remote_allocation(
            worker_id=1,
            buffer_id=2,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=4,
        )
        with pytest.raises(ValueError, match="exceeds"):
            RemoteTensorRef(handle=handle, offset=2, shape=(4,), dtype=DataType.UINT8)

    def test_remote_ref_explicit_nbytes_must_cover_tensor_view(self):
        handle = RemoteBufferHandle._from_remote_allocation(
            worker_id=1,
            buffer_id=2,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
        )
        with pytest.raises(ValueError, match="nbytes is smaller than the tensor view"):
            RemoteTensorRef(handle, offset=4, shape=(2,), dtype=DataType.FLOAT32, nbytes=7)

        ref = RemoteTensorRef(handle, offset=4, shape=(2,), dtype=DataType.FLOAT32, nbytes=12)
        assert ref.nbytes == 12

    def test_imported_views_use_owner_coordinates_and_validate_both_origins(self):
        def window(offset):
            return RemoteBufferHandle._from_imported_mapping(
                worker_id=1,
                owner_worker_id=0,
                buffer_id=2,
                generation=1,
                import_id=offset + 1,
                address_space=RemoteAddressSpace.REMOTE_WINDOW,
                nbytes=16,
                offset=offset,
                access_flags=3,
            )

        with pytest.raises(ValueError, match="smaller"):
            RemoteTensorRef(window(0), shape=(2,), dtype=DataType.FLOAT32, nbytes=4)
        with pytest.raises(ValueError, match="align"):
            RemoteTensorRef(window(2), shape=(1,), dtype=DataType.FLOAT32)
        with pytest.raises(ValueError, match="align"):
            RemoteTensorRef(window(2), offset=2, shape=(1,), dtype=DataType.FLOAT32)

        args = TaskArgs()
        for origin, offset in ((0, 8), (8, 0), (16, 0)):
            ref = RemoteTensorRef(window(origin), offset=offset, shape=(1,), dtype=DataType.FLOAT32, nbytes=8)
            args.add_tensor(ref, TensorArgType.OUTPUT_EXISTING)
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity == args.tensor(2).buffer.identity
        assert [args.tensor(i).byte_offset for i in range(3)] == [8, 8, 16]

    def test_task_args_add_tensor_local_remote_mixed_transfer_and_error_hygiene(self):
        import simpler.task_interface as task_interface_module
        from simpler.buffer import wrap_fork_inherited

        host_buf = wrap_fork_inherited(0x2000, 64, mint_owner_instance_id(), 2)
        host_tensor = host_buf.tensor((4,), DataType.UINT8)
        dev_tensor = _dev_ref(0x1000, (4,), DataType.UINT8)
        inline_ref = RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8)

        args = TaskArgs()
        args.add_tensor(host_tensor, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        args.add_tensor(tensor=host_tensor, tag=TensorArgType.INPUT, transfer=TensorTransfer.H2D)
        args.add_tensor(inline_ref, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        args.add_tensor(tensor=inline_ref, tag=TensorArgType.INPUT, transfer=TensorTransfer.H2D)
        assert args.tensor_count() == 4
        assert args.transfer(0) == TensorTransfer.NONE
        assert args.transfer(1) == TensorTransfer.H2D
        assert args.transfer(2) == TensorTransfer.NONE
        assert args.transfer(3) == TensorTransfer.H2D
        sidecar = task_interface_module._remote_sidecar_for(args)  # noqa: SLF001
        assert sidecar is not None
        assert sidecar.tensors[0] is None
        assert sidecar.tensors[1] is None
        assert sidecar.tensors[2] is not None and sidecar.tensors[2].present
        assert sidecar.tensors[3] is not None and sidecar.tensors[3].present

        with pytest.raises((TypeError, RuntimeError)):
            args.add_tensor(host_tensor, TensorArgType.INPUT, transfer="invalid")  # type: ignore[arg-type]
        with pytest.raises((TypeError, RuntimeError)):
            args.add_tensor(inline_ref, TensorArgType.INPUT, transfer="invalid")  # type: ignore[arg-type]

        # Rejected transfer or invalid tag on a clean TaskArgs must not leave a stale sidecar entry.
        args_bad_transfer = TaskArgs()
        args_bad_transfer.add_tensor(dev_tensor, TensorArgType.INPUT)
        with pytest.raises((ValueError, RuntimeError)):
            args_bad_transfer.add_tensor(inline_ref, TensorArgType.INPUT, transfer=TensorTransfer.D2H)
        assert args_bad_transfer.tensor_count() == 1
        assert args_bad_transfer not in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001
        snap = args_bad_transfer.snapshot_for_replay()
        assert snap is not None and snap.tensor_count() == 1

        args_bad_tag = TaskArgs()
        with pytest.raises(TypeError):
            args_bad_tag.add_tensor(inline_ref, "bad_tag")  # type: ignore[arg-type]
        assert args_bad_tag not in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001
        assert args_bad_tag.tensor_count() == 0

        # A resident allocation has no shared Host FD for MAP. Rejected arguments
        # must leave neither placeholders nor stale sidecar storage behind.
        owner = RemoteBufferHandle._from_remote_allocation(  # noqa: SLF001
            worker_id=3,
            buffer_id=19,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_DEVICE,
            nbytes=16,
            remote_addr=0xCAFE,
            rkey_or_token=0xBEEF,
        )
        resident = RemoteTensorRef(handle=owner, offset=0, shape=(4,), dtype=DataType.UINT8)
        args_bad_map = TaskArgs()
        with pytest.raises(ValueError, match="MAP"):
            args_bad_map.add_tensor(resident, TensorArgType.INPUT, transfer=TensorTransfer.MAP)
        assert args_bad_map.tensor_count() == 0
        assert args_bad_map not in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001

        oob_ref = RemoteTensorRef(handle=owner, offset=0, shape=(4,), dtype=DataType.UINT8)
        object.__setattr__(oob_ref, "offset", 16)
        args_oob = TaskArgs()
        with pytest.raises(ValueError):
            args_oob.add_tensor(oob_ref, TensorArgType.INPUT)
        assert args_oob.tensor_count() == 0
        assert args_oob not in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001

        args_after_scalar = TaskArgs()
        args_after_scalar.add_scalar(7)
        with pytest.raises((ValueError, RuntimeError)):
            args_after_scalar.add_tensor(inline_ref, TensorArgType.INPUT)
        assert args_after_scalar.tensor_count() == 0
        assert args_after_scalar not in task_interface_module._REMOTE_TASK_ARGS_STORAGE  # noqa: SLF001

    def test_task_args_subclass_remote_add_tensor_called_once_without_reentry(self):
        import simpler.task_interface as task_interface_module

        local0 = _dev_ref(0x1000, (4,), DataType.UINT8)
        local2 = _dev_ref(0x2000, (4,), DataType.UINT8)
        remote1 = RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8)
        remote3 = RemoteTensorRef.host_inline(b"efgh", shape=(4,), dtype=DataType.UINT8)

        class _CountingTaskArgs(TaskArgs):
            def __init__(self):
                super().__init__()
                self.calls = []

            def add_tensor(self, tensor, tag=TensorArgType.INPUT, *, transfer=None):
                self.calls.append((tensor, tag, transfer))
                return super().add_tensor(tensor, tag, transfer=transfer)

        sub = _CountingTaskArgs()
        sub.add_tensor(local0, TensorArgType.INPUT)
        sub.add_tensor(remote1, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        sub.add_tensor(local2, TensorArgType.OUTPUT_EXISTING)
        sub.add_tensor(remote3, TensorArgType.INPUT, transfer=TensorTransfer.H2D)

        assert len(sub.calls) == 4
        assert sub.calls[0] == (local0, TensorArgType.INPUT, None)
        assert sub.calls[1] == (remote1, TensorArgType.INPUT, TensorTransfer.NONE)
        assert sub.calls[2] == (local2, TensorArgType.OUTPUT_EXISTING, None)
        assert sub.calls[3] == (remote3, TensorArgType.INPUT, TensorTransfer.H2D)
        assert sub.tensor_count() == 4
        assert sub.transfer(0) == TensorTransfer.NONE
        assert sub.transfer(1) == TensorTransfer.NONE
        assert sub.transfer(2) == TensorTransfer.NONE
        assert sub.transfer(3) == TensorTransfer.H2D
        sidecar = task_interface_module._remote_sidecar_for(sub)  # noqa: SLF001
        assert sidecar is not None
        assert len(sidecar.tensors) == 4
        assert sidecar.tensors[0] is None
        assert sidecar.tensors[1] is not None and sidecar.tensors[1].present
        assert sidecar.tensors[2] is None
        assert sidecar.tensors[3] is not None and sidecar.tensors[3].present
        assert sidecar.inline_payload == b"abcdefgh"

        # A subclass that rejects raw Tensor arguments must still accept RemoteTensorRef cleanly.
        class _RemoteOnlyTaskArgs(TaskArgs):
            def __init__(self):
                super().__init__()
                self.count = 0

            def add_tensor(self, tensor, tag=TensorArgType.INPUT, *, transfer=None):
                assert isinstance(tensor, RemoteTensorRef), f"re-entered with {type(tensor).__name__}"
                self.count += 1
                return super().add_tensor(tensor, tag, transfer=transfer)

        remote_only = _RemoteOnlyTaskArgs()
        remote_only.add_tensor(remote1, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        assert remote_only.count == 1
        assert remote_only.tensor_count() == 1
        assert remote_only.transfer(0) == TensorTransfer.NONE
        with pytest.raises((ValueError, RuntimeError)):
            remote_only.add_tensor(remote3, TensorArgType.INPUT, transfer=TensorTransfer.D2H)
        assert remote_only.count == 2
        assert remote_only.tensor_count() == 1

        # Overriding tensor_count() on a TaskArgs subclass must not misalign remote sidecars.
        class _LyingCountTaskArgs(TaskArgs):
            def tensor_count(self) -> int:
                return 999

        lying = _LyingCountTaskArgs()
        lying.add_tensor(local0, TensorArgType.INPUT)
        lying.add_tensor(remote1, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        assert TaskArgs.tensor_count(lying) == 2
        raw_storage = task_interface_module._REMOTE_TASK_ARGS_STORAGE[lying]  # noqa: SLF001
        assert len(raw_storage.sidecars) == 2
        assert raw_storage.sidecars[0] is None
        assert raw_storage.sidecars[1] is not None and raw_storage.sidecars[1].present
        lying_sc = task_interface_module._remote_sidecar_for(lying)  # noqa: SLF001
        assert lying_sc is not None
        assert len(lying_sc.tensors) == TaskArgs.tensor_count(lying) == 2
        assert lying_sc.tensors[0] is None
        assert lying_sc.tensors[1] is not None and lying_sc.tensors[1].present
        task_interface_module._validate_remote_sidecar_access(lying, lying_sc)  # noqa: SLF001

        # Unhashable TaskArgs subclasses (explicit __hash__ = None or overriding __eq__ without __hash__)
        # must fail before mutating the native argument list on both empty and populated instances.
        class _NoHashTaskArgs(TaskArgs):
            __hash__ = None  # type: ignore[assignment]

        class _EqOnlyTaskArgs(TaskArgs):  # noqa: PLW1641
            def __eq__(self, other: object) -> bool:
                return self is other

        for cls in (_NoHashTaskArgs, _EqOnlyTaskArgs):
            empty_unhashable = cls()
            with pytest.raises(TypeError):
                empty_unhashable.add_tensor(remote1)
            assert TaskArgs.tensor_count(empty_unhashable) == 0

            populated_unhashable = cls()
            populated_unhashable.add_tensor(local0, TensorArgType.INPUT)
            with pytest.raises(TypeError):
                populated_unhashable.add_tensor(remote1)
            assert TaskArgs.tensor_count(populated_unhashable) == 1
            assert populated_unhashable.tensor(0) == local0

        # A failed remote append on a TaskArgs that already holds a remote ref must keep prior state intact.
        args_existing_remote = TaskArgs()
        args_existing_remote.add_tensor(remote1, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
        with pytest.raises((ValueError, RuntimeError)):
            args_existing_remote.add_tensor(remote3, TensorArgType.INPUT, transfer=TensorTransfer.D2H)
        assert args_existing_remote.tensor_count() == 1
        existing_sc = task_interface_module._remote_sidecar_for(args_existing_remote)  # noqa: SLF001
        assert existing_sc is not None
        assert len(existing_sc.tensors) == 1
        assert existing_sc.inline_payload == b"abcd"

    def test_register_remote_add_tensor_hook_edge_cases_and_reload_preserves_bindings(self):
        import gc
        import subprocess

        import simpler.task_interface as task_interface_module
        from _task_interface import _register_remote_add_tensor_hook

        local_tensor = _dev_ref(0x1000, (4,), DataType.UINT8)
        inline_ref = RemoteTensorRef.host_inline(b"abcd", shape=(4,), dtype=DataType.UINT8)

        with pytest.raises(TypeError, match="TaskArgs instance"):
            TaskArgs.add_tensor(123, local_tensor)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            TaskArgs.add_tensor(None, local_tensor)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="callable or None"):
            _register_remote_add_tensor_hook(123)

        try:
            _register_remote_add_tensor_hook(None)
            args = TaskArgs()
            args.add_tensor(local_tensor, TensorArgType.INPUT)
            assert args.tensor_count() == 1
            with pytest.raises(TypeError, match="requires a Tensor"):
                args.add_tensor(inline_ref)
            with pytest.raises(TypeError, match="requires a Tensor"):
                args.add_tensor(None)

            def _ephemeral_hook(*_args):
                raise AssertionError("collected hook must not run")

            _register_remote_add_tensor_hook(_ephemeral_hook)
            del _ephemeral_hook
            gc.collect()
            with pytest.raises(TypeError, match="requires a Tensor"):
                args.add_tensor(inline_ref)
        finally:
            _register_remote_add_tensor_hook(task_interface_module._task_args_add_remote_tensor)  # noqa: SLF001

        reload_script = "\n".join(
            [
                "import gc, importlib",
                "import simpler.buffer as buf",
                "import simpler.task_interface as ti",
                "from simpler.callable_identity import CallableHandle",
                "from _task_interface import _register_remote_add_tensor_hook",
                "orig_remote_tbl = ti._REMOTE_TASK_ARGS_STORAGE",
                "orig_callable_tbl = ti._CALLABLE_ARGUMENTS",
                "orig_lock = ti._REMOTE_TASK_ARGS_STORAGE_LOCK",
                "assert len(orig_remote_tbl) == 0 and len(orig_callable_tbl) == 0",
                "ti = importlib.reload(ti)",
                "assert ti._REMOTE_TASK_ARGS_STORAGE is orig_remote_tbl",
                "assert ti._CALLABLE_ARGUMENTS is orig_callable_tbl",
                "assert ti._REMOTE_TASK_ARGS_STORAGE_LOCK is orig_lock",
                "local_buf = buf.wrap_device_malloc(0x1000, 64, buf.mint_owner_instance_id(), 1, 'L2')",
                "local_tensor = local_buf.tensor((4,), ti.DataType.UINT8)",
                "domain = ti.CommDomainHandle(",
                "    name='d',",
                "    workers=(0,),",
                "    members=(",
                "        ti.GlobalDomainMember(",
                "            node_worker_id=0, local_worker_id=0, global_device_rank=0, domain_rank=0",
                "        ),",
                "    ),",
                "    contexts={0: ti.ChipDomainContext(",
                "        name='d', domain_rank=0, domain_size=1, device_ctx=100,",
                "        local_window_base=0, actual_window_size=64, buffers={},",
                "    )},",
                "    ref=ti.CommDomainRef(buf.mint_owner_instance_id(), 1, 1),",
                "    _release_fn=None,",
                ")",
                "prog_handle = CallableHandle('sha256:' + 'a' * 64, 'PYTHON_SERIALIZED', 'LOCAL_PYTHON')",
                "pre_domain = ti.TaskArgs()",
                "pre_domain.add_domain_context(domain, 0)",
                "pre_handle = ti.TaskArgs()",
                "pre_handle.add_handle(prog_handle)",
                "pre_remote = ti.TaskArgs()",
                "pre_remote.add_tensor(ti.RemoteTensorRef.host_inline(b'wxyz', shape=(4,), dtype=ti.DataType.UINT8))",
                "ephemeral = ti.TaskArgs()",
                "ephemeral.add_domain_context(domain, 0)",
                "ephemeral.add_handle(prog_handle)",
                "_register_remote_add_tensor_hook(None)",
                "for _ in range(3):",
                "    ti = importlib.reload(ti)",
                "    assert pre_domain.snapshot_for_replay() is None",
                "    dom_sc = ti._remote_sidecar_for(pre_domain)",
                "    assert dom_sc is not None and len(dom_sc.domain_contexts) == 1",
                "    assert pre_handle.snapshot_for_replay() is None",
                "    assert pre_handle.handle(0) is prog_handle",
                "    assert pre_remote.snapshot_for_replay() is None",
                "    rem_sc = ti._remote_sidecar_for(pre_remote)",
                "    assert rem_sc is not None and rem_sc.inline_payload == b'wxyz'",
                "    local_args = ti.TaskArgs()",
                "    local_args.add_tensor(local_tensor, ti.TensorArgType.INPUT)",
                "    snap = local_args.snapshot_for_replay()",
                "    assert snap is not None and snap.tensor_count() == 1 and snap.tensor(0) == local_tensor",
                "    remote_args = ti.TaskArgs()",
                "    ref = ti.RemoteTensorRef.host_inline(b'abcd', shape=(4,), dtype=ti.DataType.UINT8)",
                "    remote_args.add_tensor(ref, ti.TensorArgType.INPUT)",
                "    assert remote_args.tensor_count() == 1",
                "    assert ti._remote_sidecar_for(remote_args) is not None",
                "    assert remote_args.snapshot_for_replay() is None",
                "    remote_args.clear()",
                "    assert remote_args.tensor_count() == 0",
                "    assert ti._remote_sidecar_for(remote_args) is None",
                "    remote_args.add_tensor(local_tensor, ti.TensorArgType.INPUT)",
                "    reused = remote_args.snapshot_for_replay()",
                "    assert reused is not None and reused.tensor_count() == 1 and reused.tensor(0) == local_tensor",
                "for obj in (pre_domain, pre_handle, pre_remote):",
                "    obj.clear()",
                "    obj.add_tensor(local_tensor, ti.TensorArgType.INPUT)",
                "    s = obj.snapshot_for_replay()",
                "    assert s is not None and s.tensor_count() == 1",
                "del ephemeral",
                "gc.collect()",
                "assert len(ti._REMOTE_TASK_ARGS_STORAGE) == 0",
                "assert len(ti._CALLABLE_ARGUMENTS) == 0",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", reload_script],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""

    def test_remote_buffer_export_is_opaque_to_public_constructor_and_repr(self):
        with pytest.raises(TypeError, match="Worker.remote_export"):
            RemoteBufferExport(
                owner_worker_id=0,
                buffer_id=1,
                generation=1,
                address_space=RemoteAddressSpace.REMOTE_WINDOW,
                offset=0,
                nbytes=4,
                export_id=1,
                remote_addr=0xCAFE,
                rkey_or_token=0xBEEF,
                ub_ldst_va=0,
                access_flags=3,
                transport_profile="sim",
                transport_descriptor=b"psm_secret",
            )

        exported = RemoteBufferExport._from_remote_export(
            owner_worker_id=0,
            buffer_id=1,
            generation=1,
            address_space=RemoteAddressSpace.REMOTE_WINDOW,
            offset=0,
            nbytes=4,
            export_id=1,
            remote_addr=0xCAFE,
            rkey_or_token=0xBEEF,
            ub_ldst_va=0,
            access_flags=3,
            transport_profile="sim",
            transport_descriptor=b"psm_secret",
        )
        assert exported.owner_worker_id == 0
        assert exported.nbytes == 4
        assert not hasattr(exported, "remote_addr")
        assert not hasattr(exported, "rkey_or_token")
        assert not hasattr(exported, "ub_ldst_va")
        assert not hasattr(exported, "transport_descriptor")
        assert "psm_secret" not in repr(exported)
        assert "0xCAFE" not in repr(exported)


class TestRemoteL3SessionTaskArgsMaterialization:
    def test_mpi_host_pin_preserves_view_grant_and_rejects_partial_mapping(self):
        host = create_host_shared_buffer(64, mint_owner_instance_id(), 9, access=AccessMode.READ)
        try:
            tensor = host.tensor((3,), DataType.INT32, strides=(2,), byte_offset=8)
            with host._pin_host_mapping() as pin:
                identity = CanonicalIdentity(mint_owner_instance_id(), 12, 3)
                bound = tensor._with_mpi_host_pin(pin, identity)
                assert bound.buffer.identity == identity and tensor.buffer.identity == host.identity
                assert bound.buffer.backend_kind == BackendKind.FORK_SHM
                assert bound.buffer.access == AccessMode.READ and bound.buffer.nbytes == 64
                assert bound.byte_offset == 8 and bound.strides == (2,) and bound.shapes == (3,)
                assert int.from_bytes(bound.buffer.body, "little") == ctypes.addressof(ctypes.c_char.from_buffer(pin))
                with pytest.raises(ValueError, match="complete writable mapping"):
                    tensor._with_mpi_host_pin(pin[1:], identity)
                with pytest.raises(ValueError, match="complete writable mapping"):
                    tensor._with_mpi_host_pin(pin.toreadonly(), identity)
                with pytest.raises(ValueError, match="memoryview"):
                    tensor._with_mpi_host_pin(bytearray(64), identity)
                with pytest.raises(ValueError, match="shared backing"):
                    bound._with_mpi_host_pin(pin, identity)
        finally:
            host.close()

    @pytest.mark.skipif(sys.platform != "linux", reason="Host memfd mapping")
    @pytest.mark.parametrize("transfer", [TensorTransfer.H2D, TensorTransfer.MAP])
    def test_forwarded_host_loan_pins_storage_and_rejects_stale_args(self, transfer, monkeypatch):
        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage, _materialize_task_args
        from simpler.worker import _RunResources

        worker = Worker(WorkerSpec(3))
        monkeypatch.setattr(worker, "create_buffer", lambda n: worker._new_mpi_host_buffer(n, AccessMode.READWRITE))
        assert _HostStage(worker, False, forward=True).pool is None
        monkeypatch.setattr(worker, "_mpi_host_links", {0: object()})
        stage = _HostStage(worker, False, forward=True)
        pool = stage.pool
        assert pool is not None

        def receive(data):
            flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INPUT.value << 4) | (TensorTransfer.H2D.value << 2)
            desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 16, 0, 0, 0, 0, 16, flags)
            payload = wire.RemoteTaskArgsWire(
                (_remote_arg_tensor((16,), nbytes=16),), (wire.RemoteTensorSidecar(True, desc),), (), data
            )
            _, (loan,) = _materialize_task_args(
                payload, {}, 0, mint_inline_buffer=worker.create_buffer, stage=stage, forward_mapped_host=True
            )
            assert ctypes.string_at(loan.base, 16) == data
            return loan

        run = _RunResources()
        worker._building_run_resources = run
        try:
            first = receive(b"a" * 16)
            with worker._host_view_storage(first.to_descriptor()) as data:
                assert bytes(data) == b"a" * 16
            args = TaskArgs()
            args.add_tensor(first.tensor((4,), DataType.UINT8, byte_offset=4), TensorArgType.INPUT, transfer=transfer)
            original = worker._bind_mpi_host_buffers(args).tensor(0)
            with pytest.raises(BufferError, match="live CPU exports"):
                pool.release(first, reuse=True)
            assert not pool.idle
            run.release_mpi_host_backings()
            pool.release(first, reuse=True)
            second = receive(b"b" * 16)
            assert first.closed and first.identity != second.identity
            with pytest.raises(ValueError, match="live Host"):
                worker._host_view_storage(args.tensor(0).buffer)
            with worker._host_view_storage(second.to_descriptor()) as data:
                assert bytes(data) == b"b" * 16
            with pytest.raises(ValueError, match="live Buffer"):
                worker._bind_mpi_host_buffers(args)
            fresh = TaskArgs()
            fresh.add_tensor(second.tensor((4,), DataType.UINT8, byte_offset=4), TensorArgType.INPUT, transfer=transfer)
            rebound = worker._bind_mpi_host_buffers(fresh).tensor(0)
            assert original.buffer.identity == rebound.buffer.identity
            assert rebound.byte_offset == 4
            run.release_mpi_host_backings()
            pool.release(second)
            assert not pool.idle and not worker._mpi_host_loans and not worker._buffers
        finally:
            run.release_mpi_host_backings()
            worker._building_run_resources = None
            worker._release_all_buffers()

    @pytest.mark.skipif(sys.platform != "linux", reason="Host memfd mapping")
    @pytest.mark.parametrize(("limit", "value"), [("_MAX_SLOTS", 1), ("_MAX_BYTES", 4)])
    def test_forwarded_host_stage_reuses_only_after_readback_and_resets_output(self, monkeypatch, limit, value):
        from simpler.remote_l3_protocol import ControlName
        from simpler.remote_l3_session import _HostStage

        worker = Worker(WorkerSpec(3))
        monkeypatch.setattr(worker, "create_buffer", lambda n: worker._new_mpi_host_buffer(n, AccessMode.READWRITE))
        monkeypatch.setattr(worker, "_mpi_host_links", {0: object()})
        stage = _HostStage(worker, False, forward=True)
        pool = stage.pool
        assert pool is not None
        monkeypatch.setattr(pool, limit, value)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(ctypes, "memset", lambda *args: pytest.fail("zeroing a new mapping"))
                stage.control(ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQIIQI", 1, 2, 0, 4, 2, 1, 4, 2))
            first = stage.views[0].backing
            ctypes.memmove(first.base, b"abcd", 4)
            stage.complete = True
            extra = stage.views[1].backing
            assert extra.base != first.base and not pool.idle
            assert stage.control(ControlName.READ_HOST_STAGE, struct.pack("<QIQI", 1, 0, 0, 4)) == b"abcd"
            stage.control(ControlName.CLOSE_HOST_STAGE, struct.pack("<Q", 1))
            assert extra.closed and len(pool.idle) == 1
            stage.control(ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQI", 2, 1, 0, 4, 2))
            assert not pool.idle and ctypes.string_at(stage.views[0].backing.base, 4) == bytes(4)
            # A failed discard must keep the original backing through retry.
            release = worker.release_buffer
            attempts = []

            def fail_once(buf):
                attempts.append(buf)
                if len(attempts) == 1:
                    raise RuntimeError("release refused")
                release(buf)

            monkeypatch.setattr(worker, "release_buffer", fail_once)
            with pytest.raises(RuntimeError, match="release refused"):
                stage.close()
            assert not pool.idle and pool.discarding
            stage.close()
            assert attempts[0] is attempts[1] and not pool.discarding
            assert not pool.idle and not worker._mpi_host_loans and not worker._buffers
        finally:
            worker._release_all_buffers()

    @pytest.mark.parametrize(
        ("flags", "access", "error"),
        [
            (0, AccessMode.READ, "missing task argument metadata"),
            (0x42, AccessMode.READWRITE, "invalid task argument metadata"),
            (0x0A, AccessMode.READ, "invalid Host transfer"),
            (0x12, AccessMode.READ, "exceeds access grant"),
            (0x02, AccessMode.WRITE, "exceeds access grant"),
        ],
    )
    def test_remote_window_refuses_missing_or_unauthorized_direction(self, flags, access, error):
        from simpler import remote_l3_protocol as wire

        desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.REMOTE_WINDOW, 0, 1, 0, 4, 0, 0, 1, 0, 0, flags)
        backing = _session_buffer_minter()(4)
        try:
            backing.access = access
            with pytest.raises(ValueError, match=error):
                wire.decode_tensor_argument(desc, backing.to_descriptor())
        finally:
            backing.close()

    def test_tensor_extent_rejects_mismatched_shape_and_stride_counts(self):
        from simpler.remote_l3_session import _tensor_extent_bytes

        tensor = SimpleNamespace(shapes=(2, 2), strides=(2,), dtype=DataType.UINT8)

        with pytest.raises(ValueError, match="shape and stride counts disagree"):
            _tensor_extent_bytes(tensor)

    def test_task_payload_decode_preserves_scope_stats_config(self):
        from simpler.remote_l3_protocol import decode_task_payload

        prefix = b"/tmp/remote-scope"
        config = struct.pack("<8i", 3, 1, 0, 0, 0, 1, 128, 1) + struct.pack("<I", len(prefix)) + prefix
        args = struct.pack("<IIIII", 0, 0, 0, 0, 0)
        wire = (b"\xab" * 32) + config + args

        payload = decode_task_payload(wire)

        assert payload.config.enable_chip_swimlane == 3
        assert payload.config.enable_scope_stats is True
        assert payload.config.core_swimlane_ring_size_mib == 128
        assert payload.config.calendar_pgo_mode == 1
        assert payload.config.output_prefix == prefix.decode()

    def test_call_config_keeps_pgo_policy_separate_from_orchestration(self):
        from simpler.task_interface import CallConfig

        cfg = CallConfig()
        cfg.calendar_pgo_mode = "graph_only"
        assert cfg.calendar_pgo_mode == 1
        with pytest.raises(AttributeError):
            cfg.outer_calendar_hash = 0

    @pytest.mark.parametrize(
        ("flags", "tag", "transfer", "address_space"),
        [
            (0x06, TensorArgType.INPUT, TensorTransfer.H2D, AddressSpace.HOST),
            (0x23, TensorArgType.INOUT, TensorTransfer.NONE, AddressSpace.HOST),
            (0x27, TensorArgType.INOUT, TensorTransfer.H2D, AddressSpace.HOST),
            (0x23, TensorArgType.INOUT, TensorTransfer.NONE, AddressSpace.DEVICE),
        ],
    )
    def test_host_inline_descriptor_materializes_local_tensor_data(self, flags, tag, transfer, address_space):
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args

        tensor = _remote_arg_tensor((4,), nbytes=4, address_space=address_space)
        desc = RemoteTensorDesc(
            address_space=WireRemoteAddressSpace.HOST_INLINE,
            owner_worker_id=0,
            buffer_id=0,
            offset=0,
            nbytes=4,
            remote_addr=0,
            rkey_or_token=0,
            generation=0,
            inline_payload_offset=0,
            inline_payload_len=4,
            flags=flags,
        )
        wire = RemoteTaskArgsWire((tensor,), (RemoteTensorSidecar(True, desc),), (), b"abcd")

        if address_space == AddressSpace.DEVICE:

            def reject_allocation(_):
                raise AssertionError("a DEVICE placeholder must be rejected before creating a Host buffer")

            with pytest.raises(ValueError, match="requires a HOST tensor"):
                _materialize_task_args(
                    wire,
                    {},
                    worker_id=3,
                    mint_inline_buffer=reject_allocation,
                    host_writebacks=[],
                    forward_mapped_host=True,
                )
            return

        writebacks = []
        args, inline_backings = _materialize_task_args(
            wire,
            {},
            worker_id=3,
            mint_inline_buffer=_session_buffer_minter(),
            host_writebacks=writebacks,
            forward_mapped_host=bool(flags & 1),
        )

        try:
            backing = inline_backings[0]
            arg = args.tensor(0)
            assert arg.buffer.identity == backing.identity
            assert arg.byte_offset == 0
            assert args.tag(0) == tag
            assert args.transfer(0) == transfer
            assert writebacks == ([backing] if flags & 1 else [])
            assert ctypes.string_at(backing.base, 4) == b"abcd"
        finally:
            for backing in reversed(inline_backings):
                backing.close()

    @pytest.mark.parametrize("staged", [False, True])
    def test_mpi_read_aliases_share_one_compact_image(self, staged):
        import struct
        from unittest.mock import Mock

        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage, _materialize_task_args

        worker = Mock(spec=Worker)
        worker.create_buffer.side_effect = _session_buffer_minter()
        worker.release_buffer.side_effect = lambda buf: buf.close()
        stage = _HostStage(worker, False)
        data = b"abcdef"
        flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INPUT.value << 4) | (TensorTransfer.H2D.value << 2)
        if staged:
            flags |= wire.HOST_STAGED
            stage.control(wire.ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQI", 1, 1, 0, 6, 1))
            stage.control(wire.ControlName.WRITE_HOST_STAGE, struct.pack("<QIQI", 1, 0, 0, 6) + data)
        desc = wire.RemoteTensorDesc(
            wire.RemoteAddressSpace.HOST_INLINE,
            0,
            0,
            0,
            4 if staged else 6,
            0,
            0,
            int(staged),
            0,
            0 if staged else 6,
            flags,
        )
        payload = wire.RemoteTaskArgsWire(
            tuple(_remote_arg_tensor((4,), nbytes=6, byte_offset=offset) for offset in (2, 0, 2)),
            (wire.RemoteTensorSidecar(True, desc),) * 3,
            (),
            b"" if staged else data,
        )
        owned = []
        try:
            args, owned = _materialize_task_args(payload, {}, 0, mint_inline_buffer=worker.create_buffer, stage=stage)
            worker.create_buffer.assert_called_once_with(6)
            assert [args.tensor(i).byte_offset for i in range(3)] == [2, 0, 2]
            assert all(args.tensor(i).buffer.access == AccessMode.READ for i in range(3))
            assert all(args.tensor(i).buffer.identity == args.tensor(0).buffer.identity for i in range(3))
            backing = stage.views[0].backing if staged else owned[0]
            assert ctypes.string_at(backing.base, 6) == data
        finally:
            stage.close()
            for buf in owned:
                worker.release_buffer(buf)
        worker.release_buffer.assert_called_once()

    def test_mpi_stage_checks_generation_and_completeness_before_readback(self):
        import struct
        from unittest.mock import Mock

        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage, _materialize_task_args

        cmd = wire.ControlName
        token = struct.pack("<Q", 13)
        chunk = struct.pack("<QIQI", 13, 0, 0, 4)
        desc = wire.RemoteTensorDesc(
            wire.RemoteAddressSpace.HOST_INLINE,
            0,
            0,
            0,
            4,
            0,
            0,
            13,
            0,
            0,
            wire.HOST_STAGED
            | wire.HOST_INLINE_WRITEBACK
            | wire.TENSOR_ARG_PRESENT
            | (TensorArgType.INOUT.value << 4)
            | (TensorTransfer.H2D.value << 2),
        )
        payload = wire.RemoteTaskArgsWire(
            (_remote_arg_tensor((4,), nbytes=4),), (wire.RemoteTensorSidecar(True, desc),), (), b""
        )
        chip = Mock(spec=Worker)
        chip.create_buffer.side_effect = _session_buffer_minter()
        chip.release_buffer.side_effect = lambda buf: buf.close()
        stage = _HostStage(chip, False)
        try:
            layout = struct.pack("<IIQI", 1, 0, 4, 3)
            stage.control(cmd.OPEN_HOST_STAGE, struct.pack("<Q", 12) + layout)
            with pytest.raises(ValueError, match="incomplete"):
                stage.bind(payload)
            stage.control(cmd.CLOSE_HOST_STAGE, struct.pack("<Q", 12))
            stage.control(cmd.OPEN_HOST_STAGE, token + layout)
            with pytest.raises(ValueError, match="generation"):
                stage.control(cmd.CLOSE_HOST_STAGE, struct.pack("<Q", 12))
            with pytest.raises(ValueError, match="upload"):
                stage.control(cmd.WRITE_HOST_STAGE, chunk + b"abc")
            stage.control(cmd.WRITE_HOST_STAGE, chunk + b"abcd")
            args, owned = _materialize_task_args(
                payload, {}, 0, mint_inline_buffer=chip.create_buffer, stage=stage, forward_mapped_host=True
            )
            assert not owned and args.transfer(0) == TensorTransfer.H2D
            with pytest.raises(ValueError, match="readback"):
                stage.control(cmd.READ_HOST_STAGE, chunk)
            stage.complete = True
            assert stage.control(cmd.READ_HOST_STAGE, chunk) == b"abcd"
            backing = stage.views[0].backing
            stage.retained = True
            assert stage.control(cmd.CLOSE_HOST_STAGE, token) == b"\x01"
            assert not backing.closed and stage.views
            stage.retained = False
            assert stage.control(cmd.CLOSE_HOST_STAGE, token) == b""
            assert stage.control(cmd.CLOSE_HOST_STAGE, token) == b""
            assert backing.closed and not stage.views
        finally:
            stage.close()

    @pytest.mark.parametrize("size", [1 << 20, (1 << 20) + 1])
    def test_mpi_readonly_task_cannot_widen_grant_across_inline_boundary(self, size):
        from unittest.mock import Mock

        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage, _materialize_task_args

        mint = _session_buffer_minter()
        worker = Mock(spec=Worker)
        worker.create_buffer.side_effect = mint
        worker.release_buffer.side_effect = lambda buf: buf.close()
        stage = _HostStage(worker, False)
        flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INPUT.value << 4) | (TensorTransfer.H2D.value << 2)
        data = b"x" * size
        token = 0
        if size > (1 << 20):
            token = 1
            flags |= wire.HOST_STAGED
            stage.control(wire.ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQI", token, 1, 0, size, 1))
            for offset in range(0, size, 1 << 20):
                part = data[offset : offset + (1 << 20)]
                stage.control(
                    wire.ControlName.WRITE_HOST_STAGE, struct.pack("<QIQI", token, 0, offset, len(part)) + part
                )
            data = b""
        desc = wire.RemoteTensorDesc(
            wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, size, 0, 0, token, 0, len(data), flags
        )
        tensor = _remote_arg_tensor((size,), nbytes=size)
        payload = wire.RemoteTaskArgsWire((tensor,), (wire.RemoteTensorSidecar(True, desc),), (), data)
        backings = []
        try:
            args, backings = _materialize_task_args(
                payload, {}, 0, mint_inline_buffer=mint, stage=stage, forward_mapped_host=True
            )
            assert args.tensor(0).buffer.access == AccessMode.READ
            with pytest.raises(ValueError, match="access"):
                TaskArgs().add_tensor(args.tensor(0), TensorArgType.OUTPUT_EXISTING)
        finally:
            for backing in backings:
                backing.close()
            stage.close()

    @pytest.mark.parametrize("staged", [False, True])
    def test_mpi_output_allows_local_read_after_write_without_widening_owner_grant(self, staged):
        from unittest.mock import Mock

        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage, _materialize_task_args

        mint = _session_buffer_minter()
        worker = Mock(spec=Worker)
        worker._resolve_handle.return_value.target = ChipCallable.build(
            signature=[ArgDirection.OUT], func_name="write", binary=b"x", children=[]
        )
        worker.create_buffer.side_effect = mint
        worker.release_buffer.side_effect = lambda buf: buf.close()
        stage = _HostStage(worker, False)
        flags = (
            wire.HOST_INLINE_WRITEBACK
            | wire.TENSOR_ARG_PRESENT
            | (TensorArgType.OUTPUT_EXISTING.value << 4)
            | (TensorTransfer.H2D.value << 2)
        )
        data = bytes(4)
        if staged:
            flags |= wire.HOST_STAGED
            stage.control(wire.ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQI", 1, 1, 0, 4, 2))
            data = b""
        desc = wire.RemoteTensorDesc(
            wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 4, 0, 0, int(staged), 0, len(data), flags
        )
        owner = BufferDescriptor(
            identity=CanonicalIdentity(mint_owner_instance_id(), 7, 1),
            address_space=AddressSpace.HOST,
            access=AccessMode.WRITE,
            backend_kind=BackendKind.REMOTE_SIDECAR,
            nbytes=4,
            body=b"",
        )
        output = owner.tensor((4,), DataType.UINT8)
        payload = wire.RemoteTaskArgsWire((output,), (wire.RemoteTensorSidecar(True, desc),), (), data)
        backings = []
        writebacks = []
        try:
            args, backings = _materialize_task_args(
                payload, {}, 0, mint_inline_buffer=mint, stage=stage, chip_handle=Mock(), host_writebacks=writebacks
            )
            assert args.tag(0) == TensorArgType.OUTPUT_EXISTING
            assert args.tensor(0).buffer.identity != owner.identity
            assert args.tensor(0).buffer.access == AccessMode.READWRITE
            local = stage.views[0].backing if staged else writebacks[0]
            with local.host_view() as data:
                data[:] = b"abcd"
                assert bytes(data) == b"abcd"
            child = TaskArgs()
            child.add_tensor(args.tensor(0), TensorArgType.INPUT)
            assert child.tensor(0).buffer == local.to_descriptor()
            with pytest.raises(ValueError, match="not granted"):
                child.add_tensor(output, TensorArgType.INPUT)
            if staged:
                stage.complete = True
                assert stage.control(wire.ControlName.READ_HOST_STAGE, struct.pack("<QIQI", 1, 0, 0, 4)) == b"abcd"
        finally:
            for buf in backings:
                buf.close()
            stage.close()

    @pytest.mark.parametrize("direction, tag", [(2, TensorArgType.INOUT), (3, TensorArgType.OUTPUT)])
    def test_stage_requires_both_directions_before_materializing(self, direction, tag):
        from unittest.mock import Mock

        from simpler import remote_l3_protocol as wire
        from simpler.remote_l3_session import _HostStage

        worker = Mock(spec=Worker)
        worker.create_buffer.side_effect = _session_buffer_minter()
        worker.release_buffer.side_effect = lambda buf: buf.close()
        stage = _HostStage(worker, False)
        flags = (
            wire.HOST_STAGED
            | wire.HOST_INLINE_WRITEBACK
            | wire.TENSOR_ARG_PRESENT
            | (tag.value << 4)
            | (TensorTransfer.H2D.value << 2)
        )
        desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 4, 0, 0, 13, 0, 0, flags)
        payload = wire.RemoteTaskArgsWire(
            (_remote_arg_tensor((4,), nbytes=4),), (wire.RemoteTensorSidecar(True, desc),), (), b""
        )
        stage.control(wire.ControlName.OPEN_HOST_STAGE, struct.pack("<QIIQI", 13, 1, 0, 4, direction))
        if direction == 3:
            stage.control(wire.ControlName.WRITE_HOST_STAGE, struct.pack("<QIQI", 13, 0, 0, 4) + b"abcd")
        try:
            with pytest.raises(ValueError, match="direction mismatch"):
                stage.bind(payload)
        finally:
            stage.control(wire.ControlName.CLOSE_HOST_STAGE, struct.pack("<Q", 13))
        assert not stage.views

    @pytest.mark.parametrize(
        ("access", "tag"),
        [
            (AccessMode.READWRITE, TensorArgType.INPUT),
            (AccessMode.READ, TensorArgType.INPUT),
            (AccessMode.WRITE, TensorArgType.OUTPUT_EXISTING),
        ],
    )
    @pytest.mark.skipif(sys.platform != "linux", reason="Linux Host FD transport")
    def test_mpi_map_requires_local_attachment_and_preserves_the_owner(self, access, tag):
        import select
        import socket

        from simpler import remote_l3_protocol as wire
        from simpler.buffer import create_host_fd_buffer
        from simpler.remote_l3_session import _HostStage, _materialize_task_args

        mint = _session_buffer_minter()
        identity = CanonicalIdentity(mint_owner_instance_id(), 7, 3)
        parent = create_host_fd_buffer(identity, 8, access)
        key = struct.pack("<8sQI", bytes(identity.owner_instance_id), 7, 3)
        flags = wire.HOST_FD | wire.TENSOR_ARG_PRESENT | (tag.value << 4) | (TensorTransfer.MAP.value << 2)
        if tag != TensorArgType.INPUT:
            flags |= wire.HOST_INLINE_WRITEBACK
        desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 4, 0, 0, 0, 0, 0, flags)
        placeholder = BufferDescriptor(
            identity=identity,
            address_space=AddressSpace.HOST,
            access=access,
            backend_kind=BackendKind.REMOTE_SIDECAR,
            nbytes=8,
            body=b"",
        )
        views = tuple(placeholder.tensor((4,), DataType.UINT8, byte_offset=i) for i in (0, 4))
        payload = wire.RemoteTaskArgsWire(views, (wire.RemoteTensorSidecar(True, desc),) * 2, (), b"")
        sender, receiver = socket.socketpair(type=socket.SOCK_SEQPACKET)
        try:
            with pytest.raises(ValueError, match="same-host"):
                _materialize_task_args(payload, {}, 0, mint_inline_buffer=mint)
            with Worker(WorkerSpec(2, device_id=0), platform="a2a3sim") as chip:
                stage = _HostStage(chip, True)
                stage.fd.link = receiver
                fd = int.from_bytes(parent.body[4:8], "little")
                socket.send_fds(sender, [key], [fd])
                stage.control(wire.ControlName.IMPORT_HOST_FD, key + struct.pack("<QB", 8, access.value))
                alias = stage.fd.imports[key]
                for _ in range(2):
                    args, backings = _materialize_task_args(
                        payload, {}, 0, mint_inline_buffer=mint, stage=stage, allow_map=True
                    )
                    assert not backings and args.transfer(1) == TensorTransfer.MAP
                    assert args.tag(1) == tag and alias.access == access
                    assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity == alias.identity
                    assert args.tensor(1).byte_offset == 4
                if access == AccessMode.READ:
                    with pytest.raises(ValueError, match="access"):
                        TaskArgs().add_tensor(args.tensor(1), TensorArgType.OUTPUT_EXISTING)
                else:
                    ctypes.memmove(alias.base + args.tensor(1).byte_offset, b"test", 4)
                for bid in (8, 9):
                    other = struct.pack("<8sQI", bytes(identity.owner_instance_id), bid, 3)
                    socket.send_fds(sender, [other], [fd])
                    with pytest.raises(RuntimeError, match="only resource cleanup"):
                        stage.control(
                            wire.ControlName.IMPORT_HOST_FD,
                            other + struct.pack("<QB", 8, access.value),
                            reject_import=True,
                        )
                    assert not select.select([receiver], [], [], 0)[0]
                    assert list(stage.fd.imports) == [key]
                socket.send_fds(sender, [other], [fd])
                with pytest.raises(ValueError, match="packet"):
                    stage.control(wire.ControlName.IMPORT_HOST_FD, key, reject_import=True)
                assert receiver.fileno() == -1
                stage.control(wire.ControlName.RELEASE_HOST_FD, key)
                assert alias.closed
                assert ctypes.string_at(parent.base + 4, 4) == (bytes(4) if access == AccessMode.READ else b"test")
                with pytest.raises(ValueError, match="missing"):
                    stage.fd.resolve(placeholder)
        finally:
            sender.close()
            receiver.close()
            parent.close()

    def test_host_inline_backing_is_released_when_the_caller_closes_it(self):
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args

        tensor = _remote_arg_tensor((4,), nbytes=4)
        desc = RemoteTensorDesc(
            address_space=WireRemoteAddressSpace.HOST_INLINE,
            owner_worker_id=0,
            buffer_id=0,
            offset=0,
            nbytes=4,
            remote_addr=0,
            rkey_or_token=0,
            generation=0,
            inline_payload_offset=0,
            inline_payload_len=4,
            flags=0x06,  # INPUT, HOST/H2D
        )
        wire = RemoteTaskArgsWire((tensor,), (RemoteTensorSidecar(True, desc),), (), b"abcd")
        minter = _session_buffer_minter()

        _first, first_backings = _materialize_task_args(wire, {}, worker_id=3, mint_inline_buffer=minter)
        _second, second_backings = _materialize_task_args(wire, {}, worker_id=3, mint_inline_buffer=minter)

        # Two tasks' payloads are two backings, so a consumer's map-once import cache is never asked
        # to bind one identity to both.
        assert first_backings[0].identity != second_backings[0].identity
        for backing in (*first_backings, *second_backings):
            assert backing.shm is not None
            name = backing.shm.name
            backing.close()
            assert backing.shm is None
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)

    def test_remote_buffer_descriptor_materializes_session_registry_address(self):
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args, _RemoteBufferEntry

        backing = create_host_shared_buffer(8, mint_owner_instance_id(), buffer_id=9)
        try:
            ctypes.memmove(backing.base, b"01234567", 8)
            entry = _RemoteBufferEntry(backing, 8, 1, WireRemoteAddressSpace.REMOTE_DEVICE)
            tensor = _remote_arg_tensor((4,), nbytes=8, byte_offset=2)
            desc = RemoteTensorDesc(
                address_space=WireRemoteAddressSpace.REMOTE_DEVICE,
                owner_worker_id=2,
                buffer_id=9,
                offset=2,
                nbytes=4,
                remote_addr=entry.addr,
                rkey_or_token=0,
                generation=1,
                inline_payload_offset=0,
                inline_payload_len=0,
                flags=0x06,  # INPUT, HOST/H2D
            )
            wire = RemoteTaskArgsWire((tensor,), (RemoteTensorSidecar(True, desc),), (), b"")

            args, inline_backings = _materialize_task_args(
                wire, {(9, 1): entry}, worker_id=2, mint_inline_buffer=_session_buffer_minter()
            )

            assert inline_backings == []
            arg = args.tensor(0)
            # An interior range is a byte_offset on the view over the WHOLE backing, never a second
            # identity: two views of one backing must key alike for dependency inference.
            assert arg.buffer.identity == backing.identity
            assert arg.buffer.nbytes == 8
            assert arg.byte_offset == 2
            assert ctypes.string_at(backing.base + arg.byte_offset, 4) == b"2345"
        finally:
            backing.close()

    def test_two_interior_views_of_one_backing_share_its_identity(self):
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args, _RemoteBufferEntry

        backing = create_host_shared_buffer(8, mint_owner_instance_id(), buffer_id=9)
        try:
            entry = _RemoteBufferEntry(backing, 8, 1, WireRemoteAddressSpace.REMOTE_DEVICE)

            def sub_range(offset):
                return RemoteTensorDesc(
                    address_space=WireRemoteAddressSpace.REMOTE_DEVICE,
                    owner_worker_id=2,
                    buffer_id=9,
                    offset=offset,
                    nbytes=4,
                    remote_addr=entry.addr + offset,
                    rkey_or_token=0,
                    generation=1,
                    inline_payload_offset=0,
                    inline_payload_len=0,
                    flags=0x06,  # INPUT, HOST/H2D
                )

            tensor = _remote_arg_tensor((4,), nbytes=8)
            tensor_second = _remote_arg_tensor((4,), nbytes=8, byte_offset=4)
            wire = RemoteTaskArgsWire(
                (tensor, tensor_second),
                (RemoteTensorSidecar(True, sub_range(0)), RemoteTensorSidecar(True, sub_range(4))),
                (),
                b"",
            )

            args, _inline_backings = _materialize_task_args(
                wire, {(9, 1): entry}, worker_id=2, mint_inline_buffer=_session_buffer_minter()
            )

            assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity
            assert (args.tensor(0).byte_offset, args.tensor(1).byte_offset) == (0, 4)
        finally:
            backing.close()

    def test_materialize_rejects_a_wire_offset_that_disagrees_with_the_sidecar(self):
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args, _RemoteBufferEntry

        backing = create_host_shared_buffer(8, mint_owner_instance_id(), buffer_id=9)
        try:
            entry = _RemoteBufferEntry(backing, 8, 1, WireRemoteAddressSpace.REMOTE_DEVICE)
            tensor = _remote_arg_tensor((4,), nbytes=8, byte_offset=0)
            desc = RemoteTensorDesc(
                address_space=WireRemoteAddressSpace.REMOTE_DEVICE,
                owner_worker_id=2,
                buffer_id=9,
                offset=2,
                nbytes=4,
                remote_addr=entry.addr,
                rkey_or_token=0,
                generation=1,
                inline_payload_offset=0,
                inline_payload_len=0,
                flags=0x06,  # INPUT, HOST/H2D
            )
            wire = RemoteTaskArgsWire((tensor,), (RemoteTensorSidecar(True, desc),), (), b"")

            with pytest.raises(ValueError, match="byte_offset disagrees"):
                _materialize_task_args(wire, {(9, 1): entry}, worker_id=2, mint_inline_buffer=_session_buffer_minter())
        finally:
            backing.close()

    def test_materialized_args_forward_only_while_owner_is_live(self):
        from simpler.orchestrator import _split_next_level_args
        from simpler.remote_l3_protocol import (
            RemoteAddressSpace as WireRemoteAddressSpace,
        )
        from simpler.remote_l3_protocol import (
            RemoteTaskArgsWire,
            RemoteTensorDesc,
            RemoteTensorSidecar,
        )
        from simpler.remote_l3_session import _materialize_task_args, _RemoteBufferEntry

        with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")])) as worker:
            worker.init()
            backing = worker._create_exportable_host_buffer(8)
            entry = _RemoteBufferEntry(backing, 8, 1, WireRemoteAddressSpace.REMOTE_DEVICE, owner=worker)
            desc = RemoteTensorDesc(
                address_space=WireRemoteAddressSpace.REMOTE_DEVICE,
                owner_worker_id=2,
                buffer_id=9,
                offset=0,
                nbytes=4,
                remote_addr=entry.addr,
                rkey_or_token=0,
                generation=1,
                inline_payload_offset=0,
                inline_payload_len=0,
                flags=0x06,  # INPUT, HOST/H2D
            )
            wire = RemoteTaskArgsWire(
                (_remote_arg_tensor((4,), nbytes=8),), (RemoteTensorSidecar(True, desc),), (), b""
            )

            args, _inline_backings = _materialize_task_args(
                wire, {(9, 1): entry}, worker_id=2, mint_inline_buffer=worker.create_buffer, forward_mapped_host=True
            )

            # What a remote orchestration function does with its args: name them in a child's
            # TaskArgs and submit that to the next level. The chip POD accepts neither step.
            child_args = TaskArgs()
            child_args.add_tensor(args.tensor(0), TensorArgType.INPUT)
            forwarded, remote_sidecar = _split_next_level_args(child_args, chip=None)
            assert forwarded is child_args
            assert remote_sidecar is None

            def forward(_orch, _args, _cfg):
                worker._bind_mpi_host_buffers(forwarded)

            forward_entry = worker.register(forward, kind="orch")
            worker.run(forward_entry)
            entry.close()
            with pytest.raises(ValueError, match="live Buffer"):
                worker.run(forward_entry)


# ============================================================================
# ArgDirection
# ============================================================================


class TestArgDirection:
    def test_enum_values(self):
        assert ArgDirection.SCALAR.value == 0
        assert ArgDirection.IN.value == 1
        assert ArgDirection.OUT.value == 2
        assert ArgDirection.INOUT.value == 3

    @pytest.mark.parametrize(
        "direction,expected",
        [
            (ArgDirection.SCALAR, "SCALAR"),
            (ArgDirection.IN, "IN"),
            (ArgDirection.OUT, "OUT"),
            (ArgDirection.INOUT, "INOUT"),
        ],
    )
    def test_arg_direction_name(self, direction, expected):
        assert arg_direction_name(direction) == expected


# ============================================================================
# CoreCallable
# ============================================================================


class TestCoreCallable:
    def test_build_and_access(self):
        sig = [ArgDirection.IN, ArgDirection.OUT, ArgDirection.SCALAR]
        binary = b"\x01\x02\x03\x04"
        cc = CoreCallable.build(
            signature=sig,
            binary=binary,
        )
        assert cc.sig_count == 3
        assert cc.sig(0) == ArgDirection.IN
        assert cc.sig(1) == ArgDirection.OUT
        assert cc.sig(2) == ArgDirection.SCALAR
        assert cc.binary_size == 4

    def test_empty_signature(self):
        cc = CoreCallable.build(
            signature=[],
            binary=b"\xab",
        )
        assert cc.sig_count == 0
        assert cc.binary_size == 1

    def test_large_binary(self):
        binary = bytes(range(256)) * 40  # 10240 bytes
        cc = CoreCallable.build(
            signature=[ArgDirection.IN],
            binary=binary,
        )
        assert cc.binary_size == 10240

    def test_empty_binary(self):
        cc = CoreCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT],
            binary=b"",
        )
        assert cc.sig_count == 2
        assert cc.binary_size == 0

    def test_buffer_ptr_and_size(self):
        cc = CoreCallable.build(
            signature=[ArgDirection.IN],
            binary=b"\x00" * 100,
        )
        assert cc.buffer_ptr() != 0
        assert cc.buffer_size() > 100

    def test_sig_out_of_range(self):
        cc = CoreCallable.build(
            signature=[ArgDirection.IN],
            binary=b"\x00",
        )
        with pytest.raises((IndexError, RuntimeError)):
            cc.sig(1)
        with pytest.raises((IndexError, RuntimeError)):
            cc.sig(-1)

    def test_repr(self):
        cc = CoreCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT],
            binary=b"\x00" * 8,
        )
        r = repr(cc)
        assert "CoreCallable" in r
        assert "sig_count=2" in r
        assert "binary_size=8" in r
        assert cc.binary_align == 0

    def test_binary_align_from_extracted_text(self):
        from simpler_setup.elf_parser import ExtractedText

        tagged_256 = ExtractedText._from_bytes(b"\x00" * 16, 256)
        cc_tagged = CoreCallable.build(signature=[ArgDirection.IN], binary=tagged_256)
        assert cc_tagged.binary_align == 256

        tagged_4 = ExtractedText._from_bytes(b"\x00" * 16, 4)
        cc_floor = CoreCallable.build(signature=[ArgDirection.IN], binary=tagged_4)
        assert cc_floor.binary_align == 16

    def test_explicit_alignment_argument_is_not_supported(self):
        with pytest.raises(TypeError, match="binary_align"):
            CoreCallable.build(signature=[], binary=b"\x00" * 16, binary_align=256)

    def test_bytes_subclass_with_user_alignment_is_not_extracted_text(self):
        class UntaggedKernel(bytes):
            alignment = 256

        child = CoreCallable.build(signature=[], binary=UntaggedKernel(b"\x00" * 16))
        assert child.binary_align == 0


# ============================================================================
# ChipCallable
# ============================================================================


class TestChipCallable:
    HEADER_SIZE = 16560

    @pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a6", "wsesim"])
    def test_explicit_fixed_target_rejects_wide_core(self, platform):
        child = CoreCallable.build(signature=[ArgDirection.IN] * 33 + [ArgDirection.SCALAR] * 5, binary=b"code")
        with pytest.raises(ValueError, match=r"func_id=7.*38.*33.*5.*32.*32.*16"):
            ChipCallable.build(signature=[], func_name="orch", binary=b"orch", children=[(7, child)], platform=platform)

    def test_from_bytes_does_not_infer_core_limits_from_parent_capacity(self):
        child = CoreCallable.build(signature=[ArgDirection.IN] + [ArgDirection.SCALAR] * 16, binary=b"code")
        chip = ChipCallable.build(
            signature=[], func_name="orch", binary=b"orch", children=[(7, child)], platform="wsesim"
        )
        raw = bytearray(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        raw[-17] = ArgDirection.SCALAR.value
        assert ChipCallable.from_bytes(bytes(raw)).child(0).sig(0) == ArgDirection.SCALAR

    def _make_child(self, sig, binary):
        return CoreCallable.build(
            signature=sig,
            binary=binary,
        )

    @pytest.mark.parametrize(("tensors", "scalars"), [(33, 5), (1, 17), (41, 5), (48, 17), (65, 17)])
    def test_core_signature_round_trip(self, tensors, scalars):
        directions = [ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT]
        signature = [directions[i % 3] for i in range(tensors)] + [ArgDirection.SCALAR] * scalars
        code = b"first"
        first = self._make_child(signature, code)
        other = self._make_child([ArgDirection.OUT], b"last")
        chip = ChipCallable.build(
            signature=[], func_name="orch", binary=b"orch", children=[(5, first), (3, other)], ccu_modules=[b"ccu"]
        )
        raw = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
        restored = ChipCallable.from_bytes(raw)
        assert restored.ccu_modules == [b"ccu"]
        assert restored.child(1).sig(0) == ArgDirection.OUT
        child = restored.child(0)
        assert child.binary_size == len(code)
        assert child.sig_count == len(signature)
        assert [child.sig(i) for i in range(child.sig_count)] == signature
        payload = code + bytes(d.value for d in signature)
        assert ctypes.string_at(child.buffer_ptr(), child.buffer_size())[64:] == payload
        offset = self.HEADER_SIZE + chip.child_offset(0) + 64
        assert raw[offset : offset + len(payload)] == payload
        corrupt = bytearray(raw)
        corrupt[offset + len(payload) - 1] = 4
        with pytest.raises(ValueError, match="direction"):
            ChipCallable.from_bytes(bytes(corrupt))

    def test_input_cache_proof_updates_only_the_core_header(self):
        text = bytes.fromhex("2d af 13 94 d6")
        footer = bytes.fromhex("48 43 50 31 02 01 02 02 0e d2 44 41 60 c5 85 75 01 04 08 00 10 00 00 00") + bytes(16)
        sig = [ArgDirection.IN] * 64 + [ArgDirection.OUT]
        child = self._make_child(sig, text)
        chip = ChipCallable.build(signature=[], func_name="orch", binary=b"orch", children=[(2, child)])
        before = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
        annotated = chip._with_input_cache_proofs(lambda code: code + footer)
        expected = bytearray(before)
        offset = self.HEADER_SIZE + chip.child_offset(0)
        expected[offset + 24 : offset + 64] = footer
        assert ctypes.string_at(annotated.buffer_ptr(), annotated.buffer_size()) == expected
        assert ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()) == before
        assert annotated.child(0).sig(64) == ArgDirection.OUT

    @pytest.mark.parametrize("child_count", [1025, 1427, ChipCallable.MAX_CHILDREN - 1, ChipCallable.MAX_CHILDREN])
    def test_large_child_count(self, child_count):
        child = self._make_child([], b"\x01")
        chip = ChipCallable.build(
            signature=[],
            func_name="large",
            binary=b"",
            children=[(index, child) for index in range(child_count)],
        )
        assert chip.child_count == child_count
        assert chip.child_func_id(child_count - 1) == child_count - 1

    def test_child_count_overflow(self):
        child = self._make_child([], b"\x01")
        with pytest.raises(ValueError, match="child_count exceeds MaxChildren"):
            ChipCallable.build(
                signature=[],
                func_name="overflow",
                binary=b"",
                children=[(index, child) for index in range(ChipCallable.MAX_CHILDREN + 1)],
            )

    @pytest.mark.parametrize(("tensors", "scalars"), [(256, 0), (0, 128), (256, 128)])
    def test_signature_capacity(self, tensors, scalars):
        signature = [ArgDirection.IN] * tensors + [ArgDirection.SCALAR] * scalars
        chip = ChipCallable.build(signature=signature, func_name="capacity", binary=b"", children=[])
        raw = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
        restored = ChipCallable.from_bytes(raw)
        assert restored.sig_count == tensors + scalars
        assert restored.scalar_count == scalars
        assert [restored.sig(i) for i in range(restored.sig_count)] == signature

    @pytest.mark.parametrize(
        ("tensors", "scalars", "error"),
        [
            (257, 0, "tensor capacity 256"),
            (0, 129, "scalar capacity 128"),
            (257, 127, "tensor capacity 256"),
            (255, 129, "scalar capacity 128"),
        ],
    )
    def test_signature_overflow_reports_counts(self, tensors, scalars, error):
        signature = [ArgDirection.IN] * tensors + [ArgDirection.SCALAR] * scalars
        with pytest.raises(ValueError, match=error):
            ChipCallable.build(signature=signature, func_name="overflow", binary=b"", children=[])

        # Preserve the declared count and vary only the split between tensors and scalars.
        valid_tensors = min(tensors + scalars, 256)
        valid = [ArgDirection.IN] * valid_tensors + [ArgDirection.SCALAR] * (len(signature) - valid_tensors)
        chip = ChipCallable.build(signature=valid, func_name="entry", binary=b"", children=[])
        raw = bytearray(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        struct.pack_into(f"<{len(signature)}i", raw, self.HEADER_SIZE, *(direction.value for direction in signature))
        with pytest.raises(ValueError, match=error):
            ChipCallable.from_bytes(bytes(raw))

    def test_build_with_children(self):
        child0 = self._make_child([ArgDirection.IN], b"\x01\x02\x03\x04")
        child1 = self._make_child([ArgDirection.OUT, ArgDirection.SCALAR], b"\x05\x06")
        chip = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT],
            func_name="test_func",
            binary=b"\xaa" * 16,
            children=[(10, child0), (20, child1)],
        )
        assert chip.sig_count == 3
        assert chip.sig(0) == ArgDirection.IN
        assert chip.sig(1) == ArgDirection.OUT
        assert chip.sig(2) == ArgDirection.INOUT
        assert chip.binary_size == 16
        assert chip.child_count == 2
        assert chip.child_func_id(0) == 10
        assert chip.child_func_id(1) == 20

    @pytest.mark.parametrize("platform", ["", "wsesim"])
    def test_child_alignment(self, platform):
        """Each child binary must land on its declared alignment from ChipCallable base."""
        from simpler_setup.elf_parser import ExtractedText

        child0 = CoreCallable.build(signature=[ArgDirection.IN], binary=ExtractedText._from_bytes(b"\x01" * 7, 4))
        child1 = CoreCallable.build(signature=[ArgDirection.OUT], binary=ExtractedText._from_bytes(b"\x02" * 100, 256))
        child2 = CoreCallable.build(signature=[ArgDirection.SCALAR], binary=ExtractedText._from_bytes(b"\x03", 64))
        child3 = CoreCallable.build(
            signature=[ArgDirection.INOUT], binary=ExtractedText._from_bytes(b"\x04" * 33, 4096)
        )
        chip = ChipCallable.build(
            signature=[ArgDirection.IN],
            func_name="test_func",
            binary=b"\xbb" * 10,
            children=[(1, child0), (2, child1), (3, child2), (4, child3)],
            platform=platform,
        )
        expected_aligns = [16, 256, 64, 4096]
        core_binary_offset = 64
        for i, expected_align in enumerate(expected_aligns):
            assert chip.child(i).binary_align == expected_align
            assert chip.child_offset(i) % 16 == 0
            total_text_offset = self.HEADER_SIZE + chip.child_offset(i) + core_binary_offset
            assert total_text_offset % expected_align == 0, (
                f"child {i} total_text_offset={total_text_offset} not aligned to {expected_align}"
            )

    def test_no_children(self):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT],
            func_name="test_func",
            binary=b"\xcc" * 32,
            children=[],
        )
        assert chip.sig_count == 2
        assert chip.binary_size == 32
        assert chip.child_count == 0

    def test_nested_child_access(self):
        child = self._make_child([ArgDirection.IN, ArgDirection.OUT], b"\xdd" * 8)
        chip = ChipCallable.build(
            signature=[ArgDirection.SCALAR],
            func_name="test_func",
            binary=b"\xee" * 4,
            children=[(42, child)],
        )
        retrieved = chip.child(0)
        assert retrieved.sig_count == 2
        assert retrieved.sig(0) == ArgDirection.IN
        assert retrieved.sig(1) == ArgDirection.OUT
        assert retrieved.binary_size == 8

    def test_child_out_of_range(self):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN],
            func_name="test_func",
            binary=b"\x00",
            children=[],
        )
        with pytest.raises((IndexError, RuntimeError)):
            chip.child(0)
        with pytest.raises((IndexError, RuntimeError)):
            chip.child_func_id(0)

    def test_buffer_ptr_and_size(self):
        child = self._make_child([ArgDirection.IN], b"\x00" * 50)
        chip = ChipCallable.build(
            signature=[ArgDirection.IN],
            func_name="test_func",
            binary=b"\x00" * 100,
            children=[(1, child)],
        )
        assert chip.buffer_ptr() != 0
        assert chip.buffer_size() > 100

    def test_repr(self):
        child = self._make_child([ArgDirection.IN], b"\x00")
        chip = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT],
            func_name="test_func",
            binary=b"\x00" * 8,
            children=[(1, child)],
        )
        r = repr(chip)
        assert "ChipCallable" in r
        assert "sig_count=2" in r
        assert "child_count=1" in r

    def test_scalar_count_without_scalars_is_zero(self):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN],
            func_name="test_func",
            binary=b"\x00",
            children=[],
        )
        assert chip.scalar_count == 0

    def test_scalar_count_derived_from_signature(self):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT] + [ArgDirection.SCALAR] * 5,
            func_name="test_func",
            binary=b"\x00",
            children=[],
        )
        assert chip.scalar_count == 5

    def test_scalar_count_survives_from_bytes(self):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN] + [ArgDirection.SCALAR] * 7,
            func_name="test_func",
            binary=b"\x00",
            children=[],
        )
        raw = ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size()))
        clone = ChipCallable.from_bytes(raw)
        assert clone.scalar_count == 7

    @pytest.mark.parametrize(("platform", "tensors", "scalars"), [("", 256, 128), ("wsesim", 4096, 512)])
    def test_fixed_contiguous_signature(self, platform, tensors, scalars):
        capacity = tensors + scalars
        for signature in ([ArgDirection.OUT], [ArgDirection.IN] * tensors + [ArgDirection.SCALAR] * scalars):
            count = len(signature)
            chip = ChipCallable.build(
                signature=signature, func_name="orch", binary=b"code", children=[], platform=platform
            )
            raw = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
            assert struct.unpack_from("<IiiI", raw) == (4, capacity, count, 4)
            assert struct.unpack_from(f"<{count}i", raw, self.HEADER_SIZE) == tuple(d.value for d in signature)
            assert raw[self.HEADER_SIZE + capacity * struct.calcsize("<i") :] == b"code"

    @pytest.mark.parametrize("capacity", [256, 512, 1536])
    def test_from_bytes_rejects_unknown_signature_capacity(self, capacity):
        chip = ChipCallable.build(signature=[], func_name="orch", binary=b"", children=[])
        raw = bytearray(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
        struct.pack_into("<i", raw, 4, capacity)
        with pytest.raises(ValueError, match="signature capacity"):
            ChipCallable.from_bytes(bytes(raw))

    @pytest.mark.parametrize("signature_count", [-1, 385])
    def test_from_bytes_rejects_corrupt_cached_signature_count(self, signature_count):
        chip = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.SCALAR],
            func_name="test_func",
            binary=b"\x00",
            children=[],
        )
        raw = bytearray(ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size())))
        struct.pack_into("<i", raw, 8, signature_count)
        with pytest.raises(ValueError, match=rf"signature count {signature_count}.*384"):
            ChipCallable.from_bytes(bytes(raw))


# ============================================================================
# ChipTensor.child_memory
# ============================================================================


class TestChildMemory:
    def test_default_is_false(self):
        t = ChipTensor()
        assert t.child_memory is False

    def test_make_default_is_false(self):
        t = ChipTensor.make(0x1000, (4,), DataType.FLOAT32)
        assert t.child_memory is False

    def test_make_child_memory_true(self):
        t = ChipTensor.make(0xDEAD, (8,), DataType.FLOAT16, child_memory=True)
        assert t.child_memory is True
        assert t.data == 0xDEAD
        assert t.shapes == (8,)
        assert t.dtype == DataType.FLOAT16

    def test_set_child_memory(self):
        t = ChipTensor.make(0x1000, (4,), DataType.FLOAT32)
        assert t.child_memory is False
        t.child_memory = True
        assert t.child_memory is True

    def test_repr_shows_child_memory_when_set(self):
        t = ChipTensor.make(0x1000, (4,), DataType.FLOAT32, child_memory=True)
        r = repr(t)
        assert "child_memory=True" in r

    def test_repr_hides_child_memory_when_default(self):
        t = ChipTensor.make(0x1000, (4,), DataType.FLOAT32)
        r = repr(t)
        assert "child_memory" not in r

    def test_chip_storage_preserves_child_memory(self):
        args = ChipStorageTaskArgs()
        t = ChipTensor.make(0x2000, (16,), DataType.INT32, child_memory=True)
        args.add_tensor(t)
        out = args.tensor(0)
        assert out.child_memory is True
        assert out.data == 0x2000


class TestAddRefAccessSubset:
    # §3 access: add_tensor rejects an arg whose TensorArgType needs access the handle does not grant.
    def test_add_tensor_rejects_write_arg_on_read_only_backing(self):
        oid = mint_owner_instance_id()
        h = wrap_fork_inherited(0x1000, 64, owner_instance_id=oid, buffer_id=1, access=AccessMode.READ)
        ref = h.tensor((16,), DataType.FLOAT32)  # READ-only backing
        args = TaskArgs()
        with pytest.raises(ValueError, match="access"):
            args.add_tensor(ref, TensorArgType.OUTPUT_EXISTING)
        with pytest.raises(ValueError, match="access"):
            args.add_tensor(ref, TensorArgType.INOUT)
        args.add_tensor(ref, TensorArgType.INPUT)  # READ⊆READ ok

    def test_add_tensor_accepts_matching_access(self):
        oid = mint_owner_instance_id()
        h = create_host_shared_buffer(64, oid, buffer_id=1)  # READWRITE
        ref = h.tensor((16,), DataType.FLOAT32)
        try:
            args = TaskArgs()
            args.add_tensor(ref, TensorArgType.INPUT)  # READ⊆RW
            args.add_tensor(ref, TensorArgType.OUTPUT_EXISTING)  # WRITE⊆RW
            args.add_tensor(ref, TensorArgType.INOUT)  # RW⊆RW
            assert args.tensor_count() == 3
        finally:
            h.close()


def test_comm_context_abi_matches_python_layout():
    context = task_interface_module._CommContextStruct
    assert tuple(task_interface_module.COMM_CONTEXT_ABI) == (
        ctypes.sizeof(context),
        context.rankId.offset,
        context.windowsIn.offset,
        context.windowsOut.offset,
    )
