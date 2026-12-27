# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program and Kernel initialization share one resource contract per runtime.

Read the declarations from the built libraries. Each context derives its
own grant from the supported resources and the available identity directory.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from tests.ut.py.hardware.test_kernel_mode_c_api import RuntimeEnv

_PROJECT_ROOT = Path(__file__).resolve().parents[4]

#: Mirrors `PTO_PIPELINE_MAX_RESOURCES` in runtime_c_api.h. The assertions below name the depth
#: each runtime declares, so a declaration change shows up here as a failing expectation rather
#: than as a silently rescaled one.
#:
#: A program declaration carries no limit: it is what the runtime can support, and what a context
#: uses is the grant it is given, which every per-run resource is built to.
_UNLIMITED_DEPTH = 0xFFFFFFFF
_MAX_RESOURCES = 8
_CONTRACT_ABI_VERSION = 3


class _PipelineResource(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("resource_class", ctypes.c_uint32),
        ("bytes_per_copy", ctypes.c_uint64),
    ]


class _PipelineContract(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("resource_count", ctypes.c_uint32),
        ("pipeline_depth", ctypes.c_uint32),
        ("resources", _PipelineResource * _MAX_RESOURCES),
    ]


def _load(arch: str, runtime: str, variant: str = "onboard") -> ctypes.CDLL:
    path = _PROJECT_ROOT / "build" / "lib" / arch / variant / runtime / "libhost_runtime.so"
    if not path.exists():
        pytest.skip(f"{path} not built")
    if variant == "sim":
        ctypes.CDLL(str(_PROJECT_ROOT / "build/lib/libcpu_sim_context.so"), mode=ctypes.RTLD_GLOBAL)
    # RTLD_LOCAL, as the worker loads it: two runtimes export the same entry names, so a globally
    # scoped load would make the second one's calls land in the first.
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    lib.get_pipeline_contract.restype = ctypes.POINTER(_PipelineContract)
    lib.get_pipeline_contract.argtypes = []
    lib.build_kernel_pipeline_contract_impl.restype = ctypes.c_int
    lib.build_kernel_pipeline_contract_impl.argtypes = [ctypes.POINTER(RuntimeEnv), ctypes.POINTER(_PipelineContract)]
    return lib


def _program_depth(lib: ctypes.CDLL) -> int:
    contract = lib.get_pipeline_contract()
    assert contract, "get_pipeline_contract returned null"
    assert contract.contents.abi_version == _CONTRACT_ABI_VERSION
    return int(contract.contents.pipeline_depth)


def _kernel_contract(lib: ctypes.CDLL) -> _PipelineContract:
    env = RuntimeEnv()
    out = _PipelineContract()
    rc = lib.build_kernel_pipeline_contract_impl(ctypes.byref(env), ctypes.byref(out))
    assert rc == 0, f"build_kernel_pipeline_contract_impl reported {rc}"
    return out


@pytest.mark.requires_toolkit
@pytest.mark.parametrize("arch", [pytest.param(arch, marks=pytest.mark.platforms([arch])) for arch in ("a2a3", "a5")])
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_program_and_kernel_share_the_runtime_grant(arch, runtime):
    lib = _load(arch, runtime)
    program = lib.get_pipeline_contract().contents
    kernel = _kernel_contract(lib)
    assert kernel.abi_version == program.abi_version == _CONTRACT_ABI_VERSION
    assert kernel.pipeline_depth == program.pipeline_depth == _UNLIMITED_DEPTH
    assert kernel.resource_count == program.resource_count
    for index in range(kernel.resource_count):
        assert kernel.resources[index].kind == program.resources[index].kind
        assert kernel.resources[index].resource_class == program.resources[index].resource_class


@pytest.mark.ut_arches("wse")
def test_wse_keeps_heap_and_image_delivered_per_run():
    lib = _load("wse", "host_build_graph", "sim")
    assert _program_depth(lib) == _UNLIMITED_DEPTH
    contract = lib.get_pipeline_contract().contents
    # Heap and runtime image are delivered; the PE stream is an execution handle.
    assert [(r.kind, r.resource_class) for r in contract.resources[: contract.resource_count]] == [
        (1, 0),
        (3, 0),
        (6, 2),
    ]
