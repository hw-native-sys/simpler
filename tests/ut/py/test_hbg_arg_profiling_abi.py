# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""HBG argument objects cross orchestration/runtime profiling configurations."""

import ctypes
import os
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_PROBE = r"""
#include "host_build_graph/types.h"
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT size_t args_size(int core) { return core ? sizeof(CoreTaskArgs) : sizeof(GraphTaskArgs); }
EXPORT void *make_boundary() {
    GraphTaskArgs supplied;
    supplied.add_scalar(5.0F, 6.0F);
    auto *params = new GraphTaskArgs;
    params->gen_scalar_params_from_args(supplied);
    return params;
}
EXPORT void *make_core(const void *boundary) {
    const auto &params = *static_cast<const GraphTaskArgs *>(boundary);
    auto *args = new CoreTaskArgs;
    args->add_scalar(params.scalar(0), params.scalar(1));
    return args;
}
EXPORT int boundary_inherits(const void *boundary) {
    const auto &params = *static_cast<const GraphTaskArgs *>(boundary);
    return params.scalar_dynamic(0) && params.scalar_origin(0) == params.scalar_slot_base();
}
EXPORT int core_inherits(const void *core, const void *boundary) {
    const auto &args = *static_cast<const CoreTaskArgs *>(core);
    const auto &params = *static_cast<const GraphTaskArgs *>(boundary);
    return args.scalar_dynamic(0) && args.scalar_origin(0) == params.scalar_slot_base();
}
EXPORT uint64_t core_value(const void *core) {
    uint64_t values[CORE_MAX_SCALAR_ARGS]{};
    static_cast<const CoreTaskArgs *>(core)->pack_scalars(values);
    return values[0];
}
EXPORT void destroy(void *core, void *boundary) {
    delete static_cast<CoreTaskArgs *>(core);
    delete static_cast<GraphTaskArgs *>(boundary);
}
"""


@pytest.fixture(scope="module")
def profiling_consumers(tmp_path_factory):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    assert shutil.which(compiler[0]), f"C++ compiler is required: {compiler[0]}"
    root = tmp_path_factory.mktemp("hbg_arg_profiling")
    source = root / "probe.cpp"
    source.write_text(_PROBE)
    libraries = []
    link = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    includes = ["src/common", "src/common/task_interface", "src/common/platform/include", "src/common/log/include"]
    for dfx in (0, 1):
        target = root / f"probe_{dfx}.so"
        command = [*compiler, "-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden", *link, f"-DSIMPLER_DFX={dfx}"]
        for path in includes:
            command += ["-I", str(_ROOT / path)]
        result = subprocess.run(
            [*command, str(source), "-o", str(target)], capture_output=True, text=True, timeout=60, check=False
        )
        assert result.returncode == 0, result.stdout + result.stderr
        library = ctypes.CDLL(str(target))
        library.args_size.argtypes = [ctypes.c_int]
        library.args_size.restype = ctypes.c_size_t
        library.make_boundary.restype = ctypes.c_void_p
        library.make_core.argtypes = [ctypes.c_void_p]
        library.make_core.restype = ctypes.c_void_p
        library.boundary_inherits.argtypes = [ctypes.c_void_p]
        library.boundary_inherits.restype = ctypes.c_int
        library.core_inherits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        library.core_inherits.restype = ctypes.c_int
        library.core_value.argtypes = [ctypes.c_void_p]
        library.core_value.restype = ctypes.c_uint64
        library.destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        library.destroy.restype = None
        libraries.append(library)
    return libraries


@pytest.mark.parametrize("producer_dfx,consumer_dfx", [(1, 0), (0, 1)])
def test_boundary_and_core_scalar_inheritance_crosses_profiling_builds(profiling_consumers, producer_dfx, consumer_dfx):
    producer = profiling_consumers[producer_dfx]
    consumer = profiling_consumers[consumer_dfx]
    # A foreign reader must agree on the object extent before dereferencing it.
    for core in (0, 1):
        assert producer.args_size(core) == consumer.args_size(core), "DFX must preserve the public argument ABI"
    boundary = producer.make_boundary()
    core = producer.make_core(boundary)
    try:
        assert consumer.boundary_inherits(boundary) == 1
        assert consumer.core_inherits(core, boundary) == 1
        expected = struct.unpack("=I", struct.pack("=f", 5.0))[0]
        assert consumer.core_value(core) == expected
    finally:
        producer.destroy(core, boundary)
