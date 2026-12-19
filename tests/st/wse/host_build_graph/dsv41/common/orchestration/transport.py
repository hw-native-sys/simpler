# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordered endpoint metadata binding."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

DIRECTORY_SIGNATURE = [D.INOUT] + [D.IN] * 20 + [D.SCALAR] * 9


def build_directory(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Bind at most twenty source endpoints into an existing metadata directory.

    Scalars are first, count, packed two-bit child indices, four physical Device
    IDs and two packed five-bit Core words. Source logical order is caller-owned.
    PE zero writes metadata only. Payload bytes are never copied by this entry.
    """
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    binary = compiler.compile_incore(
        str(Path(__file__).with_name("directory.cpp")),
        core_type="",
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
    )
    return CoreCallable.build(signature=DIRECTORY_SIGNATURE, binary=binary)
