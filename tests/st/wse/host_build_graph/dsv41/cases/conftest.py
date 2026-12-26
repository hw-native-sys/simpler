# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cache compiled DSv4.1 simulation kernels."""

import functools
import platform
import sys
from pathlib import Path

import pytest


@pytest.fixture
def dsv41_compilation_cache(monkeypatch):
    from simpler_setup import scene_test_cache  # noqa: PLC0415
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415
    from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

    original = KernelCompiler.compile_incore

    @functools.wraps(original)
    def cached(compiler, source_path, core_type="aiv", pto_isa_root=None, extra_include_dirs=None, build_dir=None):
        def compile_binary():
            return original(compiler, source_path, core_type, pto_isa_root, extra_include_dirs, build_dir)

        if compiler.platform != "wsesim":
            return compile_binary()
        token = compiler.incore_compile_cache_token(core_type)
        if "wse_tile_probe" in token:
            return compile_binary()
        root = Path(pto_isa_root or ensure_pto_isa_root())
        include_dirs = [root / "include", root / "include/pto", *compiler.get_incore_include_dirs()]
        include_dirs.extend(extra_include_dirs or ())
        key = scene_test_cache.compile_artifact_key(
            dict(
                kind="dsv41_wse_incore",
                platform=compiler.platform,
                host_platform=sys.platform,
                host_machine=platform.machine(),
                compiler=token,
            ),
            [(source_path, include_dirs), (compiler.platform_dir / "include/wse/linx_kernel_entry.h", include_dirs)],
        )
        return scene_test_cache.get_or_compile_incore(key, compile_binary)

    monkeypatch.setattr(KernelCompiler, "compile_incore", cached)
