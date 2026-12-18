# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared WSE in-core compiler flag helpers for DSv4.1 operators."""

from simpler_setup.kernel_compiler import KernelCompiler

FLASH_NORM_FLAG = "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"


def compiler_with_flags(platform="wsesim", *extra_flags):
    """Return a KernelCompiler configured with extra simulator in-core flags."""
    if not extra_flags:
        return KernelCompiler(platform)

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), *extra_flags]

    return Compiler(platform)


def flash_norm_compiler(platform="wsesim", *, flash_norm=False):
    """Select the Flash checkpoint RMSNorm epsilon when building layer operators."""
    return compiler_with_flags(platform, FLASH_NORM_FLAG) if flash_norm else KernelCompiler(platform)
