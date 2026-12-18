# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the native kernels for the resident MLA pipeline."""

from dataclasses import dataclass
from pathlib import Path

from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration.deploy import deploy, launch, norm_source, prepare_resident, qr_source

__all__ = ["build", "deploy", "launch", "prepare_resident", "norm_source", "qr_source"]


@dataclass
class Program:
    platform: str
    pto_isa_root: object
    kernels: dict


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    root = None if build_dir is None else Path(build_dir)
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)

    def directory(name):
        if root is None:
            return None
        result = root / name
        result.mkdir(parents=True, exist_ok=True)
        return str(result)

    qa = qa_norm.build_core(platform, build_dir=directory("qa_norm"), pto_isa_root=pto_isa_root)
    qkv = window_qkv.build_cores(platform, build_dir=directory("window_qkv"), pto_isa_root=pto_isa_root)
    front = hc_qa.build_core(platform, build_dir=directory("hc_qa"), pto_isa_root=pto_isa_root)
    cache = window_cache.build_core(platform, build_dir=directory("window_cache"), pto_isa_root=pto_isa_root)
    return Program(platform, pto_isa_root, {1: front, qa_norm.KERNEL_ID: qa, 20: cache, **qkv})
