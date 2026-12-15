# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the independent native operators used by the original MLA composition."""

from pathlib import Path

from ...common import tensor_transfer
from ...common.exchange import native as exchange
from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration.deploy import deploy, launch, norm_source, prepare_resident, qr_source

__all__ = ["build", "register", "deploy", "launch", "prepare_resident", "norm_source", "qr_source"]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None, wq_b_compensated=False):
    root = None if build_dir is None else Path(build_dir)
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)

    def directory(name):
        if root is None:
            return None
        result = root / name
        result.mkdir(parents=True, exist_ok=True)
        return str(result)

    return dict(
        hc_qa=hc_qa.build(platform, build_dir=directory("hc_qa"), pto_isa_root=pto_isa_root),
        qa_norm=qa_norm.build(platform, build_dir=directory("qa_norm")),
        window_qkv=window_qkv.build(
            platform, build_dir=directory("window_qkv"), pto_isa_root=pto_isa_root, wq_b_compensated=wq_b_compensated
        ),
        window_cache=window_cache.build(platform, build_dir=directory("window_cache"), pto_isa_root=pto_isa_root),
        exchange=exchange.build(platform, build_dir=directory("exchange"), pto_isa_root=pto_isa_root),
        transfers=tensor_transfer.build(platform, build_dir=directory("transfers"), pto_isa_root=pto_isa_root),
    )


def register(worker, built):
    return dict(
        hc_qa=worker.register(built["hc_qa"]),
        qa_norm=worker.register(built["qa_norm"]),
        window_qkv={mode: worker.register(value) for mode, value in built["window_qkv"].items()},
        window_cache=worker.register(built["window_cache"]),
    )
