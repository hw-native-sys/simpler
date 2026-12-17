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

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import tensor_transfer
from ...common.deployment import CORE_LIST_WORDS
from ...common.exchange import native as exchange
from ..hc_qa import program as hc_qa
from ..qa_norm import program as qa_norm
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv
from .kernels.orchestration.deploy import deploy, launch, norm_source, prepare_resident, qr_source

__all__ = ["build", "register", "deploy", "launch", "prepare_resident", "norm_source", "qr_source"]


def build(platform="wsesim", *, flash_norm=False, build_dir=None, pto_isa_root=None):
    root = None if build_dir is None else Path(build_dir)
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)

    def directory(name):
        if root is None:
            return None
        result = root / name
        result.mkdir(parents=True, exist_ok=True)
        return str(result)

    qa = qa_norm.build_core(platform, flash_norm=flash_norm, build_dir=directory("qa_norm"), pto_isa_root=pto_isa_root)
    qkv = window_qkv.build(platform, build_dir=directory("window_qkv"), pto_isa_root=pto_isa_root)
    kv = qkv[18]
    arguments = [*(qa_norm.TENSOR_SIGNATURE * qa_norm.CORES_PER_DEVICE)]
    arguments.extend(kv.sig(i) for i in range(kv.sig_count - kv.scalar_count))
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    parallel = ChipCallable.build(
        signature=arguments + [D.SCALAR] * (1 + 2 * CORE_LIST_WORDS),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(source), build_dir=directory("parallel")
        ),
        children=[(qa_norm.KERNEL_ID, qa), (kv.child_func_id(0), kv.child(0))],
    )
    return dict(
        hc_qa=hc_qa.build(platform, build_dir=directory("hc_qa"), pto_isa_root=pto_isa_root),
        parallel=parallel,
        window_qkv=qkv,
        window_cache=window_cache.build(platform, build_dir=directory("window_cache"), pto_isa_root=pto_isa_root),
        exchange=exchange.build(platform, build_dir=directory("exchange"), pto_isa_root=pto_isa_root),
        transfers=tensor_transfer.build(platform, build_dir=directory("transfers"), pto_isa_root=pto_isa_root),
    )


def register(worker, built):
    return dict(
        hc_qa=worker.register(built["hc_qa"]),
        parallel=worker.register(built["parallel"]),
        window_qkv={mode: worker.register(value) for mode, value in built["window_qkv"].items()},
        window_cache=worker.register(built["window_cache"]),
    )
