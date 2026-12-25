# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native device sources for compositions of the independent Q and Weights operators."""

from pathlib import Path

from ..operators.q import program as q_program
from ..operators.weights import program as weights_program
from . import indexer_runtime


def qw_children(platform="wsesim", *, build_dir, pto_isa_root=None, fused_q=False):
    from .indexer_qw import QW_IDS  # noqa: PLC0415

    root = Path(build_dir)
    return [
        (QW_IDS["q"], q_program.build_core(platform, build_dir=root / "q", fused_q=fused_q, pto_isa_root=pto_isa_root)),
        (
            QW_IDS["weights"],
            weights_program.build_core(platform, build_dir=root / "weights", pto_isa_root=pto_isa_root),
        ),
    ]


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    from .indexer_qw import QW_IDS  # noqa: PLC0415

    children = dict(qw_children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))
    cores = {name: children[kernel] for name, kernel in QW_IDS.items()}
    return indexer_runtime.Program(
        platform,
        Path(build_dir),
        Path(__file__).with_name("indexer_qw.cpp"),
        cores,
    )
