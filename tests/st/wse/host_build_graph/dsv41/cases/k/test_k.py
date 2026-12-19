# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source whole-operator cases executed through native production programs."""

import os

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.k.application import cases
from tests.st.wse.host_build_graph.dsv41.cases.k.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.runtime("host_build_graph"),
]


@pytest.mark.parametrize("case", cases)
def test_k(request, case, tmp_path, st_device_ids):
    run_case(
        case,
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        pto_isa_root=None,
        device_ids=st_device_ids,
    )


def test_four_pe_tree(request, tmp_path, st_device_ids):
    run_case(
        "tree_sensitive",
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        k_postprocess="four_pe",
        device_ids=st_device_ids,
    )


@pytest.mark.parametrize("source_mode", ("external", "latent", "cache"))
def test_k_public_binding(request, source_mode, tmp_path, st_device_ids):
    run_case(
        "pipeline",
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        pto_isa_root=None,
        source_mode=source_mode,
        device_ids=st_device_ids,
    )


def test_k_remapped(request, tmp_path, st_device_ids):
    run_case(
        "pipeline",
        tmp_path,
        profile=os.environ["DSV41_PROFILE"],
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        source_mode="latent",
        placement=((17, 3, 25, 8, 1, 29, 12, 6), (), (), ()),
    )


def test_k_shared_kernel_id(request, tmp_path, st_device_ids):
    """Compute, latent gather, copy and fence share one child table."""
    run_case(
        "pipeline",
        tmp_path,
        profile=os.environ["DSV41_PROFILE"],
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        source_mode="external_cache",
    )
