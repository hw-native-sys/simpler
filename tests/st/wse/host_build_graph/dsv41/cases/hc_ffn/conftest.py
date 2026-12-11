# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the independent thirty-Core model only for device tests that request it."""

from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile, probe

from .fixtures import input_cache


@pytest.fixture(scope="session")
def hc_ffn_profile(tmp_path_factory):
    return build_profile(L25_CONFIG, tmp_path_factory.mktemp("hc-ffn-runtime"))


@pytest.fixture
def hc_ffn_workspace(tmp_path, st_platform, st_device_ids, hc_ffn_profile):
    if st_platform != "wsesim":
        pytest.skip("The native HC_FFN migration targets wsesim")
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(hc_ffn_profile["lib_dir"])
    try:
        for device in st_device_ids:
            probe(L25_CONFIG, hc_ffn_profile["lib_dir"], device_id=device)
        with input_cache(tmp_path / "inputs"):
            yield tmp_path
    finally:
        RuntimeBuilder._LIB_DIR = previous
