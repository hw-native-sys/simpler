# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import os
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile


@pytest.fixture(scope="session")
def window_qkv_profile(tmp_path_factory):
    return build_profile(L25_CONFIG, tmp_path_factory.mktemp("window-qkv-runtime"))


@pytest.fixture
def window_qkv_fixture_root(tmp_path, st_platform, window_qkv_profile):
    if st_platform != "wsesim":
        pytest.skip("The native window_qkv fixture targets wsesim")
    root = Path(os.environ.get("DSV41_FIXTURES", str(tmp_path / "fixtures"))).resolve()
    checkout = Path(__file__).resolve().parents[7]
    if root.is_relative_to(checkout):
        raise ValueError("generated operands must be outside the Simpler checkout")
    root.mkdir(parents=True, exist_ok=True)

    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(window_qkv_profile["lib_dir"])
    try:
        yield root
    finally:
        RuntimeBuilder._LIB_DIR = previous
