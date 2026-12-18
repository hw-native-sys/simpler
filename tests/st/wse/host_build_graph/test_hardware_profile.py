# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A test model has independent binaries and leaves shared defaults intact."""

import pytest

from tests.st.wse.build_profile import L25_CONFIG, build_profile, probe

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.manual(["wsesim"])
def test_l25_30core_profile_isolated(tmp_path, st_device_ids):
    manifest = build_profile(L25_CONFIG, tmp_path / "runtime")
    assert manifest["hardware"]["core_count"] == 30
    assert probe(L25_CONFIG, manifest["lib_dir"], st_device_ids[0])["core_count"] == 30
