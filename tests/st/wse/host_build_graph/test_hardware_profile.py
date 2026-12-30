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

from tests.st.wse.build_profile import L0_L39_CONFIG, build_profile, load_profile, probe

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.manual(["wsesim"])
def test_120core_profile_isolated(tmp_path, st_device_ids):
    manifest = build_profile(L0_L39_CONFIG, tmp_path / "runtime")
    assert manifest["hardware"]["core_count"] == 120
    result = probe(L0_L39_CONFIG, manifest["lib_dir"], st_device_ids[0])
    assert result["core_count"] == 120
    assert result["last_Core_bytes"] == (160 << 20) - (2 << 20)


def test_partial_profile_keeps_default_sections(tmp_path):
    config = tmp_path / "hardware-only.json"
    config.write_text('{"hardware": {"sram_bytes_per_core": 123}}')
    profile = load_profile(config)
    assert profile["hardware"]["sram_bytes_per_core"] == 123
    assert profile["runtime"]["sram_reserve_bytes_per_core"] == 262144
