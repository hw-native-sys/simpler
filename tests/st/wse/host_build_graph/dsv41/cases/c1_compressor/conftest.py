# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select or build an isolated, verified 30-Core model for compressor cases."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile


@pytest.fixture
def compressor_profile(tmp_path):
    selected_profile = os.environ.get("DSV41_PROFILE")
    selected_library = os.environ.get("DSV41_MODEL_LIB_DIR")
    if selected_profile or selected_library:
        profile_path = Path(selected_profile) if selected_profile else Path(selected_library).parent / "profile.json"
        profile = json.loads(profile_path.read_text())
    else:
        profile = build_profile(L25_CONFIG, tmp_path / "model")
    assert hashlib.sha256(L25_CONFIG.read_bytes()).hexdigest() == profile["config_sha256"]
    assert profile["hardware"]["core_count"] == 30 and profile["hardware"]["pe_per_core"] == 4
    assert profile["hardware"]["devices_per_gm_domain"] == 4
    recorded_library = Path(profile["lib_dir"]).resolve()
    library = Path(selected_library).resolve() if selected_library else recorded_library
    verified = {}
    for filename, expected in profile["binaries"].items():
        binary = library / Path(filename).resolve().relative_to(recorded_library)
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == expected
        verified[str(binary)] = expected
    profile = dict(profile, lib_dir=str(library), binaries=verified)
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = library
    try:
        yield profile
    finally:
        RuntimeBuilder._LIB_DIR = previous
