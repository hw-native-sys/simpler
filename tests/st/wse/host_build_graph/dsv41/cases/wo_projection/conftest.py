# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select an isolated 30-Core model before constructing the WO projection Worker."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile


@pytest.fixture
def wo_profile(tmp_path, monkeypatch):
    profile = os.environ.get("DSV41_PROFILE")
    library = os.environ.get("DSV41_MODEL_LIB_DIR")
    if profile or library:
        path = Path(profile) if profile else Path(library).parent / "profile.json"
        if path.is_dir():
            path = path / "profile.json"
        manifest = json.loads(path.read_text())
        library_root = Path(library or manifest["lib_dir"]).resolve(strict=True)
        assert library_root == Path(manifest["lib_dir"]).resolve(strict=True)
    else:
        manifest = build_profile(L25_CONFIG, tmp_path / "model")
        library_root = Path(manifest["lib_dir"])
    assert manifest["config_sha256"] == hashlib.sha256(L25_CONFIG.read_bytes()).hexdigest()
    assert manifest["hardware"] == json.loads(L25_CONFIG.read_text())["hardware"]
    for binary, expected in manifest["binaries"].items():
        assert hashlib.sha256(Path(binary).read_bytes()).hexdigest() == expected
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", library_root)
    if "DSV41_FIXTURES" not in os.environ:
        monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    return manifest
