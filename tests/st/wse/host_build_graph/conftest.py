# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE simulations with an explicit multi-Device memory domain."""

import fcntl
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile


@pytest.fixture(scope="session")
def _shared_domain_build(tmp_path_factory):
    # Resource cases run in separate processes. Share the incremental CMake
    # build under a lock and stage private libraries for each pytest session.
    cache = RuntimeBuilder._CACHE_DIR / "wse" / "shared-domain"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return build_profile(L25_CONFIG, tmp_path_factory.mktemp("shared-domain"), cache_dir=cache)


@pytest.fixture
def shared_domain_profile(_shared_domain_build, monkeypatch):
    """Opt into the four-Device domain only for tests of shared resources."""
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(_shared_domain_build["lib_dir"]))
    return _shared_domain_build
