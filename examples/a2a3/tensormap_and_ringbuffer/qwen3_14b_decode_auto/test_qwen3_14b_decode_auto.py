#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST wrapper for the device-resident Qwen3-14B decode driver."""

import importlib.util
import sys
from pathlib import Path

import pytest

from simpler_setup.scene_test import standalone_pytest_options

HERE = Path(__file__).resolve().parent
_AUTO = {
    "orchestration_source": HERE / "kernels/orchestration/decode_fwd_layers.cpp",
    "orchestration_function": "qwen_auto_entry",
}
_DRIVER_NAME = "_qwen3_14b_a2a3_tmr_driver"


def _driver():
    cached = sys.modules.get(_DRIVER_NAME)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(_DRIVER_NAME, HERE.parent / "qwen3_14b_decode" / "main.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the Qwen3-14B decode driver")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_DRIVER_NAME] = module
    spec.loader.exec_module(module)
    return module


def _prepare_auto(platform):
    _driver().run([], platform, compile_only=True, **_AUTO)


@pytest.mark.precompile(prepare=_prepare_auto)
@pytest.mark.manual
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
def test_qwen3_14b_decode_auto(st_platform, st_device_ids, request):
    assert _driver().run(st_device_ids, st_platform, **_AUTO, **standalone_pytest_options(request)) == 0


if __name__ == "__main__":
    sys.exit(_driver().main(case_name="AutoDepBatch16Seq3500", **_AUTO))
