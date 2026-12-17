# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qualify co-located device pairs for Direct MPI Fabric tests."""

import json
import os
import platform as host_platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

# Fabric V2 coverage on the mixed pool requires an A3 allocation.
A2_FABRIC_SKIP = "Direct MPI device domains require A3 Fabric on both allocated devices"

_DEVICE_SOC_PROBE = """
import ctypes
import json
import sys

acl = ctypes.CDLL("libascendcl.so")
acl.aclInit.argtypes = [ctypes.c_char_p]
acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
acl.aclrtGetSocName.restype = ctypes.c_char_p

def check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with code {code}")

check(acl.aclInit(None), "aclInit")
device = int(sys.argv[1])
try:
    check(acl.aclrtSetDevice(device), f"aclrtSetDevice({device})")
    try:
        soc = acl.aclrtGetSocName()
        if not soc:
            raise RuntimeError(f"aclrtGetSocName returned no model for device {device}")
    finally:
        check(acl.aclrtResetDevice(device), f"aclrtResetDevice({device})")
finally:
    check(acl.aclFinalize(), "aclFinalize")
print(json.dumps(soc.decode()))
"""


def require_a3_fabric(device):
    # CI allocates two same-model devices on one host. ACL caches the SoC
    # process-wide, so bind one allocated device and query the host once.
    result = subprocess.run(
        [sys.executable, "-c", _DEVICE_SOC_PROBE, str(device)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        pytest.fail(f"SoC probe failed on allocated device {device}: {result.stderr}")
    try:
        model = json.loads(result.stdout)
    except ValueError:
        pytest.fail(f"Invalid SoC probe output on allocated device {device}: {result.stdout!r}")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", model):
        pytest.fail(f"Invalid SoC model on allocated device {device}: {model!r}")

    cann_root = os.environ.get("ASCEND_HOME_PATH")
    if not cann_root:
        pytest.fail("ASCEND_HOME_PATH is required to resolve the SoC platform configuration")
    arch_dirs = (
        ("x86_64-linux", "aarch64-linux") if host_platform.machine() == "x86_64" else ("aarch64-linux", "x86_64-linux")
    )
    for arch_dir in arch_dirs:
        config = Path(cann_root) / arch_dir / "data" / "platform_config" / f"{model}.ini"
        if config.is_file():
            break
    else:
        pytest.fail(f"No CANN platform configuration for SoC {model!r} under {cann_root}")
    families = []
    for line in config.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "Short_SoC_version":
            families.append(value.strip())
    if families == ["Ascend910B"]:
        pytest.skip(A2_FABRIC_SKIP)
    if families != ["Ascend910_93"]:
        pytest.fail(f"Unrecognized Short_SoC_version in {config}: {families!r}")
