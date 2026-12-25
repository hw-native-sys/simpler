# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Query Host SDMA mapping in a disposable ACL process."""

import ctypes
import json
import sys

ACL_RT_HAC_TYPE_SDMA = 6


def _check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} failed: rc={rc}")


def host_sdma_capabilities(devices):
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
    acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
    acl.aclrtHostMemMapCapabilities.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    _check(acl.aclInit(None), "aclInit")
    capabilities = []
    try:
        for device in devices:
            _check(acl.aclrtSetDevice(device), f"aclrtSetDevice({device})")
            try:
                value = ctypes.c_int(-1)
                rc = acl.aclrtHostMemMapCapabilities(device, ACL_RT_HAC_TYPE_SDMA, ctypes.byref(value))
                if rc or value.value not in (0, 1):
                    raise RuntimeError(f"aclrtHostMemMapCapabilities: device={device}, rc={rc}, value={value.value}")
                capabilities.append(value.value)
            finally:
                _check(acl.aclrtResetDevice(device), f"aclrtResetDevice({device})")
    finally:
        _check(acl.aclFinalize(), "aclFinalize")
    return capabilities


if __name__ == "__main__":
    print(json.dumps(host_sdma_capabilities(map(int, sys.argv[1:]))))
