# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qualify co-located device pairs for Direct MPI Fabric tests."""

import pytest

from simpler_setup.a3_fabric import supports_a3_fabric

A2_FABRIC_SKIP = "Direct MPI device domains require A3 Fabric on both allocated devices"


def require_a3_fabric(device):
    if not supports_a3_fabric(device):
        pytest.skip(A2_FABRIC_SKIP)
