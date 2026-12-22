# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Global domain profiles shared with the extension-free MPI launcher."""

GLOBAL_DOMAIN_PROFILE_SIM = "sim"
GLOBAL_DOMAIN_PROFILE_A3_FABRIC = "a3-fabric-v1"
GLOBAL_DOMAIN_PROFILE_A5_FABRIC = "a5-fabric-v1"
FABRIC_PROFILE_BY_PLATFORM = {
    "a2a3": GLOBAL_DOMAIN_PROFILE_A3_FABRIC,
    "a5": GLOBAL_DOMAIN_PROFILE_A5_FABRIC,
}
