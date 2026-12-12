# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Private native SRAM ABI derived from compressor deploy allocations."""

X, WEIGHT, PARTIAL, GAMMA = 0, 1024, 66560, 82944
QUERY_SOURCE, QUERY_SOURCE_BYTES, LATENT_OUT = 84992, 272, 85376
QUERY_GATHER, MAIN_DESCRIPTOR, EXTENT = 93568, 111104, 131072
