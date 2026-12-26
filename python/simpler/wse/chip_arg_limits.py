# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed capacities shared by the WSE Host binding and orchestration runtime."""

from _task_interface import (
    WSE_CHIP_MAX_SCALAR_ARGS as MAX_SCALAR_ARGS,
)
from _task_interface import (
    WSE_CHIP_MAX_SIGNATURE_ARGS as MAX_SIGNATURE_ARGS,
)
from _task_interface import (
    WSE_CHIP_MAX_TENSOR_ARGS as MAX_TENSOR_ARGS,
)

__all__ = ["MAX_SCALAR_ARGS", "MAX_SIGNATURE_ARGS", "MAX_TENSOR_ARGS"]
