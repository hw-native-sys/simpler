# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Case helpers shared by the DSV41 host runners."""

from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS

SWAPPED_CORE_IDS = (DEFAULT_CORE_IDS[-1], *DEFAULT_CORE_IDS[1:-1], DEFAULT_CORE_IDS[0])
