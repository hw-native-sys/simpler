# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned CANN Recipes operators on the fixed C1 layer fixture."""

from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_recipes import main
from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import golden

if __name__ == "__main__":
    raise SystemExit(main("l24_c1_reindex", golden))
