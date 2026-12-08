# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent original golden, requiring real verified L20/L24 producers."""

import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.layers import l25_c1_reuse as golden


def prepare(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = golden.make_inputs("l25_c1_reuse")
    expected = golden.reference(inputs)
    np.savez(work / "expected.npz", **expected)
    manifest = {
        "layer": 25,
        "predecessors": inputs.incoming["provenance"],
        "golden_fields": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            }
            for name, value in expected.items()
        },
    }
    (work / "input-manifest.json").write_text(json.dumps(manifest, indent=2))
    return inputs, expected
