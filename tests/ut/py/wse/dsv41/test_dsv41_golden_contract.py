# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WO contracts from kernel-lib tests/test_dsv41_golden_contract.py."""

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import golden as wo


class GoldenContracts(unittest.TestCase):
    def test_wo_returns_current_owner_slices(self):
        result = np.arange(8 * 5120, dtype=np.float32).reshape(8, 5120)
        inputs = {"fixture": object()}
        with (
            patch.object(wo, "logical_inputs", return_value={"codes": inputs["fixture"]}) as logical,
            patch.object(wo, "compute", return_value=result) as project,
        ):
            expected = wo.reference(inputs)
        logical.assert_called_once_with(inputs)
        project.assert_called_once_with(codes=inputs["fixture"])
        self.assertEqual(set(expected), {"attention_out"})
        shards = expected["attention_out"]
        self.assertEqual(shards.shape, (80, 8, 64))
        self.assertEqual(shards.dtype, result.dtype)
        for owner, shard in enumerate(shards):
            np.testing.assert_array_equal(shard, result[:, 64 * owner : 64 * (owner + 1)])

    def test_reference_dependency_direction(self):
        root = Path(wo.__file__).parents[2]
        shared = root / "reference"
        paths = [
            Path(wo.__file__),
            *(shared / name for name in ("generated_inputs.py", "numerics.py", "projection.py", "quant.py")),
        ]
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    self.assertFalse(
                        name == "models.dsv41.operators" or name.startswith("models.dsv41.operators."), (path, name)
                    )
                    self.assertFalse(name.startswith("tests.st.wse.host_build_graph.dsv41.operators"), (path, name))
                    if path.parent == shared:
                        self.assertFalse(
                            name.startswith("tests.st.wse.host_build_graph.dsv41.reference.operators"), (path, name)
                        )
