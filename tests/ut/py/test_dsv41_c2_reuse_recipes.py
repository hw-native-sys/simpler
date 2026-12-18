# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host contracts for DSv4.1 C2 reuse Goldens and A5 replay helpers."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.c2_reuse_fa import golden as c2_fa_golden
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend, recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import recipes as hc
from tests.st.wse.host_build_graph.dsv41.cases.layers import c2_recipes
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import recipes as l3_recipes
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as reuse_program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program


class C2ReuseRecipesTest(unittest.TestCase):
    def test_reuse_build_enables_mla(self):
        with (
            patch.object(reuse_program, "build_backbone", return_value={}) as backbone,
            patch.object(reuse_program.fetch, "build_program") as fetch,
        ):
            reuse_program.build(build_dir="build")
        self.assertIs(backbone.call_args.kwargs["flash_norm"], True)
        self.assertIs(fetch.call_args.kwargs["c2_reuse_mla"], True)

    def test_a5_full_tile_and_empty_pool_do_not_clamp_peak_to_zero(self):
        query = np.zeros((1, 16), dtype=np.float32)
        query[0, 0] = 1.0
        full_tile = np.zeros((128, 16), dtype=np.float32)
        full_tile[:, 0] = -1.0  # score = -0.25 on every key, no partial tile
        empty_pool = np.empty((0, 16), dtype=np.float32)
        sink = np.array([-5.0], dtype=np.float32)
        a5 = recipes_attention_rows(query, [full_tile, empty_pool], sink, a5_mla=True)
        wse = recipes_attention_rows(query, [full_tile, empty_pool], sink, a5_mla=False)
        # No partial tile exists, so peak remains -0.25 (probability 1.0) in both modes.
        np.testing.assert_array_equal(a5, wse)

    def test_c2_reuse_fa_golden_uses_a5_mla(self):
        inputs = c2_fa_golden.make_inputs("fixed_batch")
        data = c2_fa_golden.logical_inputs(inputs)
        expected = c2_fa_golden.reference(inputs)["attention"]
        non_a5 = attend(
            data["q"],
            data["window"],
            data["visible"],
            data["sink"],
            data["pool"],
            data["table"],
            data["ids"],
            mode="online",
        ).reshape(16, 32, 512)
        self.assertEqual(expected.shape, (16, 32, 512))
        self.assertTrue(np.any(expected != non_a5))

    def test_measure_tensor_rejects_excessive_per_owner_nrms_within_rtol(self):
        reference = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        # Within elementwise rtol (0.016) at 1%, but exceeds 0.008 per-owner NRMS.
        actual_nrms_fail = np.array([[0.0, 0.0], [10.1, 0.0]], dtype=np.float32)
        result = c2_recipes.measure_tensor(actual_nrms_fail, reference)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "per-owner NRMS exceeded")
        self.assertEqual(result["first_owner"], 1)

    def test_c2_recipes_main_records_predecessor_provenance(self):
        provenance = [dict(layer=2, tensor="compressed_pool", sha256="deadbeef")]

        class FakeRecipes:
            def __init__(self, module_file):
                self.model = SimpleNamespace(__file__=str(module_file))
                self.npu = SimpleNamespace(__version__="fake-npu")
                self.torch = SimpleNamespace(
                    __version__="fake-torch",
                    npu=SimpleNamespace(get_device_name=lambda idx: "AscendA5-fake"),
                    inference_mode=nullcontext,
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "models/deepseek_v4_1/models/modeling_deepseek.py"
            source.parent.mkdir(parents=True)
            source.write_text("# fake\n", encoding="utf-8")
            out_with = root / "out_with"
            out_without = root / "out_without"

            def run_main(out_dir, inp):
                arr = np.zeros((1, 4), dtype=np.float32)
                with (
                    redirect_stdout(io.StringIO()),
                    patch.object(sys, "argv", ["recipes", "--out", str(out_dir)]),
                    patch.object(Path, "cwd", return_value=root),
                    patch.object(hc, "revision", return_value=hc.RECIPES_REVISION),
                    patch.object(c2_recipes, "Recipes", lambda: FakeRecipes(source)),
                ):
                    rc = c2_recipes.main(
                        "l3_c2_reuse",
                        ("l3_c2_reuse",),
                        lambda case: (inp, {"slot0_result": arr}),
                        lambda engine, data: {"slot0_result": arr.copy()},
                        lambda data, actual, expected: {
                            "slot0_result": c2_recipes.measure_tensor(actual["slot0_result"], expected["slot0_result"])
                        },
                    )
                self.assertEqual(rc, 0)
                return json.loads((out_dir / "report.json").read_text(encoding="utf-8"))

            report_with = run_main(out_with, SimpleNamespace(incoming={"provenance": provenance}))
            self.assertEqual(report_with["predecessor_outputs"], provenance)
            self.assertTrue(report_with["passed"])

            report_without = run_main(out_without, {"q": np.zeros((1,), dtype=np.float32)})
            self.assertNotIn("predecessor_outputs", report_without)
            self.assertTrue(report_without["passed"])

    def test_l3_replay_uses_layer_outputs(self):
        inputs = SimpleNamespace(options={"layer": 3})
        outputs = {
            "window": np.zeros((2, 2), dtype=np.uint8),
            "weights": np.ones((8, 1, 6), dtype=np.float32),
            "slot0_result": np.ones((1, 8, 5120), dtype=np.float32),
        }
        with (
            patch.object(l3_recipes.golden, "make_inputs", return_value=inputs),
            patch.object(l3_recipes.golden, "reference", return_value=outputs) as reference,
        ):
            _, expected = l3_recipes.prepare("l3_c2_reuse")
        reference.assert_called_once_with(inputs)
        self.assertIs(expected, outputs)
        actual = {k: v.copy() for k, v in expected.items()}
        actual["slot0_result"][0, 0, 0] += 0.5
        results = l3_recipes.measure(inputs, actual, expected)
        self.assertFalse(results["slot0_result"]["passed"])
        self.assertTrue(results["window"]["passed"])
        actual["window"] = actual["window"].astype(np.int32)
        self.assertFalse(l3_recipes.measure(inputs, actual, expected)["window"]["passed"])
        self.assertTrue(results["weights"]["passed"])

    def test_layer_reference_routes_all_c2_reuse_layers_to_evaluate_recipes(self):
        for layer in (3, 4, 9, 15):
            inp = SimpleNamespace(options={"layer": layer})
            front = dict(dispatch_input="h", choices="c", weights="w")
            experts = dict(expert=[], mapping=[])
            with (
                patch.object(layer_math, "evaluate_recipes", return_value=front) as eval_rec,
                patch.object(layer_math, "evaluate_experts", return_value=experts) as eval_exp,
                patch.object(layer_math, "layer_outputs", return_value={"out": np.zeros(1)}) as out_fn,
            ):
                result = layer_math.layer_reference(inp)
            eval_rec.assert_called_once_with(
                inp, a5_mla=False, a5_mhc=False, wse_mhc=False, wse_wo=False, observations=None, stage_inputs=None
            )
            eval_exp.assert_called_once_with(inp, "h", "c", "w", projection_bf16=True)
            out_fn.assert_called_once_with(inp, dict(front, **experts))
            self.assertIn("out", result)

    def test_c2_reuse_build_specs_enable_c2_reuse_mla_macro(self):
        for reuse in (False, True):
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    program.KernelCompiler, "compile_incore", autospec=True, side_effect=StopIteration
                ) as compile_core,
                self.assertRaises(StopIteration),
            ):
                program.build_program(tmp, **({"c2_reuse_mla": True} if reuse else {}))
            flags = compile_core.call_args.args[0]._sim_incore_compile_flags("")
            self.assertEqual("-DDSV41_C2_REUSE_MLA" in flags, reuse)
