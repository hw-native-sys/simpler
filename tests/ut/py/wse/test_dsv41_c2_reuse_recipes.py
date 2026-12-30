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
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import recipes as c2_recipes
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend, recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_reuse_fa import golden as c2_fa_golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as l3_recipes
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as reuse_program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program


class C2ReuseRecipesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._fixtures_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._fixtures_dir.cleanup)
        cls._env_patch = patch.dict(os.environ, {"DSV41_FIXTURES": cls._fixtures_dir.name})
        cls._env_patch.start()
        cls.addClassCleanup(cls._env_patch.stop)

    def test_reuse_build_enables_mla(self):
        with (
            tempfile.TemporaryDirectory() as build_dir,
            patch.object(reuse_program.mla, "mla_children", return_value=[]) as front,
            patch.object(reuse_program.attention, "fa_children", return_value=[]) as attention,
            patch.object(reuse_program.ffn, "local_tail_children", return_value=[]),
            patch.object(KernelCompiler, "compile_orchestration"),
        ):
            reuse_program.build_reuse(build_dir=build_dir)
        self.assertTrue(front.call_args.kwargs["c2_reuse"])
        self.assertNotIn("recipes_bf16", front.call_args.kwargs)
        self.assertTrue(attention.call_args.kwargs["c2_reuse"])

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
                    patch.object(c2_recipes, "revision", return_value=c2_recipes.RECIPES_REVISION),
                    patch.object(c2_recipes, "layer_engine", lambda: FakeRecipes(source)),
                ):
                    rc = c2_recipes.c2_main(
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

    def test_l25_standalone_reindexes_visible_history(self):
        inputs = context.make_inputs(25, "l25_c1_reuse_standalone")
        ids = inputs.incoming["ids"]
        self.assertEqual(len(ids), 8)
        for token, row in enumerate(ids):
            np.testing.assert_array_equal(row, np.arange(inputs.options["index_start"] + token + 1))

    def test_l3_replay_keeps_native_inputs_out_of_golden(self):
        inputs = context.make_inputs(3, "l3_c2_reuse_standalone")
        incoming = inputs.incoming
        provenance = [{"layer": 2, "tensor": "compressed_pool"}]
        incoming["provenance"] = provenance
        with patch.object(l3_recipes, "make_inputs", return_value=inputs):
            _, expected = l3_recipes.prepare("l3_c2_reuse")
            incoming["pool"].fill(0)
            for row in incoming["ids"]:
                row.fill(0)
            execution, replayed = l3_recipes.prepare("l3_c2_reuse")

        self.assertIs(execution, inputs)
        self.assertIs(execution.incoming, incoming)
        self.assertIs(execution.incoming["provenance"], provenance)
        self.assertFalse(execution.incoming["pool"].any())
        self.assertFalse(any(row.any() for row in execution.incoming["ids"]))
        self.assertEqual(replayed.keys(), expected.keys())
        for name, value in expected.items():
            np.testing.assert_array_equal(replayed[name], value, err_msg=name)

    def test_l3_replay_uses_layer_outputs(self):
        inputs = SimpleNamespace(options={"layer": 3})
        expected = {
            "window": np.zeros((2, 2), dtype=np.uint8),
            "weights": np.ones((8, 1, 6), dtype=np.float32),
            "slot0_result": np.ones((1, 8, 5120), dtype=np.float32),
        }
        actual = {k: v.copy() for k, v in expected.items()}
        actual["slot0_result"][0, 0, 0] += 0.5
        results = l3_recipes.measure_replay(inputs, actual, expected)
        self.assertFalse(results["slot0_result"]["passed"])
        self.assertTrue(results["window"]["passed"])
        actual["window"] = actual["window"].astype(np.int32)
        self.assertFalse(l3_recipes.measure_replay(inputs, actual, expected)["window"]["passed"])
        self.assertTrue(results["weights"]["passed"])

    def test_layer_reference_routes_all_c2_reuse_layers_to_evaluate_recipes(self):
        for layer in (3, 4, 9, 15):
            inp = SimpleNamespace(options={"layer": layer})
            result_data = dict(dispatch_input="h", choices="c", weights="w")
            with (
                patch.object(layer_math, "evaluate_recipes", return_value=result_data) as eval_rec,
                patch.object(layer_math, "layer_outputs", return_value={"out": np.zeros(1)}) as out_fn,
            ):
                result = layer_math.layer_reference(inp)
            eval_rec.assert_called_once_with(
                inp, a5_mla=False, a5_mhc=False, wse_mhc=False, owner_front=False, observations=None
            )
            out_fn.assert_called_once_with(inp, result_data)
            self.assertIn("out", result)

    def test_c2_reuse_build_specs_enable_c2_reuse_mla_macro(self):
        for reuse in (False, True):
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    KernelCompiler, "compile_incore", autospec=True, side_effect=StopIteration
                ) as compile_core,
                self.assertRaises(StopIteration),
            ):
                program.fa_children(build_dir=tmp, c2_reuse=reuse)
            flags = compile_core.call_args.args[0]._sim_incore_compile_flags("")
            self.assertEqual("-DDSV41_C2_REUSE_MLA" in flags, reuse)
