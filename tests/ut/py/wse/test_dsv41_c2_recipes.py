# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C2 host contracts. Production execution is covered by the separate A5 replay."""

import os
import runpy
import sys
import tempfile
import unittest
from io import StringIO
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import recipes as c2_recipes
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import query_and_weight
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import layer_outputs
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import golden as layer_replay
from tests.st.wse.host_build_graph.dsv41.cases.operators.c2_compressor import golden as compressor
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import golden as engram_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import inputs as engram_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw import golden as qw
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden as c1_recipes
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden as recipes
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program as full
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as compressor_program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_program


class C2Recipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._fixtures_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._fixtures_dir.cleanup)
        cls._env_patch = patch.dict(os.environ, {"DSV41_FIXTURES": cls._fixtures_dir.name})
        cls._env_patch.start()
        cls.addClassCleanup(cls._env_patch.stop)

    def test_c1_replay_scores_all_visible_positions_before_topk(self):
        inputs, _, _ = c1_recipes.prepare("history_513")
        assert isinstance(inputs["selection_scores"], list)
        self.assertEqual(len(inputs["selection_scores"]), 8)
        self.assertEqual(np.shape(inputs["ids"]), (8, 512))
        for token, (scores, positions) in enumerate(inputs["selection_scores"]):
            self.assertEqual(len(scores), 514 + token)
            np.testing.assert_array_equal(positions, np.arange(len(scores)))

    def test_full_build_enables_flash_norm(self):
        import inspect  # noqa: PLC0415
        from unittest.mock import Mock  # noqa: PLC0415

        from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as key  # noqa: PLC0415

        front_impl = full.mla_program.mla_children
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(full.mla_program, "mla_children", return_value=[]) as front,
            patch.object(full.compressor, "flash_norm_compiler") as norm,
            patch.object(full.compressor, "CoreCallable"),
            patch.object(full.compressor, "k_children", return_value=[(132, Mock())]) as key_build,
            patch.object(full.index.q, "build_core") as q_build,
            patch.object(full.index.weights, "build_core"),
            patch.object(full.retrieval, "scan_children", return_value=[]),
            patch.object(full.attention, "fa_children", return_value=[]),
            patch.object(full.ffn, "local_tail_children", return_value=[]),
            patch.object(full, "checked_children"),
            patch.object(KernelCompiler, "compile_orchestration"),
        ):
            full.build_full(build_dir=tmp)
        self.assertNotIn("recipes_bf16", front.call_args.kwargs)
        self.assertIs(
            front.call_args.kwargs.get("flash_norm", inspect.signature(front_impl).parameters["flash_norm"].default),
            True,
        )
        self.assertIs(q_build.call_args.kwargs["fused_q"], True)
        self.assertIs(
            key_build.call_args.kwargs.get("fused_k", inspect.signature(key.k_children).parameters["fused_k"].default),
            True,
        )
        self.assertIs(norm.call_args.kwargs["flash_norm"], True)

    def test_qw_prepare_uses_fused_query_and_enforces_exact_rules(self):
        _, expected, rules = qw.prepare("fixed_batch")
        old, _ = query_and_weight(qw.make_inputs("fixed_batch"))
        old = old.reshape(8, 32, 68)
        for name, value in (("index_q", old[..., :64]), ("index_scale", old[..., 64:])):
            result = qw.tolerances.measure(value, expected[name], rules[name])
            self.assertFalse(result["passed"])
            assert isinstance(result["bad"], int)
            self.assertGreater(result["bad"], 0)
            perturbed = expected[name].copy()
            perturbed.ravel()[0] ^= 1
            single = qw.tolerances.measure(perturbed, expected[name], rules[name])
            self.assertFalse(single["passed"])
            self.assertEqual(single["bad"], 1)

    def test_measure_tensor_per_owner_nrms_and_zero_reference(self):
        # A small-norm owner error must not be masked by a large-norm owner.
        reference = np.array([[1.0], [100.0]], "f4")
        actual = reference.copy()
        actual[0] += 0.01
        result = c2_recipes.measure_tensor(actual, reference)
        self.assertEqual(result["bad"], 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "per-owner NRMS exceeded")
        self.assertEqual(result["first_owner"], 0)

        # Within elementwise rtol (0.016) at 1%, but exceeds 0.008 per-owner NRMS.
        reference_rtol = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        actual_rtol = np.array([[0.0, 0.0], [10.1, 0.0]], dtype=np.float32)
        result_rtol = c2_recipes.measure_tensor(actual_rtol, reference_rtol)
        self.assertFalse(result_rtol["passed"])
        self.assertEqual(result_rtol["reason"], "per-owner NRMS exceeded")
        self.assertEqual(result_rtol["first_owner"], 1)

        # Zero-reference owner: exact zero passes; any nonzero error fails both replay and WSE checks.
        zero_ref = np.array([[0.0], [10.0]], "f4")
        self.assertTrue(c2_recipes.measure_tensor(zero_ref.copy(), zero_ref)["passed"])
        self.assertTrue(
            layer_outputs.measure_owner(zero_ref[0], zero_ref[0], atol=0.002, rtol=0.016, max_nrms=0.008)["passed"]
        )
        nonzero_on_zero = np.array([[1e-4], [10.0]], "f4")
        zero_fail = c2_recipes.measure_tensor(nonzero_on_zero, zero_ref)
        self.assertFalse(zero_fail["passed"])
        self.assertEqual(zero_fail["reason"], "per-owner NRMS exceeded")
        self.assertEqual(zero_fail["first_owner"], 0)
        self.assertFalse(
            layer_outputs.measure_owner(nonzero_on_zero[0], zero_ref[0], atol=0.002, rtol=0.016, max_nrms=0.008)[
                "passed"
            ]
        )

    def test_two_batches_checks_first_ring_and_second_output(self):
        inputs, expected = compressor.prepare("two_batches")
        actual = {k: x.copy() for k, x in expected.items()}
        actual["first_c2_state"][0, 0, 0] += 1
        actual["latent_k64"][0, 0, 0] = np.nan
        results = compressor.measure(inputs, actual, expected)
        self.assertEqual({k for k, v in results.items() if not v["passed"]}, {"first_c2_state", "latent_k64"})

    def test_top512_uses_scores_and_rejects_invalid_ids(self):
        # Row 512 ties row 511. A valid alternative must still include row 510.
        scores = -np.arange(513, dtype="f4")[None]
        scores[0, -1] = scores[0, -2]
        expected = dict(scores=scores, visible_counts=np.array([513]), index_q=np.zeros(1, "u1"))
        for last, passed in (([510, 512], True), ([511, 512], False), ([510, 510], False), ([510, 513], False)):
            ids = np.arange(512, dtype="i4")[None]
            ids[0, -2:] = last
            actual = dict(selected_ids=ids, index_q=np.ones(1, "u1"))
            results = layer_replay.measure_replay(None, actual, expected)
            self.assertEqual(results["selected_positions"]["passed"], passed)
            self.assertFalse(results["index_q"]["passed"])

    def test_retrieval_replay_cli(self):
        for mode in ("c1", "c2"):
            with (
                patch.object(sys, "argv", ["golden", mode, "--help"]),
                patch.object(sys, "stdout", StringIO()) as output,
            ):
                with self.assertRaises(SystemExit) as exit_status:
                    runpy.run_path(recipes.__file__, run_name="__main__")
            self.assertEqual(exit_status.exception.code, 0)
            self.assertIn("--out", output.getvalue())
            self.assertEqual("--compat-unused-indexer-imports" in output.getvalue(), mode == "c2")

    def test_retrieval_mla_reference_is_independent_of_device_ids(self):
        inputs, expected = recipes.prepare_c2("fixed_batch")
        fixed_ids = np.asarray(inputs["fixed_ids"])
        selected = [row[row >= 0] for row in fixed_ids]
        wse = recipes.attend(
            inputs["q"],
            inputs["window"],
            inputs["visible"],
            inputs["sink"],
            expected["pool"],
            inputs["table"],
            selected,
            mode="online",
        )
        self.assertTrue(np.any(wse != expected["attention"]))
        actual = dict(expected, selected_ids=np.full_like(fixed_ids, -1))
        results = recipes.measure_c2(inputs, actual, expected)
        self.assertFalse(results["selected_positions"]["passed"])
        self.assertTrue(results["attention"]["passed"])

    def test_masked_engram_low_token_uses_flash_rms_and_separate_clamp(self):
        inputs = engram_inputs.make_inputs("masked")
        expected = engram_golden.low_amplitude_reference(inputs)
        np.testing.assert_array_equal(expected, np.ones((80, 1, 256), "f4"))
        output = engram_golden.reference(inputs)["y"]
        token = engram_golden.LOW_AMPLITUDE_TOKEN
        np.testing.assert_array_equal(output[:, token : token + 1], expected)

    def test_decompose_compressor_skips_fused_op_import(self):
        fake_mod = ModuleType("models.deepseek_v4_1.models.modules.compressor")
        captured = {}

        class FakeCompressor:
            @staticmethod
            def compressor_prolog(context, hidden, meta, cache):
                captured["ops"] = context.compressor_ops
                captured["eps"] = context.norm.variance_epsilon
                return hidden, hidden

        fake_mod.Compressor = FakeCompressor
        fake_torch = SimpleNamespace(bfloat16="bf16", int32="i32")
        engine = SimpleNamespace(
            torch=fake_torch,
            decompose_compressor=True,
            tensor=lambda x, dtype=None: x,
        )
        inputs = dict(
            wk=np.zeros((512, 5120), "f4"),
            wg=np.zeros((512, 5120), "f4"),
            gamma=np.ones(512, "f4"),
            state=np.zeros((2, 512), "f4"),
            start=11,
        )
        hidden = np.zeros((8, 5120), "f4")
        angles = np.zeros((4, 32, 2), "f4")
        with patch.dict(
            sys.modules,
            {
                "models.deepseek_v4_1.models.modules.compressor": fake_mod,
                "cann_ops_transformer": None,
                "cann_ops_transformer.ops": None,
                "cann_ops_transformer.ops.ds41": None,
            },
        ):
            compressor.compress(engine, inputs, hidden, angles)
            self.assertEqual(captured["eps"], 1e-6)
            compressor.compress(engine, inputs, hidden, angles, rms_norm_eps=RMS_NORM_EPS)
            self.assertEqual(captured["eps"], 1e-20)
        self.assertEqual(captured["ops"].func, compressor._decomposed_pool)

    def test_fused_k_preserves_fp32_angles(self):
        for case in ("single_page", "cross_page_two_batches"):
            inputs = golden.make_inputs(case)
            expected = golden.reference(inputs)
            assert isinstance(inputs["batches"], list)
            for batch in inputs["batches"]:
                batch["rotation"] = bf16(batch["rotation"])
            rounded = golden.reference(inputs)
            self.assertFalse(np.array_equal(expected["split_k"], rounded["split_k"]), case)

    def test_flash_compiler_flags(self):
        for build in (compressor_program.children, qa_program.build_core):
            for flash in (False, True):
                with (
                    patch.object(
                        KernelCompiler, "compile_incore", autospec=True, side_effect=StopIteration
                    ) as compile_core,
                    self.assertRaises(StopIteration),
                ):
                    build(build_dir="build", flash_norm=flash)
                flags = compile_core.call_args.args[0]._sim_incore_compile_flags("")
                self.assertEqual("-DDSV41_LAYER_RMS_NORM_EPS=1e-20f" in flags, flash)

    def test_c2_source_cache_uses_independent_k_encoding_for_l2_and_l14(self):
        compressor_weight = np.ones((512, 1), "f4")
        default_weight = np.zeros((128, 512), "f4")
        gamma = np.ones(128, "f4")
        angles = np.broadcast_to(np.array([1, 0], "f4"), (4, 32, 2))
        page = np.zeros(1, "<u4")
        records = np.full((4, 68), 0x66, dtype="u1")
        records[:, 64:] = 125
        inputs = dict(
            operands=(
                None,
                None,
                None,
                compressor_weight,
                compressor_weight,
                np.ones(512, "f4"),
                np.zeros((2, 512), "f4"),
                None,
            ),
            history=(page, page, default_weight, gamma, angles, np.empty((0, 64), "u1"), np.empty((0, 4), "u1")),
        )
        for layer in (2, 14):
            with self.subTest(layer=layer):
                projection = (np.ones_like(default_weight), gamma, angles)
                attention = dict(table=page, pool=np.zeros((128, 320), "u1"), index_projection=projection)
                cfg = dict(layer=layer, index_ratio=2, index_start=1, index_seed=0)
                output = layer_math._recipes_source_cache(cfg, np.ones((8, 1), "f4"), attention, inputs)
                np.testing.assert_array_equal(output["split_k"][:4], records[:, :64])
                np.testing.assert_array_equal(output["split_s"][:4], records[:, 64:])
        # Verify fused_index_cache preserves raw FP32 angles for main-cache rotation.
        non_bf16_angles = np.broadcast_to(np.array([np.cos(0.3), np.sin(0.3)], "f4"), (4, 32, 2))
        self.assertFalse(np.array_equal(non_bf16_angles, bf16(non_bf16_angles)))
        attention = dict(
            table=page,
            pool=np.zeros((128, 320), "u1"),
            index_projection=(np.ones_like(default_weight), gamma, non_bf16_angles),
        )
        with patch.object(layer_math, "updated_cache", return_value={}) as updated:
            layer_math.fused_index_cache(np.ones((4, 512), "f4"), 1, 2, attention, inputs["history"])
        np.testing.assert_array_equal(updated.call_args.args[6][2], non_bf16_angles)
