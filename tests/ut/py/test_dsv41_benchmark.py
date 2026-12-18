# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for the DSpark reproduction's configuration and validation gate."""

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".claude/skills/dsv41-scheduler-benchmark/scripts/dspark_benchmark.py"
SPEC = importlib.util.spec_from_file_location("dspark_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class DSparkBenchmarkTests(unittest.TestCase):
    def test_calendar_coverage_uses_block_index(self):
        deps = {"tasks": [{"task_id": 7, "kernel_ids": [1], "block_num": 2}]}
        records = {
            "metadata": {"clock_freq_hz": 1_000_000},
            "aicore_tasks": [[0, 7, 1, 10, 20, 0, 0, 2], [1, 7, 1, 12, 24, 0, 1, 2]],
        }
        self.assertEqual(bench.worker_span_us(records, deps), 14)
        records["aicore_tasks"][1][6] = 0
        with self.assertRaisesRegex(ValueError, "coverage"):
            bench.worker_span_us(records, deps)

    def test_eight_card_reproduction_arguments(self):
        case = bench.make_case(8)
        flags = case["arguments"]
        values = dict(zip(flags, flags[1:]))
        self.assertEqual(case["device_count"], 8)
        for flag, expected in {
            "--ep": "8",
            "--dp": "8",
            "--lm-head-tp": "1",
            "--decode-batch": "8",
            "--active-requests": "8",
            "--start-pos": "131072",
            "--experts-per-rank": "6",
            "--draft-experts-per-rank": "2",
            "--weight-bank-size": "1",
            "--draft-weight-bank-size": "1",
            "--engram-storage": "device",
            "--engram-parallel-size": "4",
            "--engram-table-rows": "16000000",
        }.items():
            self.assertEqual(values[flag], expected)
        self.assertIn("--packed-routed-weights", flags)
        self.assertIn("--balanced-routing", flags)
        self.assertEqual((bench.BATCH, bench.ROWS_PER_REQUEST, bench.TARGET_ROWS), (8, 4, 32))

    def test_optional_b64_reproduction_arguments(self):
        default = bench.make_case(8)
        large = bench.make_case(8, batch=64)
        expected = default["arguments"].copy()
        expected[expected.index("--decode-batch") + 1] = "64"
        expected[expected.index("--active-requests") + 1] = "64"
        self.assertEqual(large["arguments"], expected)
        self.assertEqual(large["device_count"], default["device_count"])
        self.assertEqual(large["case_id"], default["case_id"].replace("-b8-", "-b64-"))

    def test_prepare_freezes_optional_round_count(self):
        defaults = {"rounds": 100, "warmup": 10}
        runtime = {"decode": "host_build_graph"}
        golden = SimpleNamespace(
            ScalarSpec=object, TensorSpec=object, runner=SimpleNamespace(_prepare_inputs=Mock()), run=Mock()
        )
        modules = {"golden": golden, "cloudpickle": Mock(), "torch": Mock()}
        daily = SimpleNamespace(
            load_manifest=lambda platform: {"sampling": defaults},
            cached_native_only=nullcontext,
            write_json=Mock(),
        )

        def run_entry(*args, **kwargs):
            self.assertEqual(os.environ["PYPTO_BENCH"], "1")
            self.assertEqual(os.environ["PYPTO_BENCH_WARMUP"], "10")
            self.assertEqual(os.environ["PYPTO_BENCH_ROUNDS"], str(expected))
            golden.run(specs=[], config={})
            return {"decode_steps": 10 + expected, "_draft_hc_head_reference": Mock()}

        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            golden.run.return_value = SimpleNamespace(passed=True, work_dir=str(root / "build"))
            try:
                with (
                    patch.dict("sys.modules", modules),
                    patch.dict(os.environ),
                    patch.object(bench, "run_entry", run_entry),
                    patch.object(bench, "apply_fixture", return_value={}),
                    patch.object(bench, "compile_cached", return_value=runtime),
                ):
                    for rounds, expected in ((None, 100), (5, 5)):
                        with self.subTest(rounds=rounds):
                            args = SimpleNamespace(
                                output=root / str(expected),
                                lib=root,
                                ep=2,
                                stage="prepare",
                                batch=8,
                                rounds=rounds,
                                lib_commit="lib",
                                runtime="host_build_graph",
                            )
                            bench.prepare(args, daily, bench.make_case(2))
                            prepared = daily.write_json.call_args.args[1]
                            self.assertEqual(prepared["sampling"], {"rounds": expected, "warmup": 10})
                            self.assertEqual(prepared["fixture"]["decode_steps"], 10 + expected)
            finally:
                os.chdir(previous)
        self.assertEqual(defaults, {"rounds": 100, "warmup": 10})

    def test_run_preserves_lib_placement_and_reports_continuous_progress(self):
        import torch  # noqa: PLC0415

        specs = [
            SimpleNamespace(name=name, resident="stacked")
            for name in (
                "state_meta",
                "state_tokens",
                "state_cache_pool",
                "mtp_logprobs_pool",
                "mtp_logprobs_index_pool",
            )
        ]
        case = bench.make_case(2)
        fixture = dict(
            initial_draft_count=0, batch_per_card=8, target_rows_per_card=32, start_position=131072, decode_steps=8
        )
        meta = dict(case=case, fixture=fixture, sampling=dict(warmup=3, rounds=5), runtime_dir="build")
        cursors = torch.full((2, 8, 1), 131080)
        cursors[1, 3, 0] = 131083
        output = dict(
            attention_num_tokens=torch.tensor([32, 32]),
            active_widths=torch.full((2, 8), 4),
            state_meta=cursors,
            draft_head_hidden=torch.zeros(2, 8, 4, dtype=torch.bfloat16),
        )
        result = SimpleNamespace(passed=True, error=None, bench=object(), tensors=output)
        run = Mock(return_value=result)
        entry = dict(
            DECODE_BATCH=8,
            ROWS=4,
            TARGET_ROWS=32,
            EP_SIZE=2,
            D=4,
            ENGRAM_STORAGE="device",
            engram_projection_codegen=nullcontext,
            l3_decode_fwd_dspark=object(),
            state_ops=SimpleNamespace(STATE_COMMITTED=0),
            _validate_compact_metadata=Mock(),
            _validate_published_metadata=Mock(),
        )
        modules = {
            "golden": SimpleNamespace(run=run, runner=SimpleNamespace()),
            "cloudpickle": SimpleNamespace(load=lambda stream: (specs, {})),
            "pypto.ir": SimpleNamespace(DistributedConfig=lambda **kw: kw),
        }
        daily = SimpleNamespace(
            cached_native_only=nullcontext,
            benchmark_payload=lambda stats: {"device_wall_samples": []},
            write_json=lambda path, data: path.write_text(json.dumps(data)),
        )
        self.addCleanup(os.chdir, Path.cwd())
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", modules),
            patch.dict(os.environ, TASK_DEVICE="1,2"),
            patch.object(bench, "run_entry", return_value=entry),
        ):
            root = Path(directory)
            args = SimpleNamespace(stage="run", output=root, lib=root)
            (root / "inputs.pkl").touch()
            torch.save(torch.zeros(4, dtype=torch.bfloat16), root / "draft-head-reference.pt")
            bench.replay(args, daily, meta)
            record = json.loads((root / "raw-result.json").read_text())
            self.assertTrue(record["passed"])
            self.assertEqual(record["final_committed"], cursors[..., 0].tolist())
            self.assertNotIn("inout_resets", record)
            self.assertTrue(all(s.resident == "stacked" for s in run.call_args.kwargs["specs"]))
            entry["_validate_published_metadata"].assert_called_once()
            cursors[0, 0, 0] = 131073
            with self.assertRaisesRegex(ValueError, "committed"):
                bench.replay(args, daily, meta)
            self.assertFalse(json.loads((root / "raw-result.json").read_text())["passed"])
            fixture.pop("decode_steps")
            with self.assertRaisesRegex(ValueError, "prepare"):
                bench.replay(args, daily, meta)
            self.assertEqual(run.call_count, 2)

    def test_replay_failures_preserve_diagnostics(self):
        run_arguments = {}
        head_dtype = object()
        reference = SimpleNamespace(shape=(5120,), dtype=head_dtype)
        stats = object()

        class RowCount:
            def clamp(self, **kwargs):
                return self

            def __add__(self, other):
                return self

            def __sub__(self, other):
                return self

            def __floordiv__(self, other):
                return self

            def tolist(self):
                return [8] * 8

        def run_frozen(**kwargs):
            run_arguments.update(kwargs)
            tensors = {"attention_num_tokens": RowCount()}
            return SimpleNamespace(passed=True, error=None, bench=stats, tensors=tensors)

        golden = SimpleNamespace(run=run_frozen, runner=SimpleNamespace())
        daily = SimpleNamespace(
            benchmark_payload=lambda stats: {"device_wall_samples": [{"0": [9000.0]}]},
            write_json=lambda path, payload: path.write_text(json.dumps(payload)),
            cached_native_only=lambda: nullcontext(),
        )

        def validate_compact(*args):
            raise AssertionError("Compact slot token payload differs from proposal output")

        def native_entry(lib, daily, case, devices, name):
            self.assertEqual(name, "dspark_replay_entry")
            return {
                "ENGRAM_STORAGE": "device",
                "engram_projection_codegen": nullcontext,
                "l3_decode_fwd_dspark": object(),
                "TARGET_ROWS": 32,
                "DECODE_BATCH": 8,
                "ROWS": 4,
                "EP_SIZE": 8,
                "D": 5120,
                "_validate_compact_metadata": validate_compact,
            }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "inputs.pkl").touch()
            args = SimpleNamespace(output=output, lib=output, stage="run")
            meta = {
                "case": bench.make_case(8),
                "fixture": {
                    "initial_draft_count": 0,
                    "batch_per_card": 8,
                    "target_rows_per_card": 32,
                    "decode_steps": 8,
                },
                "sampling": {"warmup": 3, "rounds": 5},
                "runtime_dir": str(output),
            }
            modules = {
                "golden": golden,
                "cloudpickle": SimpleNamespace(load=lambda stream: ([], {})),
                "pypto": SimpleNamespace(),
                "pypto.ir": SimpleNamespace(DistributedConfig=lambda **kwargs: kwargs),
                "torch": SimpleNamespace(
                    load=lambda *args, **kwargs: reference, is_tensor=lambda value: True, bfloat16=head_dtype
                ),
            }
            previous = Path.cwd()
            try:
                with (
                    patch.dict("sys.modules", modules),
                    patch.dict(os.environ, TASK_DEVICE="0,1,2,3,4,5,6,7"),
                    patch.object(bench, "run_entry", native_entry),
                ):
                    with self.assertRaisesRegex(AssertionError, "Compact slot token"):
                        bench.replay(args, daily, meta)
                    payload = json.loads((output / "raw-result.json").read_text())
                    self.assertFalse(payload["passed"])
                    self.assertEqual(payload["benchmark"]["device_wall_samples"], [{"0": [9000.0]}])
                    self.assertEqual(run_arguments["golden_data"], str(output / "frozen/data"))
                    self.assertEqual(run_arguments["window_memory_source"], "device")
                    self.assertEqual(os.environ["PYPTO_BENCH_ROUNDS"], "5")
                    stats = None
                    with self.assertRaisesRegex(RuntimeError, "collected no timing samples"):
                        bench.replay(args, daily, meta)
                    payload = json.loads((output / "raw-result.json").read_text())
                    self.assertFalse(payload["passed"])
                    self.assertNotIn("benchmark", payload)
                    run_arguments.clear()
                    with self.assertRaisesRegex(ValueError, "needs an empty-draft fixture"):
                        bench.replay(args, daily, {**meta, "fixture": {"initial_draft_count": 3}})
                    self.assertFalse(run_arguments)
                    fixture = {**meta["fixture"], "batch_per_card": 64, "target_rows_per_card": 256}
                    with self.assertRaisesRegex(ValueError, r"prepared \(64, 4, 8\), Lib imports \(8, 4, 8\)"):
                        bench.replay(args, daily, {**meta, "fixture": fixture})
                    self.assertFalse(run_arguments)
                    reference.shape = (1,)
                    with self.assertRaisesRegex(ValueError, "rerun DSpark prepare on CPU"):
                        bench.replay(args, daily, meta)
                    self.assertFalse(run_arguments)
            finally:
                os.chdir(previous)

    def test_summary_distinguishes_fixed_rank_medians_from_round_maxima(self):
        meta = {
            "case": {"device_count": 2},
            "sampling": {"rounds": 2, "warmup": 1},
            "fixture": {"decode_steps": 3, "batch_per_card": 1, "start_position": 131072},
        }
        wall = [{"0": [1.0, 3.0], "1": [3.0, 5.0]}, {"0": [3.0, 5.0], "1": [1.0, 3.0]}]
        times = [{"0": [1.0, 1.0], "1": [2.0, 2.0]}, {"0": [2.0, 4.0], "1": [1.0, 1.0]}]
        for metric in ("AICore wall", "Effective"):
            with self.subTest(metric=metric):
                samples = times if metric == "Effective" else [{k: [0.0, 0.0] for k in row} for row in times]
                payload = dict(
                    passed=True,
                    devices=[0, 1],
                    verification="ok",
                    final_committed=[[131075], [131075]],
                    benchmark=dict(samples=samples, aicore_wall_samples=times),
                    device_wall_samples=wall,
                )
                daily = SimpleNamespace(
                    read_json=lambda path: payload,
                    write_json=Mock(),
                    median_timing=lambda *a: (metric, 5.0),
                    effective_us=lambda *a: 8.0,
                )
                with patch("sys.stdout", StringIO()):
                    bench.summarize(SimpleNamespace(output=ROOT), daily, meta)
                report = daily.write_json.call_args.args[1]
                self.assertEqual(report["device_wall_fastest_rank_median_us"], 6.0)
                self.assertEqual(report["device_wall_slowest_rank_per_round_median_us"], 8.0)
                self.assertEqual(report["timing_median_us"], 3.0)
                self.assertEqual(report["timing_rank"], "1")
                self.assertEqual(report["timing_aggregation"], "min_rank_median")
                self.assertEqual(report["paired_device_wall_median_us"], 6.0)

    def test_prime_stages_rank_start_and_replay_rejects_a_cold_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            compiler = Mock()
            runner = SimpleNamespace(
                subprocess=SimpleNamespace(run=compiler), _is_collective_schedule=lambda path, n: n == 2
            )

            def adapter(host, work_dir, *, device_gate):
                target = work_dir / f"{host.stem}-{device_gate}.so"
                if not target.is_file():
                    runner.subprocess.run(["g++", "-o", str(target)], check=True)
                    target.touch()
                return target

            runner._build_rank_start_adapter = adapter
            daily = SimpleNamespace(cached_native_only=nullcontext)
            old = Path.cwd()
            try:
                with (
                    patch.dict(sys.modules, {"golden": SimpleNamespace(runner=runner)}),
                    patch("simpler_setup.runtime_builder.RuntimeBuilder") as builder,
                    patch.object(bench, "compile_cached") as compile_cached,
                ):
                    builder.return_value.get_binaries.side_effect = lambda name: SimpleNamespace(
                        host_path=build / (name + ".so")
                    )
                    for rt, gate in (("host_build_graph", True), ("tensormap_and_ringbuffer", False)):
                        with self.subTest(runtime=rt):
                            compile_cached.return_value = {"decode": rt}
                            meta = dict(
                                case=bench.make_case(2),
                                runtime=rt,
                                runtime_dir=str(build),
                                artifact_runtimes={"decode": rt},
                            )
                            bench.prime(SimpleNamespace(output=build), daily, meta)
                            target = build / f"{rt}-{gate}.so"
                            self.assertTrue(target.is_file())
                            with bench.cached_native_only(daily):
                                self.assertEqual(
                                    runner._build_rank_start_adapter(build / (rt + ".so"), build, device_gate=gate),
                                    target,
                                )
                                target.unlink()
                                with self.assertRaisesRegex(RuntimeError, "prime"):
                                    runner._build_rank_start_adapter(build / (rt + ".so"), build, device_gate=gate)
                            self.assertIs(runner.subprocess.run, compiler)
                    self.assertEqual(compiler.call_count, 2)
            finally:
                os.chdir(old)

    def test_optional_rank_metrics_require_complete_paired_samples(self):
        case = {"device_count": 2}
        sampling = {"rounds": 2}
        rows = [{"0": [1.0, 3.0], "1": [3.0, 5.0]}, {"0": [3.0, 5.0], "1": [1.0, 3.0]}]
        self.assertEqual(bench.rank_medians(rows, case, sampling, paired_to=rows), {"0": 6.0, "1": 6.0})
        for invalid in (
            rows[:1],
            [rows[0], {"0": [3.0, 5.0]}],
            [rows[0], {"0": [3.0, 5.0], "1": [None, 3.0]}],
            [rows[0], {"0": [3.0, 5.0], "1": [3.0]}],
        ):
            self.assertIsNone(bench.rank_medians(invalid, case, sampling, paired_to=rows))

    def test_summary_rejects_unpaired_primary_aicore_samples(self):
        payload = {
            "passed": True,
            "final_committed": [[131074]],
            "benchmark": {"samples": [{"0": [0.0, 0.0]}], "aicore_wall_samples": [{"0": [1.0]}]},
        }
        meta = {
            "case": {"device_count": 1},
            "sampling": {"rounds": 1, "warmup": 1},
            "fixture": {"decode_steps": 2, "batch_per_card": 1, "start_position": 131072},
        }
        daily = SimpleNamespace(
            read_json=lambda path: payload, median_timing=lambda *a: ("AICore wall", 1.0), write_json=Mock()
        )
        with self.assertRaisesRegex(ValueError, "lack complete rank and dispatch pairing"):
            bench.summarize(SimpleNamespace(output=ROOT), daily, meta)
        daily.write_json.assert_not_called()

    def test_summary_requires_progress_for_every_rank_and_request(self):
        meta = {
            "case": {"device_count": 2},
            "sampling": {"rounds": 2, "warmup": 1},
            "fixture": {"decode_steps": 3, "batch_per_card": 2, "start_position": 131072},
        }
        daily = SimpleNamespace(read_json=Mock(), write_json=Mock())
        for positions in (None, [[131075, 131075]], [[131075], [131075]], [[131075, 131075], [131075, 131085]]):
            daily.read_json.return_value = {"passed": True, "final_committed": positions}
            with self.subTest(positions=positions), self.assertRaisesRegex(ValueError, "committed"):
                bench.summarize(SimpleNamespace(output=ROOT), daily, meta)
        daily.write_json.assert_not_called()

    def test_daily_report_rejects_a_bundle_from_another_case(self):
        replay_spec = importlib.util.spec_from_file_location("lib_b8_replay", SCRIPT.with_name("lib_b8_replay.py"))
        assert replay_spec is not None and replay_spec.loader is not None
        replay = importlib.util.module_from_spec(replay_spec)
        replay_spec.loader.exec_module(replay)
        swa = {"case_id": "dsv4.1-flash-decode-swa-b8-s4-128k"}
        c1a = {"case_id": "dsv4.1-flash-decode-c1a-full-b8-s4-128k"}
        perf = SimpleNamespace(
            load_manifest=lambda platform: {"cases": [swa, c1a]},
            read_json=Mock(return_value={"case": swa}),
            median_timing=Mock(),
        )
        argv = ["lib_b8_replay.py", "report", "--lib", str(ROOT), "--case", c1a["case_id"], "--bundle", str(ROOT)]
        with (
            patch.dict("sys.modules", {"ci_perf": perf}),
            patch("sys.path", []),
            patch("sys.argv", argv),
            self.assertRaisesRegex(ValueError, "prepared case differs"),
        ):
            replay.main()
        perf.read_json.assert_called_once_with(ROOT / "prepared.json")
        perf.median_timing.assert_not_called()

    def test_calendar_bucket_preserves_tp1_selection_geometry(self):
        adapter_spec = importlib.util.spec_from_file_location(
            "dspark_calendar_hash", SCRIPT.with_name("dspark_calendar_hash.py")
        )
        assert adapter_spec is not None and adapter_spec.loader is not None
        adapter = importlib.util.module_from_spec(adapter_spec)
        with patch.dict("sys.modules", {"dspark_benchmark": bench}):
            adapter_spec.loader.exec_module(adapter)
        source = """extern "C" {
    int64_t markov_batch = std::max<int64_t>(submitted_requests, 1);
    int64_t markov_rows = (markov_batch * 3);
    if ((selected_rows_inline50 <= 32)) {
        int64_t rows_inline51 = logits.shapes[0];
        int64_t row_blocks_inline52 = (rows_inline51 + 31) / 32;
        int64_t storage_rows_inline53 = (row_blocks_inline52 * 32);
        if ((0 < workers_inline56)) {
            // Spmd lm_head_select_rows_spmd: lm_head_select_rows
            CoreTaskArgs params_t21;
            params_t21.add_output(selected_hidden_inline54);
            params_t21.add_input(proposal_row_indices);
            params_t21.add_input(markov_normalized);
            params_t21.add_scalar(storage_rows_inline53);
            params_t21.add_scalar(rows_inline51);
            params_t21.add_scalar(hidden_rows_inline55);
            params_t21.launch_spec.set_block_num(workers_inline56);
            TaskOutputTensors task_21_outs = rt_submit_aiv_task(321, params_t21);
            hidden = selected_hidden_inline54;
        }
    }
}
"""
        exact = adapter.wrap_orchestration(source, "exact")
        self.assertIn(
            "rt_submit_graph(&submit_markov_row_select, markov_select, MarkovSelectConfig{workers_inline56}, "
            "simpler::hbg::GraphSubmitOptions{",
            exact,
        )
        self.assertIn("static_cast<uint64_t>(rows_inline51)", exact)
        self.assertIn("rt_submit_aiv_task(321, params);", exact)
        self.assertIn("params.launch_spec.set_block_num(config.workers);", exact)
        self.assertIn("markov_select.add_scalar(storage_rows_inline53, rows_inline51, hidden_rows_inline55);", exact)
        self.assertIn("hidden = selected_hidden_inline54;", exact)
        bucket = adapter.wrap_orchestration(source, "bucket")
        self.assertIn("simpler::hbg::GraphSubmitOptions{((static_cast<uint64_t>(storage_rows_inline53) << 32)", bucket)
        self.assertIn("static_cast<uint64_t>(workers_inline56)", bucket)
        self.assertNotIn("rows_inline51) * 1099511628211ULL", bucket)
        with self.assertRaisesRegex(ValueError, "launch or dependency contract"):
            adapter.wrap_orchestration(
                source.replace("hidden = selected_hidden_inline54;", "use(task_21_outs);"), "exact"
            )
        events = StringIO(
            "A5 calendar: MISS rows=64 pid=7 kind=graph_bucket key=unrelated\n"
            "A5 calendar: MISS rows=32 pid=7 kind=graph_bucket key=markov\n"
            "[STRACE] name=chip.run.runner_run.aicpu_launch pid=7 inv=1 ts=123\n"
            "A5 calendar: STORE rows=32 pid=7 kind=graph_bucket key=markov training_us=5\n"
        )
        trace = adapter.read_arm_trace(events, "graph_bucket")
        self.assertEqual(trace.lookup_keys[7], ["markov"])
        self.assertEqual(trace.lookups_per_launch[1], {7: 1})

    @unittest.skipUnless(sys.platform.startswith("linux"), "the gate wraps an ELF shared library")
    def test_calendar_gate_only_synchronizes_device_start(self):
        source = Path(__file__).parent / "support/dspark_gate"
        common = ROOT / "src/common"
        flags = [
            "c++",
            "-std=c++17",
            f"-I{common}",
            f"-I{common}/platform/include",
            f"-I{source}",
            f"-I{SCRIPT.parent}",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "host_build_graph"
            root.mkdir()
            probe = root / "probe"
            subprocess.run(
                [
                    *flags,
                    "-ffunction-sections",
                    "-Wl,--gc-sections",
                    source / "probe.cpp",
                    "-ldl",
                    "-pthread",
                    "-o",
                    probe,
                ],
                check=True,
            )
            subprocess.run(
                [*flags, "-shared", "-fPIC", source / "runtime.cpp", "-o", root / "libhost_runtime_impl.so"],
                check=True,
            )
            for env in ({}, {"DSPARK_PHASE_SELECTION": "group"}):
                with self.subTest(env=env):
                    run = subprocess.run([probe], env=env, text=True, capture_output=True, check=True, timeout=15)
                    self.assertEqual(run.stdout.splitlines(), ["start epoch=1", "start epoch=2"])

    def test_calendar_comparison_verifies_matching_start_gate_epochs(self):
        adapter_spec = importlib.util.spec_from_file_location(
            "dspark_calendar_hash", SCRIPT.with_name("dspark_calendar_hash.py")
        )
        assert adapter_spec is not None and adapter_spec.loader is not None
        adapter = importlib.util.module_from_spec(adapter_spec)
        with patch.dict("sys.modules", {"dspark_benchmark": bench}):
            adapter_spec.loader.exec_module(adapter)
        order = list(adapter.ACTIVE_REQUESTS) * 4
        common = dict.fromkeys(
            ("case", "fixture", "lib_commit", "fixture_source_sha256", "fixture_inputs_sha256"), "same"
        )
        common.update(sampling={"warmup": 8, "rounds": 8}, business_kernel_sha256={"kernel": "same"})

        def make_arm(path, mode, gate):
            path.mkdir(exist_ok=True)
            (path / "prepared.json").write_text(json.dumps({**common, "calendar_mode": mode}))
            (path / "device-status.json").write_text(
                json.dumps(
                    {
                        "devices": [0, 1],
                        "passed": True,
                        "inout_resets": len(order),
                        "active_requests_order": order,
                        "runtime_identity": {"gate_sha256": "same" if gate == "CALENDAR" else None},
                        "started_at_ns": 1,
                        "command": [],
                    }
                )
            )
            kind = "graph_bucket"
            lines = []
            for inv, count in enumerate(order, 1):
                key = str(count) if mode == "exact" else "shared"
                for rank in range(2):
                    pid = 10 + rank
                    miss = inv <= (4 if mode == "exact" else 1)
                    lines.append(f"A5 calendar: {'MISS' if miss else 'HIT'} rows=32 pid={pid} kind={kind} key={key}")
                    if miss:
                        lines.append(f"A5 calendar: STORE rows=32 pid={pid} kind={kind} key={key} training_us=5")
                    fields = f"pid={pid} inv={inv}"
                    lines.extend(
                        (
                            f"[STRACE] name=chip.run.runner_run.aicpu_launch {fields} ts=1000",
                            f"[STRACE] name=chip.run.runner_run.device_wall {fields} dev_id={rank}",
                            f"[STRACE] name=chip.run.runner_run.aicore_wall {fields} dur=10000 "
                            "aicore_start_cycle=120 aicore_cnt_hz=100000000",
                        )
                    )
                    if gate:
                        lines.append(
                            f"[{gate}_START_GATE] epoch={inv} peer_epoch={inv} device={rank} rank={rank} "
                            "gate_begin_cycles=10 gate_end_cycles=100"
                        )
            (path / "benchmark.strace.log").write_text("\n".join(lines) + "\n")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                exact=root / "exact",
                bucket=root / "bucket",
                output=root / "result.json",
                reference_outputs=None,
                require_start_gate=True,
            )
            tensor = Mock()
            tensor.numel.return_value = 1
            outputs = {count: dict.fromkeys(adapter.OUTPUTS, tensor) for count in adapter.ACTIVE_REQUESTS}
            torch = SimpleNamespace(load=Mock(return_value=outputs), equal=Mock(return_value=True))
            with patch.dict("sys.modules", {"torch": torch}):
                for gate, kind in (("CALENDAR", "calendar"), ("DEVICE", "device")):
                    with self.subTest(gate=gate):
                        make_arm(args.exact, "exact", gate)
                        make_arm(args.bucket, "bucket", gate)
                        adapter.compare(args)
                        result = json.loads(args.output.read_text())
                        self.assertTrue(result["start_gate_verified"])
                        self.assertTrue(result["within_performance_limits"])
                        self.assertEqual(result["verified_start_gate_epochs_per_rank"], {kind: len(order)})
                make_arm(args.exact, "exact", "CALENDAR")
                make_arm(args.bucket, "bucket", "CALENDAR")
                trace = args.bucket / "benchmark.strace.log"
                good = trace.read_text()
                trace.write_text(good.replace("gate_end_cycles=100", "gate_end_cycles=1", 1))
                with self.assertRaisesRegex(ValueError, "invalid gate rendezvous"):
                    adapter.compare(args)
                trace.write_text(good + "[STRACE] name=chip.run.bind.calendar.exchange dur=4\n")
                with self.assertRaisesRegex(ValueError, "unexpected cross-rank"):
                    adapter.compare(args)
                trace.write_text(good.replace("[CALENDAR_START_GATE]", "[OMITTED]"))
                args.require_start_gate = False
                with self.assertRaisesRegex(ValueError, "missing matching calendar start"):
                    adapter.compare(args)
                args.require_start_gate = True
                make_arm(args.bucket, "bucket", "DEVICE")
                with self.assertRaisesRegex(ValueError, "differ in verified_start_gate_epochs_per_rank"):
                    adapter.compare(args)
                make_arm(args.bucket, "bucket", None)
                with self.assertRaisesRegex(ValueError, "missing matching"):
                    adapter.compare(args)
                args.require_start_gate = False
                make_arm(args.exact, "exact", None)
                adapter.compare(args)
                result = json.loads(args.output.read_text())
                self.assertFalse(result["start_gate_verified"])
                self.assertFalse(result["within_performance_limits"])

    def test_trace_restores_recurrent_state_for_both_passes_and_keeps_prefix_resident(self):
        class FakeTensor:
            def __init__(self, payload):
                self.payload = list(payload)

            def view(self, _dtype):
                return self

            def copy_(self, other):
                self.payload[:] = other.payload
                return self

        class FakeProgram:
            def prepare(self, config=None, *, persistent=False, inherited_host_tensors=None):
                return inherited_host_tensors

        def share(tensors, *, overrides, readonly, mapped, preserve_storage):
            return {**tensors, **overrides}

        recurrent_names = ("state_cache_pool", "state_meta", "state_tokens")
        param_names = ("weights", *sorted(bench.RESIDENT_INOUT_CACHE_POOLS), *recurrent_names)
        entry_source = (
            "def l3_decode_fwd_dspark("
            + ", ".join(f"{n}: pl.{'In' if n == 'weights' else 'InOut'}[T]" for n in param_names)
            + "):\n    pass\n"
        )
        specs = [
            SimpleNamespace(name=n, resident=None if n in bench.RESIDENT_INOUT_CACHE_POOLS else "stacked")
            for n in param_names
        ]
        frozen_files = {f"{n}.pt": FakeTensor([10 * (i + 1), 11 * (i + 1)]) for i, n in enumerate(recurrent_names)}
        loaded_paths = []

        def fake_load(path, **kwargs):
            loaded_paths.append(Path(path).name)
            return frozen_files[Path(path).name]

        readback_seen = []
        runner = SimpleNamespace(
            _strip_ssa_suffix=lambda name: name,
            _readback_resident_outputs=lambda rt, resident_specs, handles, tensors: readback_seen.extend(
                s.name for s in resident_specs
            ),
            _share_in_place=share,
        )
        runtime = SimpleNamespace(_dispatch=Mock(), DistributedWorker=SimpleNamespace(_submit_prepared_native=Mock()))
        modules = {
            "golden": SimpleNamespace(runner=runner),
            "golden.runner": runner,
            "pypto.runtime": SimpleNamespace(distributed_runner=runtime),
            "torch": SimpleNamespace(load=fake_load, uint8="uint8", Tensor=FakeTensor),
            "pypto": SimpleNamespace(),
            "pypto.ir": SimpleNamespace(),
            "pypto.ir.distributed_compiled_program": SimpleNamespace(DistributedCompiledProgram=FakeProgram),
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "decode_fwd_dspark.py"
            entry.write_text(entry_source, encoding="utf-8")
            with patch.dict("sys.modules", modules):
                with self.assertRaisesRegex(ValueError, "Invalid resident DSpark InOut exclusion set"):
                    bench.load_frozen_inouts(entry, specs, root, exclude={"state_meta"})
                for pair in bench.RESIDENT_INOUT_CACHE_PAIRS:
                    for member in pair:
                        with self.assertRaisesRegex(ValueError, "must not be split"):
                            bench.load_frozen_inouts(entry, specs, root, exclude={member})
                with bench.restore_inouts_between_trace_passes(entry, specs, root) as resets:
                    by_name = {spec.name: spec for spec in specs}
                    for pool in bench.RESIDENT_INOUT_CACHE_POOLS:
                        self.assertEqual(by_name[pool].resident, "stacked")
                    for recurrent in recurrent_names:
                        self.assertIsNone(by_name[recurrent].resident)
                    self.assertEqual(sorted(loaded_paths), sorted(frozen_files))

                    live = {n: FakeTensor([0, 0] if n in recurrent_names else [90]) for n in param_names}
                    packed = FakeTensor([42])
                    uploads = runner._share_in_place(
                        live, overrides={"weights": packed}, readonly=set(), mapped=set(), preserve_storage=set()
                    )
                    self.assertIs(uploads["weights"], packed)
                    self.assertNotIn("reset_persistent_windows", inspect.signature(FakeProgram.prepare).parameters)
                    self.assertIn("inherited_host_tensors", inspect.signature(FakeProgram.prepare).parameters)
                    self.assertEqual(
                        FakeProgram().prepare(persistent=True, inherited_host_tensors=(packed,)), (packed,)
                    )
                    for dispatch in (runtime._dispatch, runtime.DistributedWorker._submit_prepared_native):
                        dispatch(None, None, live)
                        for i, n in enumerate(recurrent_names):
                            self.assertEqual(live[n].payload, [10 * (i + 1), 11 * (i + 1)])
                            live[n].payload[:] = [0, 0]
                        self.assertEqual(live["compressed_cache_pool"].payload, [90])
                    self.assertEqual(resets.count, 2)

                    runner._readback_resident_outputs(None, specs, [], live)
                    self.assertNotIn("compressed_cache_pool", readback_seen)
                    self.assertIn("weights", readback_seen)

    def test_gate_runtime_scope_handles_calendar_host_contract_version(self):
        import simpler_setup.runtime_builder as rb_module  # noqa: PLC0415
        from simpler_setup.runtime_builder import RuntimeBinaries  # noqa: PLC0415

        adapter_spec = importlib.util.spec_from_file_location(
            "dspark_calendar_hash", SCRIPT.with_name("dspark_calendar_hash.py")
        )
        assert adapter_spec is not None and adapter_spec.loader is not None
        adapter = importlib.util.module_from_spec(adapter_spec)
        with patch.dict("sys.modules", {"dspark_benchmark": bench}):
            adapter_spec.loader.exec_module(adapter)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {
                "host_path": root / "libhost_runtime.so",
                "aicpu_path": root / "libaicpu_kernel.so",
                "aicore_path": root / "aicore_kernel.o",
                "dispatcher_path": root / "libsimpler_aicpu_dispatcher.so",
            }
            for name, path in paths.items():
                path.write_bytes(f"stub-{name}".encode())

            binaries = RuntimeBinaries(**paths, a5_calendar_host_contract_version=1)
            fake_builder = Mock()
            fake_builder.get_binaries.return_value = binaries
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ASCEND_HOME_PATH", None)
                with (
                    patch.object(rb_module, "RuntimeBuilder", return_value=fake_builder) as mock_builder_cls,
                    adapter.gate_runtime_scope(None) as identity,
                ):
                    mock_builder_cls.assert_called_once_with("a5")
                    fake_builder.get_binaries.assert_called_once_with("host_build_graph")
                    self.assertEqual(set(identity["runtime_sha256"]), set(paths))
                    for name, path in paths.items():
                        self.assertEqual(identity["runtime_sha256"][name], adapter.file_hash(path.resolve(strict=True)))
                    self.assertEqual(identity["a5_calendar_host_contract_version"], 1)
                    self.assertIsNone(identity["gate_sha256"])


if __name__ == "__main__":
    unittest.main()
