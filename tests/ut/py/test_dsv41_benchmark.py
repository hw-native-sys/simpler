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
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".claude/skills/dsv41-scheduler-benchmark/scripts/dspark_benchmark.py"
SPEC = importlib.util.spec_from_file_location("dspark_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class DSparkBenchmarkTests(unittest.TestCase):
    def test_eight_card_reproduction_arguments(self):
        case = bench.make_case(8)
        flags = case["arguments"]
        values = dict(zip(flags, flags[1:]))
        self.assertEqual(case["device_count"], 8)
        for flag, expected in {
            "--ep": "8",
            "--dp": "8",
            "--lm-head-tp": "1",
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
        expected[expected.index("--active-requests") + 1] = "64"
        self.assertEqual(large["arguments"], expected)
        self.assertEqual(large["device_count"], default["device_count"])
        self.assertEqual(large["case_id"], default["case_id"].replace("-b8-", "-b64-"))

    def test_native_validation_failure_preserves_diagnostic_samples(self):
        result = SimpleNamespace(passed=True, error=None, bench=object())
        golden = SimpleNamespace(run=lambda **kwargs: result)
        daily = SimpleNamespace(
            benchmark_payload=lambda stats: {"device_wall_samples": [{"0": [9000.0]}]},
            write_json=lambda path, payload: path.write_text(json.dumps(payload)),
            cached_native_only=lambda: nullcontext(),
        )

        def native_entry(*args, **kwargs):
            golden.run(fn=None)
            raise AssertionError("Compact slot token payload differs from proposal output")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "inputs.pkl").touch()
            args = SimpleNamespace(output=output, lib=output, stage="run")
            meta = {"case": bench.make_case(8), "sampling": {"warmup": 3, "rounds": 4}, "runtime_dir": str(output)}
            modules = {
                "golden": golden,
                "cloudpickle": SimpleNamespace(load=lambda stream: ([], {})),
                "pypto": SimpleNamespace(),
                "pypto.ir": SimpleNamespace(DistributedConfig=lambda **kwargs: kwargs),
            }
            previous = Path.cwd()
            try:
                with (
                    patch.dict("sys.modules", modules),
                    patch.dict(os.environ, TASK_DEVICE="0,1,2,3,4,5,6,7"),
                    patch.object(bench, "run_entry", native_entry),
                    patch.object(
                        bench, "restore_inouts_between_dispatches", return_value=nullcontext(SimpleNamespace(count=7))
                    ),
                    self.assertRaisesRegex(AssertionError, "Compact slot token"),
                ):
                    bench.replay(args, daily, meta)
            finally:
                os.chdir(previous)
            payload = json.loads((output / "raw-result.json").read_text())
            self.assertFalse(payload["passed"])
            self.assertIn("Compact slot token", payload["error"])
            self.assertEqual(payload["benchmark"]["device_wall_samples"], [{"0": [9000.0]}])


if __name__ == "__main__":
    unittest.main()
