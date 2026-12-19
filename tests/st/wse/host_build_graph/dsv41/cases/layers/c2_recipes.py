# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared A5 entry point for the pinned DSv4.1 C2 replays."""

import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import recipes as hc
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_recipes import Recipes


def measure_tensor(actual, expected, *, state=False):
    """Match the elementwise and per-owner NRMS limits of the C2 examples."""
    atol, rtol = (1e-5, 1e-4) if state else (0.002, 0.016)
    rule = layer_math.LayerTolerance(atol, rtol, 0.0, "C2 application.example")
    result = layer_math._measure_layer_tensor(actual, expected, rule)
    if result["passed"]:
        reference = expected.astype(np.float64).reshape(len(expected), -1)
        diff = actual.reshape(reference.shape) - reference
        norms = np.linalg.norm(reference, axis=1)
        errors = np.linalg.norm(diff, axis=1)
        result["max_nrms"] = 0.008
        failed = np.flatnonzero((norms > 0) & (errors > 0.008 * norms))
        result["passed"] = not len(failed)
        if len(failed):
            result.update(reason="per-owner NRMS exceeded", first_owner=int(failed[0]))
    return result


def main(name, cases, prepare, execute, measure, *, measure_stages=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=cases, nargs="?", default=cases[0])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    if name in ("c2_compressor", "l2_c2_full"):
        cli.add_argument(
            "--decompose-compressor",
            action="store_true",
            help="Use NPU primitives instead of the fused CompressorV2 for BS8 replay",
        )
    args = cli.parse_args()
    checkout = Path.cwd().resolve()
    if hc.revision(checkout) != hc.RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {hc.RECIPES_REVISION}")
    wse = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    source = checkout / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        operator=name,
        case=args.case,
        recipes_revision=hc.RECIPES_REVISION,
        golden_revision=hc.revision(wse),
        production_source=str(source),
        numpy=np.__version__,
        passed=False,
    )
    try:
        inputs, expected = prepare(args.case)
        incoming = getattr(inputs, "incoming", None)
        if isinstance(incoming, dict) and "provenance" in incoming:
            report["predecessor_outputs"] = incoming["provenance"]
        digest = hashlib.sha256()
        for key, value in sorted(expected.items()):
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([key, array.dtype.str, array.shape]).encode())
            digest.update(array.tobytes())
        report["reference_sha256"] = digest.hexdigest()
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
            stack.enter_context(hc.recipes_model_namespace())
            if args.compat_unused_indexer_imports:
                hc.optional_imports(stack)
            engine = Recipes()
            if name in ("l2_c2_full", "l3_c2_reuse"):
                engine.rms_norm_eps = RMS_NORM_EPS
                report["rms_norm_eps"] = engine.rms_norm_eps
            if hasattr(args, "decompose_compressor"):
                engine.decompose_compressor = args.decompose_compressor
                report["compressor_backend"] = "npu_primitives" if args.decompose_compressor else "CompressorV2"

            if Path(engine.model.__file__).resolve() != source:
                raise RuntimeError(f"unexpected Recipes module: {engine.model.__file__}")
            report.update(
                device=engine.torch.npu.get_device_name(0),
                torch=engine.torch.__version__,
                torch_npu=engine.npu.__version__,
            )
            with engine.torch.inference_mode():
                actual = execute(engine, inputs)
        np.savez_compressed(args.out / "observations.npz", **actual, **{"golden_" + k: v for k, v in expected.items()})
        results = measure(inputs, actual, expected)
        if measure_stages is not None:
            stages = measure_stages(inputs, actual)
            report.update(stage_results=stages, stages_passed=all(v["passed"] for v in stages.values()))
        report.update(results=results, passed=bool(results) and all(r["passed"] for r in results.values()))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        text = json.dumps(report, indent=2) + "\n"
        (args.out / "report.json").write_text(text, encoding="utf-8")
        print(text, end="")
    return 0 if report["passed"] else 1
