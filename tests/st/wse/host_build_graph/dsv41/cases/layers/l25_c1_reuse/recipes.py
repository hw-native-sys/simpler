# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Replay L25 with the production DecoderLayer of the pinned Recipes.

The layer is driven by the shared replay in ``layers/c1_decoder_replay.py``.
The expected values come from this layer's Golden, ``golden.py``.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.gate.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers import c1_decoder_replay
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_decoder_replay import (
    expert_input_digests,
    revision,
    run_layer,
    source_status,
)

from . import golden
from .precision import compare_combine, compare_observations


def compare_layer(actual, prefix, tail, same_dispatch, remote_rows):
    """Compare the observations with references that use different operands.

    ``prefix`` and ``tail`` come from the independent CPU forward and decide
    the outcome. ``same_dispatch`` evaluates every expert and the tail again
    from the dispatch, the attention residual and the mHC coefficients the NPU
    produced; it is a diagnostic and never decides the outcome. The
    same-input combine feeds the expert rows of the NPU and the remote rows
    that entered its combine (``remote_rows``) to the CPU combine of the
    Golden, and must equal the routed and the FFN output of the NPU. The
    same-input HC Post feeds the FFN output, the attention residual and the
    FFN coefficients the NPU produced to the HC Post of the Golden and
    compares it with the final output of the NPU. ``same_dispatch`` and
    ``same_input_combine`` check that the NPU computes what its operands
    imply; ``pre_dispatch`` and ``post_dispatch`` check that these operands
    agree with the independent reference. The equality of the combine is
    numeric: positive and negative zero compare equal.
    """
    names = list(tail)
    replay_combine = layer_math.combine_experts(
        golden.expert_result(actual["selected"], actual["weights"], actual), remote_rows
    )
    stages = dict(
        pre_dispatch=compare_observations(actual, prefix, names=prefix),
        post_dispatch=compare_observations(actual, tail, names=names),
        same_dispatch=compare_observations(actual, same_dispatch, names=names),
        same_input_combine=compare_combine(actual, replay_combine),
        hc_post_same_input={c1_decoder_replay.HC_POST_SAME_INPUT: c1_decoder_replay.hc_post_same_input(actual)},
    )

    attribution = dict(
        with_same_dispatch=stages["same_dispatch"]["routed_output"],
        independent=stages["post_dispatch"]["routed_output"],
    )
    return stages, attribution, c1_decoder_replay.passed(stages, diagnostic={"same_dispatch"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = parser.parse_args()

    recipes, wse = Path.cwd().resolve(), Path(__file__).resolve().parents[8]
    if revision(recipes) != RECIPES_REVISION:
        parser.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    sources = dict(recipes=source_status(recipes), wse=source_status(wse))
    args.out.mkdir(parents=True, exist_ok=False)

    sample = golden.make_inputs("l25_c1_reuse")
    inputs = golden.logical_inputs(sample)
    prefix, experts, _ = golden.evaluate_device(sample, logical=inputs)
    expert_digests = expert_input_digests(golden.expert_inputs(sample))

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [path for path in sys.path if Path(path).resolve() != wse]))
        stack.enter_context(recipes_model_namespace())
        if args.compat_unused_indexer_imports:
            optional_imports(stack)
        import torch
        import torch_npu
        from models.deepseek_v4_1.models import modeling_deepseek

        wanted = recipes / "models/deepseek_v4_1/models/modeling_deepseek.py"
        if Path(modeling_deepseek.__file__).resolve() != wanted:
            raise RuntimeError(f"production module resolved outside the pin: {modeling_deepseek.__file__}")
        with torch.inference_mode():
            actual = run_layer(inputs, sample)

    # The acceptance reference is the independent CPU forward, from the logical
    # inputs through the tail. The dispatch the NPU produced only enters the
    # diagnostic reference.
    tail = golden.reference_post_dispatch(sample, prefix, experts)
    remote_rows = actual["remote_rows"]
    same_dispatch = golden.reference_from_dispatch(sample, actual, remote_rows=remote_rows)
    stages, attribution, passed = compare_layer(actual, prefix, tail, same_dispatch, remote_rows)

    inputs.update(
        external=sample.tensors["ep"].data,
        requests=np.array(
            [(slot, rank, token) for slot, route in enumerate(sample.options["slot_rows"]) for rank, token in route],
            "i4",
        ),
    )
    inputs.update(
        {f"expert_{name}_digest": np.frombuffer(bytes.fromhex(digest), "u1") for name, digest in expert_digests.items()}
    )
    report = dict(
        case="l25_c1_reuse",
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        source_status=sources,
        production_source=str(wanted),
        input_sha256=input_sha256(inputs),
        local_combine="torch_npu.npu_moe_token_unpermute with FP32 probs",
        expert_weight_sha256=expert_digests,
        predecessors=sample.incoming.get("provenance", []),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        numpy=np.__version__,
        device=torch.npu.get_device_name(0),
        rms_norm_eps=actual.get("rms_norm_eps"),
        results=stages,
        routed_attribution=attribution,
        tail_reference="independent CPU forward",
        passed=passed,
    )

    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    # The observations of the NPU and the references they were compared with, as the L24 replay saves them.
    np.savez_compressed(
        args.out / "observations.npz",
        **{f"actual_{name}": value for name, value in actual.items() if isinstance(value, np.ndarray)},
        **{f"expected_{name}": value for name, value in prefix.items() if isinstance(value, np.ndarray)},
        **{f"tail_{name}": value for name, value in tail.items() if isinstance(value, np.ndarray)},
    )
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
