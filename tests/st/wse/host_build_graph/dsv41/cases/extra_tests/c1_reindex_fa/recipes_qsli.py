# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production selection operator on the c1_reindex_fa fixtures.

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is one of fixed_batch, history_513, history_16401, score_rounding_top512.
# Set DSV41_FIXTURES to a fresh per-run directory for the generated operands.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# PYTHONPATH="$SIMPLER_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_reindex_fa.recipes_qsli "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

``recipes.py`` in this directory replays the scoring with a fused matmul and
a CPU reduction. This entry runs the production ``quant_sparse_lightning_indexer``
operator itself on the operator fixture and validates the positions it selects
against the scores of the Golden that the WSE selection check uses. Positions
tied at the cutoff score may be exchanged; the report lists those tokens.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_search as retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant, measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_reindex_fa import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_qkv.golden import Recipes

TOPK = 512
OPERATORS = ("quant_sparse_lightning_indexer", "quant_sparse_lightning_indexer_metadata")


def prepare(case):
    data = golden.make_inputs(case)
    query = data["query"].reshape(8, 32, 68)
    decoded = dequant(query[..., :64], query[..., 64:])
    visible = (data["start"] + np.arange(8, dtype="<i4") + 1) // data["ratio"]
    candidates = np.full((8, 1, 2048), -1, dtype="<i4")
    counts = np.asarray([len(row) for row in data["blocks"]], dtype="<i4")
    if len(counts) != len(candidates):
        raise ValueError(f"expected {len(candidates)} candidate block rows, got {len(counts)}")
    for token, blocks in enumerate(data["blocks"]):
        candidates[token, 0, : len(blocks)] = blocks
    # The same Golden as retrieval.check_selection: candidate positions and
    # their BF16 fused-multiply-add scores, in the (scores, valid) order that
    # measure_topk expects.
    scored = []
    for token in range(8):
        positions, scores = retrieval.reindex_scores(
            decoded[token],
            data["weight"][token],
            data["combined"],
            data["combined_pages"],
            data["blocks"][token],
            int(visible[token]),
        )
        scored.append((scores, positions))
    logical = dict(
        query=query,
        weight=np.asarray(data["weight"], dtype="<f4"),
        combined=data["combined"],
        combined_pages=np.asarray(data["combined_pages"], dtype="<i4"),
        candidates=candidates,
        counts=counts,
        visible=visible.astype("<i4"),
        ratio=data["ratio"],
    )
    return logical, dict(selected=scored), dict(selected=tolerances.QSLI_SELECTION)


def execute(engine, inputs):
    torch = engine.torch
    from cann_ops_transformer.ops import ds41  # noqa: PLC0415 -- requires the active Recipes namespace

    for name in OPERATORS:
        if not callable(getattr(ds41, name, None)):
            raise RuntimeError(f"the installed operator package lacks {name}")
    tokens = len(inputs["query"])

    def npu(array, dtype=None):
        return engine.tensor(array, dtype)

    args = dict(
        candidate_block_indices=npu(inputs["candidates"], torch.int32),
        candidate_block_length=npu(inputs["counts"][:, None], torch.int32),
        cu_seqlens_q=npu(np.arange(tokens + 1, dtype="<i4"), torch.int32),
        seqused_k=npu(inputs["visible"], torch.int32),
        block_table=npu(
            np.broadcast_to(inputs["combined_pages"], (tokens, len(inputs["combined_pages"]))), torch.int32
        ),
    )
    query = inputs["query"]
    q = npu(query[..., :64])
    metadata = ds41.quant_sparse_lightning_indexer_metadata(
        candidate_block_length=args["candidate_block_length"],
        cu_seqlens_q=args["cu_seqlens_q"],
        seqused_q=None,
        seqused_k=args["seqused_k"],
        cmp_residual_k=None,
        batch_size=args["candidate_block_length"].shape[0],
        max_seqlen_q=-1,
        max_seqlen_k=-1,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=TOPK,
        quant_mode=1,
        candidate_block_size=8,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
    ).to(q.device)
    # cann-recipes-infer 2239704f, Indexer.quant_sparse_lightning_indexer.
    ids, _ = ds41.quant_sparse_lightning_indexer(
        q=q,
        k=npu(inputs["combined"].reshape(-1, 16, 544)),
        w=npu(inputs["weight"], torch.float32),
        descale_q=npu(query[..., 64:].reshape(tokens, 32, 2, 2)),
        output_idx_offset=None,
        metadata=metadata,
        topk=TOPK,
        candidate_block_size=8,
        quant_mode=1,
        max_seqlen_q=-1,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=False,
        **args,
    )
    return dict(selected=ids.reshape(tokens, TOPK).cpu().numpy()), {}


def compare(actual, scored, rule):
    """Score validation, as in the WSE selection check.

    Every position scoring above the cutoff must be selected and no position
    below it may be. Positions tied at the cutoff score may be exchanged, so
    the report also lists the tokens whose set differs from the set the
    Golden's ordering picks and whether each difference is such a tie.
    """
    result = measure_topk(actual, scored, cap=TOPK, source=rule.source)
    rows = actual.reshape(len(scored), TOPK)
    differences, beyond_ties = [], 0
    for token, (scores, positions) in enumerate(scored):
        row = rows[token]
        chosen = set(map(int, row[row >= 0]))
        target = set(map(int, retrieval.ordered_ids(scores, positions, TOPK)))
        if chosen == target:
            continue
        missing, extra = sorted(target - chosen), sorted(chosen - target)
        tied = bool(
            len(missing) == len(extra)
            and missing
            and extra[-1] < len(scores)
            and np.all(scores[missing] == scores[extra])
        )
        beyond_ties += int(not tied)
        differences.append(dict(token=token, missing=missing, extra=extra, tie_at_cutoff=tied))
    return dict(
        result,
        tie_break_tokens=len(differences) - beyond_ties,
        tokens_differing_beyond_ties=beyond_ties,
        different_tokens=differences,
        method="score validation; ties at the cutoff allowed",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=golden.CASES)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = cli.parse_args()
    recipes = Path.cwd().resolve()
    if revision(recipes) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[8]
    logical, expected, rules = prepare(args.case)
    wanted = recipes / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        # Adapter preparation may have imported WSE's models package. Recipes
        # uses the same top-level name for its production Python modules.
        stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
        stack.enter_context(recipes_model_namespace())
        if args.compat_unused_indexer_imports:
            optional_imports(stack)
        engine = Recipes()
        if Path(engine.model.__file__).resolve() != wanted:
            raise RuntimeError(f"production module resolved outside the pin: {engine.model.__file__}")
        with engine.torch.inference_mode():
            actual, pending = execute(engine, logical)
    results = {
        name: compare(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="c1_reindex_fa",
        replay="quant_sparse_lightning_indexer",
        case=args.case,
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        input_sha256=input_sha256(logical),
        production_source=str(wanted),
        torch=engine.torch.__version__,
        torch_npu=engine.npu.__version__,
        numpy=np.__version__,
        device=engine.torch.npu.get_device_name(0),
        results=results,
        pending=pending,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
