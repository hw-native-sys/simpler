# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Replay L24 with the production DecoderLayer of the pinned Recipes.

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# export DSV41_FIXTURES="$FIXTURE_CACHE"  # Writable directory. Set DSV41_RUN_ROOT to the same L20/L24 run.
# PYTHONPATH="$SIMPLER_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex.whole_layer_recipes \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

The layer is driven by the shared replay in ``layers/c1_decoder_replay.py``.
The expected values come from one pass of the L24 layer Golden over the
logical inputs. The same Golden serves the WSE precision check of this case;
its MoE tail reference is ``golden.layer_math.recipes_moe_tail``.

The reference does not read any output of the NPU. The selection operator is
checked against the selection of the Golden, the routing and the dispatch
input against the routing and the dispatch input of the Golden. The indexer
query is a known difference and is reported only.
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
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_inputs import front_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import golden

from . import precision

TOPK = 512
INDEX = ("index_q", "index_scale")
EXPERT_FIELDS = ("codes", "scales", "hidden_codes", "hidden_scales", "output")
# The token of every expert row, [row, (rank, token)], is bookkeeping of the
# dispatch: it names the rows for the same-input combine and is not compared.
# The codes of each row are.
ROWS = "rows"


def logical_inputs(sample):
    inputs = front_inputs(sample)
    incoming = sample.incoming
    ww, cs = (sample.index["operands"][i] for i in (2, 7))
    codes, scales = zip(*sample.index["qweights"])
    end = sample.options["index_start"] + np.arange(len(inputs["hidden_states"])) + 1
    visible = end // sample.options["index_ratio"]

    # All scan groups receive a replica of the same logical combined cache.
    combined = incoming["combined"][0]
    if any(not np.array_equal(replica, combined) for replica in incoming["combined"][1:]):
        raise ValueError("L20 combined K replicas differ")

    return dict(
        inputs,
        index_ww=ww,
        index_cs=cs,
        index_q_weight=np.concatenate(codes),
        index_q_scale=np.concatenate(scales),
        index_visible=visible.astype("<i4"),
        candidates=incoming["candidates"],
        candidate_counts=incoming["lengths"],
        combined_k=combined,
        combined_pages=incoming["combined_pages"],
    )


def configure(config, infer):
    config.candidate_source_layer = 20
    config.candidate_topk_blocks = 2048
    config.candidate_block_size = 8
    infer.model_config.custom_params["kernel_config"]["indexer_prolog_qw"] = "ascendc"


def cmp_lengths(inputs):
    """Infer FA lengths from candidate coverage, without using reference selection."""
    if not (len(inputs["index_visible"]) == len(inputs["candidates"]) == len(inputs["candidate_counts"])):
        raise ValueError("candidate metadata token counts differ")
    return np.asarray(
        [
            min(TOPK, sum(min(8, max(0, int(visible) - 8 * int(block))) for block in blocks[:count]))
            for visible, blocks, count in zip(
                inputs["index_visible"],
                inputs["candidates"],
                inputs["candidate_counts"],
            )
        ],
        dtype=np.int32,
    )


def candidate_metadata(inputs, meta, npu, torch):
    return dict(
        candidate_block_indices=npu(inputs["candidates"][:, None, :], torch.int32),
        candidate_block_length=npu(inputs["candidate_counts"][:, None], torch.int32),
        cu_seqlens_q=meta["cu_seq_lens_q"],
        seqused_k=meta["compressed_seq_lens"]["1"],
        block_table=npu(
            np.broadcast_to(inputs["combined_pages"], (len(inputs["candidates"]), len(inputs["combined_pages"]))),
            torch.int32,
        ),
    )


def qsli_metadata(op, args, *, device):
    return op(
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
        cmp_ratio=1,
        layout_q="TND",
        layout_k="PA_BBND",
    ).to(device)


class ReindexReplay:
    """Bindings of L24: the candidate blocks, the combined cache of the indexer and its observations."""

    def __init__(self, out):
        self.out = out

    configure = staticmethod(configure)
    cmp_lengths = staticmethod(cmp_lengths)

    def bind(self, cache, meta, inputs, npu, torch):
        from cann_ops_transformer.ops import ds41

        args = candidate_metadata(inputs, meta, npu, torch)
        combined = inputs["combined_k"]
        meta["block_table"]["c1a_qsli_combined_kv"] = args["block_table"]
        meta["li_candidates"] = args["candidate_block_indices"]
        meta["li_candidate_lengths"] = args["candidate_block_length"]
        meta["kernel_metadata"]["c1a_qsli_metadata"] = qsli_metadata(
            ds41.quant_sparse_lightning_indexer_metadata,
            args,
            device=cache.win_kv.device,
        )
        cache.indexer_qsli_cache = npu(combined.reshape(-1, 16, 544))
        # The resident fixture carries an index-specific rotation table.
        self.cos, self.sin = (
            npu(np.repeat(inputs["index_cs"][..., lane], 2, axis=1), torch.float32) for lane in (0, 1)
        )

    def observe(self, stack, wrap, capture, layer, op_kernel, torch):
        indexer = layer.attn.indexer
        original_qw = op_kernel.indexer_prolog_qw

        def index_qw(module, x, qr, _cos, _sin):
            value = original_qw(module, x, qr, self.cos, self.sin)
            q, scale, weights = value
            capture("index_q", q.view(torch.uint8).reshape(-1, 32, 64))
            capture("index_scale", scale.view(torch.uint8).reshape(-1, 32, 4))
            capture("index_weights", weights.float().reshape(-1, 32))
            np.savez_compressed(
                self.out / "index_qw.npz",
                attn_norm=x.float().cpu().numpy(),
                qr=qr.float().cpu().numpy(),
                index_q=q.view(torch.uint8).cpu().numpy().reshape(-1, 32, 64),
                index_scale=scale.view(torch.uint8).cpu().numpy().reshape(-1, 32, 4),
                index_weights=weights.float().cpu().numpy().reshape(-1, 32),
            )
            return value

        # The selection operator publishes the selected positions first, in any
        # order, and pads the rest with -1. The row is kept as published.
        stack.enter_context(patch.object(op_kernel, "indexer_prolog_qw", index_qw))
        wrap(
            stack,
            indexer,
            "quant_sparse_lightning_indexer",
            lambda value, _: capture("selected_positions", value.to(torch.int32).reshape(-1, TOPK)),
        )
        wrap(stack, layer.attn, "sparse_attn", lambda value, _: capture("sparse_attention", value))


def expected_values(sample):
    """Reference of every replayed observation, from one pass of the L24 layer Golden.

    The positions the Golden selects are returned separately, as one array per
    token.
    """
    trace = {}
    result = layer_math.evaluate_recipes(sample, observations=trace)
    tail = layer_math.recipes_moe_tail(sample, result)
    expected = dict(
        attn_coefficients=trace["attn_coefficients"],
        attn_norm=trace["attn_norm"],
        qa=trace["qa"],
        qr=trace["qr"],
        window=trace["window"],
        sparse_attention=trace["attention"],
        attention=trace["attention_out"],
        attn_residual=trace["attn_residual"],
        ffn_coefficients=trace["ffn_coefficients"],
        ffn_pre=trace["ffn_coefficients"][:, :4],
        ffn_norm=trace["ffn_norm"],
        dispatch_input=result["dispatch_input"],
        selected=result["choices"],
        weights=result["weights"],
        index_q=trace["index_q"],
        index_scale=trace["index_scale"],
        index_weights=trace["index_weights"],
        routed_output=tail["routed_output"],
        ffn_output=tail["ffn_output"],
        layer_output=tail["layer_output"],
    )
    for slot in range(4):
        expected.update({f"slot{slot}_{field}": result[f"slot{slot}_{field}"] for field in EXPERT_FIELDS})
        expected[f"slot{slot}_{ROWS}"] = np.asarray(result["mapping"][slot], dtype="<i4").reshape(-1, 2)
    positions = [np.asarray(row, dtype="<i4") for row in result["ids"]]
    return expected, positions


def compare_selection(actual, positions):
    """Check the selection the operator published against the selection of the Golden.

    For each token the valid count, the uniqueness of the positions, the set
    of positions and the -1 padding are checked. A difference is listed.
    """
    results = {}
    rows = np.asarray(actual["selected_positions"], dtype="<i4")
    if len(rows) != len(positions):
        raise ValueError("selection token count differs from the reference")
    for token, (row, reference) in enumerate(zip(rows, positions)):
        valid = row >= 0
        count = int(valid.sum())
        selected = row[valid]
        reference = np.sort(reference)
        prefix = bool(valid[:count].all())
        padding_ok = prefix and bool(np.all(row[count:] == -1))
        unique = len(np.unique(selected)) == len(selected)
        same = unique and np.array_equal(np.sort(selected), reference)
        results[f"selection/token{token}"] = dict(
            pass_=bool(same and padding_ok),
            selected=count,
            expected=int(len(reference)),
            duplicates=int(len(selected) - len(np.unique(selected))),
            missing=sorted(set(reference.tolist()) - set(selected.tolist())),
            unexpected=sorted(set(selected.tolist()) - set(reference.tolist())),
            padding_ok=padding_ok,
        )
    return results


def compare(actual, expected):
    """Acceptance groups.

    Every expected value comes from the pass of the Golden over the logical
    inputs. The indexer weights gate the replay, as in the indexer_qw operator
    replay. The indexer query is a known difference and is reported only.

    The same-input combine feeds the expert rows of the NPU and the remote
    rows that entered its combine to the combine of the Golden; it must equal
    the routed and the FFN output of the NPU. The same-input HC Post feeds
    the FFN output, the attention residual and the FFN coefficients the NPU
    produced to the HC Post of the Golden and compares it with the final
    output of the NPU (``c1_decoder_replay.hc_post_same_input``). Every
    stage, including ``same_input_combine``, must pass for
    ``c1_decoder_replay.passed`` to accept the replay. The combine check
    treats positive and negative zero as equal.
    """
    front = ("attn_coefficients", "attn_norm", "qa", "qr", "window")
    after = (
        "sparse_attention",
        "attention",
        "attn_residual",
        "ffn_coefficients",
        "ffn_pre",
        "ffn_norm",
        "dispatch_input",
        "selected",
        "weights",
    )
    expert_names = [name for name in expected if name.startswith("slot") and not name.endswith(f"_{ROWS}")]

    def pick(names):
        return {name: expected[name] for name in names}

    stages = dict(
        pre_selection=precision.compare_observations(actual, pick(front)),
        selection=compare_selection(actual, expected["positions"]),
        post_selection=precision.compare_observations(actual, pick(after)),
        experts=precision.compare_observations(actual, pick(expert_names)),
        combine=precision.compare_observations(actual, pick(("routed_output", "ffn_output", "layer_output"))),
    )
    stages[c1_decoder_replay.HC_POST_SAME_INPUT] = {
        c1_decoder_replay.HC_POST_SAME_INPUT: c1_decoder_replay.hc_post_same_input(actual)
    }
    # The combine needs a routing of the fixture and the rows of every slot.
    computable = (
        stages["post_selection"]["selected"]["pass_"]
        and actual.get("remote_rows") is not None
        and all(actual.get(f"slot{slot}_{field}") is not None for slot in range(4) for field in (ROWS, "output"))
    )
    if computable:
        # The operands the NPU used: its routing, its expert rows and the
        # remote rows of the rows it dispatched.
        operands = dict(
            choices=np.asarray(actual["selected"]),
            weights=np.asarray(actual["weights"], np.float32),
            mapping=[actual[f"slot{slot}_rows"] for slot in range(4)],
            expert=[actual[f"slot{slot}_output"].astype(np.float32) for slot in range(4)],
        )
        remote = np.asarray(actual["remote_rows"], np.float32)
        combine = layer_math.combine_experts(operands, remote)
        stages["same_input_combine"] = {
            name: dict(
                pass_=bool(np.array_equal(actual[name], value)),
                different_elements=int(np.count_nonzero(actual[name] != value)),
                elements=int(value.size),
            )
            for name, value in combine.items()
        }
    else:
        # Without the routing of the Golden or the rows of a slot, the rows
        # of the NPU have no combine to compare with.
        stages["same_input_combine"] = {
            name: dict(pass_=False, reason="the routing is not the routing of the Golden or a slot has no rows")
            for name in ("routed_output", "ffn_output")
        }
    stages["indexer"] = {
        "index_weights": precision.compare_tensor("index_weights", actual["index_weights"], expected["index_weights"])
    }
    index = {name: precision.compare_tensor(name, actual[name], expected[name]) for name in INDEX}
    attribution = dict(
        with_same_input_combine=stages["same_input_combine"]["routed_output"],
        independent=stages["combine"]["routed_output"],
    )
    return stages, index, attribution, c1_decoder_replay.passed(stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = parser.parse_args()

    recipes, wse = Path.cwd().resolve(), Path(__file__).resolve().parents[8]
    if c1_decoder_replay.revision(recipes) != RECIPES_REVISION:
        parser.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    sources = dict(recipes=c1_decoder_replay.source_status(recipes), wse=c1_decoder_replay.source_status(wse))
    args.out.mkdir(parents=True, exist_ok=False)

    sample = golden.make_inputs("l24_c1_reindex")
    inputs = logical_inputs(sample)
    expected, positions = expected_values(sample)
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
            actual = c1_decoder_replay.run_layer(inputs, sample, reindex=ReindexReplay(args.out))

    stages, index, attribution, passed = compare(actual, dict(expected, positions=positions))
    np.savez_compressed(
        args.out / "observations.npz",
        **{f"actual_{name}": value for name, value in actual.items() if isinstance(value, np.ndarray)},
        **{f"expected_{name}": value for name, value in expected.items() if isinstance(value, np.ndarray)},
        expected_positions=np.stack(
            [np.pad(np.sort(row), (0, TOPK - len(row)), constant_values=-1) for row in positions]
        ),
    )
    report = dict(
        case="l24_c1_reindex",
        recipes_revision=RECIPES_REVISION,
        golden_revision=c1_decoder_replay.revision(wse),
        source_status=sources,
        production_source=str(wanted),
        input_sha256=input_sha256(inputs),
        results=stages,
        reference_boundary="logical inputs: one pass of the L24 Golden",
        indexer_query=dict(
            note="Fused RoPE pairs the two halves of the query tail. The Golden pairs adjacent channels.", results=index
        ),
        pending=list(INDEX),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        numpy=np.__version__,
        device=torch.npu.get_device_name(0),
        rms_norm_eps=actual.get("rms_norm_eps"),
        routed_attribution=attribution,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
