# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production indexer Q/W projections.

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is fixed_batch. Choose a new RECIPES_OUT for each run.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# PYTHONPATH="$SIMPLER_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.indexer_qw.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

The target is the default Atlas A5 ascendc OpKernel.indexer_prolog_qw.
Head weights gate acceptance. Query codes and scales remain diagnostic while
WSE pairs adjacent RoPE channels and the fused operator pairs the two halves.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import query_and_weight
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.ffn.recipes import production_config
from tests.st.wse.host_build_graph.dsv41.cases.gate.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from tests.st.wse.host_build_graph.dsv41.cases.indexer_qw import golden
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv.recipes import Recipes

LAYER = 24  # only names the production modules; the operator has no layer state
RULES = dict(index_q=tolerances.INDEX_QUERY, index_scale=tolerances.INDEX_QUERY, index_weights=tolerances.INDEX_WEIGHTS)
QUERY = ("index_q", "index_scale")


def prepare(case):
    data = golden.make_inputs(case)
    packet, weight = query_and_weight(data)
    packet = packet.reshape(8, 32, 68)
    logical = dict(
        x=data["x"],
        # The fixture stores QR already quantized. Production quantizes the
        # BF16 query latent itself, so the decoded values are handed over.
        qr=mx_decode(data["qr"], data["qs"]).astype("<f4"),
        cs=data["cs"],
        ww=data["ww"],
        q_weight=np.concatenate([codes for codes, _ in data["qweights"]]),
        q_scale=np.concatenate([scales for _, scales in data["qweights"]]),
    )
    expected = dict(
        index_q=packet[..., :64].copy(),
        index_scale=packet[..., 64:].copy(),
        index_weights=np.asarray(weight, dtype="<f4").reshape(8, 32),
    )
    return logical, expected, RULES


def production_indexer(engine, inputs):
    """Build the production layer that owns the indexer and prepare its weights."""
    torch = engine.torch
    from executor.core.config import CommManager  # noqa: PLC0415 -- requires the active Recipes namespace
    from models.deepseek_v4_1.models.modeling_deepseek import (  # noqa: PLC0415 -- requires the active Recipes namespace
        DeepseekV41DecoderLayer,
        DeepseekV41ForCausalLM,
    )

    def parameter(module, name, array, dtype=None):
        value = engine.tensor(array, dtype or getattr(module, name).dtype)
        template = getattr(module, name)
        if value.shape != template.shape:
            raise ValueError(f"{name}: fixture {value.shape} != Recipes {template.shape}")
        setattr(module, name, torch.nn.Parameter(value, requires_grad=False))

    config, _, infer = production_config(len(inputs["x"]))
    # The indexer is constructed for the reindex layer, which rescans a
    # candidate pool published by layer 20.
    config.candidate_source_layer = 20
    config.candidate_topk_blocks = 2048
    config.candidate_block_size = 8
    infer.model_config.custom_params["kernel_config"]["indexer_prolog_qw"] = "ascendc"
    comm = CommManager(infer.parallel_config, infer.model_config.platform_version)
    owner = torch.nn.Module()
    owner.config, owner.infer_config, owner.comm_manager = config, infer, comm
    owner.low_latency_tp, owner.enable_mega_moe, owner.moe_ep_size = False, False, 1
    owner.megamoe_backend, owner.selected_op_kernels = None, {}
    DeepseekV41ForCausalLM.update_op_kernel_dict(owner, ["indexer_prolog_qw"])

    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            layer = DeepseekV41DecoderLayer(
                config, infer, comm, layer_idx=LAYER, global_rank=0, prefix=f"layers.{LAYER}"
            )
    finally:
        torch.set_default_dtype(old_dtype)
    owner.layers = torch.nn.ModuleDict({str(LAYER): layer})
    owner.eval()

    indexer = layer.attn.indexer
    parameter(indexer.weights_proj, "weight", inputs["ww"])
    parameter(indexer.wq_b, "weight", inputs["q_weight"], torch.uint8)
    indexer.wq_b.weight = torch.nn.Parameter(indexer.wq_b.weight.view(torch.float8_e4m3fn), requires_grad=False)
    parameter(indexer.wq_b, "weight_scale", inputs["q_scale"])

    # The production post-processing visits the attention projections that
    # share the layer. This operator does not read them; give them real
    # storage of the right shape so that step can run unchanged.
    for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
        module = getattr(layer.attn, name, None)
        if module is None:
            continue
        parameter(module, "weight", np.zeros(tuple(module.weight.shape), "u1"), torch.uint8)
        module.weight = torch.nn.Parameter(module.weight.view(torch.float8_e4m3fn), requires_grad=False)
        parameter(module, "weight_scale", np.full(tuple(module.weight_scale.shape), 127, "u1"))

    # MoE weights stay on meta: this operator never reads them.
    with ExitStack() as stack:
        for expert in (layer.ffn.experts, layer.ffn.shared_experts):
            for module in expert.modules():
                if getattr(module, "quant_method", None) is not None:
                    stack.enter_context(patch.object(module, "quant_method", None))
        DeepseekV41ForCausalLM.process_weights_after_loading(owner)
    return layer


def execute(engine, inputs):
    """Run the default fused production path on the prepared indexer."""
    indexer = production_indexer(engine, inputs).attn.indexer
    x = engine.tensor(inputs["x"], engine.torch.bfloat16)
    qr = engine.tensor(inputs["qr"], engine.torch.bfloat16)
    torch = engine.torch
    from models.deepseek_v4_1.models.modeling_deepseek import (  # noqa: PLC0415
        OpKernel,
    )

    if not callable(getattr(OpKernel, "indexer_prolog_qw", None)):
        raise RuntimeError("the installed Recipes operators do not provide indexer_prolog_qw")
    tokens = len(inputs["x"])
    # The fused operator takes the flat float32 angle tables.
    flat = {
        name: engine.tensor(np.repeat(inputs["cs"][..., lane], 2, axis=1), torch.float32)
        for name, lane in (("cos", 0), ("sin", 1))
    }
    q, q_scale, weights = OpKernel.indexer_prolog_qw(indexer, x, qr, flat["cos"], flat["sin"])
    return dict(
        index_q=q.view(torch.uint8).cpu().numpy().reshape(tokens, 32, 64),
        index_scale=q_scale.view(torch.uint8).cpu().numpy().reshape(tokens, 32, 4),
        index_weights=engine.host(weights).reshape(tokens, 32),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=("fixed_batch",))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = cli.parse_args()
    recipes = Path.cwd().resolve()
    if revision(recipes) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[7]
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
            actual = execute(engine, logical)
    results = {name: tolerances.measure(actual[name], expected[name], rules[name]) for name in expected}
    diagnostics = {name: results.pop(name) for name in QUERY}
    passed = results["index_weights"]["passed"]
    np.savez_compressed(
        args.out / "observations.npz", **actual, **{"golden_" + name: value for name, value in expected.items()}
    )
    report = dict(
        operator="indexer_qw",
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
        production_operator="OpKernel.indexer_prolog_qw",
        known_differences=dict(
            note="Fused RoPE pairs the two halves of the query tail. WSE pairs adjacent channels.", results=diagnostics
        ),
        pending=list(QUERY),
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
