# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- optional vendor packages load only in the original replay paths.
"""Replay the pinned Recipes production operators for gate."""

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is one of fixed_batch. Choose a new RECIPES_OUT for each case.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# ASCEND_RT_VISIBLE_DEVICES=7 PYTHONPATH="$GOLDEN_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m examples.dsv41.operators.gate.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import golden

RECIPES_REVISION = "2239704f489094605cf6db9bf9d5837841754c1c"


class Recipes:
    def __init__(self):
        # isort: off
        import torch
        import torch_npu
        import custom_ops  # noqa: F401  Register installed production kernels.

        # isort: on
        from models.deepseek_v4_1.models import modeling_deepseek as model

        if torch.npu.device_count() != 1:
            raise RuntimeError("bind exactly one physical device before running this command")
        torch.npu.set_device(0)
        self.torch = torch
        self.npu = torch_npu
        self.model = model

    def tensor(self, array, dtype=None):
        return self.torch.from_numpy(np.array(array, copy=True, order="C")).to("npu:0", dtype=dtype)

    @staticmethod
    def host(tensor):
        return tensor.float().cpu().numpy()


def revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def unused_indexer_metadata(*args, **kwargs):
    raise RuntimeError("gate unexpectedly called indexer metadata generation")


def optional_imports(stack):
    """Allow the single-card image to import classes for unused indexer paths."""
    import torch_npu  # noqa: F401  Register TorchNPU before loading the vendor module.
    from cann_ops_transformer.ops import ds41

    if importlib.util.find_spec("cann_ops_transformer_experimental") is None:
        module = ModuleType("cann_ops_transformer_experimental")
        stack.enter_context(patch.dict(sys.modules, {module.__name__: module}))
    if not hasattr(ds41, "quant_lightning_indexer_metadata"):
        stack.enter_context(
            patch.object(ds41, "quant_lightning_indexer_metadata", unused_indexer_metadata, create=True)
        )


@contextmanager
def recipes_model_namespace():
    """Temporarily free the top-level models namespace for the Recipes checkout."""

    def model_names():
        return [name for name in sys.modules if name == "models" or name.startswith("models.")]

    original = {name: sys.modules.pop(name) for name in model_names()}
    try:
        yield
    finally:
        for name in model_names():
            del sys.modules[name]
        sys.modules.update(original)


def prepare(case):
    fixture = golden.make_inputs(case)
    inputs = golden.logical_inputs(fixture)
    dispatch = golden.reference(fixture)
    ids, weights = golden.sorted_routes(dispatch.selected, dispatch.weights)
    routes = fixture["options"]["slot_rows"]
    inputs.update(
        external=golden.bf16(fixture["external"]),
        requests=np.array(
            [(slot, rank, token) for slot, route in enumerate(routes) for rank, token in route], dtype="i4"
        ).reshape(-1, 3),
    )
    expected = dict(selected=ids, weights=weights)
    for slot, result in enumerate(dispatch.slots):
        expected[f"slot{slot}_rows"] = result.rows
        expected[f"slot{slot}_codes"] = result.codes
        expected[f"slot{slot}_scales"] = result.scales
    return inputs, expected, {name: golden.GATE_WEIGHT if name == "weights" else None for name in expected}


def production_dispatch(engine, hidden, ids, remote, requests):
    """Return production slot rows, payloads and scales, ordered by source identity."""
    torch = engine.torch
    tokens = len(hidden)
    # Use the emitted Top-K for local tokens. The explicit remote requests carry
    # one rank/token per slot in WSE; represent those as one routed entry each.
    outside = torch.full_like(ids, 3)
    safe = torch.where(ids < 3, ids, outside)
    remote_rows = [(slot, rank, token) for slot, route in enumerate(requests[:3]) for rank, token in route if rank]
    n = len(remote_rows)
    if n:
        appended = torch.full((n, ids.shape[1]), 3, dtype=ids.dtype, device=ids.device)
        appended[:, 0] = torch.tensor([slot for slot, _, _ in remote_rows], dtype=ids.dtype, device=ids.device)
        hidden = torch.cat((hidden, torch.stack([remote[rank, token] for _, rank, token in remote_rows])))
        safe = torch.cat((safe, appended))
    packed, row_index, counts, scales = engine.npu.npu_moe_init_routing_v2(
        hidden,
        expert_idx=safe,
        active_num=safe.numel(),
        expert_num=4,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, 4],
        quant_mode=3,
    )
    local_ids = ids.cpu().numpy()
    routes = golden.dispatch_rows(requests, local_ids)
    remote_entry = {(slot, rank, token): tokens + i for i, (slot, rank, token) in enumerate(remote_rows)}
    indexes = row_index.reshape(-1).cpu().numpy()
    counts = counts.cpu().numpy()
    output = {}
    for slot, rows in enumerate(routes):
        output[f"slot{slot}_rows"] = np.asarray(rows, "i4").reshape(-1, 2)
        if not rows:
            if slot < 3 and counts[slot] != 0:
                raise RuntimeError(f"production reported unexpected rows for expert {slot}")
            output[f"slot{slot}_codes"] = np.empty((0, 5120), "u1")
            output[f"slot{slot}_scales"] = np.empty((0, 160), "u1")
            continue
        if slot == 3:
            q, s = engine.npu.npu_dynamic_mx_quant(hidden[[token for _, token in rows]], dst_type=torch.float8_e4m3fn)
        else:
            locations = []
            for rank, token in rows:
                if rank:
                    entry = remote_entry[slot, rank, token] * ids.shape[1]
                else:
                    (position,) = np.flatnonzero(local_ids[token] == slot)
                    entry = token * ids.shape[1] + position
                locations.append(int(indexes[entry]))
            start = int(counts[:slot].sum())
            if sorted(locations) != list(range(start, start + int(counts[slot]))):
                raise RuntimeError(f"production row map disagrees with expert {slot} count or ownership")
            q, s = packed.view(torch.uint8)[locations], scales.view(torch.uint8)[locations]
        output[f"slot{slot}_codes"] = q.view(torch.uint8).cpu().numpy().reshape(len(rows), 5120)
        output[f"slot{slot}_scales"] = s.view(torch.uint8).cpu().numpy().reshape(len(rows), 160)
    return output


def execute(engine, inputs):
    from models.deepseek_v4_1.models.modules.op_impls.gate_topk import gate_topk_ascendc

    torch = engine.torch
    hidden = engine.tensor(inputs["hidden"], torch.bfloat16)
    logits = engine.npu.npu_fused_matmul(
        hidden, engine.tensor(inputs["weight"].T, torch.bfloat16), fused_op_type="16cast32"
    )
    gate = SimpleNamespace(e_score_correction_bias=engine.tensor(inputs["bias"]))
    config = SimpleNamespace(
        gate=gate, topk_method="noaux_tc", top_k=6, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5
    )
    ids, weights, _ = gate_topk_ascendc(config, logits, None)
    ids = ids.to(torch.int32)
    requests = [[tuple(map(int, row[1:])) for row in inputs["requests"] if row[0] == slot] for slot in range(4)]
    dispatch = production_dispatch(engine, hidden, ids, engine.tensor(inputs["external"], torch.bfloat16), requests)
    selected, weights = golden.sorted_routes(ids.cpu().numpy(), engine.host(weights))
    return dict(dispatch, selected=selected, weights=weights), {}


def input_sha256(inputs):
    """Hash names, logical shapes, dtypes and bytes in canonical sorted order."""
    digest = hashlib.sha256()
    for name, array in sorted(inputs.items()):
        array = np.ascontiguousarray(array)
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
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
            actual, pending = execute(engine, logical)
    results = {
        name: golden.measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="gate",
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
