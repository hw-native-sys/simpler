# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- Recipes loads optional vendor packages during replay only.
"""CPU reference for the DSv4.1 sqrtsoftplus Gate.

Adapted from cann-recipes-infer 2239704f, ops/ascendc/examples/
test_npu_moe_gating_top_k.py (softplus and moe_gating_top_k_numpy, norm_type=2).
Copyright (c) 2025 Huawei Technologies Co., Ltd. See CANN-LICENSE.
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import route_capacity
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import mx_quantize as quantize_round_up
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import EXPERT_UP

from .inputs import make_inputs


def select_from_logits(logits, bias, *, upstream=False):
    top_k = {128: 3, 384: 6}[logits.shape[-1]]
    # CANN uses log(1 + exp(x)); WSE preserves small probabilities with log1p.
    softplus = np.log(1 + np.exp(logits)) if upstream else np.logaddexp(np.float32(0), logits)
    scores = np.sqrt(softplus)
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[:, :top_k].astype("<i4")
    weights = np.take_along_axis(scores, ids, axis=-1)
    weights /= weights.sum(axis=-1, keepdims=True) + np.float32(1e-20)
    weights *= np.float32(1.5)
    return ids, weights


def gate_reference(hidden, weight, bias):
    return select_from_logits(bf16(hidden) @ bf16(weight).T, bias)


GATE_WEIGHT = tolerances.GATE_WEIGHT


def measure(actual, expected, tolerance=None):
    """Compare one logical tensor and return JSON-serializable evidence."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    reference = expected.astype("f4", copy=False)
    error = np.abs(value - reference)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(reference)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    reference_norm = float(np.linalg.norm(reference.astype("f8").ravel()))
    error_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
    )


def sorted_routes(expert_ids, weights):
    order = np.argsort(expert_ids, axis=-1, kind="stable")
    return (np.take_along_axis(expert_ids, order, axis=-1), np.take_along_axis(weights, order, axis=-1))


def gate(hidden, weight, bias):
    return select_from_logits(hidden @ weight.T, bias, upstream=True)


def dispatch_rows(routes, selected):
    mapped = []
    for slot, route in enumerate(routes):
        if slot == 3:
            mapped.append(list(map(tuple, route)))
            continue
        rows = [(r, t) for r, t in route if r or slot in selected[t]]
        rows.extend((0, t) for t in range(len(selected)) if (0, t) not in rows and slot in selected[t])
        mapped.append(rows)
    return mapped


def dispatch_quantized(local, external_mx, rows, slot):
    """Local routed rows use the production round-up MX rule. Requests carry precomputed MX bytes."""
    if not rows:
        return np.empty((0, 5120), "u1"), np.empty((0, 160), "u1")
    if slot == 3:
        return quantize(bf16(local[[token for _, token in rows]]), "ocp_e4m3")
    q = np.empty((len(rows), 5120), "u1")
    s = np.empty((len(rows), 160), "u1")
    local_rows = [(row, token) for row, (rank, token) in enumerate(rows) if rank == 0]
    if local_rows:
        positions, tokens = zip(*local_rows)
        q[list(positions)], s[list(positions)] = quantize_round_up(local[list(tokens)])
    for row, (rank, token) in enumerate(rows):
        if rank:
            q[row], s[row] = external_mx[0][rank, token], external_mx[1][rank, token]
    return q, s


def logical_inputs(inputs):
    return dict(hidden=bf16(inputs["local"]), weight=bf16(inputs["weights"]), bias=inputs["bias"])


def reference(inputs):
    return reference_dispatch(inputs, *gate(**logical_inputs(inputs)))


class Slot(NamedTuple):
    rows: np.ndarray
    codes: np.ndarray
    scales: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


class Dispatch(NamedTuple):
    selected: np.ndarray
    weights: np.ndarray
    slots: tuple[Slot, ...]


def reference_dispatch(inputs, selected, weights):
    """Compute logical rows and quantized inputs without device capacity or placement."""
    slots = []
    for slot, rows in enumerate(dispatch_rows(inputs["options"]["slot_rows"], selected)):
        codes, scales = dispatch_quantized(inputs["local"], inputs["external_mx"], rows, slot)
        indices = np.full(len(rows) if slot < 3 else 0, -1, "<i4")
        route_weights = np.zeros(indices.shape, "<f4")
        if slot < 3:
            for row, (rank, token) in enumerate(rows):
                if rank == 0:
                    index = int(np.flatnonzero(selected[token] == slot)[0])
                    indices[row] = index
                    route_weights[row] = weights[token, index]
        slots.append(Slot(np.asarray(rows, dtype="<i4").reshape(-1, 2), codes, scales, indices, route_weights))
    return Dispatch(selected, weights, tuple(slots))


def report(case, observations):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def device_reference(inputs, dispatch):
    out = dict(selected=dispatch.selected.view("u1")[:, None, :], weights=dispatch.weights[:, None, :])
    capacity = route_capacity(inputs["options"]["slot_rows"])
    for slot, result in enumerate(dispatch.slots):
        prefix = f"slot{slot}_"
        members = len(EXPERT_UP[slot])
        rows = len(result.rows)
        count = np.array([rows], "<u8").view("u1")
        out[prefix + "slot_count"] = np.broadcast_to(count, (members, 1, 8))
        for key, data in (("q", result.codes), ("s", result.scales)):
            table = np.zeros((capacity, data.shape[1]), "u1")
            table[:rows] = data
            out[prefix + f"expert_input_{key}"] = np.broadcast_to(table, (members, *table.shape))
        if slot == 3:
            continue
        tags = np.zeros((1, capacity, 2), "<u4")
        tags[0, :rows] = result.rows
        out[prefix + "map"] = tags.view("u1")
        for row in range(capacity):
            index = result.indices[row] if row < rows else 0
            weight = result.weights[row] if row < rows else 0.0
            out[prefix + f"index_{row}"] = np.array([[[index]]], "<i4").view("u1")
            out[prefix + f"weight_{row}"] = np.array([[[weight]]], "<f4")
    return out


def row_order(actual, expected, count):
    """Align valid rows by their unique (source rank, token) keys."""
    keys = list(map(tuple, actual[:count]))
    order = {key: row for row, key in enumerate(keys)}
    wanted = list(map(tuple, expected[:count]))
    if len(set(wanted)) != count or len(order) != count or set(wanted) != set(keys):
        return None
    return [order[key] for key in wanted] + list(range(count, len(actual)))


def device_observations(views, reference_fields):
    actual_fields = {name: gather(views[name]) for name in reference_fields if name in views}
    missing = set(reference_fields) - actual_fields.keys()
    if missing:
        raise ValueError(f"missing Gate outputs: {sorted(missing)}")
    orders = {}
    for slot in range(3):
        prefix = f"slot{slot}_"
        count = reference_fields[prefix + "slot_count"][0].view("<u8").item()
        tags = actual_fields[prefix + "map"].view("<u4").reshape(-1, 2)
        wanted = reference_fields[prefix + "map"].view("<u4").reshape(-1, 2)
        order = row_order(tags, wanted, count) if len(tags) == len(wanted) else None
        if order is None:
            continue
        orders[slot] = order
        actual_fields[prefix + "map"] = actual_fields[prefix + "map"][:, order]
        for suffix in ("expert_input_q", "expert_input_s"):
            actual_fields[prefix + suffix] = actual_fields[prefix + suffix][:, order]
        for field in ("index", "weight"):
            rows = [actual_fields[prefix + f"{field}_{row}"] for row in order]
            for row, value in enumerate(rows):
                actual_fields[prefix + f"{field}_{row}"] = value

    selected = reference_fields["selected"].view("<i4").reshape(-1, 6)
    expected_weight = reference_fields["weights"].reshape(selected.shape)
    actual_ids = actual_fields["selected"].view("<i4").reshape(selected.shape)
    actual_weight = actual_fields["weights"].reshape(expected_weight.shape)
    ids, weights = sorted_routes(actual_ids, actual_weight)
    reference_ids, reference_weights = sorted_routes(selected, expected_weight)
    observations = {"selected": (ids, reference_ids), "weights": (weights, reference_weights, GATE_WEIGHT)}
    for name, value in reference_fields.items():
        if name not in observations:
            rule = GATE_WEIGHT if "_weight_" in name else None
            observations[name] = actual_fields[name], value, rule
    for slot in orders:
        count = reference_fields[f"slot{slot}_slot_count"][0].view("<u8").item()
        tags = reference_fields[f"slot{slot}_map"].view("<u4").reshape(-1, 2)
        for row, (rank, token) in enumerate(tags[:count]):
            if rank:
                continue
            raw_index, _, _ = observations.pop(f"slot{slot}_index_{row}")
            index = raw_index.view("<i4").item()
            valid = 0 <= index < actual_ids.shape[1]
            expert = actual_ids[token, index] if valid else -1
            observations[f"slot{slot}_local_expert_{row}"] = (
                np.array([expert], dtype="<i4"),
                np.array([slot], dtype="<i4"),
            )
            if valid:
                raw_weight = observations[f"slot{slot}_weight_{row}"][0]
                observations[f"slot{slot}_selection_weight_{row}"] = (
                    raw_weight,
                    np.full_like(raw_weight, actual_weight[token, index]),
                )
    return observations, orders


def check_precision(case, views):
    inputs = make_inputs(case)
    expected = device_reference(inputs, reference(inputs))
    observations, _ = device_observations(views, expected)
    return report(case, observations)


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
    fixture = make_inputs(case)
    inputs = logical_inputs(fixture)
    dispatch = reference(fixture)
    ids, weights = sorted_routes(dispatch.selected, dispatch.weights)
    routes = fixture["options"]["slot_rows"]
    inputs.update(
        external=bf16(fixture["external"]),
        requests=np.array(
            [(slot, rank, token) for slot, route in enumerate(routes) for rank, token in route], dtype="i4"
        ).reshape(-1, 3),
    )
    expected = dict(selected=ids, weights=weights)
    for slot, result in enumerate(dispatch.slots):
        expected[f"slot{slot}_rows"] = result.rows
        expected[f"slot{slot}_codes"] = result.codes
        expected[f"slot{slot}_scales"] = result.scales
    return inputs, expected, {name: GATE_WEIGHT if name == "weights" else None for name in expected}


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
    routes = dispatch_rows(requests, local_ids)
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
    selected, weights = sorted_routes(ids.cpu().numpy(), engine.host(weights))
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
        name: measure(actual[name], expected[name], rules[name])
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
