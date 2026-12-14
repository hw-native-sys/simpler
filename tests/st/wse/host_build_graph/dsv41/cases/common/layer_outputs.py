# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe original named layer outputs and apply the original layer comparison.

Endpoint enumeration adapts models/dsv41/layers/dispatch.py::observe_outputs.
The comparison is extracted unchanged from the native L0 case's original
application comparison adapter; no device payload is calculated here.
"""

import numpy as np

from ...common.deployment import EXPERT_UP
from .native_validation import read


def tail_fields(binding, expected):
    """Enumerate actual terminal SRAM views in original logical output order."""
    gate, ffn = binding.stages["gate"], binding.stages["ffn"]
    specs = {}
    for name, value in expected.items():
        dtype = value.dtype.str
        if name == "window":
            endpoints = tuple(binding.outputs["window"])
            owners = sorted(binding.stages["front"].outputs["window"])
        elif name in ("selected", "weights"):
            offset, length = (0, 24) if name == "selected" else (24, 24)
            endpoints = tuple(e.slice(offset, length) for e in gate.fields["selection"][:8])
            owners = list(range(8))
        elif name.startswith("slot"):
            slot = int(name[4])
            root = EXPERT_UP[slot][0]
            suffix = name[6:]
            if suffix == "result":
                endpoints = tuple(ffn.resident_outputs()[name])
                owners = [root]
                dtype = "bf16"
            elif suffix == "count":
                owners = list(EXPERT_UP[slot])
                endpoints = tuple(gate.fields["count"][r] for r in owners)
            elif suffix == "map":
                owners = [root]
                endpoints = (gate.fields["map"][root],)
            else:
                field, row = suffix.rsplit("_", 1)
                if field not in ("index", "weight"):
                    raise ValueError(f"unknown source routing observation {name}")
                offset = 8 * int(row) + (4 if field == "weight" else 0)
                owners = [root]
                endpoints = (gate.fields["pair"][root].slice(offset, 4),)
        else:
            continue
        if len(owners) != len(endpoints) or len(owners) != len(value):
            raise ValueError(f"source terminal owner count differs for {name}")
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


def fields(binding, expected):
    return tail_fields(binding, expected)


def collect(worker, binding, expected, *, specs=None):
    """Read actual owner payloads; retain exact bytes and original owner order."""
    specs = fields(binding, expected) if specs is None else specs
    if set(specs) != set(expected):
        raise ValueError(
            f"source output mapping differs: missing={set(expected) - set(specs)}, extra={set(specs) - set(expected)}"
        )
    actual = {}
    for name, value in expected.items():
        spec = specs[name]
        endpoints = spec["endpoints"]
        if len(endpoints) != len(value) or len(spec["owners"]) != len(endpoints):
            raise ValueError(f"source owner count differs for {name}")
        actual[name] = np.stack(
            [read(worker, endpoint, spec["storage_dtype"], value.shape[1:]) for endpoint in endpoints]
        )
    return actual


def measure(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    if name in ("weights", "c2_state") or "_weight_" in name:
        atol, rtol, max_nrms = 1e-5, 1e-4, 0.008
    elif name.endswith("_result"):
        atol, rtol, max_nrms = 0.002, 0.016, 0.008
    else:
        return dict(passed=bool(np.array_equal(actual, expected)), elements=int(expected.size), exact=True)
    owners = []
    for owner in range(len(expected)):
        observed = actual[owner].astype("f8")
        reference = expected[owner].astype("f8")
        delta = np.abs(observed - reference)
        bad = int(np.count_nonzero(delta > atol + rtol * np.abs(reference)))
        norm = float(np.linalg.norm(reference.ravel()))
        error = float(np.linalg.norm(delta.ravel()))
        nrms = error / norm if norm else (0.0 if not error else float("inf"))
        owners.append(
            dict(
                owner=owner,
                passed=bool(np.isfinite(delta).all() and bad == 0 and error <= max_nrms * norm),
                bad=bad,
                nrms=nrms,
                max_abs=float(delta.max(initial=0)),
            )
        )
    return dict(
        passed=all(owner["passed"] for owner in owners),
        elements=int(expected.size),
        owners=owners,
        atol=atol,
        rtol=rtol,
        max_nrms=max_nrms,
    )


def check(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(
            f"source output names differ: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    return {name: measure(name, actual[name], value) for name, value in expected.items()}
