# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lower WSE graph storage requirements to private operands at submission."""

from __future__ import annotations

import json
import operator
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import SupportsIndex

from ..device_memory import _LocalProgram
from ..task_interface import ArgDirection, ChipCallable, DataType, TaskArgs, TensorArgType


def build_hbg_callable(*, signature, pools, **program):
    """Compile the private pool slots after the graph's external tensors.

    The deployment supplies (Core, byte count) pairs. A Core selector may
    depend on the business arguments, e.g. the receiver of a transfer.
    """
    pools = tuple(pools)
    signature = list(signature)
    scalar_count = signature.count(ArgDirection.SCALAR)
    tensors = len(signature) - scalar_count
    if ArgDirection.SCALAR in signature[:tensors]:
        raise ValueError("WSE graph scalars must follow all tensors")
    signature[tensors:tensors] = [ArgDirection.INOUT] * len(pools)
    # The signature alone cannot distinguish an application INOUT byte
    # tensor from a private pool. Keep the split in the registered program
    # identity, outside the user arguments. See register_callable_impl.
    if pools:
        program["binary"] = b"WSEPOOL1" + len(pools).to_bytes(2, "little") + program["binary"]
    chip = ChipCallable.build(signature=signature, platform="wsesim", **program)
    return _LocalProgram(chip, partial(_bind, pools, tensors, scalar_count))


def _bind(requirements, tensors, scalars, run, args, config):
    if (args.tensor_count(), args.scalar_count()) != (tensors, scalars):
        raise ValueError(f"WSE graph expects {tensors} external tensors and {scalars} scalars")
    pools = {}
    for selector, size in requirements:
        selected = selector(args) if callable(selector) else selector
        if not isinstance(selected, SupportsIndex):
            raise TypeError("WSE graph pools require integer Core IDs")
        core = operator.index(selected)
        if isinstance(selected, bool) or core < 0 or core in pools:
            raise ValueError("WSE graph pools require distinct non-negative Core IDs")
        size = operator.index(size)
        if size <= 0 or size % 4:
            raise ValueError(f"Core {core}: WSE pool size must be a positive multiple of four bytes")
        (pools[core],) = run.alloc_local([core], shape=(size,), dtype=DataType.UINT8)

    # TaskArgs stores scalars last. Keep the caller's descriptors and raw scalar bits intact.
    bound = TaskArgs()
    for i in range(tensors):
        bound.add_tensor(args.tensor(i), args.tag(i), transfer=args.transfer(i), no_dep=args.no_dep(i))
    for pool in pools.values():
        bound.add_tensor(pool.tensor((pool.nbytes,), DataType.UINT8), TensorArgType.INOUT)
    for i in range(scalars):
        bound.add_scalar(args.scalar(i))
    if args.ccu_bindings():
        bound = bound.with_ccu_bindings(args.ccu_bindings())

    if config.output_prefix:
        worker = run.worker
        with worker._fixed_memory_lock:
            layout = _snapshot_layout(worker, pools.values())
        path = Path(config.output_prefix) / "wse_sram.json"
        run.on_success = partial(_record_layout, path, worker._fixed_memory_source_device(0, -1), layout)
    return bound


def _identity(identity):
    return dict(
        owner_instance_id=identity.owner_instance_id.hex(),
        buffer_id=identity.buffer_id,
        generation=identity.generation,
    )


def _snapshot_layout(worker, pools):
    """Group reservations by window once, under the Worker's fixed-memory lock."""
    rows = {}
    pool_ids = set()
    for pool in pools:
        pool_ids.add(pool.identity)
        plan = worker._run_local_allocations[pool.identity]
        window = plan.window
        rows[window.identity] = dict(
            core=plan.core,
            application_base=window.base,
            application_bytes=window.nbytes,
            pool_base=pool.base,
            pool_bytes=pool.nbytes,
            pool_reserved=plan.reserved,
            pool_identity=_identity(pool.identity),
            fixed_ranges=[],
        )

    def add_range(row, kind, key, offset, size, reserved):
        row["fixed_ranges"].append(
            dict(
                kind=kind,
                offset=offset,
                base=row["application_base"] + offset,
                bytes=size,
                reserved=reserved,
                identity=_identity(key),
            )
        )

    for key, (buffer, origin, offset, reserved) in worker._fixed_allocations.items():
        if origin in rows and key not in pool_ids:
            kind = "other_run" if key in worker._run_local_allocations else "allocation"
            add_range(rows[origin], kind, key, offset, buffer.nbytes, reserved)
    for origin, offset, size in worker._fixed_input_ranges:
        if origin in rows:
            add_range(rows[origin], "bound_input", origin, offset, size, size)
    for row in rows.values():
        row["fixed_ranges"].sort(key=lambda r: (r["offset"], r["reserved"]))
    return list(rows.values())


def _record_layout(path, device, layout):
    """Match the completed native report to this invocation before publishing its allocation identities."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("device_id") != device:
        raise ValueError("WSE diagnostics belong to another Device")
    rows = report["hbg_pools"]
    pools = {row["core"]: row for row in rows}
    cores = {row["owner"]: row for row in report["cores"]}
    if len(rows) != len(pools) or pools.keys() != {r["core"] for r in layout} or not pools.keys() <= cores.keys():
        raise ValueError("WSE diagnostic Core set differs from the submitted graph")
    for row in layout:
        core = row["core"]
        region, native = cores[core], pools[core]
        if (region["base"], region["capacity"] - region["reserve"]) != (
            row["application_base"],
            row["application_bytes"],
        ):
            raise ValueError(f"Core {core}: another application window in WSE diagnostics")
        if (native["base"], native["bytes"]) != (row["pool_base"], row["pool_bytes"]):
            raise ValueError(f"Core {core}: WSE diagnostics describe another HBG pool")
        counters = native["counter_bytes"]
        if type(counters) is not int or not 0 <= counters <= row["pool_bytes"] or counters % 4:
            raise ValueError(f"Core {core}: invalid HBG counter reservation")
        row["counter_bytes"] = counters
    if "hbg_layout" in report and report["hbg_layout"] != layout:
        raise ValueError("WSE diagnostics already contain another reservation snapshot")
    report["hbg_layout"] = layout
    # Keep readers on the old report until the entire snapshot is ready.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, separators=(",", ":"))
            stream.write("\n")
        temporary.chmod(path.stat().st_mode)
        temporary.replace(path)
