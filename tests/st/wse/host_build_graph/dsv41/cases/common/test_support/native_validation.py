# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-only native Tensor collection; no source math."""

import json
from contextlib import ExitStack

import numpy as np
from simpler.task_interface import CallConfig, TensorArgType
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse.chip_arg_limits import MAX_SCALAR_ARGS, MAX_SIGNATURE_ARGS, MAX_TENSOR_ARGS

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint


def validate_root_budget(args, *, physical_windows=(), check_direction_order=False):
    """Validate the bounded Root ABI shared by direct DSv4.1 launches.

    A physical SRAM window can produce several internal Tensor views, so the
    window uniqueness check is intentionally separate from the Tensor count.
    """
    tensors = args.tensor_count()
    scalars = args.scalar_count()
    if tensors > MAX_TENSOR_ARGS or tensors + scalars > MAX_SIGNATURE_ARGS:
        raise ValueError(f"Root Tensor and Scalar arguments exceed the {MAX_SIGNATURE_ARGS}-slot ABI")
    if scalars > MAX_SCALAR_ARGS:
        raise ValueError(f"Root Scalar arguments exceed the {MAX_SCALAR_ARGS}-slot ABI")
    windows = tuple(physical_windows)
    if len(windows) != len(set(windows)):
        raise ValueError("Root physical SRAM windows must be unique")
    if check_direction_order:
        saw_input = False
        for index in range(tensors):
            tag = args.tag(index)
            if tag == TensorArgType.INPUT:
                saw_input = True
            elif saw_input and tag == TensorArgType.INOUT:
                raise ValueError("Root INOUT tensors must precede INPUT tensors")
    return tensors, scalars


def allocate_frames(batch, cores, sizes):
    """Allocate per-role frames on the single L2 Device and register rollback immediately."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    memory = batch.worker.device_memory()
    cores = tuple(cores)
    counts = (sizes,) * len(cores) if isinstance(sizes, int) else tuple(sizes)
    if len(set(cores)) != len(cores) or len(counts) != len(cores):
        raise ValueError("expected one frame size per distinct physical Core")
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    grouped = {}
    for core, count in zip(cores, counts, strict=True):
        if type(count) is not int or count <= 0:
            raise ValueError("frame size must be positive")
        grouped.setdefault(count, []).append(core)
    by_core = {}
    for count, owners in grouped.items():
        addresses = memory.alloc_local(tuple(owners), shape=(count,), dtype=DataType.UINT8)
        cleanup.callback(memory.free_local, addresses)
        by_core.update(zip(owners, addresses, strict=True))
    return tuple(by_core[core] for core in cores), cleanup


def native_span(tensor):
    """Return a validated fixed-window Tensor's actual strided byte interval."""
    from simpler.buffer import BackendKind  # noqa: PLC0415
    from simpler.task_interface import get_element_size  # noqa: PLC0415

    if tensor.buffer.backend_kind != BackendKind.VMM_WINDOW or len(tensor.buffer.body) != 8:
        raise ValueError("fixed memory input needs a native VMM window descriptor")
    extent = int(get_element_size(tensor.dtype)) * (
        1 + sum((size - 1) * stride for size, stride in zip(tensor.shapes, tensor.strides, strict=True))
    )
    return int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset, extent


def same_span(left, right):
    return (
        left.child == right.child
        and left.core == right.core
        and left.device_id == right.device_id
        and left.address.base == right.address.base
        and left.nbytes == right.nbytes
    )


def tensor_endpoint(tensor, memory, *, child, core, device_id, allow_global=False):
    """Resolve an ordinary public Tensor against its declared actual fixed window.

    A permitted GM view is validated against the actual GM descriptor and
    returns None. It is never mislabeled as application SRAM. Strided views
    retain their complete bounding byte extent, including row gaps.
    """

    from simpler.task_interface import DataType, Tensor  # noqa: PLC0415

    if not isinstance(tensor, Tensor):
        raise TypeError("resident field must be an ordinary Tensor")
    window = memory.get_base_addr(coreid=core)
    declared = memory.get_base_addr(coreid=core, deviceid=device_id)
    if window.identity != declared.identity or window.base != declared.base:
        raise ValueError("resident physical Device differs from the selected Device")
    address, extent = native_span(tensor)
    relative = address - window.base
    if 0 <= relative <= window.nbytes and 0 < extent <= window.nbytes - relative:
        # Resolving an observed root is not a new lifetime-long borrow. Still
        # validate the full live descriptor, shape, strides and exact offset.
        if tensor.buffer.identity == window.identity:
            expected = (window + relative).tensor(tensor.shapes, DataType(tensor.dtype), tensor.strides)
            if tensor != expected:
                raise ValueError("observed SRAM Tensor differs from its actual root window")
        else:
            memory.bind_input(tensor, shape=tensor.shapes, dtype=DataType(tensor.dtype), strides=tensor.strides)
        return Endpoint(window + relative, extent, child, core, device_id)
    if allow_global:
        gm = memory.get_base_addr(memory="global")
        relative = address - gm.base
        if 0 <= relative <= gm.nbytes and 0 < extent <= gm.nbytes - relative:
            memory.bind_input(tensor, shape=tensor.shapes, dtype=DataType(tensor.dtype), strides=tensor.strides)
            return None
    raise ValueError("resident Tensor does not name its declared actual Core SRAM or permitted home GM")


def upload(worker, address, payload):
    require_available(worker)
    if len(payload) > address.nbytes:
        raise ValueError("fixture exceeds original allocation")
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def check_registration(chip, *, chip_args, core_args):
    assert chip.child_count == 1
    for name, target, expected in (("Chip", chip, chip_args), ("Core", chip.child(0), core_args)):
        assert target.sig_count == len(expected), (name, target.sig_count, len(expected))
        for slot, direction in enumerate(expected):
            actual = target.sig(slot)
            assert actual == direction, (name, slot, actual, direction)


def read(worker, endpoint, dtype, shape, *, capture=None):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        raw = bytes(host.host_view())
    finally:
        worker.release_buffer(host)
    if capture is not None:
        capture.append(raw)
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, dtype).copy().reshape(shape)


def verify_full_scan(worker, scan):
    """Verify the writeback graph's local score stripes and live split-cache readers."""
    args = scan.task_args
    (device,) = scan.device_ids
    assert scan.batch.worker is worker
    assert len(scan.frames) == len(scan.arenas) == 120
    assert args.scalar_count() >= 204
    rows = int(args.scalar(2))
    assert rows == 128 * len(scan.inputs["history"][0])
    ledger = []
    for name, width in (("split_k", 64), ("split_s", 4)):
        entries = []
        for rank, ep in enumerate(scan.outputs[name]["endpoints"].values()):
            core = (int(args.scalar(3)) >> (rank * 8)) & 255
            assert (ep.child, ep.device_id, ep.core, ep.nbytes) == (0, device, core, width * rows)
            window = worker.device_memory().get_base_addr(coreid=core)
            assert window.base <= ep.address.base <= window.base + window.nbytes - ep.nbytes
            entries.append((rank, core, ep.address.base, ep.nbytes))
        assert len(entries) == 8
        ledger.append(dict(field=name, owners=entries))

    # Every K138 block reads the complete source pair from the same producer.
    actual = 0
    roles = []
    replicas = {name: tuple(scan.outputs[name]["endpoints"].values()) for name in ("split_k", "split_s")}
    for (token, stripe), arena in sorted(scan.arenas.items()):
        word = int(args.scalar(4 + 25 * token + stripe))
        rank, slot, core = word >> 16, (word >> 8) & 15, word & 255
        frame = scan.frames[token, stripe]
        assert (0, core) == frame.site == scan.slots[token][slot]
        assert arena.core == core and arena.nbytes == frame.length
        control = read(worker, arena.slice(0, 128), "<u4", (32,))
        assert tuple(control[:2]) == (token, stripe)
        assert int(control[3]) == frame.visible == (scan.inputs["start"] + token + 1) // scan.inputs["ratio"]
        active = bool(control[2] & 1)
        assert active == bool(frame.fragment.rows) == ((token, stripe) in scan.cache_sources)
        if active:
            for address, name in zip(scan.cache_sources[token, stripe], ("split_k", "split_s"), strict=True):
                source = replicas[name][rank]
                assert (address.base, address.identity) == (source.address.base, source.address.identity)
                assert bool(control[2] & 128) == (source.core == core)
                actual += 1
            assert int(control[11]) == rows
            for name, size in (("scan_q", 2176), ("scan_weights", 64)):
                ep = scan.projection.operands[name][token, stripe]
                assert (ep.core, ep.nbytes) == (core, size)
        roles.append((token, stripe, core, int(control[2]), frame.visible))

    # Inspect each replica, including the count word and the signed padding.
    deliveries = []
    for token, owners in enumerate(LI_GROUPS):
        original = scan.output_addresses["selected_positions"][owners[0]]
        expected = read(worker, original, "<i4", (513,))
        count = int(expected[0])
        assert 0 <= count <= 512 and np.all(expected[count + 1 :] == -1)
        for lane in range(10):
            destination = scan.outputs["selection_fa"][token, lane // 5, lane % 5]
            core = int(args.scalar(4 + 25 * token + 15 + lane)) & 255
            assert (destination.core, destination.device_id, destination.nbytes) == (core, device, 2052)
            np.testing.assert_array_equal(read(worker, destination, "<i4", (513,)), expected)
            deliveries.append((token, core, 4 * (count + 1)))
    return dict(cache_ledger=ledger, actual_cache_endpoints=actual, roles=roles, selection_deliveries=deliveries)


def check_groups(case, final_checks, groups, views, **kwargs):
    """Apply each application check once to just the fields registered for that tag."""
    results = []
    for tag, names in groups.items():
        tensors = {name: views[name] for name in names}
        errors, count = final_checks[tag](case, tensors, **kwargs)
        if not isinstance(errors, list) or not all(isinstance(error, str) for error in errors):
            raise ValueError(f"{tag}: invalid final check errors")
        if not isinstance(count, int) or count <= 0:
            raise ValueError(f"{tag}: invalid final check element count")
        results.append(dict(outputs=list(tensors), check=tag, elements=count, errors=errors))
        assert not errors, "\n".join(errors)
    return results


def require_available(worker):
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("Indexer requires Worker teardown after unconfirmed reclamation or unregistration")


def unregister(worker, handle, *, propagate=True):
    try:
        worker.unregister(handle)
    except BaseException as exc:
        lost = getattr(worker, "_dsv41_lost_registration", [])
        lost.append((handle, type(exc).__name__, str(exc)))
        worker._dsv41_lost_registration = lost
        if propagate:
            raise


def run_indexer_binding(worker, implementation, binding, tmp_path):
    require_available(worker)
    if binding.batch.worker is not worker:
        raise ValueError("Indexer binding belongs to another Worker")
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    binary = implementation.build(binding, build_dir=tmp_path / "build")
    handle = worker.register(binary)
    run = None
    try:
        run = binding.launch(handle, config)
        binding.batch.wait(run, timeout=180)
    except BaseException as exc:
        if (
            isinstance(exc, RunReclamationUnconfirmed)
            or binding.batch._state == "quarantined"
            or (run is not None and not run.finalized)
        ):
            worker._dsv41_pending = (binding, handle, run)
        else:
            unregister(worker, handle, propagate=False)
        raise
    unregister(worker, handle)
    return json.loads((tmp_path / "capture/calendar.json").read_text())


def bound_scan_inputs(worker, inputs, devices):
    """Publish independent read-only cache images before the scan prepares."""
    from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import (  # noqa: PLC0415
        bind_index_cache,
        bind_main_cache,
    )

    initial = inputs["read_only_cache"]
    cache = bind_main_cache(
        worker, initial["pool"], inputs["table"], owners=range(8), offset=0, page_offset=0x3000000, device_ids=devices
    )
    pages = bind_index_cache(
        worker,
        *inputs["history"][:2],
        owners=range(8),
        device_ids=devices,
        initial=initial,
        offsets=dict(
            split_k=0x1000000,
            split_s=0x2000000,
            combined_k=0x2100000,
            split_pages=0x3001000,
            combined_pages=0x3002000,
        ),
    )
    return dict(inputs, main_cache=cache, index_cache=pages)


def check_retrieval(worker, scan, golden, inputs):
    views = {}
    weight_ref = golden.reference(inputs)["scan_weights"]
    for name, endpoints in scan.output_addresses.items():
        if endpoints:
            dtype = "bf16" if name in ("scan_scores", "scan_weights") else "<i4"
            views[name] = {owner: read(worker, endpoint, dtype, (1, -1)) for owner, endpoint in endpoints.items()}
    for owner, weight in views.get("scan_weights", {}).items():
        np.testing.assert_array_equal(weight, weight_ref[owner])
    errors, count = golden.selection_reference(inputs, views)
    assert count > 0 and not errors, "\n".join(errors)
    return views
