# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host input encoding, live SRAM validation and resident completion dependencies."""

import logging
from contextlib import contextmanager

import numpy as np
from simpler.task_interface import DataType, TensorArgType
from simpler.wse.chip_arg_limits import MAX_SCALAR_ARGS, MAX_SIGNATURE_ARGS, MAX_TENSOR_ARGS

from . import fixed_global_regions as storage
from .topology import DEVICE_CORES

PHYSICAL_CORE_BITS = 8
CORES_PER_WORD = 64 // PHYSICAL_CORE_BITS


def window_tensor(window, *, reserve=0):
    if not 0 <= reserve < window.nbytes:
        raise MemoryError("invalid SRAM pool reservation")
    size = window.nbytes - reserve
    if size <= 0xFFFFFFFF:
        shape = (size,)
    elif size % 4096 == 0 and size // 4096 <= 0xFFFFFFFF:
        shape = (size // 4096, 4096)
    else:
        raise ValueError("native root window exceeds the representable contiguous byte shape")
    return window.tensor(shape, DataType.UINT8)


def validate_root_budget(args, *, physical_windows=(), check_direction_order=False):
    """Validate the bounded Root ABI shared by direct DSv4.1 launches.

    A physical SRAM window can produce several internal Tensor views, so the
    window uniqueness check is intentionally separate from the Tensor count.
    """
    tensors = args.tensor_count()
    scalars = args.scalar_count()
    if tensors > MAX_TENSOR_ARGS:
        raise ValueError(f"Root Tensor count {tensors} exceeds the {MAX_TENSOR_ARGS}-slot ABI")
    if tensors + scalars > MAX_SIGNATURE_ARGS:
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


def rollback_batch(batch):
    """A secondary close failure cannot establish retirement or replace the preparation error."""
    try:
        batch.close()
    except BaseException:
        storage.quarantine(batch.worker)
        logging.getLogger(__name__).exception("Failed batch cleanup requires Worker teardown")


def retire_registrations(worker, handles, *, cause=None):
    """Attempt each public token once. An ambiguous result belongs to Worker teardown."""
    first = cause
    seen = set()
    for handle in handles:
        if id(handle) in seen:
            continue
        seen.add(id(handle))
        try:
            worker.unregister(handle)
        except BaseException as error:
            storage.unresolved_registration(worker, handle, error)
            if first is None:
                first = error
            else:
                logging.getLogger(__name__).exception("Secondary registration cleanup failure for %r", handle)
    if cause is None and first is not None:
        raise first


@contextmanager
def registering(worker, *, owned=None):
    """Rollback partial registrations before an invocation can take ownership."""
    if owned is None:
        owned = []

    def keep(value):
        owned.extend(value.values() if isinstance(value, dict) else (value,))
        return value

    try:
        yield keep
    except BaseException as error:
        retire_registrations(worker, reversed(owned), cause=error)
        raise


def launch_registered(worker, batch, register, args, config):
    """Transfer the L2 registration to the caller after admission."""
    if batch.worker is not worker:
        raise ValueError("SRAM binding belongs to another Worker")
    storage.preflight(worker, ())
    handle = register()
    try:
        run = batch.launch(handle, args, config)
    except BaseException as error:
        if batch._state == "quarantined":
            storage.quarantine(worker)
            storage.unresolved_registration(worker, handle, error)
        else:
            retire_registrations(worker, (handle,), cause=error)
        raise
    return run, (handle,)


def physical_core_words(cores, *, capacity=None, distinct=True):
    """Pack eight physical Core IDs into each scalar for direct Chip calls."""
    values = tuple(cores)
    if capacity is not None and len(values) > capacity:
        raise ValueError("physical Core list exceeds its logical capacity")
    if any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in values):
        raise ValueError(f"physical Core IDs must be distinct values in [0, {DEVICE_CORES - 1}]")
    if distinct and len(set(values)) != len(values):
        raise ValueError("physical Core IDs must be distinct")
    if capacity is None:
        capacity = len(values)
    data = bytes(values) + bytes(capacity - len(values))
    return tuple(int.from_bytes(data[start : start + 8], "little") for start in range(0, capacity, 8))


def core_words(count):
    return (count + CORES_PER_WORD - 1) // CORES_PER_WORD


# Host input encoding.
def bf16_bytes(values):
    """Pack logical floats as little-endian, nearest-even BF16, preserving Inf/NaN."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2").tobytes()


def read_bytes(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address, nbytes=size)
        return bytes(host.host_view()[:size])
    finally:
        worker.release_buffer(host)


def decode_bf16(packed):
    return (np.frombuffer(packed, "<u2").astype("<u4") << 16).view("<f4")


def encode_bf16(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        return values.astype("<u2", copy=False).tobytes()
    return bf16_bytes(values)


# Live SRAM bounds and overlap validation.
def same_span(left, right):
    return (
        left.child == right.child
        and left.core == right.core
        and left.device_id == right.device_id
        and left.address.base == right.address.base
        and left.nbytes == right.nbytes
    )


def validate(memories, device_ids, *, live, writes):
    """Check named Endpoint pairs against actual Core windows and each other.

    Both arguments are flat iterables of (source-field-name, Endpoint). They
    include every deployment member before any write begins. GM-only inputs
    must be checked by their owning GM interface, not described as SRAM here.
    No binding, copying, allocation, completion wait or upload occurs here.
    """

    from .tensor_transfer import Endpoint  # noqa: PLC0415

    memories = tuple(memories) if isinstance(memories, (tuple, list)) else (memories,)
    devices = (device_ids,) if isinstance(device_ids, int) else tuple(device_ids)
    if len(memories) != 1 or len(devices) != 1:
        raise ValueError("DSv4.1 SRAM preflight requires one Device and one memory view")
    live, writes = tuple(live), tuple(writes)
    windows = {}
    for name, endpoint in live + writes:
        if not isinstance(endpoint, Endpoint):
            raise TypeError(f"{name}: SRAM preflight requires an explicit Endpoint")
        if endpoint.child != 0 or endpoint.device_id != devices[0]:
            raise ValueError(f"{name}: endpoint must belong to the selected Device")
        key = endpoint.child, endpoint.core
        if key not in windows:
            windows[key] = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        window = windows[key]
        if endpoint.address.identity != window.identity:
            from simpler.task_interface import DataType  # noqa: PLC0415

            memories[endpoint.child].bind_input(endpoint.tensor(), shape=(endpoint.nbytes,), dtype=DataType.UINT8)
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError(f"{name}: endpoint exceeds its actual Core application SRAM")
    for source_name, source in live:
        for target_name, target in writes:
            if (source.device_id, source.core) != (target.device_id, target.core):
                continue
            if max(source.address.base, target.address.base) < min(
                source.address.base + source.nbytes, target.address.base + target.nbytes
            ):
                raise ValueError(
                    f"live SRAM {source_name} overlaps writable {target_name}; choose a disjoint arena offset"
                )


def tensor_endpoint(tensor, memory, *, child, core, device_id, allow_global=False):
    """Resolve an ordinary public Tensor against its declared actual fixed window.

    A permitted GM view is validated against the actual GM descriptor and
    returns None. It is never mislabeled as application SRAM. Strided views
    retain their complete bounding byte extent, including row gaps.
    """

    from simpler.task_interface import DataType, Tensor  # noqa: PLC0415

    from .fixed_global_regions import native_span  # noqa: PLC0415
    from .tensor_transfer import Endpoint  # noqa: PLC0415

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


# Resident producer completion dependencies.
def invocation_args(blueprint, dependencies):
    """Bind the prepared operands to this invocation's dependencies only."""
    from simpler.task_interface import TaskArgs  # noqa: PLC0415

    args = TaskArgs()
    for index in range(blueprint.tensor_count()):
        args.add_tensor(blueprint.tensor(index), blueprint.tag(index), transfer=blueprint.transfer(index))
    for index in range(blueprint.scalar_count()):
        args.add_scalar(blueprint.scalar(index))
    if dependencies:
        args.add_dep(*dependencies)
    return args


def resident_dependencies(inputs):
    """Wait submitted producers and retain genuine native task dependencies.

    Call before querying Device memory or performing any initialization upload.
    Confirm a producing SRAM batch's current Run before handing off its views.
    Even a handle reporting done must be waited. The native scheduler validates
    TaskHandle scope and lifetime.
    """

    from simpler.task_interface import TaskHandle  # noqa: PLC0415
    from simpler.worker import RunHandle  # noqa: PLC0415
    from simpler.wse.sram_init import _wait_for_sram_run  # noqa: PLC0415

    completions = []
    for name, value in inputs.items():
        if not isinstance(value, dict) or not ("endpoints" in value or "windows" in value):
            continue
        completion = value["completion"]
        if not isinstance(completion, (RunHandle, TaskHandle)):
            raise TypeError(f"{name}: resident completion must be RunHandle or native TaskHandle")
        if not any(completion is previous for previous in completions):
            completions.append(completion)
    for completion in completions:
        if isinstance(completion, RunHandle):
            _wait_for_sram_run(completion)
    return tuple(completion for completion in completions if isinstance(completion, TaskHandle))


# Native input binding for independent Tensor ABIs.
def bind_input(memory, value, *, shape, dtype, strides=None):
    """Bind a native input in place, or record Host data for the program to upload.

    Layout and encoding are caller contracts. No allocation, upload, task launch
    or readiness wait occurs here; task dependencies still establish production.
    """
    from simpler.task_interface import Tensor  # noqa: PLC0415

    if isinstance(value, Tensor):
        return memory.bind_input(value, shape=shape, dtype=dtype, strides=strides)
    return {"source": value, "shape": tuple(shape), "dtype": dtype, "strides": strides}


@contextmanager
def preparation(worker, batch=None, *sources):
    """Join the caller's batch or adopt the frames of completed upstream calls."""
    from simpler.wse import SramBinding  # noqa: PLC0415

    sources = [source for source in sources if source is not None]
    if batch is not None:
        if batch.worker is not worker or any(source["batch"] is not batch for source in sources):
            raise ValueError("pending operands require their producing batch")
        yield batch
        return
    if any(source["batch"].worker is not worker for source in sources):
        raise ValueError("resident operands belong to another Worker")
    retained = []
    try:
        for source in sources:
            cleanup = source["cleanup"]
            retained.append((cleanup, cleanup.pop_all()))
        with SramBinding(worker) as active:
            for cleanup, frames in retained:
                cleanup.callback(frames.close)
                active.callback(cleanup.close)
            retained.clear()
            yield active
    finally:
        # A rejected acquisition leaves the previous, possibly running, owner intact.
        for cleanup, frames in retained:
            cleanup.callback(frames.close)
