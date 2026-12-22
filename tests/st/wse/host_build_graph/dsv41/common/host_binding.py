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

from . import fixed_global_regions as storage

CORE_BITS = 5
CORE_CAPACITY = 1 << CORE_BITS
CORES_PER_WORD = 64 // CORE_BITS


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


def launch_grouped(worker, batch, register, calls, config=None):
    """Pass the registration to the caller only after a grouped launch returns its handle."""
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    if batch.worker is not worker:
        raise ValueError("SRAM binding belongs to another Worker")
    storage.preflight(worker, ())
    config = CallConfig() if config is None else config
    handle = register()
    entered = False

    def root(orch, _args, _config):
        nonlocal entered
        entered = True
        orch.submit_next_level_group(handle, calls, config, workers=[0, 1, 2, 3])

    try:
        run = batch.launch(root)
    except BaseException as error:
        # A busy batch can still own an earlier Run. Only this graph can use the new token.
        try:
            if entered:
                batch.close()
        except BaseException as cleanup_error:
            storage.quarantine(worker)
            storage.unresolved_registration(worker, handle, cleanup_error)
        else:
            retire_registrations(worker, (handle,), cause=error)
        raise
    return run, (handle,)


def core_words(count):
    return (count + CORES_PER_WORD - 1) // CORES_PER_WORD


def pack_cores(cores, *, capacity=CORE_CAPACITY, distinct=True, core_limit=CORE_CAPACITY):
    """Encode physical IDs in submission order. The runtime checks device availability."""
    words = [0] * core_words(capacity)
    seen = set()
    for index, core in enumerate(cores):
        if index >= capacity or type(core) is not int or not 0 <= core < min(core_limit, CORE_CAPACITY):
            raise ValueError("physical Core list exceeds the wire format")
        if distinct and core in seen:
            raise ValueError("expected distinct physical cores")
        seen.add(core)
        words[index // CORES_PER_WORD] |= core << (CORE_BITS * (index % CORES_PER_WORD))
    return words


# Host input encoding.
def bf16_bytes(values):
    """Pack logical floats as little-endian, nearest-even BF16, preserving Inf/NaN."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2").tobytes()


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

    devices = tuple(device_ids)
    if len(memories) != len(devices) or len(set(devices)) != len(devices):
        raise ValueError("SRAM preflight memory views and physical Devices differ")
    live, writes = tuple(live), tuple(writes)
    windows = {}
    for name, endpoint in live + writes:
        if not isinstance(endpoint, Endpoint):
            raise TypeError(f"{name}: SRAM preflight requires an explicit Endpoint")
        if not 0 <= endpoint.child < len(memories) or endpoint.device_id != devices[endpoint.child]:
            raise ValueError(f"{name}: physical Device differs from its Worker child")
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
        raise ValueError("resident physical Device differs from its Worker child")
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
    A successful RunHandle.wait() fences execution and cleanup and propagates
    producer failure. Even a handle reporting done must be waited. The native
    scheduler remains responsible for validating TaskHandle scope and lifetime.
    """

    from simpler.task_interface import TaskHandle  # noqa: PLC0415
    from simpler.worker import RunHandle  # noqa: PLC0415

    completions = []
    for name, value in inputs.items():
        if not isinstance(value, dict) or "endpoints" not in value:
            continue
        completion = value["completion"]
        if not isinstance(completion, (RunHandle, TaskHandle)):
            raise TypeError(f"{name}: resident completion must be RunHandle or native TaskHandle")
        if not any(completion is previous for previous in completions):
            completions.append(completion)
    for completion in completions:
        if isinstance(completion, RunHandle):
            completion.wait()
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
