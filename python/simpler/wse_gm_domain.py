# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind existing WSE GM pages through the ordinary CommDomain lifecycle."""

# ruff: noqa: SLF001 -- this backend adapter owns the Worker's native domain boundary
import operator
import os
from math import prod

from .buffer import AccessMode, Tensor, wrap_vmm_window
from .comm_domain import CommDomainRef, DomainConfig
from .global_comm_domain import GlobalDomainBuffer, GlobalDomainMember
from .task_interface import ChipDomainContext, CommDomainHandle, TaskArgs, TensorArgType, WorkerType, get_element_size


def _control(worker, child, token, operation, source=0, offset=0, nbytes=0):
    from .worker import _CTRL_WSE_GM_RANGE, _WSE_GM_FRAME  # noqa: PLC0415

    assert worker._worker is not None
    reply = worker._worker.control_payload(
        WorkerType.NEXT_LEVEL,
        child,
        _CTRL_WSE_GM_RANGE,
        _WSE_GM_FRAME.pack(token, operation, source, offset, nbytes, 0, 0),
        worker._py_control_timeout_s,
    )
    return _WSE_GM_FRAME.unpack(reply)[-2:]


def _reader_exited(worker, child):
    # Only these CPU-process mmap aliases are reclaimed by a confirmed process exit.
    pid = worker._chip_pids[child]
    if not hasattr(os, "waitid"):
        # Do not reap the Worker's child with waitpid. Until the PID is gone
        # require an explicit unmap acknowledgement, even for a zombie.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True


def _reader_ranks(values, member_count):
    readers = tuple(values)
    if any(isinstance(rank, bool) for rank in readers):
        raise ValueError("GM reader ranks must be integers, not bools")
    readers = tuple(operator.index(rank) for rank in readers)
    if not readers or len(set(readers)) != len(readers) or any(rank < 0 or rank >= member_count for rank in readers):
        raise ValueError("GM reader_ranks must be unique indices into members")
    return readers


def _capture(worker, members, bindings, retain):
    ids = tuple(worker._config.get("device_ids", ()))
    members = tuple(members)
    if any(isinstance(member, bool) for member in members):
        raise ValueError("GM member Worker IDs must be integers, not bools")
    members = tuple(worker._next_level_slot(member) for member in members)
    if not members or len(set(members)) != len(members) or any(m < 0 or m >= len(ids) for m in members):
        raise ValueError("GM bindings require unique local L3 member Worker IDs")
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError("GM bindings must be a nonempty name-to-source mapping")
    page = os.sysconf("SC_PAGE_SIZE")
    homes = {
        child: worker.device_memory(worker_id=worker._next_level_id(child)).get_base_addr(memory="global")
        for child in members
    }
    normalized = []
    for name, binding in bindings.items():
        if not isinstance(name, str) or not name or not isinstance(binding, dict):
            raise ValueError("GM bindings require nonempty names and source/readers records")
        if not {"source", "reader_ranks"} <= set(binding) or set(binding) - {"source", "reader_ranks", "access"}:
            raise ValueError("unknown GM binding fields")
        if binding.get("access", AccessMode.READ) != AccessMode.READ:
            raise ValueError("existing GM grants support read-only access")
        source = binding["source"]
        if not isinstance(source, Tensor):
            raise TypeError("GM binding source must be a native Tensor")
        readers = _reader_ranks(binding["reader_ranks"], len(members))
        shape, strides = tuple(source.shapes), tuple(source.strides)
        expected, stride = [], 1
        for size in reversed(shape):
            expected.append(stride)
            stride *= size
        if not shape or any(size <= 0 for size in shape) or strides != tuple(reversed(expected)):
            raise ValueError("GM source Tensor must be contiguous with positive dimensions")
        extent = prod(shape) * int(get_element_size(source.dtype))
        offset = int(source.byte_offset)
        candidates = [child for child, home in homes.items() if home.identity == source.buffer.identity]
        if not candidates:
            raise ValueError("GM source must be an owned home-GM Tensor of a domain member")
        child = candidates[0]
        home = homes[child]
        if offset < 0 or offset > home.nbytes or extent > home.nbytes - offset:
            raise ValueError("GM source exceeds its actual home window")
        if not extent or offset % page or extent % page or (home.base + offset) % page:
            raise ValueError("GM source must name an exact exclusive page-aligned range; no outward rounding")
        args = TaskArgs()
        args.add_tensor(source, TensorArgType.INPUT)
        with worker._child_prov_lock:
            worker._child_prov_check_dispatch_locked(args, child, api="bind_domain")
            root = worker._child_alloc.get(home.identity)
            if root is None:
                raise ValueError("GM source was revoked")
            source_ref = (root.identity, root._owner_slot, offset, root.nbytes)
        normalized.append((name, ids[child], offset, extent, readers, source_ref, int(source.dtype), shape, strides))
    config = DomainConfig(
        members=members,
        window_size=0,
        buffers=tuple((n, "", 0, size, False, False) for n, _d, _o, size, *_rest in normalized),
        retain_after_run=bool(retain),
        topology=("wsesim-existing-gm", ids, tuple(normalized)),
    )
    return config, normalized


def bind_domain(worker, *, name, members, bindings, retain_after_run, reuse):
    from .worker import _callback_frame_for, _IsolatedCallResult, _run_isolated_call  # noqa: PLC0415

    if worker.level != 3 or worker._config.get("platform") != "wsesim":
        raise ValueError("existing GM bindings require an L3 wsesim Worker")
    resources = worker._building_run_resources
    frame = _callback_frame_for(worker)
    if frame is None or resources is None or frame.has_submitted_task:
        raise RuntimeError("GM binding creation/reuse must precede the first task in this Worker's orchestration")
    if not isinstance(name, str) or not name:
        raise ValueError("domain name must be nonempty")
    with worker._control_admission("bind_domain"):
        config, sources = _capture(worker, members, bindings, retain_after_run)
        if name in worker._live_global_domains:
            raise ValueError("domain name already uses another topology")
        previous = worker._live_domains.get(name)
        if previous is not None:
            if not reuse:
                raise ValueError("domain is already live")
            if previous._config is None or previous._config.difference(config):
                raise ValueError("domain configuration differs from the existing GM grant")
            worker._use_domain(previous)
            return previous
        with worker._alloc_id_lock:
            allocation_id = worker._next_alloc_id
            worker._next_alloc_id += 1
        handle = CommDomainHandle(
            name=name,
            workers=config.members,
            allocation_id=allocation_id,
            retain_after_run=retain_after_run,
            _release_fn=lambda released: worker._release_domain_handle(released, resources),
            _release_scope=worker._domain_release_scope,
            ref=CommDomainRef(worker._owner_instance_id, allocation_id, 1),
            requested_window_size=0,
        )
        mappings = []

        def release():
            for child, token in mappings:
                if _reader_exited(worker, child):
                    continue
                try:
                    _control(worker, child, token, 1)
                except Exception:
                    if not _reader_exited(worker, child):
                        raise

        handle._backend_release = release
        handle._allocation_pending = True
        worker._live_domains[name] = handle
        resources.live_domains[name] = handle
        resources.requires_ordered_cleanup = True

        def allocate():
            contexts = {
                child: ChipDomainContext(name, rank, len(config.members), 0, 0, 0, {})
                for rank, child in enumerate(config.members)
            }
            for buffer_name, source_device, offset, extent, readers, source_ref, *_geometry in sources:
                for rank in readers:
                    child = config.members[rank]
                    identity = worker._burn_buffer_identity()
                    token = int(identity.buffer_id)
                    mappings.append((child, token))
                    base, mapped = _control(worker, child, token, 0, source_device, offset, extent)
                    if not base or mapped != extent:
                        raise RuntimeError("native GM grant returned a different range")
                    alias = wrap_vmm_window(
                        base,
                        extent,
                        bytes(identity.owner_instance_id),
                        token,
                        f"L{worker.level}",
                        generation=int(identity.generation),
                        access=AccessMode.READ,
                        owner_worker_id=worker._next_level_id(child),
                    )
                    contexts[child].buffers[buffer_name] = alias
                    contexts[child].actual_window_size += extent
                    with worker._child_prov_lock:
                        worker._record_device_alloc(alias, domain_allocation_id=allocation_id)
                        worker._gm_source_references[alias.identity] = source_ref
            handle.contexts = contexts
            ranks = tuple(worker._config.get("global_device_ranks", ())) or tuple(
                range(len(worker._config["device_ids"]))
            )
            handle.members = tuple(
                GlobalDomainMember(-1, child, ranks[child], rank, contexts[child].buffers)
                for rank, child in enumerate(config.members)
            )
            handle.buffers = tuple(GlobalDomainBuffer(n, size) for n, _d, _o, size, *_rest in sources)
            handle.mapping_size = sum(record[3] for record in sources)
            worker._publish_domain_ids(handle)
            handle._config = config
            handle._allocation_pending = False
            return handle

        result = _IsolatedCallResult()
        try:
            _run_isolated_call(result, allocate, name_prefix="wse-gm-bind-")
            if result.error is not None:
                raise result.error
            if not result.completed:
                raise RuntimeError("GM binding did not publish its allocation result")
            worker._use_domain(handle)
            return handle
        except BaseException:
            handle._released = True
            worker._release_domain_handle(handle, resources)
            raise
