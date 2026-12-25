# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordered K64 projection sites, producer bindings and disjoint per-role allocations."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ..operators.hc_qa.kernels.orchestration.norm import NormPublication
from . import fixed_global_regions as storage
from . import host_binding
from .deployment import allocate_frames
from .orchestration.native_arguments import NativeBindings, StageViews
from .tensor_transfer import Endpoint
from .topology import device_id, interleaved_owner, physical_core_id, placement_override


def activation(source, worker, batch):
    if isinstance(source, tuple) and source and isinstance(source[0], SramOperand):
        if batch is None or len(source) != 80:
            raise ValueError("pending norm must belong to this SRAM batch")
        for v in source:
            if (
                v.address is None
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or v.tensor.dtype != DataType.BFLOAT16.value
            ):
                raise ValueError("requires eighty native BF16 [8,64] shards")
            batch.indirect_input(v)
        return tuple((Endpoint(v.address, 1024, v.child, v.core, v.device), 128) for v in source)
    if isinstance(source, dict):
        publication = source.get("publication")
        if not isinstance(publication, NormPublication):
            raise ValueError("resident activation requires an actual HC norm publication")
        return publication.inputs(worker, source)
    if np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return ()


def deployment_sites(worker, device_ids, placement, members):
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    sites, ranks = positions(members, placement)
    return devices, (worker.device_memory(),), sites, ranks, placement


def positions(members, rows):
    """Map logical owners directly to physical Cores and rank order."""
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    sites = tuple((0, physical_core_id(interleaved_owner(owner), rows)) for owner in members)
    return sites, tuple(tuple(range(i, i + 20)) for i in range(0, 80, 20))


def frames(worker, memories, devices, sites, ranks, sizes, batch, offset, activations):
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=device)
        if local.identity != declared.identity or local.base != declared.base:
            raise ValueError("compressor physical Device differs from the selected Device")
    cores = tuple(site[1] for site in sites)
    if batch is not None:
        allocated, _ = allocate_frames(batch, cores, sizes)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(memories[0].get_base_addr(coreid=k) + offset for k in cores)
    frames = [
        Endpoint(address, size, 0, core, devices[0])
        for address, size, core in zip(allocated, sizes, cores, strict=True)
    ]
    host_binding.validate(
        memories,
        devices,
        live=[(f"batch_{b}.hidden_{r}", e) for b, act in enumerate(activations) for r, (e, _) in enumerate(act)],
        writes=[(f"arena_{r}", e) for r, e in enumerate(frames)],
    )
    storage.preflight(worker, (storage.region("compressor arena", e.address, e.nbytes) for e in frames), disjoint=True)
    return tuple(frames)


def prefixes(batch, targets, devices, rows, batches):
    """One writable K prefix per ordered column shard and batch."""
    if batch is None or len(targets) != 8 * batches:
        raise ValueError("one K projection needs eight ordered prefixes per batch")
    seen = set()
    sites = []
    for v in targets:
        if (
            not isinstance(v, SramOperand)
            or v.child != 0
            or v.device != devices[0]
            or v.address is None
            or not v.contiguous
            or tuple(v.tensor.shapes) != (rows, 64)
            or v.tensor.dtype != DataType.BFLOAT16.value
            or v.nbytes != 128 * rows
            or v.base in seen
        ):
            raise ValueError("invalid or repeated K64 destination")
        seen.add(v.base)
        sites.append((v.child, v.core))
        batch.indirect_input(v)
    if len(set(sites[:8])) != 8 or any(site != sites[i % 8] for i, site in enumerate(sites)):
        raise ValueError("K prefixes must have eight distinct, stable physical owners")
    return tuple(sites[:8])


BLOCKS = 80
ROOT_SCALARS = 5 + host_binding.core_words(BLOCKS) + BLOCKS


def _source_span(tensor, window, directory_bytes):
    address, size = storage.native_span(tensor)
    offset = address - window.base
    if not 0 <= offset < window.nbytes or size > window.nbytes - offset:
        raise ValueError("compressor source must belong to its executing Core window")
    if DataType(tensor.dtype) == DataType.UINT8:
        if tuple(tensor.shapes) != (directory_bytes,) or tuple(tensor.strides) != (1,) or offset % 8:
            raise ValueError("invalid compressor source directory")
        return address, size, True
    if (
        DataType(tensor.dtype) != DataType.BFLOAT16
        or tuple(tensor.shapes) != (8, 64)
        or tuple(tensor.strides) != (64, 1)
        or offset % 2
    ):
        raise ValueError("invalid compressor source activation")
    return address, size, False


def standalone_arguments(binding, workspaces, operands, group, value, batches, writers, *, directory_bytes):
    """Describe fixed workspaces, borrowed SRAM windows and the two source views per rank."""
    batch = binding.batch
    memory = binding.worker.device_memory()
    cores = tuple(core for _, core in binding.placement)
    readers = sorted({source.core for parts in binding.source_bindings for source, _ in parts} - set(cores))
    root = TaskArgs()
    source_words = []
    for rank, (core, frame, workspace) in enumerate(zip(cores, binding.frames, workspaces, strict=True)):
        window = memory.get_base_addr(coreid=core)
        start, size = storage.native_span(workspace)
        offset = start - window.base
        if not 0 <= offset < window.nbytes or not 0 < size < 1 << 24 or size > window.nbytes - offset:
            raise ValueError("compressor workspace must belong to its executing Core window")
        batch.indirect_input(batch.view(frame.tensor(), address=frame.address, child=0, core=core))
        spans = [(start, size, False)]
        spans.extend(_source_span(operands[index, rank], window, directory_bytes) for index in range(batches))
        # The first and last views start and end at the carrier boundaries. Only
        # the remaining view needs an explicit offset.
        first = min(range(len(spans)), key=lambda index: spans[index][0])
        last = max(range(len(spans)), key=lambda index: spans[index][0] + spans[index][1])
        if first == last:
            raise ValueError("compressor workspace and sources must have separate spans")
        base = spans[first][0]
        end, last_size, _ = spans[last]
        extent = end + last_size - base
        if extent > 0xFFFFFFFF:
            raise ValueError("compressor carrier exceeds the UINT8 shape limit")
        root.add_tensor((window + (base - window.base)).tensor((extent,), DataType.UINT8), TensorArgType.INOUT)
        middle = spans[3 - first - last][0] - base if batches == 2 else 0
        directories = sum(int(directory) << index for index, (_, _, directory) in enumerate(spans[1:]))
        source_words.append(middle | (size << 32) | (first << 56) | (last << 58) | (directories << 60))
    if binding.cache is not None:
        (home,) = binding.cache["pool"]["home_tensors"]
        root.add_tensor(home, TensorArgType.INOUT)
    for core in readers:
        root.add_tensor(NativeBindings._window_tensor(memory.get_base_addr(coreid=core)), TensorArgType.INPUT)
    mask = sum(1 << rank for rank in writers)
    for scalar in (
        group,
        value,
        batches,
        mask & ((1 << 64) - 1),
        mask >> 64,
        *host_binding.physical_core_words(cores),
        *source_words,
    ):
        root.add_scalar(scalar)
    host_binding.validate_root_budget(root, physical_windows=(*cores, *readers), check_direction_order=True)
    return root


def arguments(binding, frames, operands, targets, group, value, batches, prefixes, writers):
    """Describe the compressor stage of an enclosing layer graph."""
    cores = tuple(binding.placement[rank][1] for rank in range(80))
    stage = StageViews()
    for rank in range(80):
        stage.add_tensor(frames[rank], TensorArgType.INOUT)
        for n in range(batches):
            stage.add_tensor(operands[n, rank], TensorArgType.INPUT)
    prefix_lo = prefix_hi = writer_lo = writer_hi = 0
    for rank in range(80):
        if rank in prefixes:
            if rank < 64:
                prefix_lo |= 1 << rank
            else:
                prefix_hi |= 1 << (rank - 64)
            stage.add_tensor(targets[prefixes[rank]].tensor, TensorArgType.INOUT)
        if rank in writers:
            if rank < 64:
                writer_lo |= 1 << rank
            else:
                writer_hi |= 1 << (rank - 64)
    default = tuple(physical_core_id(interleaved_owner(rank)) for rank in range(80))
    words = () if cores == default else host_binding.physical_core_words(cores)
    stage.add_scalar(group, value, batches, prefix_lo, prefix_hi, writer_lo, writer_hi, *words)
    return stage


@dataclass(frozen=True)
class Program:
    orchestration: bytes
    children: tuple

    def chip(self, batches, *, readers=0, cache=False):
        if batches not in (1, 2):
            raise ValueError("expected one or two compressor batches")
        ((kernel, _),) = self.children
        return ChipCallable.build(
            signature=_root_signature(readers, cache),
            func_name=f"dsv41_compressor_{kernel}",
            config_name="aicpu_orchestration_config",
            binary=self.orchestration,
            children=self.children,
        )

    def register(self, worker, *, batches=1):
        return worker.register(self.chip(batches))

    def register_device(self, binding, *, build_dir=None):
        binding.validate()
        root = binding.arguments
        cache = binding.cache is not None
        readers = root.tensor_count() - BLOCKS - cache
        return binding.worker.register(self.chip(root.scalar(2), readers=readers, cache=cache))


def build_program(platform, source, build_dir, children):
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(binary, tuple(children))


def _root_signature(readers, cache):
    if not 0 <= readers <= host_binding.PHYSICAL_CORES - BLOCKS:
        raise ValueError("invalid compressor reader window count")
    return [D.INOUT] * (BLOCKS + cache) + [D.IN] * readers + [D.SCALAR] * ROOT_SCALARS


def launch_direct(binding, entry, config, before_submit, *, kernel):
    root = binding.arguments
    cache = binding.cache is not None
    expected = _root_signature(root.tensor_count() - BLOCKS - cache, cache)
    target = binding.worker._resolve_handle(entry, expected_namespace="LOCAL_CHIP").target
    if (
        target.func_name != f"dsv41_compressor_{kernel}"
        or target.child_count != 1
        or target.child_func_id(0) != kernel
        or target.sig_count != len(expected)
        or any(target.sig(index) != direction for index, direction in enumerate(expected))
    ):
        raise ValueError("Chip callable does not match the standalone compressor and batch count")
    return binding.batch.launch(entry, root, config, before_submit=before_submit)
