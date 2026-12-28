# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile, prepare and invoke the shared Scan computation."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import host_binding
from ...common.exchange.native import upload
from ...common.orchestration.native_arguments import NativeBindings
from ...common.topology import device_id
from ..sparse_attn import program as attention
from ..sparse_attn.kernels.orchestration import reuse
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.layout import FIELDS

HERE = Path(__file__).parent
BLOCK_SIGNATURE = (D.INOUT,) + (D.IN,) * (FIELDS - 1)


def _core(work_dir, pto_isa_root, source, signature, *, platform):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=signature,
        binary=compiler.compile_incore(
            str(HERE / "kernels/incore" / source),
            core_type="",
            build_dir=str(work_dir),
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def _chip(work_dir, source, signature, kernels, *, platform):
    return ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(HERE / "kernels/orchestration" / source), build_dir=str(work_dir)
        ),
        children=kernels,
    )


def build_device_program(work_dir, *, platform="wsesim", pto_isa_root=None):
    """One Chip call covers all eight tokens on the executing Device."""
    core = _core(work_dir, pto_isa_root, "single_device.cpp", [D.INOUT, D.IN, D.IN, D.SCALAR], platform=platform)
    return _chip(
        work_dir, "orchestration.cpp", [D.INOUT] * 120 + [D.IN] * 16 + [D.SCALAR] * 15, [(138, core)], platform=platform
    )


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    return [(138, _core(build_dir, pto_isa_root, "kernel.cpp", [*BLOCK_SIGNATURE, D.SCALAR], platform=platform))]


def _bind_direct(scan, attention_binding=None):
    batch = scan.batch
    writers = {arena.core for arena in scan.arenas.values()}
    writers.update(view.core for view, role in batch._roles.items() if role in ("output", "workspace"))
    readers = {view.core for view in (*batch._indirect_inputs, *scan.page_operands)}
    if attention_binding is not None:
        writers.update(core for panel in attention_binding["cores"] for core in panel)
        readers.update(view.core for view in attention_binding["fixed_operands"])
    native = NativeBindings(
        batch.worker, scan.device_ids, core_ids=sorted(writers), reader_core_ids=sorted(readers - writers)
    )
    if scan.page_operands:
        native.bind_operands(batch, scan.page_operands)
    native.add("scan", scan.task_args)
    if attention_binding is not None:
        native.bind_home(batch, attention_binding["pool_tensors"], writer_children=())
        native.bind_operands(batch, attention_binding["fixed_operands"])
    native.add("attention", TaskArgs() if attention_binding is None else attention_binding["tasks"])
    scan.bindings = native
    scan.root_args = native.seal(batch)


def build_program(binding, work_dir, *, platform="wsesim", pto_isa_root=None):
    work_dir = Path(work_dir)
    kernels = children(platform, build_dir=work_dir / "scan", pto_isa_root=pto_isa_root)
    if binding.bindings.records["attention"]["tensors"]:
        kernels += attention.children(platform, build_dir=work_dir / "attention", pto_isa_root=pto_isa_root)
    source = HERE / "kernels/orchestration/scan.cpp"
    return binding.bindings.compile_callable(platform, source, work_dir, kernels)


def _launch_direct(scan, handle, config):
    scan.bindings.require_live(scan.batch, scan.root_args)
    scan.bindings.require_callable(handle)
    return scan.batch.launch(
        handle,
        scan.root_args[0],
        config,
        before_submit=lambda: storage.begin_writes(scan.batch.worker, scan.writable_writes()),
    )


def prepare(worker, inputs, *, mode, device_ids=None, workspace_offset=0, global_offset=0, front=None):
    plan = deployment.plan_scan(worker, inputs, mode=mode, device_ids=device_ids, workspace_offset=workspace_offset)
    plan.preflight(global_offset, replacing=True)
    with host_binding.preparation(worker, None, front) as batch:
        bound = deployment.prepare(batch, plan, global_offset=global_offset)
        _bind_direct(bound)
    try:
        if bound.pool_upload is not None:
            bound.pool_upload.publish(worker, upload)
            bound.pool_upload = None
        if front is None:
            for image, _ in bound.images:
                image.retire_with(batch)
        return bound
    except BaseException:
        host_binding.rollback_batch(batch)
        raise


def launch(worker, handle, binding, config):
    if worker is not binding.batch.worker:
        raise ValueError("SRAM binding belongs to another Worker")
    binding.validate()
    return _launch_direct(binding, handle, config)


def prepare_reindex(worker, inputs, *, device_ids=None, workspace_offset=0, global_offset=0):
    """Prepare a rescan and attention as one transaction including all page and pool reads."""
    devices = (device_id(worker, device_ids),)
    plan = deployment.plan_scan(
        worker,
        inputs,
        mode=deployment.RetrievalMode.C1,
        device_ids=devices,
        workspace_offset=workspace_offset + (4 << 20),
    )
    if not plan.rescan:
        raise ValueError("reindex requires the ordered candidate lists")
    plan.preflight(global_offset, replacing=True)
    reuse.check_pages(worker, inputs, devices, writes=plan.writes)
    with host_binding.preparation(worker) as batch:
        scan = deployment.prepare(batch, plan, global_offset=global_offset)
        sparse = dict(
            inputs,
            query=inputs["q"],
            selection_scan=scan,
            selection_fa=scan.outputs["selection_fa"],
            global_offset=global_offset,
        )
        fa = attention.prepare(worker, sparse, device_ids=devices, batch=batch, placement=inputs.get("core_ids"))
        _bind_direct(scan, fa)
    try:
        attention.publish_pool(fa)
        for image, _ in scan.images:
            image.retire_with(batch)
    except BaseException:
        host_binding.rollback_batch(batch)
        raise
    return scan, fa


def launch_reindex(worker, handle, scan, fa, config):
    if worker is not scan.batch.worker:
        raise ValueError("SRAM binding belongs to another Worker")
    if scan.batch is not fa["batch"]:
        raise ValueError("reindex and attention require a single live binding")
    scan.validate()
    fa.validate()
    return _launch_direct(scan, handle, config)
