# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native root for the paired cache writers, immediate observers and optional Scan."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...layers.l0_swa.program import checked_children
from ...operators.c1_compressor import program as c1
from ...operators.c2_compressor import program as c2
from ...operators.k import program as key
from ...operators.retrieval import program as retrieval
from .. import host_binding
from ..indexer_build import qw_children
from .kernels.orchestration import deploy

HERE = Path(__file__).parent / "kernels"


@dataclass(frozen=True)
class Build:
    platform: str
    directory: Path
    pin: object
    post: str


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    return Build(platform, Path(build_dir), pto_isa_root, k_postprocess)


def _compile(built, plan):
    compiler = KernelCompiler(built.platform)
    root = built.directory
    header = plan.bindings.generate(root, namespace="cache_bindings")
    probe = root / "probe"
    probe.mkdir(parents=True, exist_ok=True)
    exchange = CoreCallable.build(
        signature=[D.SCALAR] * 12,
        binary=compiler.compile_incore(
            str(HERE / "incore/kernel.cpp"),
            core_type="",
            build_dir=probe,
            pto_isa_root=built.pin,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    options = dict(platform=built.platform, pto_isa_root=built.pin)
    fused = plan.keys[0].rows == 4
    children = [
        (62, exchange),
        *key.children(build_dir=root / "key", k_postprocess=built.post, fused_k=fused, **options),
    ]
    if plan.compressor is not None:
        module = c1 if plan.keys[0].rows == 8 else c2
        children.extend(module.children(build_dir=root / "compressor", **options))
    if plan.projection is not None:
        children.extend(qw_children(build_dir=root / "projection", fused_q=fused, **options))
        children.extend(retrieval.children(build_dir=root / "scan", pto_isa_root=built.pin))
    binary = compiler.compile_orchestration(
        "host_build_graph",
        str(HERE / "orchestration/orchestration.cpp"),
        build_dir=str(header.parent),
        extra_include_dirs=[str(header.parent)],
    )
    return ChipCallable.build(
        platform=built.platform,
        signature=plan.bindings.signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=checked_children(children),
    )


def prepare(worker, inputs, built, *, device_ids, rows, scope, replicas, probe, k_members, k_owner):
    with SramBinding(worker) as batch:
        plan = deploy.prepare(
            batch,
            inputs,
            device_ids=device_ids,
            rows=rows,
            scope=scope,
            replicas=replicas,
            probe=probe,
            k_members=k_members,
            k_owner=k_owner,
        )
        plan.handle = plan.registration = worker.register(_compile(built, plan))
        batch.callback(host_binding.retire_registrations, worker, (plan.handle,))
        plan.validate()
    try:
        plan.cache.publish_static()
        plan.validate()
    except BaseException:
        host_binding.rollback_batch(batch)
        raise
    return plan


def launch(plan, *, config=None):
    """A replay starts only after the previous writer and all eight owners have retired."""
    plan.validate()
    cache = plan.cache
    config = config or CallConfig()

    def root(orch, _args, _config):
        orch.submit_next_level_group(plan.handle, list(plan.tasks), config, workers=list(range(4)))

    cache.begin()
    try:
        for image in plan.images:
            image.retain(plan.batch.worker, plan.readers)
            image.require(plan.batch.worker, 0)
        run = plan.batch.launch(root)
        cache.submitted(run)
        try:
            run.wait(timeout=600)
        except TimeoutError:
            run.wait()
        cache.finish(run)
        plan.readers.close()
    except BaseException as error:
        try:
            plan.batch.close()
        except BaseException as cause:
            cache.abort(RunReclamationUnconfirmed(cause))
        else:
            cache.abort(error)
        raise
    plan.completion = run
    return run
