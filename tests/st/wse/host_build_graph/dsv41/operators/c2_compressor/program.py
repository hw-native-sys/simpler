# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and submit the shared C2 program for standalone calls."""

import logging
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, TaskArgs, TensorArgType
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import compressor_binding, host_binding, indexer_exchange
from ...common import fixed_global_regions as storage
from ...common.compiler import flash_norm_compiler
from ...common.peer_binding import retain_operands
from .kernels.orchestration import deploy

__all__ = ["build", "children", "prepare", "Program"]


@dataclass
class Program:
    core: object
    orchestration: bytes
    exchange: object

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT, D.IN] * deploy.BLOCKS + [D.IN] * 30 + [D.SCALAR] * (deploy.DIRECT_SCALARS + 1),
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(61, self.core), (120, self.exchange)],
            )
        )


def children(platform="wsesim", *, build_dir, pto_isa_root=None, flash_norm=False):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/kernel.cpp"
    compiler = flash_norm_compiler(platform, flash_norm=flash_norm)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN] + [D.SCALAR] * 8,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(61, core)]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    core = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)[0][1]
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return Program(
        core,
        KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir),
        indexer_exchange.build_core(platform, build_dir=Path(build_dir or ".") / "exchange", pto_isa_root=pto_isa_root),
    )


@dataclass
class Deployment(deploy.Binding):
    _output_run: tuple | None = field(init=False, default=None, repr=False)
    _confirmed: RunHandle | None = field(init=False, default=None, repr=False)
    _active: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self):
        self.batch.callback(self._release)

    def validate(self):
        storage.preflight(self.worker, self.writes)
        super().validate()

    def _retire(self, error):
        failure = error
        while self._active:
            current, revision = self._active.pop()
            try:
                current.complete(self.worker, revision=revision, error=failure)
            except BaseException as exc:
                if current.pending:
                    storage.quarantine(self.worker)
                if failure is None:
                    failure = exc
                else:
                    logging.getLogger(__name__).exception("Secondary C2 retirement failure")
        if error is None and failure is not None:
            self._output_run = None
            raise failure
        if failure is None:
            self._confirmed = self._output_run[0]
            if self.cache is not None:
                self.metadata["revision"] = self.metadata["generation"].revision

    def _release(self):
        """A replacement can follow a direct RunHandle.wait without an output observation."""
        if not self._active:
            return
        if self._output_run is None:
            self._retire(RuntimeError("C2 submission did not return a handle"))
            return
        try:
            self._output_run[0].wait()
        except BaseException as error:
            self._retire(error)
        else:
            self._retire(None)

    def wait(self, completion, *, timeout=None):
        if (
            self._output_run is None
            or not isinstance(completion, RunHandle)
            or completion is not self._output_run[0]
            or completion is not self.metadata.get("completion")
        ):
            raise ValueError("C2 requires its actual producing completion")
        if self._confirmed is completion:
            return
        try:
            completion.wait(timeout=timeout)
        except BaseException as error:
            if completion.finalized or isinstance(error, RunReclamationUnconfirmed):
                host_binding.rollback_batch(self.batch)
            raise
        if not completion.finalized:
            raise ValueError("C2 completion has not finalized")
        self._retire(None)

    def launch(self, entry, *, config=None, consumers=()):
        if self._output_run is not None:
            self.wait(self._output_run[0])
        for consumer in consumers:
            consumer.wait()
        self.validate()
        permit = self.metadata["permit"]
        image = self.metadata["generation"]
        revision = self.metadata["revision"]
        if image is not None:
            if self.cache["pool"]["generation"] is not image:
                raise ValueError("compressor pool publication changed after preparation")
            storage.preflight(self.worker, self.pool_updates, permit=permit, update=(image, revision))
        outputs = {
            name: storage.Image(
                self.worker,
                (storage.region(name, self.fields[rank, name].address, 512) for rank in range(8)),
            )
            for name in ("latent", "state")
        }
        scratch = storage.stable_parts(self.writes, tuple(r for result in outputs.values() for r in result.regions))
        config = config or CallConfig()

        def root(orch, _args, _config):
            if self.indirect:
                retain_operands(orch, self.indirect)
            storage.begin_writes(self.worker, scratch)
            for result in outputs.values():
                storage.begin_writes(self.worker, result.regions, update=(result, 0))
                self._active.append((result, 0))
            if image is not None:
                issued = storage.begin_writes(self.worker, self.pool_updates, permit=permit, update=(image, revision))
                self._active.append((image, revision))
            tasks = []
            for child, blueprint in enumerate(self.arguments):
                task = TaskArgs()
                for i in range(blueprint.tensor_count()):
                    task.add_tensor(blueprint.tensor(i), blueprint.tag(i), transfer=blueprint.transfer(i))
                # The standalone callable has one signature. Reuse local input views for inactive slots.
                for core in range(30):
                    table = self.delivery[child][core] if self.delivery else blueprint.tensor(2 * (core % 20) + 1)
                    task.add_tensor(table, TensorArgType.INPUT)
                for i in range(blueprint.scalar_count()):
                    task.add_scalar(blueprint.scalar(i))
                task.add_scalar(int(bool(self.delivery)))
                tasks.append(task)
            orch.submit_next_level_group(entry, tasks, config, workers=list(range(4)))
            if image is not None:
                storage.written(permit, issued)

        self._output_run = None
        try:
            run = self.batch.launch(root)
        except BaseException:
            host_binding.rollback_batch(self.batch)
            raise
        self.metadata["completion"] = run
        self._output_run = run, outputs
        return run

    def _require_outputs(self, completion):
        self.wait(completion)
        super().validate()
        for image in self._output_run[1].values():
            image.require(self.worker, 1)

    def output_bindings(self):
        self._require_outputs(self.metadata.get("completion"))
        return {
            name: [(self.fields[i, field].address, 512) for i in range(8)]
            for name, field in (("c2_state", "state"), ("latent_k64", "latent"))
        }

    def _publication(self, name, completion, owners):
        value = super().output(name, completion, owners=owners)
        value["publication"] = deploy.Publication(
            self, name, completion, self._output_run[1][name], owners, tuple(value["endpoints"].values())
        )
        return value

    def output(self, field, completion):
        self._require_outputs(completion)
        return self._publication(field, completion, self.options["owners"])

    def resident_outputs(self, completion, *, latent_owners=None):
        self._require_outputs(completion)
        owners = self.options["owners"]
        labels = owners
        if latent_owners is not None:
            if not isinstance(latent_owners, (tuple, list, range)):
                raise ValueError("C2 publication requires ordered logical owners")
            labels = tuple(latent_owners)
            if len(labels) != 8 or len(set(labels)) != 8 or any(type(o) is not int or not 0 <= o < 120 for o in labels):
                raise ValueError("C2 publication requires eight ordered logical owners")
        return dict(
            latent_k64=self._publication("latent", completion, labels),
            c2_state=self._publication("state", completion, owners),
        )


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    members=None,
    arena_offset=16 * 1024**2,
):
    """Adopt completed HC frames and initialize one fixed SRAM batch."""
    upstream = []
    for source in deploy.activations(inputs):
        if isinstance(source, dict):
            compressor_binding.activation(source, worker, None)
            publication = source["publication"]
            if not isinstance(publication.completion, RunHandle):
                raise ValueError("C2 standalone preparation requires completed resident producers")
            if all(producer is not publication.producer for producer in upstream):
                publication.completion.wait()
                upstream.append(publication.producer)
    with host_binding.preparation(worker, None, *upstream) as batch:
        cache = inputs.get("main_cache")
        generation = cache["pool"]["generation"] if cache is not None else None
        with ExitStack() as protected:
            if generation is not None:
                generation.retain(worker, protected)
            binding = deploy.prepare(
                batch,
                inputs,
                device_ids=device_ids,
                placement=placement,
                members=members,
                arena_offset=arena_offset,
                binding_type=Deployment,
            )
        permit = inputs.get("pool_write")
        revision = generation.revision if generation is not None else 0
        if generation is not None:
            if permit is not None:
                permit.expect(binding.pool_updates)
            storage.preflight(worker, binding.pool_updates, permit=permit, update=(generation, revision))
        binding.metadata.update(permit=permit, generation=generation, revision=revision)
        return binding
