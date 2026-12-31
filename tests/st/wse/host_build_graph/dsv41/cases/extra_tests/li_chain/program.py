# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the LI root from the same Core implementations as the standalone operators."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from simpler.callable_identity import CallableHandle
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, TensorArgType
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    require_available,
    unregister,
)
from tests.st.wse.host_build_graph.dsv41.common.communication import indexer_exchange
from tests.st.wse.host_build_graph.dsv41.operators.indexer_head_weights import program as weights
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q import program as q
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm

# ── Program Build ─────────────────────


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram", with_qa=False):
    root = Path(build_dir)
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    cores = dict(
        q=q.build_core(build_dir=root / "q", **options),
        exchange=indexer_exchange.build_core(build_dir=root / "exchange", **options),
        weights=weights.build_core(build_dir=root / "weights", **options),
        k=k.children(build_dir=root / "k", k_postprocess=k_postprocess, **options)[0][1],
    )
    if with_qa:
        cores["qa"] = qa_norm.build_core(build_dir=root / "qa", **options)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=str(root))
    return Program(platform, binary, cores)


@dataclass(frozen=True)
class Program:
    platform: str
    binary: object
    cores: dict

    def register(self, binding):
        require_available(binding.batch.worker)
        binding.validate()
        if ("qa" in self.cores) != (binding.producer is not None):
            raise ValueError("LI producer differs from the compiled program")
        args = binding.args
        tags = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
        signature = [tags[args.tag(i)] for i in range(args.tensor_count())]
        signature.extend([D.SCALAR] * args.scalar_count())
        ids = dict(q=0, exchange=1, weights=2, k=3, qa=qa_norm.KERNEL_ID)
        binary = ChipCallable.build(
            platform=self.platform,
            signature=signature,
            binary=self.binary,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            children=[(ids[name], core) for name, core in self.cores.items()],
        )
        worker = binding.batch.worker
        handle = worker.register(binary)
        return Registration(binding, binary, handle)


# ── Execution ─────────────────────────


@dataclass(eq=False)
class Registration:
    binding: object
    binary: object
    handle: CallableHandle
    retired: bool = field(init=False, default=False)
    _lock: object = field(init=False, default_factory=Lock)

    def __post_init__(self):
        self._batch = self.binding.batch
        self._readers = ExitStack()

        self._identity = self.binding, self.binary, self.handle
        self._issued = self._token()
        self._last = None
        self._completed = None
        self._busy = False

    def _token(self):
        token = self.handle
        if not isinstance(token, CallableHandle) or token.kind != "CHIP_CALLABLE":
            raise ValueError("Indexer requires its registered Chip callable")
        return token.digest, token.hashid, token.kind, token.target_namespace

    def check(self, binding):
        require_available(binding.batch.worker)
        if self.retired:
            raise RuntimeError("Indexer registration is already retired")
        if (
            binding is not self.binding
            or binding.batch is not self._batch
            or self.binding is not self._identity[0]
            or self.binary is not self._identity[1]
            or self.handle is not self._identity[2]
            or self._token() != self._issued
        ):
            raise ValueError("Indexer requires the original registration, owner and issued token")
        binding.validate()

    def launch(self, binding, config=None):
        with self._lock:
            self.check(binding)
            if self._busy or self._completed is not self._last:
                raise RuntimeError("previous Indexer invocation has not retired")
            self._busy = True
        try:
            binding.image.retain(self._batch.worker, self._readers)
            try:
                run = self._batch.launch(self.handle, binding.args, config)
            except BaseException as exc:
                self._release_or_hold(exc)
                raise
            if not isinstance(run, RunHandle) or run is self._last:
                raise ValueError("Indexer launch requires its own new RunHandle")
            with self._lock:
                self._last = run
                self._completed = None
            return run
        finally:
            with self._lock:
                self._busy = False

    def _release_or_hold(self, error):
        if isinstance(error, RunReclamationUnconfirmed) or self._batch._state == "quarantined":
            self._batch.worker._dsv41_pending = self
        else:
            self._readers.close()

    def wait(self, completion, timeout=None):
        with self._lock:
            if self._busy or self.retired or completion is not self._last or completion is None:
                raise ValueError("Indexer wait requires the latest issued RunHandle")
            self._busy = True
        try:
            try:
                self._batch.wait(completion, timeout=timeout)
            except BaseException as exc:
                if completion.finalized or isinstance(exc, RunReclamationUnconfirmed):
                    self._release_or_hold(exc)
                raise
            self._readers.close()
            with self._lock:
                self._completed = completion
        finally:
            with self._lock:
                self._busy = False

    def retire(self, completion):
        with self._lock:
            if self.retired:
                raise RuntimeError("Indexer registration is already retired")
            if self._busy or completion is None or self._last is not completion or self._completed is not completion:
                raise ValueError("Indexer retirement requires the latest issued RunHandle")
            if self.handle is not self._identity[2] or self._token() != self._issued:
                raise ValueError("Indexer retirement requires the original issued token")
            self.retired = True
        unregister(self._batch.worker, self.handle)

    def abort(self):
        worker = self._batch.worker
        if getattr(worker, "_dsv41_pending", None) is not None:
            return
        if self._last is not None and self._completed is not self._last and not self._last.finalized:
            worker._dsv41_pending = self
            return
        if not self.retired:
            self.retired = True
            unregister(worker, self._identity[2], propagate=False)
