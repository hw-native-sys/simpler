# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Drive the application's real ownership paths through SramBinding callbacks."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, ChipCallable, DataType, RunPreparationRefused, TaskArgs
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import (
    Image,
    Region,
    preflight,
    quarantined,
    submit,
)
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program as swa
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.program import Binding
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.kernels.orchestration.publication import Sources
from tests.st.wse.host_build_graph.dsv41.layers.retirement import Calls, deployment


@pytest.fixture(scope="module")
def wse_empty_callable(tmp_path_factory):
    directory = tmp_path_factory.mktemp("retirement")
    source = directory / "empty.cpp"
    source.write_text(
        '#include "orchestration_api.h"\n'
        'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {}; }\n'
        'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &) {}\n'
    )
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=directory)
    return ChipCallable.build(
        platform="wsesim",
        signature=[],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=[],
    )


@pytest.mark.parametrize("removed", [False, True])
@pytest.mark.parametrize("original", [False, True])
def test_unregister_error_is_owned_until_teardown(removed, original):
    handles = tuple(object() for _ in range(3))
    live = list(handles)
    attempted = []
    primary = ValueError("original call failure")
    secondary = RuntimeError("unregister outcome unknown")

    class Registry:
        def unregister(self, handle):
            attempted.append(handle)
            if handle is not handles[1] or removed:
                live.remove(handle)
            if handle is handles[1]:
                raise secondary

    worker = Registry()
    calls = Calls(worker)
    binding = SimpleNamespace(worker=worker, calls=calls, stages={}, batch=None)
    with pytest.raises((ValueError, RuntimeError)) as caught, deployment(binding):
        calls.keep(*handles)
        if original:
            raise primary
        calls.retire(*handles)
    assert caught.value is (primary if original else secondary)
    assert attempted == (list(reversed(handles)) if original else list(handles))
    assert live == ([] if removed else [handles[1]])
    assert quarantined(worker)
    with pytest.raises(RuntimeError, match="teardown"), deployment(binding):
        pytest.fail("unconfirmed registration was reused")


def test_failed_batch_unregister_prevents_public_return():
    error = RuntimeError("unconfirmed unregister")
    attempted = []

    class Registry:
        def unregister(self, handle):
            attempted.append(handle)
            raise error

    worker = Registry()
    calls = Calls(worker)
    token = object()
    binding = SimpleNamespace(worker=worker, calls=calls, stages={}, batch=None)
    with pytest.raises(RuntimeError) as outcome, deployment(binding), ExitStack() as batch:
        calls.batch_registration(batch, token)
    assert outcome.value is error and attempted == [token] and quarantined(worker)


@contextmanager
def _chip_registry(worker, registration):
    """Instrument chip ownership while the binding manages real root entries."""
    register, unregister = worker.register, worker.unregister
    issue, retire = Mock(return_value=registration), Mock()

    def register_program(program, **options):
        if options.get("kind") == "orch":
            return register(program, **options)
        return issue(program, **options)

    def unregister_program(handle):
        if handle is registration:
            return retire(handle)
        return unregister(handle)

    with patch.object(worker, "register", register_program), patch.object(worker, "unregister", unregister_program):
        yield issue, retire


class Completion:
    """Inject at the Worker boundary. The callback and caller can see different errors."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.error = ValueError("original execution error")
        self.waits = []
        self.finalized = False
        self.callback = None

    def submit(self, entry, *, completion_callback):
        self.entry = entry
        self.callback = completion_callback
        if self.outcome.startswith("submit"):
            self.finish()
        return self

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.outcome == "timeout-twice-unconfirmed":
            raise self.error
        if self.outcome.startswith("timeout") and len(self.waits) == 1:
            raise TimeoutError("still active")
        self.finish()

    def finish(self):
        assert self.callback is not None and not self.finalized
        self.finalized = True
        if self.outcome.endswith("success"):
            self.callback(None)
            return
        if self.outcome.endswith("unconfirmed"):
            self.callback(RunReclamationUnconfirmed(self.error))
        else:
            self.callback(self.error)
        raise self.error


@pytest.mark.parametrize(
    "outcome",
    ["success", "wait-confirmed", "timeout-success", "timeout-unconfirmed", "submit-confirmed", "submit-unconfirmed"],
)
def test_delayed_input_retires_only_after_real_callback(outcome):
    worker = Completion(outcome)
    field = Region("WK", (64,), 128)
    image = Image(worker, [field])

    def call():
        entry = object()
        handle = submit(worker, entry, readers=(image,))
        assert worker.entry is entry
        if outcome.startswith("timeout"):
            with pytest.raises(TimeoutError):
                handle.wait(1200)
        with pytest.raises(ValueError, match="reader"):
            preflight(worker, [field])
        handle.wait()

    if outcome.endswith("success"):
        call()
    else:
        with pytest.raises(ValueError, match="original execution") as failure:
            call()
        assert failure.value is worker.error
    if outcome.endswith("unconfirmed"):
        assert quarantined(worker)
        with pytest.raises(RuntimeError, match="teardown"):
            preflight(worker, [field])
    else:
        preflight(worker, [field])
        image.require(worker, 0)


class DirectCompletion(Completion):
    def __init__(self, outcome):
        super().__init__(outcome)
        self._error = None
        self._cleanup_published = False
        self._finalization_abandoned = False
        if outcome == "submit-confirmed":
            self.error = RunPreparationRefused("original execution error")

    def submit(self, handle, args, config, *, before_l2_launch):
        before_l2_launch(set(args.identities()), {})
        if self.outcome.startswith("submit"):
            raise self.error
        return self

    def finish(self):
        assert not self.finalized
        self._cleanup_published = self.outcome.endswith("success")
        self.finalized = True
        if not self.outcome.endswith("success"):
            self._error = self.error
            raise self.error

    @property
    def requires_teardown(self):
        return self.outcome not in ("success", "timeout-success", "submit-confirmed", "compile")


def _frame(memory, stack):
    allocations = memory.alloc_local([2], shape=(128,), dtype=DataType.UINT8)
    stack.callback(memory.free_local, allocations)
    return allocations[0]


def _predecessor(worker, tmp_path, entry):
    memory = worker.device_memory(worker_id=0)
    front = dict(cleanup=ExitStack())
    with SramBinding(worker) as batch:
        batch.callback(front["cleanup"].close)
        source = _frame(memory, front["cleanup"])
    binding = Binding(worker, (0,), CallConfig(), {}, tmp_path, None, None, batch=batch)
    binding.stages["front"] = front
    with patch.object(worker, "_submit_locked", DirectCompletion("success").submit):
        binding.complete(batch.launch(entry, TaskArgs()))
    return binding, front, source


@pytest.mark.parametrize(
    "outcome",
    [
        "submit-confirmed",
        "submit-unconfirmed",
        "wait-confirmed",
        "wait-unconfirmed",
        "timeout-success",
        "timeout-unconfirmed",
        "timeout-twice-unconfirmed",
        "success",
    ],
)
def test_edge_retirement(tmp_path, outcome, wse_empty_callable):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        registration = worker.register(wse_empty_callable)
        binding, front, source = _predecessor(worker, tmp_path, registration)
        memory = worker.device_memory(worker_id=0)
        frames = [source.identity]
        result = DirectCompletion(outcome)
        if outcome == "timeout-twice-unconfirmed":
            result.error = TimeoutError("original execution timed out")
        positions = (object(),)
        scan = SimpleNamespace(output_addresses={"selected_positions": positions})

        sources = SimpleNamespace(release=binding.calls.resources.close)
        producer = SimpleNamespace(cache=SimpleNamespace(sources=sources, phase="aborted"), published=Mock())
        held = front["cleanup"].pop_all()
        binding.calls.resources.callback(held.close)

        def prepare(owner, inputs, reservations, placement):
            assert reservations is sources
            batch = owner.batch
            for _ in range(2):
                stack = ExitStack()
                batch.callback(stack.close)
                frames.append(_frame(memory, stack).identity)
            return SimpleNamespace(
                batch=batch,
                producer=producer,
                scan=scan,
                tasks=(TaskArgs(),),
                submitted=None,
                completed=(),
                require_live=Mock(),
                finish=Mock(),
            )

        def call():
            with deployment(binding):
                session = program._register(binding, {}, None)
                session.launch()
                session.close()

        with (
            patch.object(program, "admit_pool", return_value=(memory,)),
            patch.object(program.edge, "reserve_sources", return_value=sources),
            patch.object(program, "_prepare", prepare),
            patch.object(program, "_compile", return_value=object()),
            patch.object(program, "output_bindings"),
            patch.object(program, "cache_producers") as cache,
            patch.object(binding, "bindings", Mock()),
            _chip_registry(worker, registration) as (_, retire),
            patch.object(worker, "_submit_locked", result.submit),
        ):
            cache.finish_updates.return_value = {}
            if outcome.endswith("success"):
                call()
                assert binding.outputs["selected_positions"] is positions
                assert binding.completion is result and set(frames) <= set(worker._fixed_allocations)
                binding.batch.close()
                front["cleanup"].close()
            else:
                with pytest.raises(type(result.error), match="original execution") as caught:
                    call()
                assert caught.value is result.error
            cache.begin_updates.assert_called_once_with(producer.cache)
            if outcome.endswith("success"):
                cache.finish_updates.assert_called_once_with(producer.cache, result)
                producer.published.assert_called_with(result)
            else:
                cache.finish_updates.assert_called_once_with(
                    producer.cache,
                    None if outcome.startswith("submit") else result,
                    error=result.error,
                    confirmed=not result.requires_teardown,
                )
                producer.published.assert_called_once_with()
            assert result.waits == (
                [] if outcome.startswith("submit") else [1200, 1200] if outcome.startswith("timeout") else [1200]
            )
            if result.requires_teardown:
                assert quarantined(worker)
                assert set(frames) <= set(worker._fixed_allocations)
                retire.assert_not_called()
                with pytest.raises(RuntimeError):
                    binding.batch.close()
            else:
                retire.assert_called_once_with(registration)
                assert set(frames).isdisjoint(worker._fixed_allocations)
                assert not quarantined(worker)


@pytest.mark.parametrize(
    "outcome", ["compile", "submit-confirmed", "wait-confirmed", "wait-unconfirmed", "timeout-success"]
)
def test_swa_public_retirement(tmp_path, outcome, wse_empty_callable):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        registration = worker.register(wse_empty_callable)
        result = DirectCompletion(outcome)
        observed = []

        def prepare(owner, _inputs):
            with SramBinding(worker) as batch:
                owner.batch = batch
                owner.bindings = Mock()
                owner.bindings._l0_build_options = swa._build_options(owner.built)
                owner.bindings.arguments.return_value = (TaskArgs(),)
                stack = ExitStack()
                batch.callback(stack.close)
                observed.append(_frame(memory, stack).identity)

        descriptor = swa.build(build_dir=tmp_path)
        with (
            patch.object(swa, "_prepare_graph", prepare),
            patch.object(
                swa, "compile", return_value=object(), side_effect=result.error if outcome == "compile" else None
            ),
            patch.object(swa, "output_bindings"),
            _chip_registry(worker, registration) as (register, retire),
            patch.object(worker, "_submit_locked", result.submit),
        ):
            if outcome.endswith("success"):
                owner = swa.deploy(worker, {}, built=descriptor, device_ids=(0,))
                assert owner.completion is result and result.waits == [1200, 1200]
                owner.batch.close()
            else:
                with pytest.raises(type(result.error), match="original execution") as caught:
                    swa.deploy(worker, {}, built=descriptor, device_ids=(0,))
                assert caught.value is result.error
            assert len(observed) == 1
            if result.requires_teardown:
                assert quarantined(worker) and observed[0] in worker._fixed_allocations
                retire.assert_not_called()
            else:
                assert observed[0] not in worker._fixed_allocations and not quarantined(worker)
                if outcome == "compile":
                    register.assert_not_called()
                    retire.assert_not_called()
                else:
                    retire.assert_called_once_with(registration)


def test_stage_prefix_is_local(tmp_path):
    config = CallConfig()
    config.output_prefix = "capture"
    config.enable_dep_gen = True
    binding = Binding(None, (0,), config, {}, tmp_path, None, None, capture_prefix=config.output_prefix)
    layer = binding.config_for("layer")
    front = binding.config_for("front")
    assert config.output_prefix == "capture"
    assert layer.output_prefix == "capture-layer" and layer.enable_dep_gen
    assert front.output_prefix == "capture-front"


def test_submit_failure_releases_both_sources_without_deployment(tmp_path):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        binding = Binding(worker, (0,), CallConfig(), {}, tmp_path, None, None)
        inputs = dict(index=dict(history=([0], [0])), attention=dict(table=[0]), options=dict(index_ratio=2))
        main = Region("main", (64,), 64)
        sources = Sources(binding, inputs, worker.device_memory(), [main], ())
        index = sources.index.regions[0]
        batch = binding.batch = Mock()
        cache = SimpleNamespace(batch=batch, sources=sources, active=(), permits=ExitStack(), phase="updating")
        prepared = SimpleNamespace(
            batch=batch,
            producer=SimpleNamespace(cache=cache),
            tasks=(TaskArgs(),),
            submitted=None,
            completed=(),
            require_live=Mock(),
        )

        def fail(handle, args, config):
            sources.release()
            raise OSError("launch")

        batch.launch.side_effect = fail
        cache.permits.enter_context(sources.main.writer([main]))
        cache.permits.enter_context(sources.index.writer([index]))
        with patch.object(program.cache_producers, "begin_updates"), pytest.raises(OSError, match="launch"):
            program._execute(binding, prepared, object())
        assert sources.main.writing is sources.index.writing is None
        preflight(worker, [main, index])
        assert not worker._fixed_allocations


def test_bad_pool_keeps_previous_batch_live(tmp_path, wse_empty_callable):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        registration = worker.register(wse_empty_callable)
        memory = worker.device_memory()
        previous, _, source = _predecessor(worker, tmp_path, registration)
        replacement = Binding(worker, (0,), CallConfig(), {}, tmp_path, None, None)
        end = memory.get_base_addr(memory="global").nbytes
        values = dict(options={}, attention=dict(pool=bytes(128), pool_offset=end))
        with (
            pytest.raises(ValueError, match="exceeds a selected home GM window"),
            deployment(replacement),
        ):
            program._register(replacement, values, None)
        assert source.identity in worker._fixed_allocations
        with patch.object(worker, "_submit_locked", DirectCompletion("success").submit):
            previous.complete(previous.batch.launch(registration, TaskArgs()))
        previous.batch.close()
        assert source.identity not in worker._fixed_allocations
