# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise SWA and C2 ownership with real SRAM batches and injected Worker outcomes."""

from unittest.mock import Mock, call, patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, ChipCallable, RunPreparationRefused, TensorArgType
from simpler.worker import RunHandle, RunReclamationUnconfirmed
from simpler.wse import SramBinding, exclusive

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.inputs import make_inputs as swa_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.inputs import make_inputs as full_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.inputs import make_inputs as reuse_inputs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l2_l3 import golden
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program as swa
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program as full
from tests.st.wse.host_build_graph.dsv41.multilayers.l2_l3 import program as pair
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k.program import CacheGeneration, region

# ── Program Build ─────────────────────


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    directory = tmp_path_factory.mktemp("retirement")
    source = directory / "empty.cpp"
    source.write_text(
        '#include "orchestration_api.h"\n'
        'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {}; }\n'
        'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &) {}\n'
    )
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=directory)
    return binary, []


# ── Request Preparation ───────────────


@pytest.fixture
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as owner:
        owner.init()
        yield owner


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DSV41_FIXTURES", str(tmp_path_factory.mktemp("fixtures")))
        return {0: swa_inputs("l0_swa"), 2: full_inputs("l2_c2_full"), 3: reuse_inputs("l3_c2_reuse_standalone")}


# ── Execution ─────────────────────────


@pytest.mark.parametrize("removed", [False, True])
@pytest.mark.parametrize("original", [False, True])
@pytest.mark.parametrize("layer", [0, 2])
def test_unregister_error_is_owned_until_teardown(worker, samples, built, tmp_path, layer, original, removed):
    module = swa if layer == 0 else full
    run = _completion("wait-confirmed" if original else "success")
    error = RuntimeError("unregister outcome unknown")
    unregister = worker.unregister

    def lose_ack(handle):
        if removed:
            unregister(handle)
        raise error

    def deploy():
        if layer == 0:
            return swa.deploy(worker, samples[0], built=built, device_ids=(0,))
        return full.deploy_full(worker, samples[2], built=built, build_dir=tmp_path)

    with (
        patch.object(worker, "_submit_locked", side_effect=_submit(run)) as submit,
        patch.object(worker, "unregister", side_effect=lose_ack) as retire,
    ):
        with pytest.raises((ValueError, RuntimeError)) as caught:
            deploy()
        assert caught.value is (run.error if original else error)
        assert module.quarantined(worker) and not module.reclamation_pending(worker)
        assert not worker._fixed_allocations
        with pytest.raises(RuntimeError, match="teardown"):
            deploy()
        with pytest.raises(RuntimeError, match="teardown"):
            if layer == 0:
                full.deploy_full(worker, samples[2], built=built, build_dir=tmp_path)
            else:
                swa.deploy(worker, samples[0], built=built)
        submit.assert_called_once()
        handle = submit.call_args.args[0]
        retire.assert_called_once_with(handle)
        assert worker._dsv41_lost_registration == [(handle, "RuntimeError", str(error))]
        assert (handle._handle_id in worker._live_handles) is not removed


_OUTCOMES = (
    "submit-confirmed",
    "submit-unconfirmed",
    "wait-confirmed",
    "wait-unconfirmed",
    "timeout-success",
    "timeout-unconfirmed",
    "timeout-twice-unconfirmed",
    "success",
)


@pytest.mark.parametrize("outcome", _OUTCOMES)
def test_edge_retirement(worker, samples, built, tmp_path, outcome):
    run = _completion(outcome)
    with (
        patch.object(worker, "_submit_locked", side_effect=_submit(run)) as submit,
        patch.object(worker, "unregister", wraps=worker.unregister) as retire,
    ):

        def launch():
            with full.prepare(worker, samples[2], built=built, build_dir=tmp_path) as session:
                nonlocal binding, cache, frames
                binding = session.binding
                cache = binding.stages["cache"]["begin_updates"].__self__
                frames = set(worker._fixed_allocations)
                assert frames and cache.phase == "ready"
                assert len(cache.images) == 2
                session.launch()

        binding = cache = frames = None
        if outcome.endswith("success"):
            launch()
            assert binding.completion is run and frames <= worker._fixed_allocations.keys()
            assert binding.outputs["selected_positions"] == binding.stages["scan"]["selected_positions"]
            assert cache.phase == "complete" and cache.run is run
            assert all(image.revision == 1 and not image.pending for image in cache.images)
            binding.batch.close()
        else:
            with pytest.raises(type(run.error)) as caught:
                launch()
            assert caught.value is run.error
            assert not binding.outputs and not binding.runs
            assert binding.stages["scan_attention"].terminals is None
            assert cache.phase == ("quarantined" if run.pending else "aborted")
            assert cache.run is (None if outcome.startswith("submit") else run)
            for image in cache.images:
                assert image.pending is run.pending and image.revision == 0
                assert image.closed is not run.pending

        submit.assert_called_once()
        _check_retirement(worker, full, run, frames, binding.batch, submit.call_args.args[0], retire)


@pytest.mark.parametrize("outcome", ("compile", *_OUTCOMES))
def test_swa_public_retirement(worker, samples, built, outcome):
    run = _completion(outcome)
    compile_layer = swa.compile_layer

    def compile_binding(binding):
        nonlocal owner, frames
        owner = binding
        frames = set(worker._fixed_allocations)
        assert frames
        if outcome == "compile":
            raise run.error
        return compile_layer(binding)

    owner = frames = None
    with (
        patch.object(swa, "compile_layer", compile_binding),
        patch.object(worker, "register", wraps=worker.register) as register,
        patch.object(worker, "unregister", wraps=worker.unregister) as retire,
        patch.object(worker, "_submit_locked", side_effect=_submit(run)) as submit,
    ):
        if outcome.endswith("success"):
            result = swa.deploy(worker, samples[0], built=built, device_ids=(0,))
            assert result is owner and result.completion is run
            assert result.outputs["window"] and frames <= worker._fixed_allocations.keys()
            owner.batch.close()
        else:
            with pytest.raises(type(run.error)) as caught:
                swa.deploy(worker, samples[0], built=built, device_ids=(0,))
            assert caught.value is run.error and not owner.outputs and not owner.runs
        if outcome == "compile":
            register.assert_not_called()
            submit.assert_not_called()
        else:
            register.assert_called_once()
            submit.assert_called_once()
        handle = None if outcome == "compile" else submit.call_args.args[0]
        _check_retirement(worker, swa, run, frames, owner.batch, handle, retire)


def test_submit_failure_releases_both_sources_without_deployment(worker, samples, built, tmp_path):
    inputs = vars(samples[2])
    binding = full.create_binding(worker, built=built, build_dir=tmp_path)
    placement, _, _ = full.plan_layout(inputs)
    with SramBinding(worker) as batch:
        plan, registration = full.plan(batch, binding, inputs, placement)
    session = full.activate(binding, plan, registration)
    regions = golden.handoff_regions(binding)
    main, index = binding.stages["cache"]["begin_updates"].__self__.images
    failure = OSError("launch")

    def fail(handle, args, config):
        assert handle is session.handle and args is plan.tasks[0]
        assert main.pending and index.pending
        batch.close()
        raise failure

    with patch.object(batch, "launch", fail), pytest.raises(OSError, match="launch") as caught:
        session.launch()
    assert caught.value is failure
    assert not main.pending and not index.pending and main.closed and index.closed
    assert plan.submitted is plan.terminals is None and binding.handle is None
    assert not full.quarantined(worker)
    golden.check_released(worker, regions)


def test_bad_pool_keeps_previous_batch_live(worker, samples, built, tmp_path):
    end = worker.device_memory().get_base_addr(memory="global").nbytes
    inputs = vars(samples[2])
    invalid = dict(inputs, attention=dict(inputs["attention"], pool_offset=end))
    with (
        patch.object(
            worker, "_submit_locked", side_effect=_submit(_completion("success"), _completion("success"))
        ) as submit,
        full.prepare(worker, inputs, built=built, build_dir=tmp_path) as session,
    ):
        session.launch()
        frames = set(worker._fixed_allocations)
        with pytest.raises(ValueError, match="invalid C2 main pool interval"):
            full.deploy_full(worker, invalid, built=built, build_dir=tmp_path)
        assert frames and frames == worker._fixed_allocations.keys()
        assert session.launch() is session.binding.completion
        assert submit.call_count == 2
    session.binding.batch.close()
    assert not worker._fixed_allocations


@pytest.mark.parametrize("original", [False, True])
def test_failed_batch_unregister_prevents_public_return(worker, samples, built, tmp_path, original):
    run = _completion("wait-confirmed" if original else "success")
    unregister = worker.unregister
    error = RuntimeError("unconfirmed unregister")
    attempted = []

    def lose_first_ack(handle):
        attempted.append(handle)
        unregister(handle)
        if len(attempted) == 1:
            raise error

    with (
        patch.object(worker, "unregister", lose_first_ack),
        patch.object(worker, "_submit_locked", side_effect=_submit(run)) as submit,
        pytest.raises((ValueError, RuntimeError)) as caught,
    ):
        pair.deploy(
            worker,
            samples,
            built={2: built, 3: built},
            build_dir=tmp_path,
            device_ids=(0,),
            config=CallConfig(),
            accept=lambda _: pytest.fail("accepted a failed producer"),
        )
    assert caught.value is (run.error if original else error)
    submit.assert_called_once()
    assert len(attempted) == 2 and attempted[0] is not attempted[1]
    # L3 registers before L2. Failure unwinds the batch callbacks in reverse allocation order.
    assert attempted[int(original)] is submit.call_args.args[0]
    assert worker._dsv41_lost_registration == [(attempted[0], "RuntimeError", str(error))]
    assert not worker._fixed_allocations
    assert full.quarantined(worker) and not full.reclamation_pending(worker)


@pytest.mark.parametrize("outcome", _OUTCOMES)
def test_delayed_input_retires_only_after_reader(worker, samples, built, tmp_path, outcome):
    producer, reader = _completion("success"), _completion(outcome)
    config = CallConfig()
    config.output_prefix = "capture"
    config.enable_dep_gen = True
    regions = ()
    frames = set()

    def accept(binding):
        nonlocal regions
        assert binding.completion is producer and producer.finalized
        regions = golden.handoff_regions(binding)
        assert len(regions) == 93
        frames.update(worker._fixed_allocations)
        # Numerical acceptance is external to the ownership test. Require this exact completed generation.
        edge = binding.stages["scan_attention"]
        edge.receipt = full.Acceptance(edge.terminals, b"{}", "retirement")
        return {}

    def check_reader():
        assert regions and frames and frames <= worker._fixed_allocations.keys()
        for span in regions:
            with pytest.raises(ValueError, match="overlaps retained"):
                full.preflight(worker, [span])

    def launch():
        return pair.deploy(
            worker,
            samples,
            built={2: built, 3: built},
            build_dir=tmp_path,
            device_ids=(0,),
            config=config,
            accept=accept,
        )

    reader.check = check_reader
    with (
        patch.object(worker, "_submit_locked", side_effect=_submit(producer, reader)) as submit,
        patch.object(worker, "unregister", wraps=worker.unregister) as retire,
    ):
        if outcome.endswith("success"):
            result = launch()
            assert result.layers[3].completion is reader
            golden.check_entries(result.layers[2], result.layers[3], [c.args[1] for c in submit.call_args_list])
            golden.reject_overwrite(worker, regions)
            result.close()
        else:
            with pytest.raises(type(reader.error)) as caught:
                launch()
            assert caught.value is reader.error
        _check_waits(producer)
        _check_waits(reader)
        assert config.output_prefix == "capture" and config.enable_dep_gen
        first, second = submit.call_args_list
        for invocation, layer in ((first, 2), (second, 3)):
            current = invocation.args[2]
            assert current.output_prefix == f"capture-l{layer}-layer" and current.enable_dep_gen
        assert retire.call_args_list == [call(first.args[0])] + ([] if reader.pending else [call(second.args[0])])
        assert full.quarantined(worker) is reader.pending
        assert full.reclamation_pending(worker) is reader.pending
        if reader.pending:
            assert frames <= worker._fixed_allocations.keys()
            with pytest.raises(RuntimeError, match="teardown"):
                full.preflight(worker, regions)
        else:
            golden.check_released(worker, regions)


@pytest.mark.parametrize(
    "outcome",
    ["success", "wait-confirmed", "timeout-success", "timeout-unconfirmed", "submit-confirmed", "submit-unconfirmed"],
)
def test_delayed_input_retires_only_after_real_callback(outcome, built):
    spec = WorkerSpec(2, device_id=0)
    with Worker(spec, platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        binary, children = built
        entry = worker.register(
            ChipCallable.build(
                platform="wsesim",
                signature=[],
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=binary,
                children=children,
            )
        )
        address = worker.device_memory(worker_id=0).get_base_addr(memory="global")
        field = region("WK", address + 64, 128)
        image = CacheGeneration(worker, [field])
        with SramBinding(worker) as batch:
            image.retain(worker, batch)

        run = Mock(spec=RunHandle, finalized=False)
        # A confirmed L2 fence has published cleanup and not abandoned finalization.
        run._cleanup_published = True
        run._finalization_abandoned = False
        error = ValueError("original execution error")
        pending = outcome.endswith("unconfirmed")

        def submit(entry, args, config, *, before_l2_launch):
            def finish():
                assert not run.finalized
                run.finalized = True
                if outcome.endswith("success"):
                    return
                raise RunReclamationUnconfirmed(error) if pending else error

            def wait(timeout):
                if outcome.startswith("timeout") and run.wait.call_count == 1:
                    raise TimeoutError("still active")
                finish()

            run.wait.side_effect = wait
            # The L2 path reserves the bound views before the Worker accepts the Run.
            before_l2_launch(set(args.identities()) if args else set(), {})
            if outcome.startswith("submit"):
                finish()
            return run

        def read():
            assert batch.launch(entry) is run
            if outcome.startswith("timeout"):
                with pytest.raises(TimeoutError):
                    batch.wait(run, timeout=1200)
            with pytest.raises(RuntimeError, match="busy"):
                batch.close()
            with pytest.raises(ValueError, match="reader"):
                image.begin(worker, 0, [field])
            batch.wait(run, timeout=1200)

        with patch.object(worker, "_submit_locked", side_effect=submit) as issue:
            if outcome.endswith("success"):
                read()
            else:
                # An unconfirmed L2 fence wraps the original error and quarantines the Worker.
                with pytest.raises(RunReclamationUnconfirmed if pending else ValueError) as caught:
                    read()
                assert (caught.value.__cause__ if pending else caught.value) is error
            issue.assert_called_once()
        assert run.finalized
        # An unconfirmed fence or a failure after L2 reservation leaves teardown to Worker.close().
        if pending or outcome.startswith("submit"):
            with pytest.raises(RuntimeError, match="teardown"):
                batch.close()
            with pytest.raises(RuntimeError, match="teardown"), exclusive(worker):
                pytest.fail("unconfirmed reader allowed Worker reuse")
            with pytest.raises(ValueError, match="reader"):
                image.begin(worker, 0, [field])
        else:
            batch.close()
            image.require(worker, 0)
            image.check(worker, 0, [field])
            assert image.readers == 0
            worker.unregister(entry)


# ── Results ───────────────────────────


def _check_waits(run):
    expected = (
        0
        if run.outcome.startswith("submit") or run.outcome == "compile"
        else 2
        if run.outcome.startswith("timeout")
        else 1
    )
    assert [c.kwargs["timeout"] for c in run.wait.call_args_list] == [1200] * expected


def _check_retirement(worker, module, run, frames, batch, handle, retire):
    _check_waits(run)
    assert module.quarantined(worker) is run.pending
    assert module.reclamation_pending(worker) is run.pending
    if run.pending:
        retire.assert_not_called()
        assert handle._handle_id in worker._live_handles
        assert full.reclamation_pending(worker) and swa.reclamation_pending(worker)
        with pytest.raises(RuntimeError, match="teardown"):
            full.preflight(worker, ())
        with pytest.raises(RuntimeError, match="teardown"):
            swa.prepare(worker, {}, built=())
        assert frames <= worker._fixed_allocations.keys()
        with pytest.raises(RuntimeError):
            batch.close()
    else:
        if handle is None:
            retire.assert_not_called()
        else:
            retire.assert_called_once_with(handle)
        assert not worker._fixed_allocations


# ── Private Implementation ────────────


def _completion(outcome):
    run = Mock(spec=RunHandle, finalized=False, _cleanup_published=False, _finalization_abandoned=False, _error=None)
    run.error = ValueError("original execution error")
    if outcome == "submit-confirmed":
        run.error = RunPreparationRefused("original execution error")
    if outcome == "timeout-twice-unconfirmed":
        run.error = TimeoutError("original execution timed out")
    run.check = Mock()
    run.outcome = outcome
    run.pending = outcome.endswith("unconfirmed")

    def wait(timeout):
        run.check()
        assert not run.finalized
        if outcome == "timeout-twice-unconfirmed":
            raise run.error
        if outcome.startswith("timeout") and run.wait.call_count == 1:
            raise TimeoutError("still active")
        run.finalized = True
        run._cleanup_published = not run.pending
        if not outcome.endswith("success"):
            run._error = run.error
            raise run.error

    run.wait.side_effect = wait
    return run


def _submit(*runs):
    results = iter(runs)

    def submit(handle, args, config, *, before_l2_launch):
        run = next(results)
        run.check()
        before_l2_launch(set(args.identities()), {})
        count = args.tensor_count()
        assert count in (2026, 2157, 1983) and not args.scalar_count()
        first = 1520 if count == 2026 else 1521
        for rank in range(120):
            assert args.tag(80 + rank) == TensorArgType.INOUT
            assert args.tag(first + rank) == TensorArgType.INPUT
            assert args.tensor(80 + rank).buffer.identity != args.tensor(first + rank).buffer.identity
        if first == 1521:
            assert tuple(args.tensor(360).shapes) == (256, 320)
            assert args.tag(360) == (TensorArgType.INOUT if count == 2157 else TensorArgType.INPUT)
        if run.outcome.startswith("submit"):
            raise run.error
        return run

    return submit
