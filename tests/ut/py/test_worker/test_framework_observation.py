# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Actual facade ownership over a recording native transport, without a device."""

import gc
import os
import threading
import weakref
from types import SimpleNamespace

import pytest
from simpler import worker as worker_module
from simpler.buffer import Buffer, _DeviceBufferSource
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    DataType,
    ExecutionContextRefused,
    RunPreparationRefused,
    TaskArgs,
    TensorTransfer,
)

from . import test_native_submission
from .test_l2_argument_binding import arguments

prepared = test_native_submission.prepared
chip_fixture = test_native_submission.chip_fixture


@pytest.fixture
def eager(prepared, monkeypatch):
    chip, pending = prepared
    chip.impl._execution_environment = (*chip.impl._execution_environment[:4], True)
    prepare = chip.impl._prepare_chip_submission

    def prepare_kernel(*args, **kwargs):
        native = prepare(*args, **kwargs)
        native._framework_claimed = False
        native._framework_transferred = False
        native._framework_submit_failed = False
        native._framework_cancelled = False
        state = native.progress = SimpleNamespace(complete=False, transfers=0, own_waits=0)
        native._wait_framework = native.wait

        def claim():
            if native._framework_claimed or native.ready.is_set():
                raise RuntimeError("already consumed")
            if not chip.impl._execution_environment[4]:
                raise RunPreparationRefused("borrowed Kernel required")
            native._framework_claimed = True

        def retire(wait_for_own_completion, timeout=-1):
            if native._framework_transferred:
                return True
            if wait_for_own_completion:
                state.own_waits += 1
            if native.error:
                raise native.error
            if not native.ready.is_set() or not state.complete:
                return False
            state.transfers += 1
            native._framework_transferred = True
            chip.live.discard(native.run)
            native.recovery_required = False
            return True

        native._claim_framework = claim
        native._retire_framework = retire
        return native

    monkeypatch.setattr(chip.impl, "_prepare_chip_submission", prepare_kernel)
    return chip, pending


def test_enqueue_kernel_releases_completed_owners_on_next_enqueue_without_waiting(eager):
    chip, pending = eager
    stream = threading.Event()
    owner = weakref.ref(stream)
    queue = []
    assert (
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append, keepalive=(stream,)) is None
    )
    del stream
    gc.collect()
    assert owner() is not None
    assert not chip.runs
    queue.pop().submit()
    pending[0].progress.complete = True
    chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    gc.collect()
    assert owner() is None
    assert pending[0].retired and not pending[0].entered_wait.is_set()
    queue.pop().submit()
    pending[1].progress.complete = True
    chip.worker.close()
    assert pending[1].retired and not pending[1].entered_wait.is_set()
    assert chip.impl.finalized


def test_close_rejects_reentry_from_last_kernel_keepalive_finalizer(eager, monkeypatch):
    chip, pending = eager
    errors = []

    class Owner:
        def __del__(self):
            try:
                chip.worker.close()
            except Exception as exc:
                errors.append(exc)

    chip.worker.enqueue_kernel(
        chip.callable, caller_stream=123, enqueue=lambda capsule: capsule.submit(), keepalive=(Owner(),)
    )
    pending[0].progress.complete = True
    assert not errors

    # A self-join would otherwise wait forever for this finalizer to return.
    def unexpected_wait(timeout):
        raise AssertionError("close tried to join its own attempt")

    monkeypatch.setattr(chip.worker._hierarchical_start_cv, "wait", unexpected_wait)
    chip.worker.close()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "reentrant" in str(errors[0])
    assert pending[0].retired and chip.impl.finalized
    chip.worker.close()


@pytest.mark.parametrize("try_in_flight", [False, True])
def test_register_fresh_callable_reaps_completed_kernel_without_waiting(eager, try_in_flight):
    chip, pending = eager
    fresh = ChipCallable.build(signature=[], func_name="fresh", binary=b"\x01", children=[])

    # The recording transport mirrors the native registry's outstanding-run gate.
    def register_callable(_cid, _target):
        if chip.live:
            raise RuntimeError("native run must be finalized")

    chip.impl.register_callable = register_callable
    chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=lambda capsule: capsule.submit())
    native = pending[0]
    if try_in_flight:
        with pytest.raises(RuntimeError, match="native run must be finalized"):
            chip.worker.register(fresh)
        assert not native.retired

    native.progress.complete = True
    handle = chip.worker.register(fresh)
    assert handle.digest != chip.callable.digest
    assert native.retired and not native.entered_wait.is_set() and native.progress.own_waits == 0
    chip.worker.unregister(handle)


def test_enqueue_kernel_bounds_polling_and_rotates_past_a_stalled_queue(eager, monkeypatch):
    chip, queue = eager
    polls = 0
    retire = worker_module.PreparedSubmission._retire_framework

    def counted(handle, **kwargs):
        nonlocal polls
        polls += 1
        return retire(handle, **kwargs)

    monkeypatch.setattr(worker_module.PreparedSubmission, "_retire_framework", counted)

    def enqueue():
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=lambda _: None)

    for _ in range(512):
        enqueue()
    assert polls <= 8 * len(queue), polls
    later = queue[-1]
    later.submit()
    later.progress.complete = True
    for _ in range(len(queue)):
        before = polls
        enqueue()
        assert polls - before <= 8
        if later.retired:
            break
    assert later.retired and not queue[0].retired
    for capsule in queue:
        if not capsule.ready.is_set():
            capsule.submit()
            capsule.progress.complete = True
    chip.worker.close()
    assert all(item.retired and not item.entered_wait.is_set() for item in queue)


def test_rotating_poll_prefers_earliest_error_and_retries_a_live_failure(eager):
    chip, queue = eager
    for _ in range(33):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=lambda _: None)

    primary = RuntimeError("original transfer failure")
    queue[0].error = primary
    queue[0].ready.set()
    for capsule in queue[1::2]:
        capsule.error = RunPreparationRefused("discarded")
        capsule._framework_cancelled = True
        capsule.ready.set()
    for _ in range(2):
        with pytest.raises(RuntimeError) as failure:
            chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=lambda _: None)
        assert failure.value is primary
    assert len(queue) == 33 and all(item.retired for item in queue[1::2])
    queue[0].error = None
    queue[0].progress.complete = True
    for capsule in queue[2::2]:
        capsule.submit()
        capsule.progress.complete = True
    with pytest.raises(RuntimeError, match="original transfer failure"):
        chip.worker.close()
    assert all(item.retired for item in queue)


def test_enqueue_kernel_preflight_refusal_never_exports_a_program_token(eager):
    chip, pending = eager
    chip.impl._execution_environment = (*chip.impl._execution_environment[:4], False)
    queue = []
    with pytest.raises(RunPreparationRefused, match="borrowed Kernel required"):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    assert not queue and not chip.runs and pending[0].retired
    chip.worker.unregister(chip.callable)
    chip.worker.close()


def test_close_keeps_owners_if_kernel_queue_still_holds_a_live_callback(eager):
    chip, pending = eager
    queue = []
    stream = threading.Event()
    owner = weakref.ref(stream)
    chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append, keepalive=(stream,))
    del stream
    with pytest.raises(TimeoutError):
        chip.worker.close()
    assert owner() is not None and not pending[0].retired and not chip.impl.finalized
    queue.pop().submit()
    pending[0].progress.complete = True
    chip.worker.close()
    gc.collect()
    assert owner() is None and pending[0].retired and chip.impl.finalized


@pytest.mark.parametrize("resource", ["buffer", "callable"])
def test_release_after_last_enqueue_polls_only_ready_kernels(eager, resource):
    chip, pending = eager
    buf = Buffer.wrap(address=0x8000, nbytes=64, location=chip.worker.device_location)
    chip.worker.enqueue_kernel(
        chip.callable, arguments(buf), caller_stream=123, enqueue=lambda capsule: capsule.submit()
    )
    with pytest.raises(RuntimeError, match="in-flight|unretired"):
        if resource == "buffer":
            chip.worker.release_buffer(buf)
        else:
            chip.worker.unregister(chip.callable)
    pending[0].progress.complete = True
    if resource == "buffer":
        chip.worker.release_buffer(buf)
        chip.worker.unregister(chip.callable)
    else:
        chip.worker.unregister(chip.callable)
        chip.worker.release_buffer(buf)
    assert buf.closed and pending[0].retired and not pending[0].entered_wait.is_set()
    chip.worker.close()


@pytest.mark.parametrize("failure", ["status", "exception", "after_submit"])
def test_enqueue_kernel_rejection_discharges_only_unconsumed_calls(eager, failure):
    chip, pending = eager

    def reject(capsule):
        if failure == "status":
            return -27
        if failure == "after_submit":
            capsule.submit()
        raise RuntimeError("queue refused with status -27")

    with pytest.raises(RuntimeError, match="-27"):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=reject)
    if failure == "after_submit":
        assert not pending[0].retired
        with pytest.raises(RuntimeError, match="unretired"):
            chip.worker.unregister(chip.callable)
        pending[0].progress.complete = True
    else:
        assert pending[0].retired and not chip.runs
    chip.worker.unregister(chip.callable)
    chip.worker.close()
    assert pending[0].retired


@pytest.mark.parametrize("observer", ["next_enqueue", "close"])
@pytest.mark.parametrize("reason", ["queue dropped kernel", "native submit failed"])
def test_enqueue_kernel_propagates_deferred_host_failure_without_external_ticket(eager, observer, reason):
    chip, pending = eager
    queue = []
    chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    # The native queue publishes a refusal only after it knows no work was launched.
    capsule = queue.pop()
    capsule.error = RunPreparationRefused(reason)
    capsule._framework_cancelled = reason == "queue dropped kernel"
    capsule.ready.set()
    with pytest.raises(RunPreparationRefused, match=reason):
        if observer == "next_enqueue":
            chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
        else:
            chip.worker.close()
    assert not queue and not chip.runs and len(pending) == 1 and capsule.retired
    if observer == "next_enqueue":
        chip.worker.unregister(chip.callable)
        chip.worker.close()
    assert chip.impl.finalized


@pytest.mark.parametrize("observer", ["next_enqueue", "close"])
@pytest.mark.parametrize("error_type", [RunPreparationRefused, RuntimeError])
def test_enqueue_kernel_prefers_first_submit_failure_over_dropped_callbacks(eager, monkeypatch, observer, error_type):
    chip, pending = eager
    queue = []
    for _ in range(4):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)

    # The accepted set need not iterate in submission order. Simulate two
    # failed queues with a discarded callback before and after the failures.
    class ReverseOrder(set):
        def __iter__(self):
            return iter(sorted(super().__iter__(), key=lambda handle: handle._run_id, reverse=True))

    monkeypatch.setattr(chip.worker, "_accepted_run_handles", ReverseOrder(chip.worker._accepted_run_handles))
    primary = error_type("first real submission failure")
    queue[1].error = primary
    queue[2].error = error_type("second real submission failure")
    for index, capsule in enumerate(queue):
        if index in (0, 3):
            capsule.error = RunPreparationRefused("queue dropped kernel")
            capsule._framework_cancelled = True
        else:
            capsule._framework_submit_failed = error_type is RuntimeError
        capsule.ready.set()

    with pytest.raises(error_type) as failure:
        if observer == "next_enqueue":
            chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
        else:
            chip.worker.close()
    assert failure.value is primary
    if observer == "next_enqueue":
        chip.worker.close()
    else:
        assert chip.worker._close_framework() is primary
    assert len(pending) == 4 and all(item.retired for item in pending)
    assert chip.impl.finalized


@pytest.mark.parametrize("observer", ["next_enqueue", "close"])
@pytest.mark.parametrize("error_type", [RuntimeError, ExecutionContextRefused, TimeoutError])
def test_failed_submit_without_run_keeps_kernel_owners_until_native_close(eager, monkeypatch, observer, error_type):
    chip, pending = eager
    buf = Buffer.wrap(address=0x8000, nbytes=64, location=chip.worker.device_location)
    stream = threading.Event()
    owner = weakref.ref(stream)
    queue = []
    chip.worker.enqueue_kernel(
        chip.callable, arguments(buf), caller_stream=123, enqueue=queue.append, keepalive=(stream,)
    )
    del stream
    # The callback failed after a possible partial launch. It returned no
    # native run on which the Worker could ever establish completion.
    native = queue.pop()
    primary = native.error = error_type("kernel submit failed during launch")
    native._framework_submit_failed = True
    native.ready.set()
    attempts = []
    original_finalize = chip.impl.finalize

    def finalize():
        attempts.append(True)
        assert owner() is not None and not native.retired
        assert chip.worker._chip_source_uses and not buf.closed
        if len(attempts) == 1:
            raise RuntimeError("owner close refused")
        original_finalize()

    monkeypatch.setattr(chip.impl, "finalize", finalize)
    if observer == "next_enqueue":
        with pytest.raises(error_type) as failure:
            chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
        assert failure.value is primary
        with pytest.raises(RuntimeError, match="ordered cleanup"):
            chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
        with pytest.raises(RuntimeError, match="owner close refused"):
            chip.worker.close()
    else:
        with pytest.raises(error_type) as failure:
            chip.worker.close()
        assert failure.value is primary

    assert len(attempts) == 1 and not chip.impl.finalized
    assert owner() is not None and not native.retired and not queue and len(pending) == 1
    with pytest.raises(RuntimeError, match="in-flight"):
        buf.close()
    assert chip.worker._close_framework() is (primary if observer == "close" else None)
    gc.collect()
    assert owner() is None and native.retired and chip.impl.finalized
    assert len(attempts) == 2
    buf.close()


@pytest.mark.parametrize("submit_failed", [False, True])
def test_close_retry_reports_dropped_kernel_unless_a_real_failure_arrives(eager, submit_failed):
    chip, _ = eager
    queue = []
    for _ in range(2):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    discarded, live = queue
    discarded.error = RunPreparationRefused("queue dropped kernel")
    discarded._framework_cancelled = True
    discarded.ready.set()
    with pytest.raises(TimeoutError):
        chip.worker.close()
    assert discarded.retired and not live.retired and not chip.impl.finalized
    if submit_failed:
        live.error = RunPreparationRefused("submit failed")
        live.ready.set()
    else:
        live.submit()
        live.progress.complete = True
    with pytest.raises(RunPreparationRefused) as failure:
        chip.worker.close()
    assert failure.value is (live.error if submit_failed else discarded.error)
    assert live.retired and chip.impl.finalized


def test_enqueue_kernel_ignores_ordinary_prepared_tickets_and_keeps_incomplete_owners(eager):
    chip, pending = eager
    ticket = chip.worker.prepare_submission(chip.callable, caller_stream=123)
    queue = []
    for _ in range(2):
        chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    queue[1].submit()
    queue[1].progress.complete = True
    chip.worker.enqueue_kernel(chip.callable, caller_stream=123, enqueue=queue.append)
    assert not pending[0].retired and not queue[0].retired and queue[1].retired
    assert not any(item.entered_wait.is_set() for item in pending)
    assert ticket.cancel()
    for capsule in (queue[0], queue[2]):
        capsule.submit()
        capsule.progress.complete = True
    chip.worker.close()
    assert all(item.retired for item in pending)


@pytest.fixture
def transferred(eager, request):
    chip, pending = eager
    control_buffer = None
    args = None
    if getattr(request, "param", False):
        control_buffer = chip.worker.create_buffer(64)
        chip.callable = chip.worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="host_control", binary=b"\0", children=[])
        )
        args = TaskArgs()
        args.add_tensor(control_buffer.tensor((4,), DataType.INT32), transfer=TensorTransfer.NONE)

    handle = chip.worker.prepare_submission(chip.callable, args, caller_stream=123)
    native = pending[0]
    state = native.progress
    state.control_buffer = control_buffer
    state.run_id = handle._run_id
    handle._claim_framework()
    yield chip, handle, native, state
    if handle._framework_source_release_unknown:
        # This fixture has no device/native carrier. Discard its deliberately
        # quarantined recording state after assertions so it cannot escape into
        # another test. This is not a product cleanup/recovery qualification.
        chip.live.clear()
        with chip.worker._registry_lock:
            for records in (
                chip.worker._chip_runs,
                chip.worker._chip_source_uses,
                chip.worker._chip_call_values,
                chip.worker._chip_run_touched_identities,
                chip.worker._chip_run_callable_ids,
            ):
                records.pop(handle._run_id, None)
        chip.worker._accepted_run_handles.discard(handle)
        worker_module._native_submission_roots.pop(handle, None)
        handle._publish_terminal(handle._error)
    try:
        if not handle._terminal:
            handle.cancel()
            if native.run is not None:
                state.complete = True
                handle._retire_framework()
    except Exception:
        pass
    # Recording transport cleanup only, after assertions; no native work exists.
    worker_module._native_submission_roots.pop(handle, None)
    if state.control_buffer is not None and not state.control_buffer.closed:
        chip.worker._chip_import_registry.host_mappings.release(state.run_id)
        chip.worker.release_buffer(state.control_buffer)


@pytest.mark.parametrize("transferred", [True], indirect=True)
@pytest.mark.parametrize("completion", ["retire", "wait", "cancel", "close"])
def test_framework_host_control_releases_uses_after_proven_completion(transferred, completion):
    chip, handle, native, state = transferred
    buffer = state.control_buffer
    run_id = state.run_id
    registry = chip.worker._chip_import_registry.host_mappings
    assert registry._uses[run_id] == frozenset((buffer.identity,))
    assert not handle._retire_framework()
    with pytest.raises(RuntimeError, match="in-flight"):
        chip.worker.release_buffer(buffer)
    if completion == "cancel":
        assert handle.cancel()
    else:
        native.submit()
        assert not handle._retire_framework()
        assert not handle.safe_to_release and run_id in registry._uses
        state.complete = True
        if completion == "wait":
            native.recovery_required = False
            handle._wait_framework()
        elif completion == "close":
            chip.worker.close()
        else:
            assert handle._retire_framework()
    assert handle.safe_to_release and not chip.live
    assert run_id not in registry._uses
    if completion != "close":
        chip.worker.release_buffer(buffer)
        chip.worker.close()
    assert buffer.closed and chip.impl.finalized


@pytest.mark.parametrize("transferred", [True], indirect=True)
def test_framework_host_control_retains_uses_when_completion_is_unknown(transferred, monkeypatch):
    chip, handle, native, state = transferred
    native.submit()
    run_id = state.run_id
    registry = chip.worker._chip_import_registry.host_mappings

    def unknown(*_):
        raise RuntimeError("completion unknown")

    with monkeypatch.context() as patch:
        patch.setattr(native, "_retire_framework", unknown)
        with pytest.raises(RuntimeError, match="completion unknown"):
            handle._retire_framework()
    assert not handle.safe_to_release and run_id in registry._uses
    with pytest.raises(RuntimeError, match="in-flight"):
        chip.worker.release_buffer(state.control_buffer)
    state.complete = True
    with pytest.raises(RuntimeError, match="completion unknown"):
        handle._retire_framework()
    assert handle.safe_to_release and run_id not in registry._uses
    chip.worker.release_buffer(state.control_buffer)
    chip.worker.close()
    assert chip.impl.finalized


@pytest.mark.parametrize("transferred", [True], indirect=True)
@pytest.mark.parametrize("released_before_error", [False, True])
def test_framework_host_release_retry_does_not_repeat_device_decrement(transferred, monkeypatch, released_before_error):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    run_id = handle._run_id
    device_releases = []
    chip.worker._chip_source_uses[run_id] = ("source",)
    chip.worker._device_buffer_source = SimpleNamespace(release=device_releases.append)
    registry = chip.worker._chip_import_registry.host_mappings
    release = registry.release

    def fail_release(run):
        if released_before_error:
            release(run)
        raise RuntimeError("Host release interrupted")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(registry, "release", fail_release)
            with pytest.raises(RuntimeError, match="Host release interrupted"):
                handle._retire_framework()
        assert device_releases == [("source",)]
        assert run_id not in chip.worker._chip_source_uses
        assert run_id in chip.worker._chip_call_values and run_id in chip.worker._chip_runs
        assert not handle.safe_to_release and not native.retired
        assert not handle._framework_source_release_unknown
        with pytest.raises(RuntimeError, match="Host release interrupted"):
            handle._retire_framework()
        assert device_releases == [("source",)]
        assert handle.safe_to_release and run_id not in registry._uses
    finally:
        chip.worker._device_buffer_source = None
    chip.worker.release_buffer(state.control_buffer)
    chip.worker.close()
    assert chip.impl.finalized


def test_private_retirement_does_not_call_public_wait_and_releases_call_roots(transferred):
    chip, handle, native, state = transferred
    assert not handle._retire_framework()
    native.submit()
    assert not handle._retire_framework()
    with pytest.raises(RuntimeError, match="publicly observed"):
        _ = handle.done
    with pytest.raises(RuntimeError, match="publicly observed"):
        handle.wait()
    state.complete = True
    assert handle._retire_framework()
    assert handle.safe_to_release and state.transfers == 1
    assert not native.entered_wait.is_set()
    assert handle not in worker_module._native_submission_roots
    assert not chip.worker._chip_runs


def test_source_release_failure_keeps_records_without_replaying_an_unknown_decrement(transferred):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    run_id = handle._run_id
    chip.worker._chip_source_uses[run_id] = ("source",)
    release_calls = []

    def release(identities):
        release_calls.append(identities)
        if len(release_calls) == 1:
            raise RuntimeError("source release refused")

    chip.worker._device_buffer_source = SimpleNamespace(release=release)
    with pytest.raises(RuntimeError, match="source release refused"):
        handle._retire_framework()
    assert native._framework_transferred and not handle.safe_to_release
    assert chip.worker._chip_source_uses[run_id] == ("source",)
    assert run_id in chip.worker._chip_runs
    assert state.transfers == 1
    with pytest.raises(RuntimeError, match="source release refused"):
        handle._retire_framework()
    assert state.transfers == 1 and len(release_calls) == 1
    assert not handle.safe_to_release and run_id in chip.worker._chip_source_uses
    assert handle._framework_source_release_unknown
    # The recording leaf is now settled by fixture teardown, not a product
    # permission to retry this ambiguous source release.
    chip.worker._chip_source_uses.pop(run_id)
    chip.worker._device_buffer_source = None


def test_destroyed_with_cleanup_error_retires_roots_but_preserves_first_error(transferred, monkeypatch):
    _, handle, native, state = transferred
    native.submit()
    state.complete = True
    retire = native._retire_framework

    def fail_after_destroy(wait_for_own_completion, timeout=-1):
        assert retire(wait_for_own_completion, timeout)
        raise RuntimeError("returned cleanup error after destruction")

    monkeypatch.setattr(native, "_retire_framework", fail_after_destroy)
    with pytest.raises(RuntimeError, match="returned cleanup error"):
        handle._retire_framework()
    assert handle.safe_to_release and native.retired
    with pytest.raises(RuntimeError, match="returned cleanup error"):
        handle._retire_framework()
    assert state.transfers == 1


@pytest.mark.parametrize("transferred", [False, True], indirect=True)
def test_actual_two_identity_partial_release_is_never_replayed(transferred):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    run_id = handle._run_id
    chip.worker._chip_source_uses[run_id] = ("first", "missing")
    # Drive the real source method: it decrements the first identity before
    # discovering the second is absent. A fake atomic refusal cannot prove this.
    source = _DeviceBufferSource.__new__(_DeviceBufferSource)
    source._lock = threading.Lock()
    source._pid = os.getpid()
    source._records = {"first": SimpleNamespace(uses=1)}
    chip.worker._device_buffer_source = source
    with pytest.raises(KeyError):
        handle._retire_framework()
    assert source._records["first"].uses == 0
    assert native._framework_transferred and handle._framework_source_release_unknown
    with pytest.raises(KeyError):
        handle._retire_framework()
    with pytest.raises(KeyError):
        handle._wait_framework()
    assert source._records["first"].uses == 0 and state.transfers == 1
    for _ in range(2):
        with pytest.raises(KeyError):
            chip.worker._close_framework()
        assert not chip.worker._close_completion._outcome.cleanup_complete
    assert source._records["first"].uses == 0
    assert not handle.safe_to_release and handle in worker_module._native_submission_roots
    if state.control_buffer is not None:
        assert run_id in chip.worker._chip_import_registry.host_mappings._uses
        with pytest.raises(RuntimeError, match="in-flight"):
            chip.worker.release_buffer(state.control_buffer)
    chip.worker._chip_source_uses.pop(run_id)
    chip.worker._device_buffer_source = None


def test_close_only_waits_for_native_retirement(transferred):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    chip.worker.close()
    assert handle.safe_to_release and native.retired
    assert state.own_waits == 1
    assert not native.entered_wait.is_set()
    assert chip.impl.finalized


def test_private_close_refuses_an_unconfirmed_domain_tail(transferred):
    chip, _, native, state = transferred
    native.submit()
    state.complete = True
    fault = RuntimeError("domain retirement remains unproved")
    confirmed = False

    def retire():
        if not confirmed:
            raise fault

    chip.worker._cleanup_journal.add("domain-retirement", "unconfirmed tail", retire)
    with pytest.raises(RuntimeError) as failure:
        chip.worker._close_framework()
    assert failure.value is fault
    assert chip.impl.finalized and not chip.worker._has_native_tree()
    assert not chip.worker._cleanup_journal.empty
    assert not chip.worker._close_completion._outcome.cleanup_complete
    confirmed = True
    assert chip.worker._close_framework() is None
    assert chip.worker._cleanup_journal.empty
    assert chip.worker._close_completion._outcome.cleanup_complete


def test_private_close_does_not_infer_cleanup_from_an_absent_native_tree():
    worker = worker_module.Worker(worker_module.WorkerSpec(3))
    handle = worker_module.RunHandle(worker, 1, (object(),))
    worker._accepted_run_handles.add(handle)
    worker._publish_abandoned_run(handle, RuntimeError("unknown original run"))
    assert not worker._has_live_resources() and worker._abandoned_run_handles
    try:
        with pytest.raises(RuntimeError, match="cleanup.*unconfirmed"):
            worker._close_framework()
        assert worker._abandoned_run_handles == [handle]
        assert handle._keepalive is not None
        attempt = worker._close_completion
        assert attempt is not None and attempt._outcome is not None
        assert not attempt._outcome.cleanup_complete
    finally:
        # No native run exists in this fixture. This disposal is not proof
        # that an unknown production carrier can be reclaimed by another API.
        worker._abandoned_run_handles.clear()
        handle._keepalive = None


def test_private_close_pins_the_joined_attempt_when_a_real_retry_finishes_first(monkeypatch):
    worker = worker_module.Worker(worker_module.WorkerSpec(3))
    fault = RuntimeError("domain retirement failed")
    entered = threading.Event()
    release = threading.Event()
    joiner_waiting = threading.Event()
    created = []
    nested = []
    results = []
    cleanup_calls = []
    original_attempt = worker_module._CloseAttempt

    def retire():
        cleanup_calls.append(True)
        if len(cleanup_calls) == 1:
            entered.set()
            assert release.wait(5)
            raise fault

    worker._cleanup_journal.add("domain-retirement", "retryable tail", retire)

    class ObservedAttempt(original_attempt):
        def __init__(self):
            super().__init__()
            created.append(self)

        @property
        def done(self):
            done = super().done
            if not done and threading.current_thread().name == "framework-close-joiner":
                joiner_waiting.set()
            return done

        def publish(self, error, incomplete, *, cleanup_complete=False, fallback_error=None):
            outcome = super().publish(
                error,
                incomplete,
                cleanup_complete=cleanup_complete,
                fallback_error=fallback_error,
            )
            if self is created[0] and not nested:
                # The old outcome is committed. A real reentrant retry completes
                # the same owner's journal before the old callers return.
                nested.append(worker._close_framework())
            return outcome

    monkeypatch.setattr(worker_module, "_CloseAttempt", ObservedAttempt)

    def close():
        try:
            results.append(("returned", worker._close_framework()))
        except BaseException as exc:  # noqa: BLE001
            results.append(("raised", exc))

    owner = threading.Thread(target=close, name="framework-close-owner")
    joiner = threading.Thread(target=close, name="framework-close-joiner")
    owner.start()
    try:
        assert entered.wait(5)
        joiner.start()
        assert joiner_waiting.wait(5)
        release.set()
        owner.join(5)
        joiner.join(5)
        assert not owner.is_alive() and not joiner.is_alive()
        assert results == [("raised", fault), ("raised", fault)]
        assert nested == [None] and len(created) == 2
        assert worker._close_completion is created[1]
        assert not created[0]._outcome.cleanup_complete
        assert created[1]._outcome.cleanup_complete
        assert created[0].error is fault and created[1].error is None
        assert worker._close_framework() is None
        worker.close()
    finally:
        release.set()
        owner.join(5)
        if joiner.ident is not None:
            joiner.join(5)


def test_interrupted_framework_election_releases_only_its_own_wait(transferred, monkeypatch):
    _, handle, native, state = transferred
    native.submit()
    state.complete = True
    cv = handle._cv
    interrupt = KeyboardInterrupt("interrupted after election")

    class InterruptedExit:
        def __enter__(self):
            return cv.__enter__()

        def __exit__(self, *exc):
            cv.__exit__(*exc)
            if handle._wait_in_progress:
                raise interrupt

        def notify_all(self):
            cv.notify_all()

    with monkeypatch.context() as patch:
        patch.setattr(handle, "_cv", InterruptedExit())
        try:
            with pytest.raises(KeyboardInterrupt) as failure:
                handle._retire_framework()
            assert failure.value is interrupt
            assert not handle._wait_in_progress
            assert state.transfers == 0
        finally:
            handle._wait_in_progress = False
    assert handle._retire_framework()


def test_interrupted_framework_waiter_does_not_clear_another_election(transferred, monkeypatch):
    _, handle, _, _ = transferred

    def interrupt_wait(_):
        raise KeyboardInterrupt("interrupted before election")

    with monkeypatch.context() as patch:
        patch.setattr(handle._cv, "wait", interrupt_wait)
        handle._wait_in_progress = True
        try:
            with pytest.raises(KeyboardInterrupt, match="before election"):
                handle._wait_framework(timeout=1)
            assert handle._wait_in_progress
        finally:
            handle._wait_in_progress = False


def test_framework_wait_expiry_keeps_ownership_without_querying_the_lane(transferred, monkeypatch):
    chip, handle, native, _ = transferred
    native.submit()
    chip.state.completes = False

    def blocked_recovery_query(_):
        pytest.fail("the predecessor still holds the lane after the wait expires")

    with monkeypatch.context() as patch:
        patch.setattr(type(native), "_owner_recovery_required", property(blocked_recovery_query))
        with pytest.raises(TimeoutError, match="framework submission wait timed out"):
            handle._wait_framework(timeout=0)
    assert not handle.safe_to_release and native.run in chip.live
    chip.state.completes = True
    native.recovery_required = False
    handle._wait_framework(timeout=1)
    assert handle.safe_to_release and not chip.live


def test_framework_wait_expiry_preserves_a_prior_native_error(transferred):
    chip, handle, native, _ = transferred
    native.submit()
    chip.state.error = RuntimeError("native observation failed")
    with pytest.raises(RuntimeError, match="native observation failed"):
        handle._wait_framework(timeout=1)
    chip.state.error = None
    chip.state.completes = False
    with pytest.raises(RuntimeError, match="native observation failed"):
        handle._wait_framework(timeout=0)
    assert not handle.safe_to_release
    chip.state.completes = True
    native.recovery_required = False
    with pytest.raises(RuntimeError, match="native observation failed"):
        handle._wait_framework(timeout=1)
    assert handle.safe_to_release and not chip.live


def test_framework_context_refusal_can_retry_without_caching_run_error(transferred, monkeypatch):
    _, handle, native, state = transferred
    native.submit()
    state.complete = True
    refusal = ExecutionContextRefused("wrong execution context")

    def refuse(*_):
        raise refusal

    with monkeypatch.context() as patch:
        patch.setattr(native, "_retire_framework", refuse)
        with pytest.raises(ExecutionContextRefused) as failure:
            handle._retire_framework()
        assert failure.value is refusal
    assert not handle.safe_to_release
    assert handle._error is None
    assert handle._retire_framework()
    handle._wait_framework()


@pytest.mark.parametrize("failure_stage", ["destroyed", "poll_transient", "poll_persistent"])
def test_close_recovers_framework_carrier_and_retains_first_error(transferred, monkeypatch, failure_stage):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    primary = RuntimeError("framework transfer" if failure_stage == "destroyed" else "framework completion poll")
    retry_error = RuntimeError("later poll error")
    attempts = []
    retire = native._retire_framework
    close_lane = chip.impl._close_chip_run_lane
    allow_recovery = failure_stage != "poll_persistent"

    def retire_with_error(wait_for_own_completion, timeout):
        assert wait_for_own_completion and 0 <= timeout <= worker_module._ROLLBACK_GRACEFUL_TIMEOUT_S
        attempts.append(timeout)
        if len(attempts) == 1:
            if failure_stage == "destroyed":
                assert retire(wait_for_own_completion, timeout)
            raise primary
        if not allow_recovery:
            raise retry_error
        return retire(wait_for_own_completion, timeout)

    def close_poisoned_lane(report_run_error=True):
        close_lane()
        if report_run_error:
            raise primary

    monkeypatch.setattr(native, "_retire_framework", retire_with_error)
    monkeypatch.setattr(chip.impl, "_close_chip_run_lane", close_poisoned_lane)
    if failure_stage == "poll_persistent":
        with pytest.raises(RuntimeError) as failed:
            chip.worker._close_framework()
        assert failed.value is primary
        assert not chip.worker._close_completion._outcome.cleanup_complete
        assert not handle.safe_to_release and handle in worker_module._native_submission_roots
        assert not chip.impl.finalized
        assert len(attempts) == 2 and attempts[1] <= attempts[0]
        allow_recovery = True

    assert chip.worker._close_framework() is primary
    assert chip.worker._close_completion._outcome.cleanup_complete
    assert handle.safe_to_release and native.retired
    assert state.transfers == 1
    assert chip.impl.finalized and not native.entered_wait.is_set()
    assert len(attempts) == {"destroyed": 1, "poll_transient": 2, "poll_persistent": 3}[failure_stage]


@pytest.mark.parametrize("recover_between_attempts", [False, True])
def test_close_retry_preserves_first_error_when_later_ticket_is_already_safe(
    transferred, prepared, monkeypatch, recover_between_attempts
):
    chip, original, native, state = transferred
    later = chip.worker.prepare_submission(chip.callable, caller_stream=123)
    later_native = prepared[1][-1]
    monkeypatch.setattr(later_native, "_framework_claimed", False, raising=False)
    monkeypatch.setattr(
        later_native, "_claim_framework", lambda: setattr(later_native, "_framework_claimed", True), raising=False
    )
    later._claim_framework()
    native.submit()
    later_native.submit()
    native_by_handle = {original: native, later: later_native}
    first, second = chip.worker._accepted_run_handles
    first_error = RuntimeError("first ticket poll failed")
    second_error = RuntimeError("second ticket cleanup returned an error after transfer")
    allow_first = False
    close_lane = chip.impl._close_chip_run_lane

    def close_poisoned_lane(report_run_error=True):
        close_lane()
        if report_run_error:
            raise second_error

    monkeypatch.setattr(chip.impl, "_close_chip_run_lane", close_poisoned_lane)

    def retire_carrier(item):
        item._framework_transferred = True
        chip.live.discard(item.run)
        item.recovery_required = False

    def retire_first(*_):
        if not allow_first:
            raise first_error
        retire_carrier(native_by_handle[first])
        return True

    def retire_second(*_):
        retire_carrier(native_by_handle[second])
        raise second_error

    monkeypatch.setattr(native_by_handle[first], "_retire_framework", retire_first, raising=False)
    monkeypatch.setattr(native_by_handle[second], "_retire_framework", retire_second, raising=False)
    monkeypatch.setattr(later_native, "_framework_transferred", False, raising=False)
    with pytest.raises(RuntimeError) as first_close:
        chip.worker._close_framework()
    assert first_close.value is first_error
    assert not chip.worker._close_completion._outcome.cleanup_complete
    assert not first.safe_to_release and second.safe_to_release

    allow_first = True
    if recover_between_attempts:
        with pytest.raises(RuntimeError) as retired:
            first._retire_framework()
        assert retired.value is first_error and first.safe_to_release
    assert chip.worker._close_framework() is first_error
    assert chip.worker._close_completion._outcome.cleanup_complete
    assert first.safe_to_release and second.safe_to_release
    assert chip.impl.finalized


def test_close_journal_retries_keep_selected_framework_error(transferred, monkeypatch):
    chip, handle, native, state = transferred
    native.submit()
    state.complete = True
    primary = RuntimeError("framework transfer result")
    cleanup_errors = [RuntimeError("first native finalize refusal"), RuntimeError("second native finalize refusal")]
    finalize_calls = 0
    original_retire = native._retire_framework
    original_close_lane = chip.impl._close_chip_run_lane
    original_finalize = chip.impl.finalize

    def retire_with_error(*args):
        assert original_retire(*args)
        raise primary

    def close_poisoned_lane(report_run_error=True):
        original_close_lane()
        if report_run_error:
            raise primary

    def finalize():
        nonlocal finalize_calls
        finalize_calls += 1
        if finalize_calls <= len(cleanup_errors):
            raise cleanup_errors[finalize_calls - 1]
        original_finalize()

    monkeypatch.setattr(native, "_retire_framework", retire_with_error)
    monkeypatch.setattr(chip.impl, "_close_chip_run_lane", close_poisoned_lane)
    monkeypatch.setattr(chip.impl, "finalize", finalize)
    for index, cleanup_error in enumerate(cleanup_errors, start=1):
        with pytest.raises(RuntimeError) as failed:
            chip.worker._close_framework()
        assert failed.value is primary
        assert finalize_calls == index
        assert cleanup_error in chip.worker._cleanup_journal.errors
        assert not chip.worker._close_completion._outcome.cleanup_complete
        assert handle.safe_to_release and not chip.impl.finalized

    assert chip.worker._close_framework() is primary
    assert finalize_calls == 3
    assert chip.impl.finalized and chip.worker._close_completion._outcome.cleanup_complete
    assert state.transfers == 1


@pytest.mark.parametrize("cached_error", [False, True])
def test_mixed_close_rotates_framework_successor_before_failed_predecessor(transferred, monkeypatch, cached_error):
    chip, successor, native, state = transferred
    predecessor = chip.worker.submit(chip.callable, caller_stream=123)
    earlier = chip.runs[-1]
    native.submit()
    now = [0.0]
    visits = []
    retire = native._retire_framework
    wait = earlier.wait
    transfer_error = RuntimeError("framework transfer failed with carrier intact")
    predecessor_error = RuntimeError("device error 507015")

    class SuccessorFirst(set):
        def __iter__(self):
            return (h for h in (successor, predecessor) if h in self)

    def retire_successor(block, timeout):
        if not block:
            raise transfer_error
        visits.append("successor")
        if earlier in chip.live:
            now[0] += timeout
            return False
        state.complete = True
        return retire(block, timeout)

    def fail_predecessor(timeout):
        visits.append("predecessor")
        wait(timeout)
        raise predecessor_error

    monkeypatch.setattr(worker_module, "_monotonic", lambda: now[0])
    monkeypatch.setattr(chip.worker, "_accepted_run_handles", SuccessorFirst(chip.worker._accepted_run_handles))
    monkeypatch.setattr(native, "_retire_framework", retire_successor)
    monkeypatch.setattr(earlier, "wait", fail_predecessor)
    if cached_error:
        with pytest.raises(RuntimeError) as failed:
            successor._retire_framework()
        assert failed.value is transfer_error and not successor.safe_to_release
    with pytest.raises(RuntimeError) as caught:
        chip.worker.close()
    assert caught.value is (transfer_error if cached_error else predecessor_error)
    assert visits == ["successor", "predecessor", "successor"]
    assert successor.safe_to_release and not chip.worker._accepted_run_handles
    assert state.transfers == 1
    assert not chip.live and chip.impl.finalized
