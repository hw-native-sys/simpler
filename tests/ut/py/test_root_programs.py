# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root programs execute only in the scope of their live registration."""

import multiprocessing
from functools import partial

import pytest
from simpler import Worker, WorkerSpec, trace
from simpler.task_interface import TaskArgs


def _request(value, *programs):
    args = TaskArgs()
    args.add_scalar(value)
    for program in programs:
        args.add_handle(program)
    return args


def _stage(orch, args, config):
    value = args.scalar(0)
    if orch.topology.level == 4:
        orch.submit_next_level(args.handle(0), _request(value, args.handle(1)), config, worker=0)
        return
    if value == 0:
        raise ValueError("stage input must be nonzero")
    orch.submit_sub(args.handle(0), _request(value + 1))


async def _coroutine(*args):
    pass


async def _async_generator(*args):
    yield args


def _generator(*args):
    yield args


class _AsyncCallable:
    async def __call__(self, *args):
        pass


class _AsyncPartial(partial):
    async def __call__(self, *args):
        pass


class _CallbackDescriptor:
    def __init__(self, fn):
        self.__wrapped__ = fn

    def __get__(self, instance, owner=None):
        return self if instance is None else partial(self, instance)

    def __call__(self, *args):
        return self.__wrapped__(*args)


@pytest.mark.parametrize("call", [_coroutine, _generator, _async_generator])
@pytest.mark.parametrize("kind", ["orch", "sub"])
def test_registration_checks_descriptor_call(call, kind):
    class Descriptor(_CallbackDescriptor):
        __call__ = call

    callback = Descriptor(lambda *args: None)
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as root:
        for target in (callback, partial(callback)):
            with pytest.raises(TypeError, match="synchronous"):
                root.register(target, kind=kind)


def _nested_partial():
    inner = partial(_AsyncCallable())
    inner.label = "dispatch"  # An instance attribute prevents partial from flattening the pair.
    return partial(inner)


@trace.span("stage")
def _traced_generator(*args):
    yield args


@pytest.mark.parametrize(
    "callback",
    [
        _coroutine,
        _async_generator,
        _generator,
        _AsyncCallable(),
        partial(_AsyncCallable()),
        _AsyncPartial(_stage),
        _nested_partial(),
        _traced_generator,
        trace.span("async")(_async_generator),
    ],
)
def test_python_registration_rejects_non_synchronous_callbacks(callback):
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(stage, transport="mailbox") as root:
        for kind in ("orch", "sub"):
            with pytest.raises(TypeError, match="synchronous"):
                root.register(callback, kind=kind)


@pytest.mark.parametrize("name", ["_generator", "_traced_generator"])
def test_imported_orchestration_rejects_a_generator(name):
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as root:
        with pytest.raises(TypeError, match="synchronous"):
            root.register(f"{__name__}:{name}", kind="orch")


def test_synchronous_callable_instance_runs_as_root():
    class Entry:
        def __init__(self):
            self.calls = []

        @trace.span("sync")
        def __call__(self, orch, args, config):
            self.calls.append(args)
            return 42

    callback = Entry()
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(stage, transport="mailbox") as root:
        entry = root.register(partial(callback), kind="orch")
        root.init()
        args = TaskArgs()
        root.run(entry, args)
        assert callback.calls == [args]


class _Awaitable:
    def __await__(self):
        yield


@pytest.mark.parametrize("factory", [_coroutine, _generator, _async_generator, _Awaitable])
def test_root_rejects_a_delayed_result_from_a_sync_function(factory):
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(stage, transport="mailbox") as root:
        entry = root.register(lambda *args: factory(), kind="orch")
        root.init()
        with pytest.raises(TypeError, match="synchronous"):
            root.run(entry)


def _delayed_stage(orch, args, config):
    return _async_generator(orch, args, config)


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_child_callbacks_propagate_a_delayed_result_as_failure(transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport=transport) as root:
        entry = root.register(_stage, kind="orch")
        child = root.child("stage")
        dispatch = child.register(_stage, kind="orch")
        delayed = child.register(_delayed_stage, kind="orch")
        cpu = child.register(lambda args: _generator(args), kind="sub")
        root.init()
        with pytest.raises(RuntimeError, match="orchestration callback must be synchronous"):
            root.run(entry, _request(41, delayed, cpu))
        with pytest.raises(RuntimeError, match="SubWorker callback must be synchronous"):
            root.run(entry, _request(41, dispatch, cpu))


def test_root_entry_owns_the_graph_until_retirement():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    calls = []
    with Worker(spec, transport="mailbox") as root, Worker(spec, transport="mailbox") as other:

        def graph(orch, args, config):
            calls.append(args)
            if args is None:
                raise LookupError("missing input")

        entry = root.register(graph, kind="orch")
        other_entry = other.register(graph, kind="orch")
        cpu = root.register(lambda args: None, kind="sub")
        root.init()
        args = TaskArgs()
        run = root.submit(entry, args)
        try:
            with pytest.raises(RuntimeError, match="unretired"):
                root.unregister(entry)
        finally:
            run.wait()
        with pytest.raises(LookupError, match="missing input"):
            root.run(entry)
        root.unregister(entry)
        with pytest.raises(KeyError, match="not live"):
            root.submit(entry, args)
        with pytest.raises(KeyError, match="does not belong"):
            root.run(other_entry, args)
        with pytest.raises(TypeError, match="root"):
            root.run(cpu, args)
        with pytest.raises(TypeError, match="CallableHandle"):
            root.submit(graph, args)
        assert calls == [args, None]


@trace.span("report")
def _report(results, args):
    with results.open("a") as output:
        output.write(f"{args.scalar(0)}\n")
    return 42


def test_synchronous_descriptors_run_as_root_and_subworker(tmp_path):
    results = tmp_path / "descriptor-results"
    dispatch = _CallbackDescriptor(_stage)
    report = _CallbackDescriptor(partial(_report, results))
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as root:
        root.init()
        for orch, sub in ((dispatch, report), (partial(dispatch), partial(report))):
            entry = root.register(orch, kind="orch")
            cpu = root.register(sub, kind="sub")
            root.run(entry, _request(41, cpu))
    assert results.read_text().splitlines() == ["42", "42"]


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_same_orchestration_runs_on_root_and_child(transport, require_mpi, tmp_path):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    results = tmp_path / "stage-results"
    results.touch()

    report = partial(_report, results)

    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub")])
    with Worker(stage, platform="a2a3sim", transport=transport) as root:
        root.init()
        entry = root.register(_stage, kind="orch")
        cpu = root.register(report, kind="sub")
        root.run(entry, _request(41, cpu))
        assert results.read_text().splitlines() == ["42"]
        with pytest.raises(ValueError, match="stage input must be nonzero"):
            root.run(entry, _request(0, cpu))

    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport=transport) as root:
        child = root.child("stage")
        calls = []

        def record(orch, args, config):
            calls.append(args.scalar(0))

        with pytest.raises(ValueError, match="importable"):
            child.register(record, kind="orch")
        with pytest.raises(ValueError, match="importable"):
            root.register(record, children=[root.topology, child])
        with pytest.raises(ValueError, match="importable"):
            root.register("__main__:record", kind="orch", level=3)
        with pytest.raises(TypeError, match="synchronous"):
            child.register(_coroutine, kind="orch")
        nested = child.register(_stage, kind="orch")
        cpu = child.register(report, kind="sub")
        both = root.register(f"{__name__}:_stage", children=[root.topology, child])
        assert nested.kind == both.kind == "PYTHON_IMPORT"
        assert nested.digest == both.digest
        root.init()
        for name in ("_async_generator", "_traced_generator"):
            with pytest.raises(RuntimeError, match="synchronous"):
                child.register(f"{__name__}:{name}", kind="orch")
        with pytest.raises(TypeError, match="root"):
            root.run(nested, TaskArgs())
        child.unregister(nested)
        root.submit(both, _request(41, both, cpu)).wait()
        assert results.read_text().splitlines() == ["42", "42"]
        root.run(root.register(record, kind="orch"), _request(1))
        assert calls == [1]
        failed = root.submit(both, _request(0, both, cpu))
        with pytest.raises(RuntimeError, match="stage input must be nonzero"):
            failed.wait()


def test_fork_does_not_transfer_registration_authority():
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage]), transport="mailbox") as root:
        child = root.child("stage")
        entry = child.register(_stage, kind="orch")

        def check_inherited_reference():
            with pytest.raises(RuntimeError, match="application root"):
                root.submit(entry)
            with pytest.raises(RuntimeError, match="application root"):
                child.unregister(entry)
            with pytest.raises(RuntimeError, match="application root"):
                child.register(_stage, kind="orch")

        process = multiprocessing.get_context("fork").Process(target=check_inherited_reference)
        process.start()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
            pytest.fail("inherited Worker operation blocked in the child process")
        assert process.exitcode == 0
        child.unregister(entry)
