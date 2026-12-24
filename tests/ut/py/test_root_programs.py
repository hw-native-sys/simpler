# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root programs execute only in the scope of their live registration."""

from functools import partial

import pytest
from simpler import Worker, WorkerSpec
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


@pytest.mark.parametrize(
    "callback",
    [_coroutine, _async_generator, _generator, _AsyncCallable(), partial(_AsyncCallable())],
)
def test_python_registration_rejects_non_synchronous_callbacks(callback):
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(stage, transport="mailbox") as root:
        for kind in ("orch", "sub"):
            with pytest.raises(TypeError, match="synchronous"):
                root.register(callback, kind=kind)


def test_imported_orchestration_rejects_a_generator():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as root:
        with pytest.raises(TypeError, match="synchronous"):
            root.register(f"{__name__}:_generator", kind="orch")


def test_synchronous_callable_instance_runs_as_root():
    class Entry:
        def __init__(self):
            self.calls = []

        def __call__(self, orch, args, config):
            self.calls.append(args)

    callback = Entry()
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(stage, transport="mailbox") as root:
        entry = root.register(partial(callback), kind="orch")
        root.init()
        args = TaskArgs()
        root.run(entry, args)
        assert callback.calls == [args]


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


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_same_orchestration_runs_on_root_and_child(transport, require_mpi, tmp_path):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    results = tmp_path / "stage-results"
    results.touch()

    def report(args):
        with results.open("a") as output:
            output.write(f"{args.scalar(0)}\n")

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
        with pytest.raises(RuntimeError, match="synchronous"):
            child.register(f"{__name__}:_async_generator", kind="orch")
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
