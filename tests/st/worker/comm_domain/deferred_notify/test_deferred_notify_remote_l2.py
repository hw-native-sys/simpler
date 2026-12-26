# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the deferred notification scene across local and remote L2 workers."""

import json
import time

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, GroupTaskArgs, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level
from simpler_setup.hardware import verify_l2_transport
from simpler_setup.torch_interop import make_tensor_arg
from tests.st.worker.comm_domain.deferred_notify import test_deferred_notify as local_scene
from tests.st.worker.comm_domain.failed_notify.test_failed_notify import build_callable as build_fault_callable

_RUNTIME = "tensormap_and_ringbuffer"
_PROFILE = "a3-fabric-v1"


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=local_scene.TestDeferredNotifyDemo._compile_l3_callables)
def test_deferred_notify_local_and_remote_l2(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    capfd,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    worker = _network_worker(st_platform, st_device_ids, st_network1_peer, st_network1_remote_device_ids, network1_mpi)
    try:
        _run_deferred_notify(worker, st_platform)
    finally:
        worker.close()

    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in capfd.readouterr().out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert sorted((report["rank"], report["role"]) for report in reports) == [(0, "L3"), (1, "L2"), (2, "L2")], reports
    assert all(report["cleanup"] == "succeeded" for report in reports), reports
    with capfd.disabled():
        print("Deferred Notify golden matched on both ranks; domain unmap and release completed")
        for report in reports:
            print(json.dumps({"mpi_direct_cleanup": report}))


def _network_worker(platform, device_ids, peer, remote_device_ids, network1_mpi):
    local_host, mpi_python = network1_mpi
    chips = [WorkerSpec(2, device_id=device) for device in device_ids]
    chips.extend(WorkerSpec(2, device_id=device, host=peer.host) for device in remote_device_ids)
    return Worker(
        WorkerSpec(3, host=local_host, children=chips),
        transport="mpi",
        platform=platform,
        runtime=_RUNTIME,
        comm_profile=_PROFILE,
        mpi_python_executable=mpi_python,
        startup_timeout_s=peer.session_timeout_s,
        session_timeout_s=peer.session_timeout_s,
    )


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.manual(["a2a3"])
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("a3_fabric")
@pytest.mark.parametrize("retained", [True, False], ids=["retained", "run"])
def test_deferred_notify_producer_failure(
    st_platform, st_device_ids, tmp_path, monkeypatch, capfd, require_mpi, retained
):
    require_mpi(native=True, default_mpich=True)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime=_RUNTIME,
        transport="mpi",
        session_timeout_s=30,
    )
    _run_deferred_notify_failure(worker, st_platform, tmp_path, monkeypatch, capfd, retained=retained)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.manual
@pytest.mark.direct_mpi
def test_deferred_notify_remote_producer_failure(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    tmp_path,
    monkeypatch,
    capfd,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    worker = _network_worker(st_platform, st_device_ids, st_network1_peer, st_network1_remote_device_ids, network1_mpi)
    _run_deferred_notify_failure(worker, st_platform, tmp_path, monkeypatch, capfd)


def _run_deferred_notify_failure(worker, platform, tmp_path, monkeypatch, capfd, *, retained=True):
    domains = []
    output = [torch.empty(16, dtype=torch.int32).share_memory_() for _ in range(2)]
    handle = worker.register(build_fault_callable(platform, tmp_path))
    config = CallConfig()
    config.enable_chip_swimlane = 0

    def allocate(orch, _args, _config):
        domains.append(
            orch.allocate_domain(
                name="failed-notify",
                members=[0, 1],
                window_size=4096,
                buffers=[CommBufferSpec("signals", "uint32", 32, 128)],
                retain_after_run=retained,
            )
        )

    def exchange(orch, _args, cfg):
        if not retained:
            allocate(orch, _args, cfg)
        domain = domains[0]
        tasks = []
        for rank in range(2):
            orch.copy_to_domain(domain, rank, bytes(128), buffer="signals")
            args = TaskArgs()
            args.add_tensor(make_tensor_arg(worker, output[rank]), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(domain.member(rank).buffers["signals"].tensor((32,), DataType.UINT32))
            args.add_domain_context(domain, rank)
            args.add_scalar(4)
            args.add_scalar(rank)
            tasks.append(args)
        orch.submit_next_level_group(handle, tasks, cfg, workers=[0, 1])

    release_steps = []
    control = worker._global_domain_control  # noqa: SLF001 -- verify actual unmap acknowledgements

    def record_reclamation(node, command, payload, **options):
        if command not in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
            return control(node, command, payload, **options)
        try:
            result = control(node, command, payload, **options)
        except RuntimeError as error:
            release_steps.append((node, command, str(error)))
            raise
        release_steps.append((node, command, None))
        return result

    monkeypatch.setattr(worker, "_global_domain_control", record_reclamation)
    reclamation_unknown = False
    try:
        worker.init()
        verify_l2_transport(worker, None, 2)
        if retained:
            worker.run(worker.register(allocate, kind="orch"))
        started = time.monotonic()
        exchange_entry = worker.register(exchange, kind="orch")
        # CANN can surface an AICPU exception before the kernel status.
        # Require both device diagnostics below even when the Host sees 507018.
        status = "-200302" if platform.endswith("sim") else "(?:-200302|507018)"
        with pytest.raises(RuntimeError, match=rf"finalize_native_run failed with code {status}\b"):
            worker.run(exchange_entry, config=config)
        domain = domains[0]
        elapsed = time.monotonic() - started
        assert domain.released, "failed run did not retire its communication domain"
        reclamation_unknown = not domain.freed
        assert len(release_steps) == (2 if reclamation_unknown else 4), release_steps
        assert {(node, command) for node, command, _ in release_steps[:2]} == {
            (node, ControlName.UNMAP_DOMAIN) for node in (0, 1)
        }
        if reclamation_unknown:
            failures = [message for _, _, message in release_steps if message is not None]
            assert failures and all(
                " control sequence=" in message and ("unconfirmed" in message or "confirmed quiescence" in message)
                for message in failures
            ), failures
        else:
            assert all(error is None for _, _, error in release_steps), release_steps
            assert {(node, command) for node, command, _ in release_steps[2:]} == {
                (node, ControlName.RELEASE_DOMAIN) for node in (0, 1)
            }
    finally:
        try:
            worker.close()
        except RuntimeError:
            if not reclamation_unknown:
                raise
    captured = capfd.readouterr()
    evidence = captured.out + captured.err
    assert "runtime_status=-200302" in evidence and "runtime_status=-400101" in evidence, evidence
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in captured.out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    l2_reports = [report for report in reports if report["role"] == "L2"]
    assert len(l2_reports) == 2 and all(report["command"] == "observed" for report in l2_reports), reports
    assert {report["worker_id"] for report in l2_reports} == {0, 1}, reports
    if reclamation_unknown:
        assert any(report["cleanup"] == "failed" for report in l2_reports), reports
    else:
        assert all(report["cleanup"] == "succeeded" for report in l2_reports), reports
    print(f"Peer cancellation retired the run in {elapsed:.3f}s; domain release confirmed={not reclamation_unknown}")


def _prepare_exchange(worker, scene, chip, *, use_template=False):
    expected = scene.generate_args({})
    # The second exchange must not pass with stale results from the retained window.
    if use_template:
        for rank in range(local_scene.NRANKS):
            getattr(expected, f"partial_{rank}").add_(local_scene.NRANKS)
    scene.compute_golden(expected, {})
    result = torch.full_like(expected.result_1, -77).share_memory_()
    task = TaskArgs()
    task.add_tensor(make_tensor_arg(worker, expected.partial_0.share_memory_()))
    task.add_tensor(make_tensor_arg(worker, expected.partial_1.share_memory_()))
    task.add_tensor(make_tensor_arg(worker, result), TensorArgType.OUTPUT_EXISTING)
    task.add_handle(chip)
    task.add_scalar(int(use_template))
    return task, result, expected


def _allocate_domain(orch):
    elements = local_scene.N
    nbytes = elements * local_scene.DTYPE_NBYTES
    buffers = [CommBufferSpec(name, "float32", elements, nbytes) for name in ("partial", "mailbox", "result")]
    buffers.append(CommBufferSpec("notify_counter", "int32", 1, 64))
    return orch.allocate_domain(
        name="deferred-notify",
        members=[0, 1],
        window_size=3 * nbytes + 64,
        buffers=buffers,
        retain_after_run=True,
    )


def _submit_exchange(orch, task, cfg, domain):
    use_template = task.scalar(0)
    with orch.host_view(task.tensor(1)) as partial:
        orch.copy_to_domain(domain, 1, bytes(partial), buffer="partial")
    tasks = []
    for rank in range(local_scene.NRANKS):
        orch.copy_to_domain(domain, rank, bytes(64), buffer="notify_counter")
        buffers = domain.member(rank).buffers
        args = TaskArgs()
        args.add_tensor(task.tensor(0) if rank == 0 else buffers["partial"].tensor((local_scene.N,), DataType.FLOAT32))
        args.add_tensor(buffers["mailbox"].tensor((local_scene.N,), DataType.FLOAT32), TensorArgType.INOUT)
        result = buffers["result"].tensor((local_scene.N,), DataType.FLOAT32) if rank == 0 else task.tensor(2)
        args.add_tensor(result, TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(buffers["notify_counter"].tensor((1,), DataType.INT32))
        if not use_template:
            args.add_domain_context(domain, rank)
        tasks.append(args)
    if use_template:
        template = GroupTaskArgs()
        for index in range(tasks[0].tensor_count()):
            template.add_tensor([args.tensor(index) for args in reversed(tasks)], tasks[0].tag(index))
        template.add_domain_context(domain)
        orch.submit_next_level_group(task.handle(0), template, cfg, workers=[1, 0])
    else:
        orch.submit_next_level_group(task.handle(0), tasks, cfg, workers=[0, 1])


def _verify_domain(orch, domain, expected):
    data = orch.copy_from_domain(domain, 0, local_scene.N * local_scene.DTYPE_NBYTES, buffer="result")
    device_result = torch.frombuffer(bytearray(data), dtype=torch.float32)
    scene = local_scene.TestDeferredNotifyDemo
    torch.testing.assert_close(device_result, expected, rtol=scene.RTOL, atol=scene.ATOL)


def _run_deferred_notify(worker, platform):
    scene = local_scene.TestDeferredNotifyDemo()
    chip = worker.register(scene._compile_l3_callables(platform)["deferred_notify"])  # noqa: SLF001
    worker.init()
    task, result, expected = _prepare_exchange(worker, scene, chip)
    worker.run(worker.register(lambda orch, *_: _allocate_domain(orch), kind="orch"))
    domain = worker.live_domains["deferred-notify"]
    try:
        exchange = worker.register(lambda orch, args, cfg: _submit_exchange(orch, args, cfg, domain), kind="orch")
        worker.run(exchange, task)
        worker.run(worker.register(lambda orch, *_: _verify_domain(orch, domain, expected.result_0), kind="orch"))
        torch.testing.assert_close(result, expected.result_1, rtol=scene.RTOL, atol=scene.ATOL)
    finally:
        domain.release()
        assert domain.freed


def _nested_exchange(orch, args, cfg):
    domain = orch.get_domain("deferred-notify") if args.scalar(0) else _allocate_domain(orch)
    _submit_exchange(orch, args, cfg, domain)


def _nested_verify(orch, args, _cfg):
    domain = orch.get_domain("deferred-notify")
    with orch.host_view(args.tensor(0)) as golden:
        _verify_domain(orch, domain, torch.frombuffer(bytearray(golden), dtype=torch.float32))
    if args.scalar(0):
        orch.release_domain(domain)
        assert domain.released


def _run_nested_deferred_notify(platform, host, chips, capfd, python_executable=None):
    stage = WorkerSpec(3, name="stage", children=chips)
    spec = WorkerSpec(4, host=host, children=[stage])
    scene = local_scene.TestDeferredNotifyDemo()
    kernel = scene._compile_l3_callables(platform)["deferred_notify"]  # noqa: SLF001
    with Worker(
        spec,
        platform=platform,
        runtime=_RUNTIME,
        transport="mpi",
        mpi_python_executable=python_executable,
    ) as worker:
        chip = worker.register(kernel)

        def register_stage(fn):
            target = worker.child("stage").register(fn, kind="orch")

            def submit(orch, task, config):
                orch.submit_next_level(target, task, config, worker=orch.topology["stage"])

            return worker.register(submit, kind="orch")

        exchange = register_stage(_nested_exchange)
        verify = register_stage(_nested_verify)
        worker.init()
        for use_template in (False, True):
            task, result, expected = _prepare_exchange(worker, scene, chip, use_template=use_template)
            worker.run(exchange, task)
            torch.testing.assert_close(result, expected.result_1, rtol=scene.RTOL, atol=scene.ATOL)

            check = TaskArgs()
            check.add_tensor(make_tensor_arg(worker, expected.result_0.share_memory_()))
            check.add_scalar(int(use_template))
            worker.run(verify, check)

    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in capfd.readouterr().out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert sorted((r["rank"], r["role"], r["cleanup"]) for r in reports) == [
        (0, "L4", "succeeded"),
        (1, "L3", "succeeded"),
        (2, "L2", "succeeded"),
        (3, "L2", "succeeded"),
    ]


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("a3_fabric")
def test_nested_deferred_notify(st_platform, st_device_ids, capfd, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_nested_deferred_notify(st_platform, "127.0.0.1", [WorkerSpec(2, device_id=d) for d in st_device_ids], capfd)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=local_scene.TestDeferredNotifyDemo._compile_l3_callables)
def test_nested_deferred_notify_remote(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    capfd,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    host, python = network1_mpi
    chips = [WorkerSpec(2, device_id=d) for d in st_device_ids]
    chips.extend(WorkerSpec(2, device_id=d, host=st_network1_peer.host) for d in st_network1_remote_device_ids)
    _run_nested_deferred_notify(st_platform, host, chips, capfd, python)
