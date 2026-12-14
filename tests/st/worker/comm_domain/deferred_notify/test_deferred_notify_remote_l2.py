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
import os
import platform as host_platform
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.remote_l3_protocol import ControlName
from simpler.remote_l3_session import get_inner_handle
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable, Worker

from simpler_setup import SceneTestLevel, scene_level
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
        _run_deferred_notify(worker, list(range(local_scene.NRANKS)), st_platform)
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
    remote_host = peer.endpoint.rsplit(":", 1)[0]
    return Worker(
        level=3,
        controller_host=local_host,
        platform=platform,
        runtime=_RUNTIME,
        comm_profile=_PROFILE,
        device_ids=[*device_ids, *remote_device_ids],
        device_ips=[None] * len(device_ids) + [remote_host] * len(remote_device_ids),
        mpi_python_executable=mpi_python,
        startup_timeout_s=peer.session_timeout_s,
        remote_session_timeout_s=peer.session_timeout_s,
    )


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.manual(["a2a3"])
@pytest.mark.direct_mpi
def test_deferred_notify_producer_failure(st_platform, st_device_ids, tmp_path, monkeypatch, capfd, require_mpi):
    require_mpi(native=True, default_mpich=True)
    worker = Worker(
        level=3,
        platform=st_platform,
        runtime=_RUNTIME,
        device_ids=st_device_ids,
        remote_session_timeout_s=30,
    )
    _run_deferred_notify_failure(worker, st_platform, tmp_path, monkeypatch, capfd)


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


def _run_deferred_notify_failure(worker, platform, tmp_path, monkeypatch, capfd):
    domains = []
    output = [torch.full((16,), 0x55555555, dtype=torch.int32).share_memory_() for _ in range(2)]
    handle = worker.register(build_fault_callable(platform, tmp_path))
    config = CallConfig()
    config.aicpu_thread_num = 3
    config.enable_chip_swimlane = 0

    def allocate(orch, _args, _config):
        domains.append(
            orch.allocate_domain(
                name="failed-notify",
                members=[0, 1],
                window_size=4096,
                buffers=[CommBufferSpec("signals", "uint32", 32, 128)],
                retain_after_run=True,
            )
        )

    def exchange(orch, _args, cfg):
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
            release_steps.append((command, str(error)))
            raise
        release_steps.append((command, None))
        return result

    monkeypatch.setattr(worker, "_global_domain_control", record_reclamation)
    reclamation_unknown = False
    try:
        worker.init()
        worker.run(allocate)
        domain = domains[0]
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="finalize_native_run failed with code -106"):
            with domain.request():
                worker.run(exchange, config=config)
        elapsed = time.monotonic() - started
        assert all(torch.all(tensor == 0x55555555) for tensor in output)
        assert domain.released, "failed run did not retire its communication domain"
        reclamation_unknown = not domain.freed
        if reclamation_unknown:
            assert [command for command, _ in release_steps] == [ControlName.UNMAP_DOMAIN] * 2, release_steps
            failures = [message for _, message in release_steps if message is not None]
            assert failures and all(
                " control sequence=" in message and ("unconfirmed" in message or "confirmed quiescence" in message)
                for message in failures
            ), failures
        else:
            assert release_steps == [(ControlName.UNMAP_DOMAIN, None)] * 2 + [(ControlName.RELEASE_DOMAIN, None)] * 2
    finally:
        try:
            worker.close()
        except RuntimeError:
            if not reclamation_unknown:
                raise
    captured = capfd.readouterr()
    assert "runtime_status=-108" in captured.out + captured.err, captured.out + captured.err
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in captured.out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    l2_reports = [report for report in reports if report["role"] == "L2"]
    assert len(l2_reports) == 2 and all(report["command"] == "observed" for report in l2_reports), reports
    if reclamation_unknown:
        assert any(report["cleanup"] == "failed" for report in l2_reports), reports
    print(f"Peer cancellation retired the run in {elapsed:.3f}s; domain release confirmed={not reclamation_unknown}")


def _run_deferred_notify(worker, targets, platform):
    scene = local_scene.TestDeferredNotifyDemo()
    chip = scene._compile_l3_callables(platform)["deferred_notify"]  # noqa: SLF001
    handle = worker.register(chip)
    worker.init()
    with _deferred_notify_request(worker, targets, handle) as exchange:
        worker.run(exchange)


@contextmanager
def _deferred_notify_request(worker, targets, handle):
    scene = local_scene.TestDeferredNotifyDemo()
    expected = scene.generate_args({})
    scene.compute_golden(expected, {})
    elements = local_scene.N
    nbytes = elements * local_scene.DTYPE_NBYTES
    buffers = [CommBufferSpec(name, "float32", elements, nbytes) for name in ("partial", "mailbox", "result")]
    buffers.append(CommBufferSpec("notify_counter", "int32", 1, 64))
    host_partial = expected.partial_0.share_memory_()
    host_result = torch.full_like(expected.result_1, -77).share_memory_()

    def allocate(orch, _args, _cfg):
        domains.append(
            orch.allocate_domain(
                name="deferred-notify",
                members=targets,
                window_size=3 * nbytes + 64,
                buffers=buffers,
                retain_after_run=True,
            )
        )

    def exchange(orch, _args, cfg):
        tasks = []
        for rank in range(local_scene.NRANKS):
            orch.copy_to_domain(domain, rank, bytes(64), buffer="notify_counter")
            member = domain.member(rank)
            args = TaskArgs()
            if rank == 0:
                args.add_tensor(make_tensor_arg(worker, host_partial))
            else:
                partial = getattr(expected, f"partial_{rank}").numpy().tobytes()
                orch.copy_to_domain(domain, rank, partial, buffer="partial")
                args.add_tensor(member.buffers["partial"].tensor((elements,), DataType.FLOAT32))
            args.add_tensor(member.buffers["mailbox"].tensor((elements,), DataType.FLOAT32), TensorArgType.INOUT)
            if rank == 0:
                args.add_tensor(
                    member.buffers["result"].tensor((elements,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING
                )
            else:
                # The CHIP signature drives Host writeback even with the default dependency tag.
                args.add_tensor(make_tensor_arg(worker, host_result))
            args.add_tensor(member.buffers["notify_counter"].tensor((1,), DataType.INT32))
            args.add_domain_context(domain, rank)
            tasks.append(args)
        orch.submit_next_level_group(handle, tasks, cfg, workers=targets)

    def verify(orch, _args, _cfg):
        data = orch.copy_from_domain(domain, 0, nbytes, buffer="result")
        device_result = torch.frombuffer(bytearray(data), dtype=torch.float32)
        torch.testing.assert_close(device_result, expected.result_0, rtol=scene.RTOL, atol=scene.ATOL)
        torch.testing.assert_close(host_result, expected.result_1, rtol=scene.RTOL, atol=scene.ATOL)

    domains = []
    worker.run(allocate)
    domain = domains[0]
    try:
        with domain.request():
            yield exchange
            worker.run(verify)
    finally:
        domain.release()
    assert domain.freed


# The nested L3 command loop owns its hook and runs one request at a time.
_nested_exchange = None


class _NestedDeferredNotify:
    def __init__(self, worker):
        self.worker = worker

    @contextmanager
    def task_scope(self, args):
        global _nested_exchange  # noqa: PLW0603 -- scoped bridge to the importable dispatcher
        digest = b"".join(int(args.scalar(i)).to_bytes(8, "little") for i in range(4))
        handle = get_inner_handle(digest.hex())
        with _deferred_notify_request(self.worker, [0, 1], handle) as exchange:
            _nested_exchange = exchange
            try:
                yield
            finally:
                _nested_exchange = None

    def close(self):
        assert _nested_exchange is None


def _nested_hook(context):
    return _NestedDeferredNotify(context.inner_worker)


def _nested_orchestration(orch, args, config):
    assert _nested_exchange is not None
    _nested_exchange(orch, args, config)


def _nested_controller(context):
    (l3,) = context.topology.children_of(0)
    assert len(context.topology.children_of(l3.rank)) == 2
    worker = context.create_worker()
    scene = local_scene.TestDeferredNotifyDemo()
    chip = worker.register(scene._compile_l3_callables(l3.platform)["deferred_notify"])  # noqa: SLF001
    dispatcher = worker.register(RemoteCallable(f"{__name__}:_nested_orchestration"), workers=[0])
    args = TaskArgs()
    digest = bytes(chip.digest)
    for index in range(0, len(digest), 8):
        args.add_scalar(int.from_bytes(digest[index : index + 8], "little"))
    worker.init()

    def submit(orch, task, config):
        orch.submit_next_level(dispatcher, task, config, worker=0)

    worker.run(submit, args)


def _run_nested_deferred_notify(tmp_path, platform, host, devices, device_ips=None, python_executable=None):
    topology = tmp_path / "nested-deferred-notify.json"
    topology.write_text(
        json.dumps(
            {
                "controller_host": host,
                "executor_ranks": [
                    {
                        "rank": 1,
                        "worker_id": 0,
                        "host": host,
                        "platform": platform,
                        "runtime": _RUNTIME,
                        "comm_profile": "sim" if platform.endswith("sim") else _PROFILE,
                        "device_ids": list(devices),
                        "device_ips": device_ips,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reports = {}
    assert (
        run_supervisor(
            str(topology),
            f"{__name__}:_nested_controller",
            launcher_family="mpich",
            python_executable=python_executable,
            startup_by_rank={1: {"startup_hook": NodeStartupHook(f"{__name__}:_nested_hook").to_manifest()}},
            cleanup_reports=reports,
        )
        == 0
    )
    assert [(rank, reports[rank].role, reports[rank].cleanup) for rank in sorted(reports)] == [
        (0, "L4", "succeeded"),
        (1, "L3", "succeeded"),
        (2, "L2", "succeeded"),
        (3, "L2", "succeeded"),
    ]


# Fabric V2 coverage on the mixed pool requires an A3 allocation.
_A2_NESTED_FABRIC_SKIP = "Nested Deferred Notify requires A3 Fabric on both allocated devices"

_DEVICE_SOC_PROBE = """
import ctypes
import json
import sys

acl = ctypes.CDLL("libascendcl.so")
acl.aclInit.argtypes = [ctypes.c_char_p]
acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
acl.aclrtGetSocName.restype = ctypes.c_char_p

def check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with code {code}")

check(acl.aclInit(None), "aclInit")
device = int(sys.argv[1])
try:
    check(acl.aclrtSetDevice(device), f"aclrtSetDevice({device})")
    try:
        soc = acl.aclrtGetSocName()
        if not soc:
            raise RuntimeError(f"aclrtGetSocName returned no model for device {device}")
    finally:
        check(acl.aclrtResetDevice(device), f"aclrtResetDevice({device})")
finally:
    check(acl.aclFinalize(), "aclFinalize")
print(json.dumps(soc.decode()))
"""


def _check_nested_fabric_host(device):
    # CI allocates two same-model devices on one host. ACL caches the SoC
    # process-wide, so bind one allocated device and query the host once.
    result = subprocess.run(
        [sys.executable, "-c", _DEVICE_SOC_PROBE, str(device)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        pytest.fail(f"SoC probe failed on allocated device {device}: {result.stderr}")
    try:
        model = json.loads(result.stdout)
    except ValueError:
        pytest.fail(f"Invalid SoC probe output on allocated device {device}: {result.stdout!r}")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", model):
        pytest.fail(f"Invalid SoC model on allocated device {device}: {model!r}")

    cann_root = os.environ.get("ASCEND_HOME_PATH")
    if not cann_root:
        pytest.fail("ASCEND_HOME_PATH is required to resolve the SoC platform configuration")
    arch_dirs = (
        ("x86_64-linux", "aarch64-linux") if host_platform.machine() == "x86_64" else ("aarch64-linux", "x86_64-linux")
    )
    for arch_dir in arch_dirs:
        config = Path(cann_root) / arch_dir / "data" / "platform_config" / f"{model}.ini"
        if config.is_file():
            break
    else:
        pytest.fail(f"No CANN platform configuration for SoC {model!r} under {cann_root}")
    families = []
    for line in config.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "Short_SoC_version":
            families.append(value.strip())
    if families == ["Ascend910B"]:
        pytest.skip(_A2_NESTED_FABRIC_SKIP)
    if families != ["Ascend910_93"]:
        pytest.fail(f"Unrecognized Short_SoC_version in {config}: {families!r}")


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.coverage_skip(reason=_A2_NESTED_FABRIC_SKIP, platforms=["a2a3"])
def test_nested_deferred_notify(st_platform, st_device_ids, tmp_path, require_mpi):
    require_mpi(native=True, default_mpich=True)
    if st_platform == "a2a3":
        _check_nested_fabric_host(st_device_ids[0])
    _run_nested_deferred_notify(tmp_path, st_platform, "127.0.0.1", st_device_ids)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
def test_nested_deferred_notify_remote(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    tmp_path,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    host, python = network1_mpi
    peer = st_network1_peer.endpoint.rsplit(":", 1)[0]
    _run_nested_deferred_notify(
        tmp_path, st_platform, host, [*st_device_ids, *st_network1_remote_device_ids], [None, peer], python
    )
