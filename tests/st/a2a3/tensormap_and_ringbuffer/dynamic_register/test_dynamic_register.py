#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""End-to-end ST for post-start Worker.register(ChipCallable) at L3.

The MPI cases exercise publication to running ranks, execution of the resulting
handles, and unregister/re-register behavior. The mixed CPU/CHIP capacity case
still covers the local registry and its capacity limit.
"""

import os
import sys
from contextlib import ExitStack

import pytest
import torch
from _task_interface import MAX_REGISTERED_CALLABLE_IDS  # pyright: ignore[reportMissingImports]
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable
from simpler.worker import Worker

from simpler_setup import TaskArgsBuilder, TensorArg
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.scene_test import _build_l3_task_args, _RehostedTaskArgs

_RUNTIME = "tensormap_and_ringbuffer"
_HERE = os.path.dirname(os.path.abspath(__file__))
_KERNELS = os.path.join(
    _HERE,
    "..",
    "..",
    "..",
    "..",
    "..",
    "examples",
    "a2a3",
    "tensormap_and_ringbuffer",
    "vector_example",
    "kernels",
)
_ORCH_SRC = os.path.join(_KERNELS, "orchestration", "example_orchestration.cpp")
_AIV_ADD = os.path.join(_KERNELS, "aiv", "kernel_add.cpp")
_AIV_ADD_SCALAR = os.path.join(_KERNELS, "aiv", "kernel_add_scalar.cpp")
_AIV_MUL = os.path.join(_KERNELS, "aiv", "kernel_mul.cpp")

_ORCH_SIG = [D.IN, D.IN, D.OUT]


def _build_vector_callable(platform: str, *, extra_unused_child: bool = False) -> ChipCallable:
    """Compile the vector_example orchestration + 3 AIV kernels.

    Mirrors how scene_test.compile_chip_callable_spec assembles
    a ChipCallable, but inline so the test can call register_callable() on it both
    before and after init().
    """
    from simpler.task_interface import CoreCallable  # noqa: PLC0415

    from simpler_setup.elf_parser import extract_text_section  # noqa: PLC0415
    from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

    kc = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    inc_dirs = kc.get_orchestration_include_dirs(_RUNTIME)

    orch_bytes = kc.compile_orchestration(runtime_name=_RUNTIME, source_path=_ORCH_SRC)

    def _aiv(path: str) -> bytes:
        raw = kc.compile_incore(path, core_type="aiv", pto_isa_root=pto_isa_root, extra_include_dirs=inc_dirs)
        return raw if platform.endswith("sim") else extract_text_section(raw)

    add = CoreCallable.build(signature=[D.IN, D.IN, D.OUT], binary=_aiv(_AIV_ADD))
    add_scalar = CoreCallable.build(signature=[D.IN, D.OUT], binary=_aiv(_AIV_ADD_SCALAR))
    mul = CoreCallable.build(signature=[D.IN, D.IN, D.OUT], binary=_aiv(_AIV_MUL))

    children = [(0, add), (1, add_scalar), (2, mul)]
    if extra_unused_child:
        children.append((99, add))

    return ChipCallable.build(
        signature=_ORCH_SIG,
        func_name="aicpu_orchestration_entry",
        binary=orch_bytes,
        children=children,
    )


def _unique_py_callable(index: int):
    def fn(args, _index=index):
        return _index

    return fn


def _make_args(a: float, b: float, *, shared=False) -> TaskArgsBuilder:
    size = 128 * 128
    tensors = [torch.full((size,), value, dtype=torch.float32) for value in (a, b, 0.0)]
    if shared:
        for tensor in tensors:
            tensor.share_memory_()
    return TaskArgsBuilder(*(TensorArg(name, tensor) for name, tensor in zip(("a", "b", "f"), tensors)))


def _golden(a: float, b: float) -> float:
    # Matches the orchestration: f = (a+b+1) * (a+b+2) + (a+b)
    s = a + b
    return (s + 1) * (s + 2) + s


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    "transport",
    [pytest.param(None, marks=pytest.mark.direct_mpi)] if sys.platform == "linux" else ["mailbox"],
)
def test_prepare_new_identity_after_start_then_run(st_platform, st_device_ids, require_mpi, transport):
    """Happy path: prepare one identity pre-start and another post-start.

    Proves the post-start control path delivers a usable handle for a
    previously unseen hashid. Both identities execute equivalent kernels and
    must produce numerically identical outputs.
    """
    if transport is None:
        require_mpi(native=True, default_mpich=True)
    chip_callable = _build_vector_callable(st_platform)
    post_callable = _build_vector_callable(st_platform, extra_unused_child=True)

    worker = Worker(
        level=3,
        l2_transport=transport,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    with worker, ExitStack() as buffers:
        pre_handle = worker.register(chip_callable)
        worker.init()

        a, b = 2.0, 3.0
        expected = _golden(a, b)
        args_pre = _make_args(a, b)
        args_post = _make_args(a, b)
        buffers.callback(_RehostedTaskArgs(worker, args_pre).release)
        buffers.callback(_RehostedTaskArgs(worker, args_post).release)
        chip_args_pre, output_names_pre = _build_l3_task_args(args_pre, _ORCH_SIG)
        chip_args_post, output_names_post = _build_l3_task_args(args_post, _ORCH_SIG)
        assert output_names_pre == ["f"] and output_names_post == ["f"]

        config = CallConfig()

        def orch_pre(o, _args, _cfg):
            o.submit_next_level(pre_handle, chip_args_pre, config, worker=0)

        worker.run(worker.register(orch_pre, kind="orch"))
        actual = args_pre.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5), (
            f"pre_handle={pre_handle.hashid}: expected {expected}, got {actual[:4].tolist()}..."
        )

        # The new identity must be registered on the already running child.
        post_handle = worker.register(post_callable)
        assert post_handle.hashid != pre_handle.hashid

        def orch_post(o, _args, _cfg):
            o.submit_next_level(post_handle, chip_args_post, config, worker=0)

        worker.run(worker.register(orch_post, kind="orch"))
        actual = args_post.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5), (
            f"post_handle={post_handle.hashid}: expected {expected}, got {actual[:4].tolist()}..."
        )


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.manual(["a2a3sim"])
@pytest.mark.device_count(2)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    "transport",
    [pytest.param(None, marks=pytest.mark.direct_mpi)] if sys.platform == "linux" else ["mailbox"],
)
def test_prepare_new_identity_after_start_parallel_broadcast(st_platform, st_device_ids, require_mpi, transport):
    """Two chip children, post-start prepare broadcasts to both in parallel.

    Asserts that the prepared handle runs successfully on each chip — proving
    the registration reaches both L2 child workers.
    """
    if transport is None:
        require_mpi(native=True, default_mpich=True)
    chip_callable = _build_vector_callable(st_platform)
    post_callable = _build_vector_callable(st_platform, extra_unused_child=True)
    device_ids = [int(d) for d in st_device_ids[:2]]
    worker = Worker(
        level=3,
        l2_transport=transport,
        device_ids=device_ids,
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    with worker, ExitStack() as buffers:
        pre_handle = worker.register(chip_callable)
        worker.init()
        a, b = 2.0, 3.0
        expected = _golden(a, b)
        args_pre = _make_args(a, b)
        args_post = [_make_args(a, b) for _ in device_ids]
        for args in (args_pre, *args_post):
            buffers.callback(_RehostedTaskArgs(worker, args).release)
        chip_args_pre, _ = _build_l3_task_args(args_pre, _ORCH_SIG)
        chip_args_post = [_build_l3_task_args(args, _ORCH_SIG)[0] for args in args_post]

        config = CallConfig()

        def orch_pre(o, _a, _c):
            o.submit_next_level(pre_handle, chip_args_pre, config, worker=0)

        worker.run(worker.register(orch_pre, kind="orch"))
        actual = args_pre.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)

        # Verify the new identity is published to both L2 child workers.
        post_handle = worker.register(post_callable)

        def orch_post(o, _a, _c):
            o.submit_next_level_group(post_handle, chip_args_post, config, workers=[0, 1])

        worker.run(worker.register(orch_post, kind="orch"))
        for args in args_post:
            actual = args.f.clone()
            assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.manual(["a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_prepare_capacity_overflow_post_start(st_platform, st_device_ids):
    """Saturate callable capacity pre-start, then verify post-start prepare hits
    the same ``MAX_REGISTERED_CALLABLE_IDS`` ceiling for a new hashid.

    Confirms the public capacity guard is shared between pre-start preparation
    and the post-start control path (and that the error message is
    protocol-aware so the operator sees the same diagnostic in both paths).
    """
    chip_callable = _build_vector_callable(st_platform)
    worker = Worker(
        level=3,
        device_ids=[int(st_device_ids[0])],
        # A sub worker gives the LOCAL_PYTHON fillers below a valid resolver, so
        # they exercise the shared capacity ceiling as eligible registrations
        # (not inert ones) alongside the chip callable.
        num_sub_workers=1,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    # Fill the registry pre-start with distinct sub fn identities (cheap, no
    # device cost).
    for i in range(MAX_REGISTERED_CALLABLE_IDS - 1):
        worker.register(_unique_py_callable(i))
    chip_handle = worker.register(chip_callable)  # final capacity entry

    a, b = 2.0, 3.0
    args_pre = _make_args(a, b, shared=True)
    chip_args_pre, _ = _build_l3_task_args(args_pre, _ORCH_SIG, worker)

    worker.init()
    try:
        config = CallConfig()

        def orch_pre(o, _a, _c):
            o.submit_next_level(chip_handle, chip_args_pre, config, worker=0)

        worker.run(worker.register(orch_pre, kind="orch"))

        # The very next dynamic prepare of a new identity hits the capacity
        # ceiling. Re-preparing ``chip_callable`` itself would only create
        # another handle to the existing identity.
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            worker.register(_build_vector_callable(st_platform, extra_unused_child=True))
    finally:
        worker.close()


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.manual(["a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    "transport",
    [pytest.param(None, marks=pytest.mark.direct_mpi)] if sys.platform == "linux" else ["mailbox"],
)
def test_duplicate_prepare_same_hashid_survives_one_unregister(st_platform, st_device_ids, require_mpi, transport):
    """prepare same hashid twice, unregister one handle, run the other.

    This is the hashid-specific post-start path: the second
    ``register_callable(same_chip_callable)`` must return a distinct handle for
    the same hashid. Unregistering one handle must only drop that public
    handle; the remaining handle must still dispatch successfully.
    """
    if transport is None:
        require_mpi(native=True, default_mpich=True)
    chip_callable = _build_vector_callable(st_platform)
    worker = Worker(
        level=3,
        l2_transport=transport,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    with worker, ExitStack() as buffers:
        pre_handle = worker.register(chip_callable)
        worker.init()

        a, b = 2.0, 3.0
        expected = _golden(a, b)
        args_one = _make_args(a, b)
        args_two = _make_args(a, b)
        buffers.callback(_RehostedTaskArgs(worker, args_one).release)
        buffers.callback(_RehostedTaskArgs(worker, args_two).release)
        chip_args_one, _ = _build_l3_task_args(args_one, _ORCH_SIG)
        chip_args_two, _ = _build_l3_task_args(args_two, _ORCH_SIG)

        config = CallConfig()

        def orch_one(o, _args, _cfg):
            o.submit_next_level(pre_handle, chip_args_one, config, worker=0)

        worker.run(worker.register(orch_one, kind="orch"))
        actual = args_one.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)

        # 2. Prepare the same callable after start. This returns another
        # public handle for the same hashid, not a new identity.
        duplicate_handle = worker.register(chip_callable)
        assert duplicate_handle.hashid == pre_handle.hashid
        assert duplicate_handle.digest == pre_handle.digest
        assert duplicate_handle._handle_id != pre_handle._handle_id

        # 3. Drop the first handle. The child must keep the prepared identity
        # alive for duplicate_handle.
        worker.unregister(pre_handle)

        with pytest.raises(KeyError, match="not live"):
            worker.run(
                worker.register(
                    lambda o, _args, _cfg: o.submit_next_level(pre_handle, chip_args_one, config, worker=0), kind="orch"
                )
            )

        def orch_two(o, _args, _cfg):
            o.submit_next_level(duplicate_handle, chip_args_two, config, worker=0)

        worker.run(worker.register(orch_two, kind="orch"))
        actual = args_two.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)

        # 4. Dropping the final handle invalidates it through the public API.
        worker.unregister(duplicate_handle)
        with pytest.raises(KeyError, match="not live"):
            worker.run(
                worker.register(
                    lambda o, _args, _cfg: o.submit_next_level(duplicate_handle, chip_args_two, config, worker=0),
                    kind="orch",
                )
            )


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.manual(["a2a3sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.parametrize(
    "transport",
    [pytest.param(None, marks=pytest.mark.direct_mpi)] if sys.platform == "linux" else ["mailbox"],
)
def test_unregister_last_handle_allows_reprepare_same_hashid(st_platform, st_device_ids, require_mpi, transport):
    """prepare → run → unregister final handle → prepare same identity again.

    After unregister reaches the L2 child, the old handle is invalid. Registering
    the same identity again yields a usable handle.
    """
    if transport is None:
        require_mpi(native=True, default_mpich=True)
    chip_callable = _build_vector_callable(st_platform)
    post_callable = _build_vector_callable(st_platform, extra_unused_child=True)
    worker = Worker(
        level=3,
        l2_transport=transport,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    with worker, ExitStack() as buffers:
        pre_handle = worker.register(chip_callable)
        worker.init()

        a, b = 2.0, 3.0
        expected = _golden(a, b)
        args_one = _make_args(a, b)
        args_two = _make_args(a, b)
        args_three = _make_args(a, b)
        buffers.callback(_RehostedTaskArgs(worker, args_one).release)
        buffers.callback(_RehostedTaskArgs(worker, args_two).release)
        buffers.callback(_RehostedTaskArgs(worker, args_three).release)
        chip_args_one, _ = _build_l3_task_args(args_one, _ORCH_SIG)
        chip_args_two, _ = _build_l3_task_args(args_two, _ORCH_SIG)
        chip_args_three, _ = _build_l3_task_args(args_three, _ORCH_SIG)

        config = CallConfig()

        def orch_one(o, _args, _cfg):
            o.submit_next_level(pre_handle, chip_args_one, config, worker=0)

        worker.run(worker.register(orch_one, kind="orch"))
        actual = args_one.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)

        dyn_handle = worker.register(post_callable)

        def orch_two(o, _args, _cfg):
            o.submit_next_level(dyn_handle, chip_args_two, config, worker=0)

        worker.run(worker.register(orch_two, kind="orch"))
        actual = args_two.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)

        worker.unregister(dyn_handle)
        with pytest.raises(KeyError, match="not live"):
            worker.run(
                worker.register(
                    lambda o, _args, _cfg: o.submit_next_level(dyn_handle, chip_args_two, config, worker=0), kind="orch"
                )
            )

        # Re-prepare the same hashid after its final handle was dropped.
        again_handle = worker.register(post_callable)
        assert again_handle.hashid == dyn_handle.hashid
        assert again_handle.digest == dyn_handle.digest
        assert again_handle._handle_id != dyn_handle._handle_id

        def orch_three(o, _args, _cfg):
            o.submit_next_level(again_handle, chip_args_three, config, worker=0)

        worker.run(worker.register(orch_three, kind="orch"))
        actual = args_three.f.clone()
        assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
