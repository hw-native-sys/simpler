# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side structural and Root ABI budget checks for DSv4.1 single-Device orchestration."""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from simpler import Worker
from simpler.buffer import AddressSpace
from simpler.callable_identity import build_chip_callable_descriptor, compute_callable_hashid
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable, DataType, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common import compressor_binding
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.host_binding import validate_root_budget
from tests.st.wse.host_build_graph.dsv41.common.orchestration.native_arguments import NativeBindings, StageViews
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, interleaved_owner, physical_core_id, region_owner
from tests.st.wse.host_build_graph.dsv41.operators.engram import program as engram
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc_qa
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration import single_device
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program as window_cache
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program as qkv
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

REPO_ROOT = Path(__file__).resolve().parents[4]
DSV41_ROOT = REPO_ROOT / "tests/st/wse/host_build_graph/dsv41"


class _Root:
    def __init__(self, tensors, scalars, tags):
        self._tensors = tensors
        self._scalars = scalars
        self._tags = tuple(tags)

    def tensor_count(self):
        return self._tensors

    def scalar_count(self):
        return self._scalars

    def tag(self, index):
        return self._tags[index]


def _root(tensors, scalars, *, ordering="prefix"):
    if ordering == "prefix":
        tags = [TensorArgType.INOUT] * (tensors // 2) + [TensorArgType.INPUT] * (tensors - tensors // 2)
    elif ordering == "inout":
        tags = [TensorArgType.INOUT] * tensors
    else:
        tags = [tag for _ in range(tensors // 2) for tag in (TensorArgType.INOUT, TensorArgType.INPUT)]
    return _Root(tensors, scalars, tags)


@pytest.fixture
def worker():
    with Worker(level=2, platform="wsesim", runtime="host_build_graph", device_id=0) as worker:
        worker.init()
        yield worker


@pytest.fixture(params=[False, True], ids=["default", "core-143"])
def cores(request):
    default = tuple(physical_core_id(owner) for owner in range(CORES))
    return (143, *default[1:]) if request.param else default


@pytest.fixture
def core_callable():
    return CoreCallable.build(signature=[], binary=b"core")


@pytest.fixture
def compile_chip(monkeypatch):
    monkeypatch.setattr(KernelCompiler, "compile_orchestration", Mock(return_value=b"orchestration"))


def _directions(root):
    return tuple(D.INOUT if root.tag(i) == TensorArgType.INOUT else D.IN for i in range(root.tensor_count()))


def _check_root(root, chip, *, writers, readers, scalars):
    expected = (D.INOUT,) * writers + (D.IN,) * readers
    assert validate_root_budget(root, check_direction_order=True) == (writers + readers, scalars)
    assert _directions(root) == expected
    assert tuple(chip.sig(i) for i in range(chip.sig_count)) == expected + (D.SCALAR,) * scalars


def _check_placement(root, offset, cores, *, trailing=0):
    words = tuple(root.scalar(i) for i in range(offset, root.scalar_count() - trailing))
    assert len(words) == (len(cores) + 7) // 8
    assert tuple(words[i // 8] >> (8 * (i % 8)) & 0xFF for i in range(len(cores))) == cores


@pytest.mark.parametrize("module", [gate, ffn], ids=["gate", "ffn"])
@pytest.mark.parametrize("resident", [False, True], ids=["host", "resident"])
def test_gate_ffn_root(worker, cores, core_callable, module, resident):
    memory = worker.device_memory()
    windows = tuple(memory.get_base_addr(coreid=core) for core in cores)
    frames = tuple((window + 256).tensor((256,), DataType.UINT8) for window in windows)
    plans = tuple(SimpleNamespace(arena=SimpleNamespace(address=window + 256)) for window in windows)
    peer = memory.get_base_addr(coreid=30)
    sources = (
        (
            SimpleNamespace(core=cores[0], window=windows[0]),
            SimpleNamespace(core=30, window=peer),
            SimpleNamespace(core=30, window=peer),
        )
        if resident
        else ()
    )
    binding: dict = dict(owners=cores, plans=plans, frames=frames, words=cores, capacity=16)
    if module is gate:
        binding.update(sources=sources, external_rows=2, slot_rows=(5, 6, 7))
        group_ids = (1, 3)
        header = (1 + 256 * 3, 16, 2, 5 | 6 << 16 | 7 << 32)
    else:
        binding.update(sources=[dict(enumerate(sources))], keep_down_shards=True)
        group_ids = (5,)
        header = (5, 16, 1)
    root = module.arguments(binding, group_ids=group_ids)
    register = SimpleNamespace(register=lambda chip: chip)
    chip = module.Program(core_callable, orchestration=b"orchestration").register(register, root)
    _check_root(root, chip, writers=120, readers=int(resident), scalars=len(header) + 60)
    assert tuple(root.scalar(i) for i in range(len(header))) == header
    ranks = tuple(root.scalar(len(header) + i // 2) >> (32 * (i % 2)) & 0xFFFFFFFF for i in range(120))
    assert ranks == cores
    assert tuple(root.tensor(i).buffer.identity for i in range(120)) == tuple(window.identity for window in windows)
    if resident:
        assert root.tensor(120).buffer.identity == peer.identity


def test_window_qkv_root(worker, cores, core_callable, compile_chip, monkeypatch, tmp_path):
    memory = worker.device_memory()
    rows = tuple(cores[start : start + 30] for start in range(0, CORES, 30))
    query = tuple(rows[rank % 4][rank // 4] for rank in range(64))
    kv = tuple(rows[rank % 4][20 + rank // 4] for rank in range(40))
    rank_cores = query + kv
    frames = tuple(memory.get_base_addr(coreid=core).tensor((256,), DataType.UINT8) for core in rank_cores)
    batch = SimpleNamespace(worker=worker, launch=lambda _handle, root, _config: root)
    binding = dict(batch=batch, full_frames=frames, group_id=5, compensated=True, query_cores=query, kv_cores=kv)
    monkeypatch.setattr(qkv, "children", Mock(return_value=[(17, core_callable)]))
    chip = qkv.build(build_dir=tmp_path)
    root = qkv.launch(worker, chip, binding, None)
    _check_root(root, chip, writers=104, readers=0, scalars=15)
    assert (root.scalar(0), root.scalar(1)) == (5, 1)
    _check_placement(root, 2, rank_cores)
    assert len({root.tensor(i).buffer.identity for i in range(104)}) == 104


def test_retrieval_full_history_root(worker, cores, core_callable, compile_chip, monkeypatch, tmp_path):
    memory = worker.device_memory()
    windows = tuple(memory.get_base_addr(coreid=core) for core in cores)
    frames = tuple(window.tensor((4096,), DataType.UINT8) for window in windows)
    cache = tuple((window + offset).tensor((512,), DataType.UINT8) for window in windows[:8] for offset in (4096, 4608))
    monkeypatch.setattr(retrieval, "_core", Mock(return_value=core_callable))
    chip = retrieval.build_device_program(tmp_path)
    root = single_device._root_arguments(frames, cache, cores)
    _check_root(root, chip, writers=120, readers=16, scalars=15)
    _check_placement(root, 0, cores)
    assert len({root.tensor(i).buffer.identity for i in range(120)}) == 120
    assert tuple(root.tensor(i) for i in range(120, 136)) == cache


@pytest.mark.parametrize("attention_count", [0, 1, 16])
def test_wo_input_root(worker, cores, core_callable, compile_chip, monkeypatch, tmp_path, attention_count):
    memory = worker.device_memory()
    active = tuple(cores[30 * (index // 16) + (index % 16)] for index in range(64))
    windows = tuple(memory.get_base_addr(coreid=core) for core in active)
    workspace = {
        (0, core): SimpleNamespace(tensor=(window + 500_000).tensor((65536,), DataType.UINT8))
        for core, window in zip(active, windows, strict=True)
    }
    rotation = tuple(
        SimpleNamespace(tensor=(window + 1_000_000).tensor((8, 32, 2), DataType.FLOAT32)) for window in windows
    )
    attention = tuple(
        SimpleNamespace(tensor=(windows[i] + 2_000_000).tensor((32, 512), DataType.BFLOAT16))
        for i in range(attention_count)
    )
    batch = SimpleNamespace(worker=worker, launch=lambda _handle, root, _config: root)
    binding = dict(
        batch=batch,
        group_id=3,
        frame_bytes=16384,
        windows=windows,
        workspace=workspace,
        rotation=rotation,
        attention=attention,
        cores=active,
        remote=0,
        local_packets=attention_count == 16,
    )
    monkeypatch.setattr(wo_input, "build_core", Mock(return_value=core_callable))
    chip = wo_input.build(build_dir=tmp_path, attention_count=attention_count)
    root = wo_input.launch_device(worker, chip, binding)
    _check_root(root, chip, writers=128, readers=64 + attention_count, scalars=12)
    assert tuple(root.scalar(i) for i in range(4)) == (3, attention_count, int(attention_count == 16), 0)
    _check_placement(root, 4, active)
    assert tuple(root.tensor(192 + i) for i in range(attention_count)) == tuple(s.tensor for s in attention)


@pytest.mark.parametrize("resident", [False, True], ids=["host", "resident"])
def test_engram_root(worker, cores, core_callable, compile_chip, monkeypatch, tmp_path, resident):
    cores = cores[:80]
    memory = worker.device_memory()
    frames = tuple(Endpoint(memory.get_base_addr(coreid=core), 16_384, 0, core, 0) for core in cores)
    residual = tuple(
        Endpoint(frame.address + 32_768, 4096, 0, frame.core, 0) if resident else frame.slice(8192, 4096)
        for frame in frames
    )
    stage = SimpleNamespace(frames=frames, residual=residual)
    monkeypatch.setattr(engram, "build_core", Mock(return_value=core_callable))
    plain = engram._root_arguments(stage, False, ())
    observed = engram._root_arguments(stage, True, ())
    chip = engram.build(SimpleNamespace(root_args=plain), build_dir=tmp_path)
    lookup_chip = engram.build(SimpleNamespace(root_args=observed), build_dir=tmp_path)
    for root, entry in ((plain, chip), (observed, lookup_chip)):
        _check_root(root, entry, writers=80, readers=80 * resident, scalars=12)
        _check_placement(root, 2, cores)
        assert root.scalar(1) == int(resident)
        if resident:
            assert tuple(root.tensor(80 + i) for i in range(80)) == tuple(x.tensor() for x in residual)
    assert (plain.scalar(0), observed.scalar(0)) == (0, 1)
    assert compute_callable_hashid(
        build_chip_callable_descriptor(target=chip, platform="wsesim", runtime="host_build_graph")
    ) == (
        compute_callable_hashid(
            build_chip_callable_descriptor(target=lookup_chip, platform="wsesim", runtime="host_build_graph")
        )
    )


@pytest.mark.parametrize(("kernel", "directory_bytes"), [(60, 40), (61, 320)], ids=["c1", "c2"])
@pytest.mark.parametrize("batches", [1, 2], ids=["single-batch", "dual-batch"])
@pytest.mark.parametrize("resident", [False, True], ids=["host", "resident-cache"])
def test_compressor_root(worker, cores, core_callable, kernel, directory_bytes, batches, resident):
    cores = cores[:80]
    memory = worker.device_memory()
    frames = tuple(Endpoint(memory.get_base_addr(coreid=core) + 16_384, 16_384, 0, core, 0) for core in cores)
    workspaces = tuple(frame.slice(0, 4096).tensor() for frame in frames)
    operands = {
        (b, rank): frame.slice(4096 + 1024 * b, 1024).tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
        for rank, frame in enumerate(frames)
        for b in range(batches)
    }
    source = Endpoint(memory.get_base_addr(coreid=30), 1024, 0, 30, 0)
    home = memory.get_base_addr(memory="global").tensor((8, 320), DataType.UINT8)
    compiled = compressor_binding.Program(b"orchestration", ((kernel, core_callable),))
    with SramBinding(worker) as batch:
        binding = SimpleNamespace(
            worker=worker,
            batch=batch,
            placement=tuple((0, core) for core in cores),
            frames=frames,
            cache={"pool": {"home_tensors": (home,)}} if resident else None,
            source_bindings=(((source, 128),),) if resident else (),
        )
        if resident:
            operands[0, 0] = frames[0].slice(6144, directory_bytes).tensor()
        root = compressor_binding.standalone_arguments(
            binding,
            workspaces,
            operands,
            1,
            2,
            batches,
            (0,) if resident else (),
            directory_bytes=directory_bytes,
        )
        chip = compiled.chip(batches, readers=int(resident), cache=resident)
        _check_root(root, chip, writers=80 + resident, readers=int(resident), scalars=95)
        assert tuple(root.scalar(i) for i in range(5)) == (1, 2, batches, int(resident), 0)
        _check_placement(root, 5, cores, trailing=80)
        word = root.scalar(15)
        middle, workspace, first, last, directories = (
            word & 0xFFFFFFFF,
            (word >> 32) & 0xFFFFFF,
            (word >> 56) & 3,
            (word >> 58) & 3,
            word >> 60,
        )
        assert (workspace, first, directories) == (4096, 0, int(resident))
        assert last == (1 if resident or batches == 1 else 2)
        assert middle == ((5120 if resident else 4096) if batches == 2 else 0)
        size = 6144 + directory_bytes if resident else 4096 + 1024 * batches
        assert root.tensor(0) == frames[0].slice(0, size).tensor()
        if resident:
            assert root.tensor(80) == home
            assert root.tensor(81).buffer.identity == source.address.identity


def _standalone_inputs(operator, memory, cores, resident):
    def endpoint(core, size, offset=32 << 20):
        return Endpoint(memory.get_base_addr(coreid=core) + offset, size, 0, core, 0)

    if operator is hc_qa:
        x = np.zeros((8, 4, 5120), "f4")
        if resident:
            x = dict(endpoints=(endpoint(30, 4096),) * 80, completion=None, host_initialized=True)
        return dict(
            x=x,
            pre_mix=np.zeros((8, 4), "f4"),
            fn=np.zeros((24, 4, 5120), "f4"),
            gamma=np.ones(5120, "f4"),
            scales=np.ones(3, "f4"),
            base=np.zeros(24, "f4"),
            wqa=np.zeros((1280, 5120), "u1"),
            wscale=np.zeros((1280, 160), "u1"),
        )
    if operator is hc_ffn:
        return dict(
            residual=(endpoint(30, 4096),) * 80 if resident else np.zeros((8, 4, 5120), "f4"),
            attention=np.zeros((8, 5120), "f4"),
            coeff=np.zeros((8, 24), "f4"),
            fn=np.zeros((24, 4, 5120), "f4"),
            gamma=np.ones(5120, "f4"),
            scale=np.ones(3, "f4"),
            bias=np.zeros(24, "f4"),
        )
    if operator is window_cache:
        kv = np.zeros((8, 512), "f4")
        if resident:
            kv = dict(endpoints=tuple(endpoint(cores[region_owner(r % 4, 20 + r // 4)], 16_384) for r in range(32)))
        return dict(
            kv_sum=kv,
            rotation=np.zeros((8, 32, 2), "f4"),
            gamma=np.ones(512, "f4"),
            slots=np.arange(8, dtype="u4"),
            window=np.zeros((256, 544), "u1"),
        )
    inputs = dict(
        codes=np.zeros((8, 64, 512), "u1"),
        scales=np.zeros((8, 64, 16), "u1"),
        wa=np.zeros((8, 32, 4096, 32), "u1"),
        sa=np.zeros((8, 64, 1024, 2), "u1"),
        wb=np.zeros((160, 8192, 32), "u1"),
        sb=np.zeros((128, 5120, 2), "u1"),
    )
    if resident:
        owners = (30, *(cores[interleaved_owner(r)] for r in range(1, 64)))
        inputs.update(
            codes=tuple(endpoint(core, 32_768) for core in owners),
            scales=tuple(endpoint(core, 1024, (32 << 20) + 32_768) for core in owners),
        )
    return inputs


@pytest.mark.parametrize(
    ("operator", "placement_key", "budget"),
    [
        (hc_qa, "cores", (201, 80, 1, 13)),
        (hc_ffn, "placement", (234, 80, 1, 22)),
        (window_cache, "cores", (20, 112, 32, 21)),
        (wo_projection, "placement", (101, 80, 64, 23)),
    ],
    ids=["hc-qa", "hc-ffn", "window-cache", "wo-projection"],
)
@pytest.mark.parametrize("resident", [False, True], ids=["host", "resident"])
def test_direct_frame_root(
    worker,
    cores,
    core_callable,
    compile_chip,
    monkeypatch,
    tmp_path,
    operator,
    placement_key,
    budget,
    resident,
):
    kernel, writers, readers, scalars = budget
    memory = worker.device_memory()
    binding = operator.prepare(worker, _standalone_inputs(operator, memory, cores, resident), **{placement_key: cores})
    try:
        chip = _build_direct_frame_chip(worker, binding, operator, kernel, core_callable, monkeypatch, tmp_path)
        (root,) = binding["root_args"]
        _check_root(root, chip, writers=writers, readers=readers if resident else 0, scalars=scalars)
        assert "bindings" not in binding
        assert all(root.tensor(i).buffer.address_space == AddressSpace.DEVICE for i in range(root.tensor_count()))
        frames = [root.tensor(i) for i in range(writers)]
        spans = {native_span(root.tensor(i)) for i in range(root.tensor_count())}
        assert len(spans) == root.tensor_count()
        window = memory.get_base_addr(coreid=cores[0])
        assert any(window.base <= start < window.base + window.nbytes for start, _ in map(native_span, frames))
        if operator in (hc_qa, hc_ffn) and resident:
            assert root.tensor(writers).buffer.identity == memory.get_base_addr(coreid=30).identity
        if operator is wo_projection and resident:
            assert root.tensor(writers).shapes == (8 * (4096 + 128),)
    finally:
        binding["batch"].close()


def _build_direct_frame_chip(worker, binding, operator, kernel, core_callable, monkeypatch, tmp_path):
    if operator is hc_ffn:
        monkeypatch.setattr(worker, "register", lambda chip: chip)
        return operator.register_device(operator.Program(core_callable, "wsesim", tmp_path), binding)
    member = "build_core" if operator is wo_projection else "children"
    result = core_callable if operator is wo_projection else [(kernel, core_callable)]
    monkeypatch.setattr(operator, member, Mock(return_value=result))
    return operator.build(binding, build_dir=tmp_path)


@pytest.mark.parametrize(
    ("operator", "writers", "readers", "scalars"),
    [(hc_qa, 80, 160, 13), (window_cache, 112, 64, 21), (wo_projection, 80, 128, 23)],
    ids=["hc-qa-split", "window-cache-two-streams", "wo-projection-split"],
)
def test_direct_frame_root_maximum_inputs(
    worker, operator, writers, readers, scalars, core_callable, compile_chip, monkeypatch, tmp_path
):
    memory = worker.device_memory()
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    inputs: dict = _standalone_inputs(operator, memory, cores, True)

    def view(core, offset, size):
        return Endpoint(memory.get_base_addr(coreid=core) + offset, size, 0, core, 0)

    if operator is hc_qa:
        # The Root test supplies resident buffers directly and has no producer task.
        monkeypatch.setattr(hc_qa.deployment, "resident_dependencies", lambda _: ())
        inputs["x"]["endpoints"] = tuple(view(core, 32 << 20, 4096) for core in cores[:80])
        inputs["pre_mix"] = dict(
            endpoints=tuple(view(core, 33 << 20, 128) for core in (*cores[1:80], cores[0])), completion=None
        )
    elif operator is window_cache:
        inputs["rotation"] = dict(
            endpoints=tuple(view(endpoint.core, 33 << 20, 2048) for endpoint in inputs["kv_sum"]["endpoints"])
        )
    else:
        # Reverse the order of the data blocks to force separate codes and scales inputs.
        inputs["scales"] = tuple(view(endpoint.core, 31 << 20, 1024) for endpoint in inputs["codes"])

    binding = operator.prepare(worker, inputs)
    try:
        chip = _build_direct_frame_chip(worker, binding, operator, 1, core_callable, monkeypatch, tmp_path)
        (root,) = binding["root_args"]
        _check_root(root, chip, writers=writers, readers=readers, scalars=scalars)
        assert len({native_span(root.tensor(i)) for i in range(root.tensor_count())}) == root.tensor_count()
    finally:
        binding["batch"].close()


@pytest.mark.parametrize("mode", ("shared-paired", "paired", "three-merged", "two-split", "three-split"))
def test_hc_ffn_resident_carriers(worker, mode, core_callable, compile_chip, monkeypatch, tmp_path):
    cores = tuple(physical_core_id(interleaved_owner(rank)) for rank in range(80))
    memory = worker.device_memory()
    inputs = _standalone_inputs(hc_ffn, memory, cores, False)

    def shards(shift, offset, size):
        return tuple(
            Endpoint(memory.get_base_addr(coreid=cores[(i + shift) % 80]) + offset, size, 0, cores[(i + shift) % 80], 0)
            for i in range(80)
        )

    if mode == "shared-paired":
        base = memory.get_base_addr(coreid=30)
        inputs["residual"] = (Endpoint(base + (16 << 20), 4096, 0, 30, 0),) * 80
        inputs["coeff"] = (Endpoint(base + (22 << 20), 768, 0, 30, 0),) * 80
    else:
        inputs["residual"] = shards(0, 16 << 20, 4096)
        inputs["coeff"] = shards(0 if mode in ("paired", "three-merged") else 1, 22 << 20, 768)
        if mode == "three-split":
            inputs["attention"] = shards(2, 20 << 20, 1024)
        elif mode == "three-merged":
            inputs["attention"] = shards(0, 20 << 20, 1024)
    binding: dict = hc_ffn.prepare(worker, inputs)
    try:
        chip = _build_direct_frame_chip(worker, binding, hc_ffn, 234, core_callable, monkeypatch, tmp_path)
        (root,) = binding["root_args"]
        if mode == "three-split":
            assert "bindings" in binding
            assert chip.func_name == "aicpu_orchestration_entry"
            _check_root(root, chip, writers=80, readers=0, scalars=0)
        else:
            assert "bindings" not in binding
            assert chip.func_name == hc_ffn._ENTRY
            readers, scalars = {
                "shared-paired": (1, 22),
                "paired": (80, 22),
                "three-merged": (80, 62),
                "two-split": (160, 16),
            }[mode]
            _check_root(root, chip, writers=80, readers=readers, scalars=scalars)
            if mode != "two-split":
                assert tuple(root.tensor(80).shapes) == (6 * (1 << 20) + 768,)
    finally:
        binding["batch"].close()


def test_native_window_root_has_one_shared_gm_home(worker, cores):
    memory = worker.device_memory()
    home = memory.get_base_addr(memory="global").tensor((8, 320), DataType.UINT8)
    with SramBinding(worker) as batch:
        abi = NativeBindings(worker, (0,), core_ids=cores, reader_core_ids=(30,))
        abi.bind_home(batch, (home,), writer_children=())
        for name in ("producer", "consumer"):
            stage = StageViews()
            stage.add_tensor(home, TensorArgType.INPUT)
            abi.add(name, stage)
        (root,) = abi.seal(batch)
        chip = abi.build_callable(b"orchestration", [])
        _check_root(root, chip, writers=120, readers=2, scalars=0)
        identities = tuple(root.tensor(i).buffer.identity for i in range(root.tensor_count()))
        assert len(set(identities)) == 122 and identities.count(home.buffer.identity) == 1
        assert abi.records["producer"][0]["tensors"][0]["window"] == 121
        assert abi.records["consumer"][0]["tensors"][0]["window"] == 121


def test_stage_views_supports_unbounded_l2_internal_views():
    # L2 orchestration views (e.g. Q 360 views, Retrieval 600 views, Sparse Attention 321 views)
    # must never be truncated to 256 or packed into an intermediate ChipTaskArgs.
    stage = StageViews()
    for index in range(600):
        stage.add_tensor(f"view-{index}", TensorArgType.INOUT if index % 5 == 0 else TensorArgType.INPUT)
    stage.add_scalar(1, 2, 3)
    assert stage.tensor_count() == 600
    assert stage.scalar_count() == 3
    assert stage.tag(0) == TensorArgType.INOUT
    assert stage.tag(1) == TensorArgType.INPUT


def test_root_budget_rejects_duplicate_physical_windows():
    root = _root(120, 15)
    with pytest.raises(ValueError, match="physical SRAM windows"):
        validate_root_budget(root, physical_windows=tuple(range(119)) + (118,))


@pytest.mark.parametrize("tensors,scalars", ((244, 13), (120, 129)))
def test_root_budget_rejects_abi_overflow(tensors, scalars):
    root = _root(tensors, scalars)
    with pytest.raises(ValueError):
        validate_root_budget(root, physical_windows=tuple(range(min(tensors, 144))))


def test_workspace_available_bytes_respects_fixed_global_regions():
    import threading  # noqa: PLC0415
    from contextlib import ExitStack  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.common.workspace import _available_bytes  # noqa: PLC0415

    class _DummyWorker:
        def __init__(self):
            self._fixed_memory_lock = threading.Lock()
            self._fixed_allocations = {}
            self._fixed_input_ranges = set()

    dummy = _DummyWorker()
    window = SimpleNamespace(identity="core0", base=0x1000_0000, nbytes=100 << 20)
    # 5 MiB dynamic allocation at low SRAM.
    dummy._fixed_allocations["alloc0"] = (None, "core0", 0, 5 << 20)

    # Retained fixed cache at 32 MiB (L2 main_pages/split_k pattern) must cap workspace before 32 MiB.
    retained = storage.Reservation(dummy, [storage.Region("main_pages", (window.base + (32 << 20),), 4096)])
    try:
        assert _available_bytes(dummy, window) == (27 << 20)
    finally:
        retained.close()

    # Active fixed content Image with a reader at 42 MiB (L20 retrieve/cand_pool pattern) must cap before 42 MiB.
    image = storage.Image(dummy, [storage.Region("retrieve", (window.base + (42 << 20),), 8192)])
    with ExitStack() as reader:
        image.retain(dummy, reader)
        assert _available_bytes(dummy, window) == (37 << 20)
    image.close()

    # After release, the full 95 MiB tail is available again.
    assert _available_bytes(dummy, window) == (95 << 20)

    # A retained range at the start of an earlier gap forces skipping to a larger safe later gap.
    dummy._fixed_allocations.clear()
    dummy._fixed_allocations["mid"] = (None, "core0", 4 << 20, 4 << 20)
    low = storage.Reservation(dummy, [storage.Region("low", (window.base,), 4096)])
    try:
        assert _available_bytes(dummy, window) == (92 << 20)
    finally:
        low.close()

    # Root-aliased batch views (e.g. L20 cand_pool 516-byte live write prefix before stable tail)
    # must cap workspace before the live prefix even before Publication retains the full region.
    class _DummyView:
        def __init__(self, view_window, buffer_identity, offset, span):
            self.window = view_window
            self.tensor = SimpleNamespace(buffer=SimpleNamespace(identity=buffer_identity))
            self.offset = offset
            self.span = span

    dummy._fixed_allocations.clear()
    dummy._fixed_allocations["alloc0"] = (None, "core0", 0, 5 << 20)
    cand_offset = (64 << 20) + 140800
    root_live = _DummyView(window, "core0", cand_offset, 516)
    other_alloc_view = _DummyView(window, "sub_alloc", 10 << 20, 4096)
    other_core_view = _DummyView(SimpleNamespace(identity="core1"), "core1", 8 << 20, 516)
    batch = SimpleNamespace(_roles={root_live: "output", other_alloc_view: "output", other_core_view: "output"})
    tail_image = storage.Image(dummy, [storage.Region("cand_pool", (window.base + cand_offset + 516,), 7680)])
    with ExitStack() as reader:
        tail_image.retain(dummy, reader)
        assert _available_bytes(dummy, window, batch=batch) == (cand_offset - (5 << 20)) // 128 * 128
    tail_image.close()

    # Staged batch Image not yet passed to activate_batch must also cap workspace until closed or activated.
    class _DummyBatch:
        def __init__(self):
            self.worker = dummy
            self._roles = {}
            self._stack = ExitStack()

        def callback(self, fn, *args):
            self._stack.callback(fn, *args)

    staged_batch = _DummyBatch()
    staged_image = storage.Image(
        dummy, [storage.Region("staged_cache", (window.base + (30 << 20),), 4096)], batch=staged_batch
    )
    assert _available_bytes(dummy, window, batch=staged_batch) == (25 << 20)
    staged_batch._stack.close()
    assert staged_image.staged is None
    assert _available_bytes(dummy, window, batch=staged_batch) == (95 << 20)


def test_r6_r8_structural_cleanliness():
    """Keep retired four-part containers, R1-R5 transitional shims and runtime indirection out of DSv4.1."""
    forbidden = re.compile(
        r"\b("
        r"FlatViews|RootViewList|NativeViewArguments|add_stage_views|add_panels|join_panels|split_chip_args|Panels|"
        r"panel[0-3]|segment[0-3]|rank_segment[0-3]|storage[0-3]|qb[0-3]|qblock[0-3]|post[0-3]|postblock[0-3]|"
        r"engram[0-3]|combine[0-3]|scan[0-3]|attention[0-3]|c[12]_compress[0-3]|compressor[0-3]|"
        r"bind_host_control|_host_control\w*|FrameRootReader|fixed_frames|pack_locations|"
        r"core_placement|single_device_ids|owner_site|bound_direct|deploy_bound_direct|compressor_direct|"
        r"DSV41_L0_DIRECT|deploy_output_ffn_direct|direct_phase|direct_delivery|_deploy_direct|_project_panels"
        r")\b|TensorTransfer\s*(?:\.|::)\s*NONE\b|"
        r">>\s*\(?\s*5\s*\*|\b(?:child|panel|reticle|shard)\s*\*\s*30\b|\b30\s*\*\s*(?:child|panel|reticle|shard)\b|"
        r"std::array\s*<\s*(?:ChipTaskArgs|std::unique_ptr\s*<\s*NativeArguments\s*>)\s*,\s*4\s*>"
    )
    violations = []
    for path in sorted(DSV41_ROOT.rglob("*")):
        if path.suffix not in (".py", ".h", ".cpp"):
            continue
        if match := forbidden.search(path.stem):
            violations.append(f"{path.relative_to(DSV41_ROOT)}: {match.group(0)}")
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if match := forbidden.search(line):
                violations.append(f"{path.relative_to(DSV41_ROOT)}:{lineno}: {match.group(0)}")
    assert not violations, "\n".join(violations)

    native_h = (DSV41_ROOT / "common/orchestration/native_arguments.h").read_text(encoding="utf-8")
    assert "compat_" not in native_h
    assert "operator const ChipTaskArgs" not in native_h
    assert "source_kind" in native_h

    abi_h = (REPO_ROOT / "src/common/task_interface/arg_direction.h").read_text(encoding="utf-8")
    assert "CHIP_MAX_TENSOR_ARGS = 256" in abi_h
    assert "CHIP_MAX_SCALAR_ARGS = 128" in abi_h
