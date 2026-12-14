# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Storage and deterministic inputs for a TP8 shard of DS4.1 Lowlat."""

import hashlib
import json
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from simpler.task_interface import DataType

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root, prepared_pto_isa_root
from simpler_setup.scene_test_cache import compile_artifact_key, get_or_compile, load_cached_callable
from tests.st.a5.host_build_graph.deepseek_v41_full_model import native

HERE = Path(__file__).resolve().parent
LAYOUT = json.loads((HERE / "layout.json").read_text())
STORAGE_BYTES, STATE_BYTES, WINDOW_BYTES = LAYOUT["bytes"]
STAGING_BYTES = 64 * 1024 * 1024
HISTORY = 131072
VOCAB = 129280
DTYPES = {0: "f4", 2: "i4", 5: "u1", 6: "u2", 7: "i8", 9: "u2", 12: "u1", 13: "u1"}


def tensor(storage, name):
    bank, offset, dtype, shape = LAYOUT["buffers"][name]
    assert len(storage) == LAYOUT["bytes"][bank]
    return np.ndarray(shape, dtype=DTYPES[dtype], buffer=storage, offset=offset)


def initialize(raw, start):
    """Initialize the intersection of each resident tensor with one upload chunk."""
    np.frombuffer(raw, dtype=np.uint8).fill(0)

    def fill(name, value, *, rows=None):
        bank, offset, code, shape = LAYOUT["buffers"][name]
        assert bank == 0
        dtype = np.dtype(DTYPES[code])
        count = math.prod(shape) if rows is None else rows * shape[-1]
        left = max(offset, start)
        right = min(offset + count * dtype.itemsize, start + len(raw))
        if left >= right:
            return
        view = np.frombuffer(raw, dtype=dtype, offset=left - start, count=(right - left) // dtype.itemsize)
        if np.isscalar(value):
            view.fill(value)
        else:
            # flat assignment repeats the row. A chunk may begin partway through it.
            skip = (left - offset) // dtype.itemsize
            view.flat[:] = np.roll(value, -skip)

    for name, (bank, _, dtype, _) in LAYOUT["buffers"].items():
        if bank == 0 and dtype == 13:
            fill(name, 127)  # E8M0 unity
    for name in (
        "target_window_table",
        "target_c1a_table",
        "target_c2a_table",
        "c1a_index_block_table",
        "c2a_index_block_table",
        "draft_table",
        "sampling_positions",
    ):
        fill(name, np.arange(LAYOUT["buffers"][name][3][-1]))
    fill("generations", 1)
    fill("sampling_temperatures", 0.7)
    for name in ("draft_main_norm_weight", "markov_final_norm_weight", "final_norm_weight"):
        fill(name, 0x3F80)
    for name in ("freqs_cos", "draft_cos"):
        fill(name, 1)
    for name in ("window_cache_pool", "draft_window_cache", "compressed_cache_pool"):
        compressed = name == "compressed_cache_pool"
        row = np.full(LAYOUT["buffers"][name][3][-1], 0x21 if compressed else 0x20, dtype=np.uint8)
        row[256 if compressed else 512 :].view(np.uint16).fill(0x3F80)
        fill(name, row)
    fill("index_cache_pool", 0x21)
    ids = np.full((2, 16, 24), -1, dtype=np.int32)
    ids[:, :6] = np.random.default_rng(166).integers(0, 4096, (2, 6, 24))
    fill("engram_ids", ids.ravel())
    fill("target_embedding_weight", 0x3E00, rows=2)
    fill("hc_attn_fn", 1 / 4096)
    for name in ("correction_bias", "draft_correction_bias"):
        fill(name, np.linspace(0, 0.1, math.prod(LAYOUT["buffers"][name][3])))


@contextmanager
def stage_model(worker, count, *, release_on_close=False):
    """Upload once per rank. A dedicated Worker can own the models until its run fences drain."""
    with ExitStack() as allocations:
        chunk = min(STAGING_BYTES, STORAGE_BYTES)
        staging = worker.create_buffer(chunk)
        devices = []
        try:
            for rank in range(count):
                memory = worker.device_memory(worker_id=rank)
                device = memory.malloc(STORAGE_BYTES)
                allocations.callback(memory.free, device)
                devices.append(device)
            for start in range(0, STORAGE_BYTES, chunk):
                size = min(chunk, STORAGE_BYTES - start)
                with staging.host_view() as raw:
                    initialize(raw, start)
                for device in devices:
                    worker.copy_to(device, staging, dst_offset=start, nbytes=size)
            models = [device.tensor((STORAGE_BYTES // 4,), DataType.INT32) for device in devices]
        finally:
            worker.release_buffer(staging)
        if release_on_close:
            # A timed-out wait can leave the asynchronous run holding both buffers.
            allocations.pop_all()
        yield models


def initial_state():
    state = np.zeros(STATE_BYTES, dtype=np.uint8)
    meta = tensor(state, "state_meta")[0]
    meta[:6] = [1, 1, HISTORY, HISTORY, 5, HISTORY + 128]
    proposals = meta[16:].view(np.float32).reshape(5, VOCAB)
    proposals[:, 0] = 1
    proposals[0, :2] = [0, 1]
    tensor(state, "state_tokens")[0, 1] = 1
    return state


def check_state(state, *, rank, ranks):
    meta = tensor(state, "state_meta")[0]
    committed = tensor(state, "committed").item()
    accepted = tensor(state, "accepted_counts").item()
    drafts = tensor(state, "draft_ids")[0]
    confidence = tensor(state, "confidences")
    tokens = tensor(state, "state_tokens")[0]
    embedding = tensor(state, "embedding")
    partials = tensor(state, "hc_partials")
    experts = tensor(state, "active_experts").item()
    # Rank zero contributes 1/8. The seven logical peers replay the other
    # physical rank (rank zero itself in loopback). Each HC split sums 5120 terms.
    copies = 8 if ranks == 1 else (1 if rank == 0 else 7)
    value = np.float32(copies / 8)
    np.testing.assert_array_equal(embedding[0], value.view(np.uint32) >> 16)
    np.testing.assert_array_equal(partials[0, :24], value * 5120 / 4096)
    assert experts == 6
    assert committed == 1 and 1 <= accepted <= 6
    np.testing.assert_array_equal(meta[2:5], [HISTORY + accepted, HISTORY + accepted, 5])
    # All five proposals fit before the length limit. accept_state selects
    # the first rejected row, or the bonus row if every proposal was accepted.
    sampled = tensor(state, "target_sampled_ids")
    assert tensor(state, "num_sampled").item() == accepted
    assert accepted == 1 + np.cumprod(sampled[:-1, 1] == 1).sum()
    accepted_ids = tensor(state, "accepted_ids")[0]
    prefix = accepted_ids[:accepted]
    np.testing.assert_array_equal(prefix, sampled[:accepted, 0])
    assert np.all((0 <= prefix) & (prefix < VOCAB))
    np.testing.assert_array_equal(accepted_ids[accepted:], -1)
    assert tokens[0] == tensor(state, "last_sampled").item() == prefix[-1]
    np.testing.assert_array_equal(tokens[1:], drafts)
    assert np.all((0 <= drafts) & (drafts < VOCAB))
    assert np.all((0 <= confidence) & (confidence <= 1))
    np.testing.assert_array_equal(confidence, 0.5)
    print(
        f"Rank {rank} verified embedding {value}, HC partial {partials[0, 0]}, {experts} experts, {accepted} accepted"
    )


def arguments(entry):
    indices = [int(i) for i in entry["tensors"].split()]
    scalars = [int({"rank": "-2", "ctx": "-3"}.get(v, v)) for v in entry["scalars"].split()]
    assert len(indices) <= 20 and len(scalars) <= 8
    values = [len(scalars), *scalars, *([0] * (8 - len(scalars)))]
    for i in indices:
        bank, offset, dtype, *dims = LAYOUT["views"][i]
        assert 1 <= len(dims) <= 5 and all(d > 0 for d in dims)
        assert offset + math.prod(dims) * np.dtype(DTYPES[dtype]).itemsize <= LAYOUT["bytes"][bank]
        values.extend([bank, offset, dtype, len(dims), *dims, *([0] * (5 - len(dims)))])
    values.extend([0] * ((20 - len(indices)) * 9))
    return len(indices), values


def callable_for_replay(*, cache_only):
    """Hash all sources and resolve each distinct set of includes once."""
    compiler = KernelCompiler(platform="a5")
    assert compiler.ccec is not None
    config = HERE / "kernel_config.json"
    isa = Path(prepared_pto_isa_root() if cache_only else ensure_pto_isa_root())
    spec, inputs = native.program_inputs(compiler, isa, config)
    sources = [config, Path(native.__file__)]
    seen = set()
    for kernel in spec["incores"]:
        path = kernel["source"]
        sources.extend([path, *kernel.get("vpto_sources", ())])
        includes = kernel["include_dirs"]
        directives = tuple(line for line in path.read_bytes().splitlines() if line.lstrip().startswith(b"#include"))
        group = path.parent, includes, directives
        if group not in seen:
            inputs.append((path, includes))
            seen.add(group)
    key = compile_artifact_key(
        {
            "program": HERE.name,
            "compiler": compiler.compile_cache_token(native.RUNTIME, ["aic", "aiv"]),
            "sources": [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources],
        },
        inputs,
    )
    if cache_only:
        chip = load_cached_callable(key)
        if chip is None:
            raise RuntimeError("Prepare the Lowlat callable with scene_test_compile before allocating devices")
        return chip
    return get_or_compile(key, lambda: native.compile_program(program="ds41_lowlat", config=config)[0])
