# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the B1 K5 request state, Engram parameters and RoPE tables on the CPU."""

from pathlib import Path

import torch

RANKS = 2
VOCAB = 129280
HISTORY = 131072
PAGE_SIZE = 128
LIMIT = HISTORY + PAGE_SIZE


def _store(output: Path, name: str, data: torch.Tensor, copies: int = 1) -> None:
    target = torch.from_file(str(output / f"{name}.bin"), shared=True, size=copies * data.numel(), dtype=data.dtype)
    target.view(copies, -1).copy_(data.flatten())


def _engram(output: Path) -> None:
    # Each layer maps half of its columns to each 2048-row partition of the replicated table.
    gen = torch.Generator().manual_seed(166)
    owners = torch.stack([torch.randperm(24, generator=gen) % RANKS for _ in range(2)])
    offsets = torch.randint(2048 - 251 + 1, (2, 24), generator=gen, dtype=torch.int32)
    _store(output, "engram_offsets", owners.int() * 2048 + offsets)
    _store(output, "engram_history", torch.randint(VOCAB, (RANKS, 3), generator=gen, dtype=torch.int32))
    _store(output, "engram_token_map", torch.randperm(VOCAB, generator=gen, dtype=torch.int32))
    _store(output, "engram_multipliers", torch.randint(1, 1 << 31, (2, 4), generator=gen, dtype=torch.int64))


def _rope(output: Path) -> None:
    # Each rank stores the base and compressed profiles in that order. YaRN interpolates pairs 15 to 25.
    pairs = torch.arange(32, dtype=torch.float32)
    base = 1.0 / (10000.0 ** (pairs / 32))
    compressed = 1.0 / (160000.0 ** (pairs / 32))
    smooth = 1 - ((pairs - 15) / 10).clamp(0, 1)
    compressed = compressed / 16 * (1 - smooth) + compressed * smooth
    positions = torch.arange(LIMIT, dtype=torch.float32)
    angles = torch.stack([torch.outer(positions, profile) for profile in (base, compressed)])
    _store(output, "freqs_cos", angles.cos(), RANKS)
    _store(output, "freqs_sin", angles.sin(), RANKS)


def write_inputs(output: Path) -> None:
    """Write the nonuniform fixture tensors to a fresh program directory."""
    _store(output, "slot_ids", torch.zeros(RANKS, dtype=torch.int32))
    _store(output, "generations", torch.ones(RANKS, dtype=torch.int32))
    _store(output, "state_tokens", torch.zeros((RANKS, 6), dtype=torch.int64))
    # Valid, generation, anchor, committed, draft count and limit precede five vocabulary rows.
    state = torch.zeros(16 + 5 * VOCAB, dtype=torch.int32)
    state[:6] = torch.tensor([1, 1, HISTORY, HISTORY, 0, LIMIT])
    _store(output, "state_meta", state, RANKS)
    _store(output, "state_block_table", torch.zeros(RANKS, dtype=torch.int32))
    window = torch.arange(3, dtype=torch.int32)
    _store(output, "target_window_table", window, RANKS)
    _store(output, "draft_table", window, RANKS * 3)
    prefix = torch.arange(LIMIT // PAGE_SIZE, dtype=torch.int32)
    for suffix in ("c1a", "c2a"):
        _store(output, f"target_{suffix}_table", prefix, RANKS)
        _store(output, f"{suffix}_index_block_table", prefix, RANKS)
    _store(output, "correction_bias", torch.tensor([4.0, -1.0, -1.0, -1.0], dtype=torch.float32), RANKS * 6)
    _store(output, "sampling_seeds", torch.zeros((RANKS, 6), dtype=torch.int32))
    _store(output, "sampling_positions", torch.arange(6, dtype=torch.int32), RANKS)
    _engram(output)
    _rope(output)
