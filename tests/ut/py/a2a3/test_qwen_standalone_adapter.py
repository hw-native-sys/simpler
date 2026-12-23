# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

CASE = Path(__file__).resolve().parents[4] / "examples/a2a3/host_build_graph/qwen3_14b_serving_effective"
sys.path.insert(0, str(CASE))
spec = importlib.util.spec_from_file_location("qwen_standalone_adapter", CASE / "standalone_adapter.py")
assert spec is not None and spec.loader is not None
adapter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adapter
spec.loader.exec_module(adapter)


class Fixture:
    manifest = {"decode_dispatches_remaining": 2, "physical_layout": {"page_size": 4, "num_pages": 128}}
    metadata = {
        "first_generated_token_ids": torch.tensor([10, 11] + [12] * 14, dtype=torch.int32),
        "block_table": torch.full((16, 4), -1, dtype=torch.int32),
    }

    def load_golden(self):
        return {
            "decode_input_token_ids": torch.tensor([[10, 11] + [12] * 14, [20, 21] + [22] * 14], dtype=torch.int32),
            "decode_output_token_ids": torch.tensor([[20, 21] + [22] * 14, [30, 31] + [32] * 14], dtype=torch.int32),
            "seq_lens": torch.tensor([[5] * 16, [6] * 16], dtype=torch.int32),
            "slot_mapping": torch.tensor([[4] * 16, [5] * 16], dtype=torch.int32),
        }


def test_autoregressive_feedback_and_page_state():
    state = adapter.StandaloneDecodeAdapter(Fixture())
    first = state.next_step()
    assert first.input_token_ids.tolist()[:2] == [10, 11]
    assert first.block_table.view(16, 4)[:, 1].eq(1).all()
    state.complete_step(first.expected_output_token_ids)
    second = state.next_step()
    assert second.input_token_ids.tolist()[:2] == [20, 21]
    state.complete_step(second.expected_output_token_ids)
    assert state.finished


def test_identical_requests_keep_independent_adapter_state():
    first = adapter.StandaloneDecodeAdapter(Fixture())
    second = adapter.StandaloneDecodeAdapter(Fixture())
    first_step = first.next_step()
    second_step = second.next_step()
    assert torch.equal(first_step.input_token_ids, second_step.input_token_ids)
    first.complete_step(first_step.expected_output_token_ids)
    assert first.next_step().index == 1
    with pytest.raises(RuntimeError, match="previous decode step"):
        second.next_step()
    second.complete_step(second_step.expected_output_token_ids)
    assert first.completed_steps == second.completed_steps == 1


def test_step_cannot_be_reused_or_completed_before_submission():
    state = adapter.StandaloneDecodeAdapter(Fixture())
    with pytest.raises(RuntimeError, match="no decode step"):
        state.complete_step(torch.zeros(16, dtype=torch.int32))
    state.next_step()
    with pytest.raises(RuntimeError, match="previous decode step"):
        state.next_step()


def test_sampled_mismatch_is_rejected_and_stream_remains_inflight():
    state = adapter.StandaloneDecodeAdapter(Fixture())
    state.next_step()
    with pytest.raises(ValueError, match="sampled token mismatch"):
        state.complete_step(torch.zeros(16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="previous decode step"):
        state.next_step()


def test_submit_step_uses_worker_submit_and_worker_id():
    state = adapter.StandaloneDecodeAdapter(Fixture())
    events = []

    class Orchestrator:
        def submit_next_level(self, *args, **kwargs):
            events.append((args, kwargs))

    class Worker:
        def register(self, callback, *, kind):
            assert kind == "orch"
            self.callback = callback
            return object()

        def submit(self, program, *, args, config):
            assert program is entry
            if args is None:
                raise ValueError("missing task args")
            self.callback(Orchestrator(), args, config)
            return SimpleNamespace(wait=lambda: None)

    worker = Worker()
    entry = state.register_step(worker, chip_handle="chip", worker_id=3)
    with pytest.raises(ValueError, match="missing task args"):
        state.submit_step(worker, entry=entry, task_args=None, config="cfg")
    for index in range(2):
        step, handle = state.submit_step(worker, entry=entry, task_args=index, config="cfg")
        assert step.index == index
        handle.wait()
        state.complete_step(step.expected_output_token_ids)
    assert events == [(("chip", index, "cfg"), {"worker": 3}) for index in range(2)]


@pytest.mark.parametrize("columns", [1, 8])
def test_single_and_padded_sample_columns(columns):
    state = adapter.StandaloneDecodeAdapter(Fixture())
    step = state.next_step()
    values = step.expected_output_token_ids[:, None].expand(-1, columns).clone()
    state.complete_step(values)
    assert state.completed_steps == 1
