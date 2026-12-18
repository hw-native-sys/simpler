#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Paged attention — tensormap_and_ringbuffer test (production scale, bfloat16).

AIC+AIV mixed execution with online softmax paged attention.
Production-scale cases for A5 hardware validation.
"""

import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import TensorTransfer

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.goldens.paged_attention import compute_golden as _pa_compute_golden
from simpler_setup.goldens.paged_attention import generate_inputs as _pa_generate_inputs


@scene_test(level=2, runtime="host_build_graph")
class TestPagedAttentionHostBuildGraphA5(SceneTestCase):
    """Paged attention with tensormap_and_ringbuffer runtime on A5."""

    RTOL = 1e-3
    ATOL = 1e-3

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/paged_attention_orch.cpp",
            "function_name": "build_paged_attention_graph",
            "signature": [D.IN, D.IN, D.IN, D.IN, D.IN, D.OUT, D.IN, D.IN],
        },
        "incores": [
            {
                "func_id": 0,
                "name": "QK",
                "source": "kernels/aic/aic_qk_matmul.cpp",
                "core_type": "aic",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 2,
                "name": "PV",
                "source": "kernels/aic/aic_pv_matmul.cpp",
                "core_type": "aic",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "name": "SF",
                "source": "kernels/aiv/aiv_softmax_prepare.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT, D.OUT, D.OUT],
            },
            {
                "func_id": 3,
                "name": "UP",
                "source": "kernels/aiv/aiv_online_update.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.IN, D.INOUT, D.INOUT, D.INOUT, D.INOUT],
            },
        ],
    }

    CASES = [
        {
            "name": "Case1",
            "platforms": ["a5"],
            "manual": True,
            "config": {
                "runtime_env": {
                    "ring_task_window": 131072,
                }
            },
            "params": {
                "batch": 256,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 128,
                "block_size": 128,
                "context_len": 8192,
                "max_model_len": 32768,
                "dtype": "bfloat16",
            },
        },
        {
            "name": "Case2",
            "platforms": ["a5"],
            "manual": True,
            "config": {
                "runtime_env": {
                    "ring_task_window": 65536,
                }
            },
            "params": {
                "batch": 64,
                "num_heads": 64,
                "kv_head_num": 1,
                "head_dim": 128,
                "block_size": 64,
                "context_len": 8192,
                "max_model_len": 32768,
                "dtype": "bfloat16",
            },
        },
        {
            "name": "Case3",
            "platforms": ["a5"],
            "manual": True,
            "config": {
                "runtime_env": {
                    "ring_task_window": 65536,
                }
            },
            "params": {
                "batch": 64,
                "num_heads": 64,
                "kv_head_num": 1,
                "head_dim": 256,
                "block_size": 64,
                "context_len": 8192,
                "max_model_len": 32768,
                "dtype": "bfloat16",
            },
        },
        {
            "name": "SmallCase1",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5"],
            "params": {
                "batch": 1,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 16,
                "block_size": 16,
                "context_len": 33,
                "max_model_len": 256,
                "dtype": "bfloat16",
            },
        },
        {
            # Device operands use child memory; host graph controls are
            # separate HOST/NONE arguments even in this variant.
            "name": "SmallCase1ChildMemory",
            "platforms": ["a5sim", "a5"],
            "params": {
                "batch": 1,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 16,
                "block_size": 16,
                "context_len": 33,
                "max_model_len": 256,
                "dtype": "bfloat16",
                "child_memory": True,
            },
        },
        {
            "name": "SmallCase2",
            "platforms": ["a5sim", "a5"],
            "manual": True,
            "params": {
                "batch": 1,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 16,
                "block_size": 16,
                "context_len": 128,
                "max_model_len": 256,
                "dtype": "bfloat16",
            },
        },
        {
            "name": "SmallCaseVarSeq2",
            "platforms": ["a5sim", "a5"],
            "manual": True,
            "params": {
                "batch": 2,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 16,
                "block_size": 16,
                "context_len": 33,
                "context_lens_list": [33, 17],
                "max_model_len": 256,
                "dtype": "bfloat16",
            },
        },
        {
            "name": "SmallCaseVarSeq4",
            "platforms": ["a5sim", "a5"],
            "manual": True,
            "params": {
                "batch": 4,
                "num_heads": 16,
                "kv_head_num": 1,
                "head_dim": 16,
                "block_size": 16,
                "context_len": 128,
                "context_lens_list": [33, 64, 128, 15],
                "max_model_len": 256,
                "dtype": "bfloat16",
            },
        },
    ]

    def generate_args(self, params):
        inputs = _pa_generate_inputs(params)
        child_memory = params.get("child_memory", False)
        specs = []
        for name, val in inputs:
            if isinstance(val, torch.Tensor):
                specs.append(TensorArg(name, val, child_memory=child_memory))
            else:
                specs.append(Scalar(name, val))
        tensors = [s for s in specs if isinstance(s, TensorArg)]
        scalars = [s for s in specs if isinstance(s, Scalar)]
        by_name = {s.name: s.value for s in tensors}
        tensors.append(TensorArg("host_context_lens", by_name["context_lens"].clone(), transfer=TensorTransfer.NONE))
        tensors.append(TensorArg("host_block_table", by_name["block_table"].clone(), transfer=TensorTransfer.NONE))
        return TaskArgsBuilder(*tensors, *scalars)

    def compute_golden(self, args, params):
        tensors = {s.name: s.value for s in args.specs if isinstance(s, TensorArg)}
        _pa_compute_golden(tensors, params)
        for s in args.specs:
            if isinstance(s, TensorArg) and s.name in tensors:
                getattr(args, s.name)[:] = tensors[s.name]


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
