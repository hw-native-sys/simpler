/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
// Qwen3-14B decode using the shared 37-kernel signature and AUTO dependencies.
#include <algorithm>
#include "runtime.h"
#include "orchestration_api.h"

// All downstream readers of these buffers need the same complete set of writers.
// An ordinary INOUT joins that set once and becomes the producer for later reads.
template <typename... Tensors>
static void join_writers(const Tensors &...tensors) {
    CoreTaskArgs join;
    join.add_inout(tensors...);
    rt_submit_dummy_task(join);
}

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;
    return OrchestrationConfig{
        .expected_arg_count = 20,
    };
}

__attribute__((visibility("default"))) void qwen_auto_entry(const ChipTaskArgs &orch_args) {
    // External tensors
    const simpler::tmr::Tensor &ext_hidden_states = orch_args.tensor(0).ref();
    const simpler::tmr::Tensor &ext_input_rms_weight = orch_args.tensor(1).ref();
    const simpler::tmr::Tensor &ext_wq = orch_args.tensor(2).ref();
    const simpler::tmr::Tensor &ext_wk = orch_args.tensor(3).ref();
    const simpler::tmr::Tensor &ext_wv = orch_args.tensor(4).ref();
    const simpler::tmr::Tensor &ext_q_norm_weight = orch_args.tensor(5).ref();
    const simpler::tmr::Tensor &ext_k_norm_weight = orch_args.tensor(6).ref();
    const simpler::tmr::Tensor &ext_seq_lens = orch_args.tensor(7).ref();
    const simpler::tmr::Tensor &ext_block_table = orch_args.tensor(8).ref();
    const simpler::tmr::Tensor &ext_slot_mapping = orch_args.tensor(9).ref();
    const simpler::tmr::Tensor &ext_rope_cos = orch_args.tensor(10).ref();
    const simpler::tmr::Tensor &ext_rope_sin = orch_args.tensor(11).ref();
    const simpler::tmr::Tensor &ext_k_cache = orch_args.tensor(12).ref();
    const simpler::tmr::Tensor &ext_v_cache = orch_args.tensor(13).ref();
    const simpler::tmr::Tensor &ext_wo = orch_args.tensor(14).ref();
    const simpler::tmr::Tensor &ext_w_gate = orch_args.tensor(15).ref();
    const simpler::tmr::Tensor &ext_w_up = orch_args.tensor(16).ref();
    const simpler::tmr::Tensor &ext_w_down = orch_args.tensor(17).ref();
    const simpler::tmr::Tensor &ext_post_rms_weight = orch_args.tensor(18).ref();
    const simpler::tmr::Tensor &ext_out = orch_args.tensor(19).ref();

    // Dynamic-dim symbols (extent of the declaring argument)
    int64_t BLOCK_TABLE_FLAT_DYN = (int64_t)orch_args.tensor(8).ref().shapes[0];
    int64_t KV_CACHE_ROWS_DYN = (int64_t)orch_args.tensor(12).ref().shapes[0];

    SIMPLER_SCOPE(ScopeMode::AUTO) {
        uint32_t pa_metadata_ci_shapes[1] = {27840};
        TensorCreateInfo pa_metadata_ci(pa_metadata_ci_shapes, 1, DataType::UINT8);
        uint32_t pa_workspace_ci_shapes[1] = {66132544};
        TensorCreateInfo pa_workspace_ci(pa_workspace_ci_shapes, 1, DataType::UINT8);
        uint32_t cur_ci_shapes[2] = {16, 5120};
        TensorCreateInfo cur_ci(cur_ci_shapes, 2, DataType::FLOAT32);
        uint32_t normed_ci_shapes[2] = {16, 5120};
        TensorCreateInfo normed_ci(normed_ci_shapes, 2, DataType::BFLOAT16);
        TaskOutputTensors alloc_0 = alloc_tensors(pa_metadata_ci, pa_workspace_ci, cur_ci, normed_ci);
        const simpler::tmr::Tensor &pa_metadata = alloc_0.get_ref(0);
        const simpler::tmr::Tensor &pa_workspace = alloc_0.get_ref(1);
        const simpler::tmr::Tensor &cur = alloc_0.get_ref(2);
        const simpler::tmr::Tensor &normed = alloc_0.get_ref(3);
        int64_t pa_num_layers = 40;
        int64_t pa_num_pages = (KV_CACHE_ROWS_DYN / (pa_num_layers * 1024));
        int64_t pa_max_blocks = (BLOCK_TABLE_FLAT_DYN / 16);
        int32_t pa_num_pages_i32 = static_cast<int32_t>(pa_num_pages);
        int32_t pa_max_blocks_i32 = static_cast<int32_t>(pa_max_blocks);
        {
            CoreTaskArgs args;
            args.add_input(ext_seq_lens);
            args.add_output(pa_metadata);
            args.add_scalar(pa_max_blocks_i32);
            args.add_scalar(pa_num_pages_i32);
            args.launch_spec.set_block_num(1);
            args.set_allow_early_resolve(true);
            rt_submit_aiv_task(0, args);
        }
        int64_t cb0 = 0;
        {
            CoreTaskArgs args;
            args.add_output(cur);
            args.add_input(ext_hidden_states);
            args.add_scalar(cb0);
            rt_submit_aiv_task(1, args);
        }
        {
            CoreTaskArgs args;
            args.add_output(normed);
            args.add_input(cur);
            args.add_input(ext_input_rms_weight);
            args.launch_spec.set_block_num(5);
            args.set_allow_early_resolve(true);
            rt_submit_aiv_task(2, args);
        }
        simpler::tmr::Tensor current_hidden = cur;
        simpler::tmr::Tensor current_normed = normed;
        for (int64_t i = 0; i < 40; i += 1) {
            SIMPLER_SCOPE(ScopeMode::AUTO) {
                uint32_t next_hidden_ci_shapes[2] = {16, 5120};
                TensorCreateInfo next_hidden_ci(next_hidden_ci_shapes, 2, DataType::FLOAT32);
                uint32_t next_normed_ci_shapes[2] = {16, 5120};
                TensorCreateInfo next_normed_ci(next_normed_ci_shapes, 2, DataType::BFLOAT16);
                uint32_t inv_rms_states_ci_shapes[2] = {16, 1};
                TensorCreateInfo inv_rms_states_ci(inv_rms_states_ci_shapes, 2, DataType::FLOAT32);
                uint32_t q_proj_ci_shapes[2] = {16, 5120};
                TensorCreateInfo q_proj_ci(q_proj_ci_shapes, 2, DataType::FLOAT32);
                uint32_t k_proj_ci_shapes[2] = {16, 1024};
                TensorCreateInfo k_proj_ci(k_proj_ci_shapes, 2, DataType::FLOAT32);
                uint32_t v_proj_ci_shapes[2] = {16, 1024};
                TensorCreateInfo v_proj_ci(v_proj_ci_shapes, 2, DataType::FLOAT32);
                uint32_t q_tnd_flat_ci_shapes[2] = {640, 128};
                TensorCreateInfo q_tnd_flat_ci(q_tnd_flat_ci_shapes, 2, DataType::BFLOAT16);
                uint32_t attn_out_ci_shapes[2] = {16, 5120};
                TensorCreateInfo attn_out_ci(attn_out_ci_shapes, 2, DataType::BFLOAT16);
                TaskOutputTensors alloc_1 = alloc_tensors(
                    next_hidden_ci, next_normed_ci, inv_rms_states_ci, q_proj_ci, k_proj_ci, v_proj_ci, q_tnd_flat_ci,
                    attn_out_ci
                );
                const simpler::tmr::Tensor &next_hidden = alloc_1.get_ref(0);
                const simpler::tmr::Tensor &next_normed = alloc_1.get_ref(1);
                const simpler::tmr::Tensor &inv_rms_states = alloc_1.get_ref(2);
                const simpler::tmr::Tensor &q_proj = alloc_1.get_ref(3);
                const simpler::tmr::Tensor &k_proj = alloc_1.get_ref(4);
                const simpler::tmr::Tensor &v_proj = alloc_1.get_ref(5);
                const simpler::tmr::Tensor &q_tnd_flat = alloc_1.get_ref(6);
                const simpler::tmr::Tensor &attn_out = alloc_1.get_ref(7);
                int64_t next_gamma_idx = std::min<int64_t>((i + 1), 39);
                int64_t layer_hidden_base = (static_cast<int64_t>(i) * 5120);
                int64_t layer_inter_base = (static_cast<int64_t>(i) * 17408);
                int64_t num_layers_actual = 40;
                int64_t cache_rows = (int64_t)orch_args.tensor(12).ref().shapes[0];
                int64_t layer_cache_rows = (cache_rows / num_layers_actual);
                int64_t layer_cache_base = (static_cast<int64_t>(i) * layer_cache_rows);
                uint32_t q_norm_w_offsets[2] = {static_cast<uint32_t>(i), 0};
                uint32_t q_norm_w_shapes[2] = {
                    (q_norm_w_offsets[0] >= ext_q_norm_weight.shapes[0] ?
                         0u :
                         std::min<uint32_t>(1, ext_q_norm_weight.shapes[0] - q_norm_w_offsets[0])),
                    (q_norm_w_offsets[1] >= ext_q_norm_weight.shapes[1] ?
                         0u :
                         std::min<uint32_t>(128, ext_q_norm_weight.shapes[1] - q_norm_w_offsets[1]))
                };
                simpler::tmr::Tensor q_norm_w = ext_q_norm_weight.view(q_norm_w_shapes, q_norm_w_offsets);
                uint32_t k_norm_w_offsets[2] = {static_cast<uint32_t>(i), 0};
                uint32_t k_norm_w_shapes[2] = {
                    (k_norm_w_offsets[0] >= ext_k_norm_weight.shapes[0] ?
                         0u :
                         std::min<uint32_t>(1, ext_k_norm_weight.shapes[0] - k_norm_w_offsets[0])),
                    (k_norm_w_offsets[1] >= ext_k_norm_weight.shapes[1] ?
                         0u :
                         std::min<uint32_t>(128, ext_k_norm_weight.shapes[1] - k_norm_w_offsets[1]))
                };
                simpler::tmr::Tensor k_norm_w = ext_k_norm_weight.view(k_norm_w_shapes, k_norm_w_offsets);
                uint32_t down_acc_all_ci_shapes[2] = {16, 5120};
                TensorCreateInfo down_acc_all_ci(down_acc_all_ci_shapes, 2, DataType::FLOAT32);
                uint32_t gate_acc_all_ci_shapes[2] = {16, 17408};
                TensorCreateInfo gate_acc_all_ci(gate_acc_all_ci_shapes, 2, DataType::FLOAT32);
                uint32_t up_acc_all_ci_shapes[2] = {16, 17408};
                TensorCreateInfo up_acc_all_ci(up_acc_all_ci_shapes, 2, DataType::FLOAT32);
                uint32_t attn_proj_fp32_ci_shapes[2] = {16, 5120};
                TensorCreateInfo attn_proj_fp32_ci(attn_proj_fp32_ci_shapes, 2, DataType::FLOAT32);
                uint32_t post_norm_partial_ci_shapes[2] = {16, 5120};
                TensorCreateInfo post_norm_partial_ci(post_norm_partial_ci_shapes, 2, DataType::FLOAT32);
                uint32_t mlp_norm_in_ci_shapes[2] = {16, 5120};
                TensorCreateInfo mlp_norm_in_ci(mlp_norm_in_ci_shapes, 2, DataType::BFLOAT16);
                uint32_t inv_rms_tile_ci_shapes[2] = {16, 1};
                TensorCreateInfo inv_rms_tile_ci(inv_rms_tile_ci_shapes, 2, DataType::FLOAT32);
                uint32_t mlp_tile_ci_shapes[2] = {16, 17408};
                TensorCreateInfo mlp_tile_ci(mlp_tile_ci_shapes, 2, DataType::BFLOAT16);
                TaskOutputTensors alloc_2 = alloc_tensors(
                    down_acc_all_ci, gate_acc_all_ci, up_acc_all_ci, attn_proj_fp32_ci, post_norm_partial_ci,
                    mlp_norm_in_ci, inv_rms_tile_ci, mlp_tile_ci
                );
                const simpler::tmr::Tensor &down_acc_all = alloc_2.get_ref(0);
                const simpler::tmr::Tensor &gate_acc_all = alloc_2.get_ref(1);
                const simpler::tmr::Tensor &up_acc_all = alloc_2.get_ref(2);
                const simpler::tmr::Tensor &attn_proj_fp32 = alloc_2.get_ref(3);
                const simpler::tmr::Tensor &post_norm_partial = alloc_2.get_ref(4);
                const simpler::tmr::Tensor &mlp_norm_in = alloc_2.get_ref(5);
                const simpler::tmr::Tensor &inv_rms_tile = alloc_2.get_ref(6);
                const simpler::tmr::Tensor &mlp_tile = alloc_2.get_ref(7);
                SIMPLER_SCOPE(ScopeMode::AUTO) {
                    {
                        CoreTaskArgs args;
                        args.add_input(attn_out);
                        args.set_allow_early_resolve(true);
                        rt_submit_aiv_task(3, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_input(current_hidden);
                        args.add_inout(inv_rms_states);
                        args.set_allow_early_resolve(true);
                        rt_submit_aiv_task(4, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(q_proj);
                        args.set_allow_early_resolve(true);
                        rt_submit_aiv_task(5, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(q_proj);
                        args.add_input(current_normed);
                        args.add_input(ext_wq);
                        args.add_scalar(layer_hidden_base);
                        args.launch_spec.set_block_num(50);
                        args.set_allow_early_resolve(true);
                        rt_submit_aic_task(6, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(k_proj);
                        args.add_inout(v_proj);
                        rt_submit_aiv_task(7, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(down_acc_all);
                        args.add_inout(gate_acc_all);
                        args.add_inout(up_acc_all);
                        args.add_inout(attn_proj_fp32);
                        args.set_allow_early_resolve(true);
                        rt_submit_aiv_task(8, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(k_proj);
                        args.add_input(current_normed);
                        args.add_input(ext_wk);
                        args.add_scalar(layer_hidden_base);
                        args.launch_spec.set_block_num(10);
                        args.set_allow_early_resolve(true);
                        rt_submit_aic_task(9, args);
                    }
                    {
                        CoreTaskArgs args;
                        args.add_inout(v_proj);
                        args.add_input(current_normed);
                        args.add_input(ext_wv);
                        args.add_scalar(layer_hidden_base);
                        args.launch_spec.set_block_num(10);
                        args.set_allow_early_resolve(true);
                        rt_submit_aic_task(10, args);
                    }
                    uint32_t q_tnd_shapes[3] = {16, 40, 128};
                    simpler::tmr::Tensor q_tnd = q_tnd_flat.reshape(q_tnd_shapes, 3);
                    uint32_t attn_out_tnd_shapes[3] = {16, 40, 128};
                    simpler::tmr::Tensor attn_out_tnd = attn_out.reshape(attn_out_tnd_shapes, 3);
                    int64_t attention_core_num = 24;
                    {
                        CoreTaskArgs args;
                        args.add_inout(attn_out_tnd);
                        args.add_inout(q_tnd);
                        args.add_inout(ext_k_cache);
                        args.add_inout(ext_v_cache);
                        args.add_input(ext_block_table);
                        args.add_inout(pa_workspace);
                        args.add_inout(pa_metadata);
                        args.add_input(q_proj);
                        args.add_input(k_proj);
                        args.add_input(v_proj);
                        args.add_input(q_norm_w);
                        args.add_input(k_norm_w);
                        args.add_input(ext_rope_cos);
                        args.add_input(ext_rope_sin);
                        args.add_input(inv_rms_states);
                        args.add_input(ext_slot_mapping);
                        args.add_input(ext_seq_lens);
                        args.add_scalar(layer_cache_base);
                        MixedKernels mixed_11 = {11, 12, 12};
                        args.launch_spec.set_block_num(attention_core_num);
                        args.launch_spec.set_require_sync_start(true);
                        args.set_allow_early_resolve(true);
                        rt_submit_task(mixed_11, args);
                    }
                    // Both the direct splits and the SPMD blocks atomically add into the seeded output.
                    auto out_sum = attn_proj_fp32.with_parallel_group(1);
                    int64_t N_OUT_DIRECT = 26;
                    for (int64_t out_idx = 0; out_idx < N_OUT_DIRECT; out_idx += 1) {
                        int64_t n_out_proj = (out_idx / 5);
                        int64_t k_split_out = (out_idx % 5);
                        int64_t n_op = (n_out_proj * 512);
                        int64_t k_op = (k_split_out * 1024);
                        {
                            CoreTaskArgs args;
                            args.add_input(attn_out);
                            args.add_input(ext_wo);
                            args.add_inout(out_sum);
                            args.add_scalar(k_op);
                            args.add_scalar(layer_hidden_base);
                            args.add_scalar(n_op);
                            rt_submit_aic_task(13, args);
                        }
                    }
                    {
                        CoreTaskArgs args;
                        args.add_input(attn_out);
                        args.add_input(ext_wo);
                        args.add_inout(out_sum);
                        args.add_scalar(N_OUT_DIRECT);
                        args.add_scalar(layer_hidden_base);
                        args.launch_spec.set_block_num(24);
                        rt_submit_aic_task(14, args);
                    }
                    join_writers(attn_proj_fp32);

                    // Each residual kernel stores a distinct 1024-column band using the parent address.
                    auto norm_bands = mlp_norm_in.with_parallel_group(1);
                    auto partial_bands = post_norm_partial.with_parallel_group(1);
                    for (int band = 0; band < 5; ++band) {
                        int64_t k_base = band * 1024;
                        {
                            CoreTaskArgs args;
                            args.add_inout(norm_bands);
                            args.add_inout(partial_bands);
                            args.add_input(attn_proj_fp32);
                            args.add_input(current_hidden);
                            args.add_input(ext_post_rms_weight);
                            args.add_scalar(k_base);
                            args.add_scalar(i);
                            args.set_allow_early_resolve(true);
                            rt_submit_aiv_task(15 + band, args);
                        }
                    }
                    {
                        CoreTaskArgs args;
                        args.add_input(attn_proj_fp32);
                        args.add_input(current_hidden);
                        args.add_inout(inv_rms_tile);
                        rt_submit_aiv_task(20, args);
                    }
                    join_writers(mlp_norm_in);

                    // Each block covers one 1024-column band, with five atomic K splits.
                    auto gate_sum = gate_acc_all.with_parallel_group(1);
                    auto up_sum = up_acc_all.with_parallel_group(1);
                    for (int split = 0; split < 5; ++split) {
                        int64_t k_base = split * 1024;
                        {
                            CoreTaskArgs args;
                            args.add_input(mlp_norm_in);
                            args.add_input(ext_w_gate);
                            args.add_inout(gate_sum);
                            args.add_scalar(k_base);
                            args.add_scalar(layer_hidden_base);
                            args.launch_spec.set_block_num(17);
                            rt_submit_aic_task(21 + 2 * split, args);
                        }
                        {
                            CoreTaskArgs args;
                            args.add_input(mlp_norm_in);
                            args.add_input(ext_w_up);
                            args.add_inout(up_sum);
                            args.add_scalar(k_base);
                            args.add_scalar(layer_hidden_base);
                            args.launch_spec.set_block_num(17);
                            rt_submit_aic_task(22 + 2 * split, args);
                        }
                    }
                    join_writers(gate_acc_all, up_acc_all);

                    // SiLU stores disjoint bands. Down projection accumulates all 17 splits atomically.
                    auto silu_bands = mlp_tile.with_parallel_group(1);
                    for (int64_t n_out = 0; n_out < 17; n_out += 1) {
                        int64_t silu_n = (n_out * 1024);
                        {
                            CoreTaskArgs args;
                            args.add_input(inv_rms_tile);
                            args.add_inout(silu_bands);
                            args.add_input(gate_acc_all);
                            args.add_input(up_acc_all);
                            args.add_scalar(silu_n);
                            rt_submit_aiv_task(33, args);
                        }
                    }
                    join_writers(mlp_tile);

                    auto down_sum = down_acc_all.with_parallel_group(1);
                    for (int64_t n_out = 0; n_out < 5; n_out += 1) {
                        int64_t down_n = (n_out * 1024);
                        for (int64_t k_split = 0; k_split < 17; k_split += 1) {
                            int64_t down_k = (k_split * 1024);
                            {
                                CoreTaskArgs args;
                                args.add_input(mlp_tile);
                                args.add_input(ext_w_down);
                                args.add_inout(down_sum);
                                args.add_scalar(down_k);
                                args.add_scalar(layer_inter_base);
                                args.add_scalar(down_n);
                                args.set_allow_early_resolve(true);
                                rt_submit_aic_task(34, args);
                            }
                        }
                    }
                }
                {
                    CoreTaskArgs args;
                    args.add_input(down_acc_all);
                    args.add_input(post_norm_partial);
                    args.add_inout(next_hidden);
                    args.add_input(ext_input_rms_weight);
                    args.add_inout(next_normed);
                    args.add_scalar(next_gamma_idx);
                    args.launch_spec.set_block_num(5);
                    args.set_allow_early_resolve(true);
                    rt_submit_aiv_task(35, args);
                }
                current_hidden = next_hidden;
                current_normed = next_normed;
            }
        }
        int64_t ob0 = 0;
        {
            CoreTaskArgs args;
            args.add_output(ext_out);
            args.add_input(current_hidden);
            args.add_scalar(ob0);
            rt_submit_aiv_task(36, args);
        }
    }
}
}  // extern "C"
