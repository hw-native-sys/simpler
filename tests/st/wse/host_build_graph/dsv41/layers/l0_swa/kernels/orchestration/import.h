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
#pragma once
#include "../../../../common/orchestration/composition.h"

#define rt_submit_wse_task dsv41::orchestration::submit
#define aicpu_orchestration_config l0_hc_qa_config
#define aicpu_orchestration_entry l0_hc_qa_entry
#include "../../../../operators/hc_qa/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_qa_norm_config
#define aicpu_orchestration_entry l0_qa_norm_entry
#include "../../../../operators/qa_norm/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_window_qkv_config
#define aicpu_orchestration_entry l0_window_qkv_entry
#include "../../../../operators/window_qkv/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_window_cache_config
#define aicpu_orchestration_entry l0_window_cache_entry
#include "../../../../operators/window_cache/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_sparse_attn_config
#define aicpu_orchestration_entry l0_sparse_attn_entry
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_wo_input_config
#define aicpu_orchestration_entry l0_wo_input_entry
#include "../../../../operators/wo_input/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_wo_projection_config
#define aicpu_orchestration_entry l0_wo_projection_entry
#include "../../../../operators/wo_projection/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_hc_ffn_config
#define aicpu_orchestration_entry l0_hc_ffn_entry
#include "../../../../operators/hc_ffn/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_gate_config
#define aicpu_orchestration_entry l0_gate_entry
#include "../../../../operators/gate/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_ffn_config
#define aicpu_orchestration_entry l0_ffn_entry
#include "../../../../operators/ffn/kernels/orchestration/orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_transfer_config
#define aicpu_orchestration_entry l0_transfer_entry
#include "../../../../common/tensor_transfer_orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#define aicpu_orchestration_config l0_exchange_config
#define aicpu_orchestration_entry l0_exchange_entry
#include "../../../../common/exchange/native_orchestration.cpp"
#undef aicpu_orchestration_entry
#undef aicpu_orchestration_config
#undef rt_submit_wse_task
namespace hc_qa {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_hc_qa_entry);
}
}  // namespace hc_qa
namespace qa_norm {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_qa_norm_entry);
}
}  // namespace qa_norm
namespace window_qkv {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_window_qkv_entry);
}
}  // namespace window_qkv
namespace window_cache {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_window_cache_entry);
}
}  // namespace window_cache
namespace sparse_attn {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_sparse_attn_entry);
}
}  // namespace sparse_attn
namespace wo_input {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_wo_input_entry);
}
}  // namespace wo_input
namespace wo_projection {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_wo_projection_entry);
}
}  // namespace wo_projection
namespace hc_ffn {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_hc_ffn_entry);
}
}  // namespace hc_ffn
namespace gate {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_gate_entry);
}
}  // namespace gate
namespace ffn {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_ffn_entry);
}
}  // namespace ffn
namespace transfer {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_transfer_entry, 1800);
}
}  // namespace transfer
namespace exchange {
inline dsv41::orchestration::Tasks orchestration(const ChipTaskArgs &args) {
    return dsv41::orchestration::invoke(args, l0_exchange_entry, 1801);
}
}  // namespace exchange
