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
#include "import.h"
#include "l0_bindings.h"

namespace l0 {
inline constexpr uint32_t core_count = 30;
inline constexpr int32_t fence_kernel = 1802;
inline dsv41::orchestration::CompositionConfig composition_config(const ChipTaskArgs &args) {
    std::vector<uint32_t> devices;
    const auto mask = args.scalar<uint32_t>(0);
    for (uint32_t device = 0; device < 16; ++device)
        if (mask & (1u << device)) devices.push_back(device);
    if (devices.size() != 4) throw std::invalid_argument("L0 requires four physical Devices");
    return {std::move(devices), {19, {0}}, fence_kernel, "l0", transfer::orchestration, exchange::orchestration};
}
}  // namespace l0

using dsv41::orchestration::joined;

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = l0::core_count + 2};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition layer(l0::composition_config(args));
    auto hc0 = layer.step("hc0", l0::bindings::hc0(args), hc_qa::orchestration, {});
    auto hc1 = layer.step("hc1", l0::bindings::hc1(args), hc_qa::orchestration, hc0);
    auto hc2 = layer.step("hc2", l0::bindings::hc2(args), hc_qa::orchestration, hc1);
    auto hidden = layer.gather("hidden", l0::bindings::hidden_pub(args), l0::bindings::hidden_get(args), hc2);
    auto hc3 = layer.step("hc3", l0::bindings::hc3(args), hc_qa::orchestration, hidden);
    auto hc4 = layer.step("hc4", l0::bindings::hc4(args), hc_qa::orchestration, hc3);
    auto front = layer.step("hc5", l0::bindings::hc5(args), hc_qa::orchestration, hc4);

    // Source scopes: Q/QA [:80], KV [80:120], cache [80:112].
    // These compute branches use disjoint Cores; neither depends on the other's completion.
    auto qa_input =
        layer.transfer("qa_input", l0::bindings::qa_input_pub(args), l0::bindings::qa_input_get(args), front);
    auto qa = layer.step("qa", l0::bindings::qa(args), qa_norm::orchestration, qa_input);
    auto qr_codes = layer.gather("qr_codes", l0::bindings::qr_codes_pub(args), l0::bindings::qr_codes_get(args), qa);
    auto qr_scales =
        layer.gather("qr_scales", l0::bindings::qr_scales_pub(args), l0::bindings::qr_scales_get(args), qr_codes);
    auto query = layer.call(l0::bindings::query(args), window_qkv::orchestration, qr_scales);

    auto kv0 = layer.step("kv0", l0::bindings::kv0(args), window_qkv::orchestration, front);
    auto kv1 = layer.step("kv1", l0::bindings::kv1(args), window_qkv::orchestration, kv0);
    auto kv2 = layer.step("kv2", l0::bindings::kv2(args), window_qkv::orchestration, kv1);
    auto cache_input =
        layer.transfer("cache_input", l0::bindings::cache_input_pub(args), l0::bindings::cache_input_get(args), kv2);
    auto cache = layer.step("cache", l0::bindings::cache(args), window_cache::orchestration, cache_input);
    // Delivery targets include KV Cores: wait for both branches before those shared-Core tasks.
    auto query_views = layer.gather(
        "query_views", l0::bindings::query_views_pub(args), l0::bindings::query_views_get(args), joined(query, cache)
    );
    auto windows =
        layer.gather("windows", l0::bindings::windows_pub(args), l0::bindings::windows_get(args), query_views);
    auto attention = layer.step("swa", l0::bindings::swa(args), sparse_attn::orchestration, windows);

    auto wo_input = layer.transfer(
        "wo_input_move", l0::bindings::wo_input_move_pub(args), l0::bindings::wo_input_move_get(args), attention
    );
    wo_input = layer.gather(
        "wo_input_gather", l0::bindings::wo_input_gather_pub(args), l0::bindings::wo_input_gather_get(args), wo_input
    );
    wo_input = layer.step("wo27", l0::bindings::wo27(args), wo_input::orchestration, wo_input);
    wo_input = layer.step("wo28", l0::bindings::wo28(args), wo_input::orchestration, wo_input);
    auto projection = layer.transfer(
        "wo_projection_move", l0::bindings::wo_projection_move_pub(args), l0::bindings::wo_projection_move_get(args),
        wo_input
    );
    projection = layer.gather(
        "wo_projection_gather", l0::bindings::wo_projection_gather_pub(args),
        l0::bindings::wo_projection_gather_get(args), projection
    );
    projection = layer.step("wo101", l0::bindings::wo101(args), wo_projection::orchestration, projection);
    projection = layer.step("wo1101", l0::bindings::wo1101(args), wo_projection::orchestration, projection);
    auto mixed = layer.transfer(
        "hc_ffn_move", l0::bindings::hc_ffn_move_pub(args), l0::bindings::hc_ffn_move_get(args), projection
    );
    mixed = layer.gather(
        "hc_ffn_gather", l0::bindings::hc_ffn_gather_pub(args), l0::bindings::hc_ffn_gather_get(args), mixed
    );
    mixed = layer.step("hc34", l0::bindings::hc34(args), hc_ffn::orchestration, mixed);
    mixed = layer.step("hc35", l0::bindings::hc35(args), hc_ffn::orchestration, mixed);
    mixed = layer.step("hc135", l0::bindings::hc135(args), hc_ffn::orchestration, mixed);
    mixed = layer.step("hc36", l0::bindings::hc36(args), hc_ffn::orchestration, mixed);

    auto routed =
        layer.transfer("gate_move", l0::bindings::gate_move_pub(args), l0::bindings::gate_move_get(args), mixed);
    routed = layer.step("gate38", l0::bindings::gate38(args), gate::orchestration, routed);
    routed = layer.gather(
        "gate_publish", l0::bindings::gate_publish_pub(args), l0::bindings::gate_publish_get(args), routed
    );
    routed = layer.step("gate39", l0::bindings::gate39(args), gate::orchestration, routed);
    routed = layer.step("gate139", l0::bindings::gate139(args), gate::orchestration, routed);
    routed = layer.step("gate40", l0::bindings::gate40(args), gate::orchestration, routed);
    routed = layer.gather("gate_roots", l0::bindings::gate_roots_pub(args), l0::bindings::gate_roots_get(args), routed);
    routed = layer.step("gate41", l0::bindings::gate41(args), gate::orchestration, routed);
    routed = layer.step("gate42", l0::bindings::gate42(args), gate::orchestration, routed);
    routed = layer.gather(
        "gate_dispatch", l0::bindings::gate_dispatch_pub(args), l0::bindings::gate_dispatch_get(args), routed
    );
    routed = layer.step("gate43", l0::bindings::gate43(args), gate::orchestration, routed);

    auto expert =
        layer.transfer("ffn_move", l0::bindings::ffn_move_pub(args), l0::bindings::ffn_move_get(args), routed);
    expert =
        layer.transfer("ffn_counts", l0::bindings::ffn_counts_pub(args), l0::bindings::ffn_counts_get(args), expert);
    expert = layer.step("ffn_clear_up", l0::bindings::ffn_clear_up(args), ffn::orchestration, expert);
    expert = layer.step("ffn44", l0::bindings::ffn44(args), ffn::orchestration, expert);
    expert = layer.step("ffn_up_ready", l0::bindings::ffn_up_ready(args), ffn::orchestration, expert);
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto suffix = std::to_string(slot);
        expert = layer.gather(
            "ffn_hidden" + suffix, l0::bindings::ffn_hidden_pub(args, slot), l0::bindings::ffn_hidden_get(args, slot),
            expert
        );
        expert = layer.step("ffn46_" + suffix, l0::bindings::ffn46(args, slot), ffn::orchestration, expert);
    }
    expert = layer.step("ffn_down_ready", l0::bindings::ffn_down_ready(args), ffn::orchestration, expert);
    expert = layer.step("ffn47", l0::bindings::ffn47(args), ffn::orchestration, expert);
    expert = layer.step("ffn_publish_ready", l0::bindings::ffn_publish_ready(args), ffn::orchestration, expert);
    for (unsigned slot = 0; slot < 4; ++slot) {
        const auto suffix = std::to_string(slot);
        expert = layer.gather(
            "ffn_publish" + suffix, l0::bindings::ffn_publish_pub(args, slot),
            l0::bindings::ffn_publish_get(args, slot), expert
        );
        expert = layer.step("ffn48_" + suffix, l0::bindings::ffn48(args, slot), ffn::orchestration, expert);
    }
}
