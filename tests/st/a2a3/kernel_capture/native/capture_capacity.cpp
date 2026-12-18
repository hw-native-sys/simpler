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

#include "capture_capacity_fixture.h"
using namespace simpler::capture_test;
int main(int argc, char **argv) {
    // Three private TMR heaps fit with metadata. A fourth heap plus
    // metadata exceeds the budget until the retained models are released.
    CaptureFixture fixture(argc, argv, 3, workspace_budget / 4);
    if (fixture.tmr) {
        auto &model = fixture.models[0];
        check(fixture.prepare(model), "prepare-eager");
        fixture.enqueue_ordered_inputs(model, 23);
        check(simpler_submit_run_on_stream(fixture.context, model.run, fixture.caller), "submit-eager");
        require(last_launch_has_inline_runtime(), "eager-inline-runtime");
        fixture.complete_ordered_output(model, 23);
        check(simpler_finalize_run(fixture.context, model.run), "finalize-eager");
        model.run = nullptr;
        fixture.poison(model);
        std::printf("TMR_CALLER_EAGER_PASS\n");
    }
    for (auto &model : fixture.models) {
        check(fixture.prepare(model), "prepare-capture");
        fixture.unchanged(model);
        fixture.record(model);
    }
    for (const auto &model : fixture.models)
        fixture.unchanged(model);
    fixture.report("three-models-grant-two");
    for (size_t i = 0; i < fixture.models.size(); ++i)
        fixture.replay(fixture.models[i], static_cast<int>(i));
    const auto before_budget = fixture.report("before-refusal");
    const auto before = launch_counts();
    require(before.core > 0 && before.cpu > 0, "launch-observer-reached");
    Model refused;
    refused.output = fixture.models[0].output;
    const int rc = fixture.prepare(refused, fixture.tmr ? 0 : workspace_budget * 2);
    std::printf("workspace-refusal rc=%d accepted=%d\n", rc, fixture.accepted);
    require(
        rc == (fixture.tmr ? SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE : PTO_RUNTIME_ERR_INVALID_ARGUMENT),
        "typed-workspace-refusal"
    );
    require(fixture.accepted == 0 && launch_counts() == before, "refusal-before-kernel-submission");
    const auto after_budget = fixture.report("after-refusal");
    require(
        after_budget.reserved_bytes <= before_budget.reserved_bytes &&
            after_budget.live_blocked == before_budget.live_blocked,
        "refusal-budget-balanced"
    );
    std::printf(
        "refusal-launch-counts core_before=%llu core_after=%llu cpu_before=%llu cpu_after=%llu\n",
        static_cast<unsigned long long>(before.core), static_cast<unsigned long long>(launch_counts().core),
        static_cast<unsigned long long>(before.cpu), static_cast<unsigned long long>(launch_counts().cpu)
    );
    require(
        simpler_unregister_callable(fixture.context, 0) == PTO_RUNTIME_ERR_INVALID_STATE, "refusal-keeps-live-callable"
    );
    for (size_t i = 0; i < fixture.models.size(); ++i)
        fixture.replay(fixture.models[i], static_cast<int>(i + 10));
    for (auto &model : fixture.models)
        fixture.release(model);
    fixture.report("released-three");
    fixture.poison(fixture.models[0]);
    check(fixture.prepare(fixture.models[0]), "readmit-capture");
    fixture.record(fixture.models[0]);
    fixture.replay(fixture.models[0], 20);
    fixture.release(fixture.models[0]);
    fixture.close();
    if (fixture.tmr) std::printf("TMR_CALLER_STREAM_ORDER_PASS\n");
    std::printf(
        "CAPTURE_WORKSPACE_CAPACITY_PASS runtime=%s budget=%llu models=3 grants=2 offset_views=2 refused=%d "
        "recovered=1\n",
        argv[6], static_cast<unsigned long long>(workspace_budget), rc
    );
}
