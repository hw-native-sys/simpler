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

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "call_config.h"
#include "runtime_c_api.h"
#include "task_args.h"

static std::vector<uint8_t> read_binary(const char *path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return {std::istreambuf_iterator<char>(input), {}};
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const auto callable = read_binary(argv[1]);
    const auto executor = read_binary(argv[2]);
    auto ctx = create_device_context();
    assert(ctx);
    assert(simpler_init(ctx, 0, nullptr, 0, executor.data(), executor.size(), nullptr, 0, nullptr, 0, nullptr, 0) == 0);
    assert(simpler_register_callable(ctx, 1, callable.data()) == 0);

    ChipStorageTaskArgs args{};
    CallConfig config{};
    // A regular file cannot be the first call's diagnostics directory.
    assert(std::strlen(argv[1]) < sizeof(config.output_prefix));
    std::strcpy(config.output_prefix, argv[1]);
    RuntimeHandle calls[2]{};
    int32_t cancel = 0;
    auto launch = [&](RuntimeHandle &call, uint64_t id) {
        assert(posix_memalign(&call, get_runtime_alignment(), get_runtime_size()) == 0);
        std::memset(call, 0, get_runtime_size());
        NativeRunDescriptor run{};
        run.run_id = run.run_epoch = run.dispatch_id = run.generation = id;
        assert(simpler_prepare_run(ctx, call, 1, &args, &config, &run) == 0);
        assert(simpler_bind_peer_cancel(ctx, call, &cancel) == 0);
        assert(simpler_launch_run(ctx, call) == 0);
    };
    launch(calls[0], 1);
    assert(simpler_wait_run_completion(ctx, calls[0]) == 0);
    assert(finalize_device(ctx) != 0);

    config.output_prefix[0] = '\0';
    launch(calls[1], 2);
    assert(simpler_wait_run(ctx, calls[1]) == 0);
    cancel = 1;
    assert(simpler_poll_run(ctx, calls[1]) == SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    assert(finalize_device(ctx) != 0);
    // Both executions retired on the same slot. The first still owns its observation.
    assert(simpler_finalize_run(ctx, calls[1]) == 0);
    assert(finalize_device(ctx) != 0);
    assert(simpler_wait_run(ctx, calls[0]) == PTO_RUNTIME_ERR_INTERNAL);
    assert(simpler_finalize_run(ctx, calls[0]) == PTO_RUNTIME_ERR_INTERNAL);
    for (auto call : calls)
        std::free(call);
    assert(finalize_device(ctx) == 0);
    destroy_device_context(ctx);
}
