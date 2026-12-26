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
#include "callable.h"
#include "runtime_c_api.h"
#include "wse/chip_arg_limits.h"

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
    assert(simpler_init(ctx, 0, nullptr, 0, executor.data(), executor.size(), nullptr, 0, nullptr, nullptr, 0) == 0);
    // Native clients can submit a well-formed image that fits the signature
    // but exceeds one of the two fixed argument arrays.
    const auto *chip = reinterpret_cast<const ChipCallable *>(callable.data());
    auto reject_excess = [&](ArgDirection kind, int count) {
        std::vector<ArgDirection> signature(count, kind);
        const auto image = make_chip_callable(
            signature.data(), count, chip->func_name(), chip->binary_data(), chip->binary_size(), nullptr, nullptr, 0,
            chip->config_name(), {}, wse::ChipArgLimits::kMaxSignatureArgs
        );
        assert(simpler_register_callable(ctx, 1, image.data()) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    };
    reject_excess(ArgDirection::IN, wse::ChipArgLimits::kMaxTensorArgs + 1);
    reject_excess(ArgDirection::SCALAR, wse::ChipArgLimits::kMaxScalarArgs + 1);
    assert(simpler_register_callable(ctx, 1, callable.data()) == 0);

    wse::ChipArgs args{};
    assert(get_chip_args_size() == sizeof(args));
    CallConfig config{};
    // A regular file cannot be the first call's diagnostics directory.
    assert(std::strlen(argv[1]) < sizeof(config.output_prefix));
    std::strcpy(config.output_prefix, argv[1]);
    RuntimeHandle calls[2]{};
    int32_t cancel = 0;
    auto launch = [&](RuntimeHandle &call) {
        assert(posix_memalign(&call, get_runtime_alignment(), get_runtime_size()) == 0);
        std::memset(call, 0, get_runtime_size());
        NativeRunDescriptor run{};
        assert(simpler_prepare_run(ctx, call, 1, &args, &config, &run) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        ChipStorageTaskArgs default_args{};
        run.chip_args_size = sizeof(default_args);
        assert(simpler_run(ctx, call, 1, &default_args, &config, &run) == PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        run.chip_args_size = sizeof(args);
        assert(simpler_prepare_run(ctx, call, 1, &args, &config, &run) == 0);
        assert(simpler_bind_peer_cancel(ctx, call, &cancel) == 0);
        assert(simpler_launch_run(ctx, call) == 0);
    };
    launch(calls[0]);
    assert(simpler_wait_run_completion(ctx, calls[0]) == 0);
    assert(finalize_device(ctx) != 0);

    config.output_prefix[0] = '\0';
    // Deliberately reuse the complete descriptor while the first observation is live.
    launch(calls[1]);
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
