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
#include "launch.h"
#include "runtime_c_api.h"
#include "wse/counter_types.h"
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace wse {
class CounterRun;
class CounterService {
public:
    CounterService(std::string directory, std::vector<int32_t> devices, uint32_t device);
    std::unique_ptr<CounterRun>
    prepare(const WseGraphDescriptor &, const NativeRunDescriptor &, const BarrierTracePort & = {});
    CounterPort port();
    void abort(const char *) noexcept;

private:
    friend class CounterRun;
    struct Mapping;
    CounterRef bind(uint32_t);
    std::shared_ptr<Mapping> lookup(CounterRef);
    void clear(uint64_t) noexcept;
    std::string directory_;
    std::vector<int32_t> devices_;
    uint32_t device_;
    std::mutex mutex_;
    uint64_t generation_{0};
    std::vector<std::shared_ptr<Mapping>> active_;
};
class CounterRun {
public:
    ~CounterRun();
    void await_ready();

private:
    friend class CounterService;
    explicit CounterRun(CounterService &service) :
        service_(service) {}
    CounterService &service_;
    uint64_t generation_{};
    std::vector<std::shared_ptr<CounterService::Mapping>> mappings_;
    bool ready_{};
};
}  // namespace wse
