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
#include "host_runner.h"
#include "sim_run_completion.h"
#include "launch.h"
#include "sram_storage.h"
#include "dma_engine.h"
#include "group_service.h"

namespace wse {
class UrmaService;
}  // namespace wse

class DeviceRunner : public WseHostRunner {
public:
    DeviceRunner();
    explicit DeviceRunner(wse::SramStorage::DeviceGroup group);
    void bind_group_memory(int32_t device_id) override;
    void *allocate_tensor(size_t bytes) override;
    void initialize_fixed_memory() override;
    std::vector<wse::GlobalMemoryWindow> global_memory_windows() const override {
        return sram_.global_memory_windows();
    }
    std::vector<wse::SramAllocation> sram_allocations() const override { return sram_.allocations(); }
    std::vector<wse::KernelSyncWindow> kernel_sync_windows() const override { return sram_.kernel_sync_windows(); }
    wse::MemoryWindow fixed_memory_window(int32_t core, int32_t device = -1) const {
        return sram_.window(core, device);
    }
    wse::MemoryWindow fixed_logical_window(int32_t core) const { return sram_.logical_window(core); }
    uint32_t fixed_logical_core_count() const { return sram_.core_count(); }
    bool supports_group_urma() const override { return bool(urma_service_); }
    void prepare_batcher_peers() { sram_.prepare_peer_batchers(); }
    void *allocate_graph_storage(size_t bytes) override;
    void free_graph_storage(void *ptr) override;
    size_t committed_device_memory() const override;
    void *acquire_child_memory_host_view(void *ptr, size_t bytes) override;
    int device_memset(void *ptr, int value, size_t bytes) override;
    void free_tensor(void *ptr) override;
    int copy_to_device(void *ptr, const void *host, size_t bytes) override;
    int copy_from_device(void *host, const void *ptr, size_t bytes) override;
    ~DeviceRunner() override;
    const char *cpu_sim_target_family() const override { return "wsesim"; }
    int prepare_launch_shape(Runtime &, const CallConfig &) override;
    std::unique_ptr<wse::GroupRun> begin_submission(const NativeRunDescriptor &native) override {
        if (!group_service_) throw std::logic_error("WSE Device has no initialized group service");
        return group_service_->begin_submission(native);
    }
    int prepare_execution(
        Runtime &, const CallConfig &, const NativeRunIdentity &, const NativeRunDescriptor &,
        std::unique_ptr<wse::GroupRun>, std::unique_ptr<PreparedExecution> *
    ) override;
    void abandon_prepared_execution(PreparedExecution &) noexcept override;
    int poll_execution(const ActiveExecution &) override;
    int request_peer_cancel(const ActiveExecution &active) override;
    DrainOutcome drain_execution(ActiveExecution &) override;
    int finalize() override;

    wse::MemoryWindow import_gm_range(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes);
    void release_gm_range(uint64_t token);

private:
    WseLaunchTransactionResult launch_execution_impl(PreparedExecution &, WseLaunchPermit) override;
    int ensure_binaries_loaded() override;
    void cleanup_run() noexcept;
    void clear_fixed_memory();
    void unload_executor();
    wse::SramStorage sram_;
    std::unique_ptr<wse::GroupService> group_service_;
    std::vector<std::unique_ptr<wse::DmaEngine>> dma_engines_;
    std::unique_ptr<wse::BatcherDmaEngine> batcher_dma_;
    std::unique_ptr<wse::UrmaService> urma_service_;
    MemoryAllocator host_graph_storage_;
    struct ActiveRun;
    std::unique_ptr<ActiveRun> active_run_;
    simpler::common::sim_host::SimRunCompletion completion_;
    decltype(&wse_create_run_with_gm_windows) create_run_{nullptr};
    decltype(&wse_destroy_run) destroy_run_{nullptr};
    decltype(&wse_cancel_run) cancel_run_{nullptr};
    decltype(&wse_dma_visible) dma_visible_{nullptr};
    decltype(&wse_execute_pe) execute_pe_{nullptr};
    decltype(&wse_execute_core) execute_core_{nullptr};
    decltype(&wse_run_events) run_events_{nullptr};
    decltype(&wse_completed_tasks) completed_tasks_{nullptr};
    decltype(&wse_runtime_used) runtime_used_{nullptr};
    decltype(&wse_memory_sections) memory_sections_{nullptr};
    decltype(&wse_sync_records) sync_records_{nullptr};
    decltype(&wse_control_address) control_address_{nullptr};
};
