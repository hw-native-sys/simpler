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
#define main unused_a2a3_lifecycle_main
#include "../a2a3/toolkit/a2a3_domain_lifecycle_host.cpp"
#undef main

#include <filesystem>
#include <signal.h>
#include <sys/wait.h>
#include <driver/ascend_hal_base.h>

namespace {
uint32_t expected_counter_device = 0;
}

extern "C" drvError_t halMemcpy(void *out, size_t capacity, void *in, size_t bytes, struct memcpy_info *info) {
    assert(info != nullptr && info->dir == DRV_MEMCPY_DEVICE_TO_HOST);
    assert(info->devid == expected_counter_device && info->reserve[0] == 0 && info->reserve[1] == 0);
    assert(capacity == sizeof(uint32_t) && bytes == sizeof(uint32_t));
    if (in == fail_device_read) return DRV_ERROR_INVALID_VALUE;
    const auto value = rdma_fixture::counter_value(reinterpret_cast<uint64_t>(in));
    std::memcpy(out, &value, bytes);
    return DRV_ERROR_NONE;
}

namespace {

struct TestDomain {
    std::unique_ptr<CommHandle_> handle = std::make_unique<CommHandle_>();
    std::string folder;
    uint64_t context = 0;
    uint64_t window = 0;
    size_t size = 0;

    TestDomain() {
        const char *tmp = std::getenv("TMPDIR");
        const std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/simpler-rdma-ut-XXXXXX";
        std::vector<char> pattern(tmpl.begin(), tmpl.end());
        pattern.push_back('\0');
        assert(mkdtemp(pattern.data()));
        folder = pattern.data();
        handle->rootinfo_path = folder + "/root";
        handle->run_token = 7;
        handle->rank = 0;
        handle->nranks = 1;
        handle->hccl_comm = reinterpret_cast<HcclComm>(uintptr_t{1});
    }
    ~TestDomain() { std::filesystem::remove_all(folder); }

    int allocate(uint32_t port = 0) {
        const uint32_t ranks[]{0};
        const CommWorkspaceConfig options{1, 0, COMM_CCU_MODE_SCHED, 2, port, {}};
        return comm_alloc_domain_windows(
            handle.get(), 1, ranks, 1, 0, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA), &context, &window, &size,
            &options
        );
    }
    int release(bool abort = false) {
        return abort ? comm_abort_domain_windows(handle.get(), 1, 1, 0) :
                       comm_release_domain_windows(handle.get(), 1, 1, 0);
    }
};

void test_exchange() {
    TestDomain domain;
    DomainAllocation left, right;
    for (auto *owner : {&left, &right}) {
        owner->nranks = 2;
        owner->rdma_rootinfo = domain.handle->rootinfo_path;
        owner->rdma_run_token = 7;
        owner->rdma_allocation_id = 1;
        owner->rdma_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    }
    left.rank = 0;
    right.rank = 1;
    const uint32_t sent[2]{0x12003400, 0xab00cd00};
    uint32_t received[2][2]{};
    auto a = std::async(std::launch::async, [&] {
        return domain_host_all_gather(&left, &sent[0], 4, received[0]);
    });
    auto b = std::async(std::launch::async, [&] {
        return domain_host_all_gather(&right, &sent[1], 4, received[1]);
    });
    assert(a.get() && b.get());
    for (const auto &values : received)
        assert(values[0] == sent[0] && values[1] == sent[1]);
    left.rdma_deadline = std::chrono::steady_clock::now();
    assert(!domain_host_all_gather(&left, &sent[0], 4, received[0]));
}

void test_failed_allocation_notifies_peer(
    int failing_call, rdma_fixture::WorkspaceMutation mutate_workspace = nullptr
) {
    TestDomain domain;
    std::array<pid_t, 2> children{};
    for (int rank = 0; rank < 2; ++rank) {
        children[rank] = fork();
        assert(children[rank] >= 0);
        if (children[rank] != 0) continue;
        domain.handle->rank = rank;
        domain.handle->nranks = 2;
        if (rank == 0) {
            fail_device_alloc_call = failing_call;
            fail_device_memset = failing_call == 0;
            rdma_fixture::mutate_workspace = mutate_workspace;
        }
        const uint32_t ranks[]{0, 1};
        CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED, 1, 0, {}};
        std::snprintf(config.rdma_local_ip, sizeof(config.rdma_local_ip), "192.0.2.%d", rank + 1);
        const auto start = std::chrono::steady_clock::now();
        const auto rc = comm_alloc_domain_windows(
            domain.handle.get(), 1, ranks, 2, rank, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA), &domain.context,
            &domain.window, &domain.size, &config
        );
        assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(3));
        assert(domain.context == 0 && domain.window == 0);
        assert(comm_abort_domain_windows(domain.handle.get(), 1, 2, rank) == 0);
        assert(mappings.empty() && rdma_fixture::providers == 0 && rdma_fixture::bootstrap_devices == 0);
        _exit(0);
    }
    bool passed = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    for (const auto pid : children) {
        int status = 0;
        while (waitpid(pid, &status, WNOHANG) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                kill(pid, SIGKILL);  // Only this fixture's own child can be terminated.
                waitpid(pid, &status, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        passed = passed && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    assert(passed);
}

void test_workspace_metadata(bool mismatch, const std::string &release_fault = {}) {
    TestDomain domain;
    std::array<pid_t, 2> children{};
    for (int rank = 0; rank < 2; ++rank) {
        children[rank] = fork();
        assert(children[rank] >= 0);
        if (children[rank] != 0) continue;
        // Domain rank order differs from global rank order.
        domain.handle->rank = 1 - rank;
        domain.handle->nranks = 2;
        const uint32_t ranks[]{1, 0};
        CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED, mismatch ? uint32_t(rank + 1) : 2U, 0, {}};
        std::snprintf(config.rdma_local_ip, sizeof(config.rdma_local_ip), "2001:db8::%d", rank + 1);
        const int rc = comm_alloc_domain_windows(
            domain.handle.get(), 1, ranks, 2, rank, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA), &domain.context,
            &domain.window, &domain.size, &config
        );
        if (mismatch) {
            assert(rc == COMM_INITIALIZATION_ABORT_REQUIRED && rdma_fixture::providers == 0);
            assert(comm_abort_domain_windows(domain.handle.get(), 1, 2, rank) == 0);
        } else {
            assert(rc == 0 && device_alloc_calls == 3);
            const auto &prepared = rdma_fixture::last_config;
            assert(prepared.rankId == uint32_t(rank) && prepared.rankCount == 2 && prepared.qpNum == 2);
            assert(prepared.peerIps[0] == "2001:db8::1" && prepared.peerIps[1] == "2001:db8::2");
            assert(prepared.phyId == uint32_t(getpid()));
            assert(prepared.peerPhyIds[0] != prepared.peerPhyIds[1]);
            const auto &context = *reinterpret_cast<const CommContext *>(domain.context);
            assert(context.windowsIn[rank] == domain.window && context.windowsOut[rank] == domain.window);
            assert(context.windowsIn[1 - rank] == 0 && context.windowsOut[1 - rank] == 0);
            size_t view_count = 0;
            assert(comm_query_domain_allocation(domain.handle.get(), 1, nullptr, 0, &view_count) == 0);
            assert(view_count == 2);
            CommAllocationSpan views[2]{};
            assert(comm_query_domain_allocation(domain.handle.get(), 1, views, 2, &view_count) == 0);
            assert(views[0].addr == domain.context && views[0].bytes == sizeof(CommContext));
            assert(views[1].addr == domain.window && views[1].bytes == domain.size);
            const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(context);
            auto &header = *reinterpret_cast<pto::comm::rdma::RdmaInfo *>(workspace.addr);
            const auto *memory = reinterpret_cast<const pto::comm::rdma::RdmaMemInfo *>(header.memPtr);
            assert(memory[1 - rank].addr == prepared.peerSymAddrs[1 - rank]);
            assert(memory[1 - rank].size == 4096 && workspace.size == 65536);
            if (!release_fault.empty() && rank == 0) {
                auto &queue = reinterpret_cast<pto::comm::rdma::in_die::Queue *>(header.sqPtr)[3];
                const auto saved_header = header;
                const auto saved_queue = queue;
                rdma_fixture::counter_value(queue.sq.head) = 9;
                rdma_fixture::counter_value(queue.sq.tail) = 9;
                rdma_fixture::counter_value(queue.cq.tail) = 9;
                if (release_fault == "pending_qp" || release_fault == "pending_sq")
                    rdma_fixture::counter_value(queue.sq.tail) = 8;
                if (release_fault == "pending_qp" || release_fault == "pending_cq")
                    rdma_fixture::counter_value(queue.cq.tail) = 8;
                if (release_fault == "qp_error") queue.error = 1;
                if (release_fault == "invalid_queue_counter") queue.cq.tail = 0;
                if (release_fault == "invalid_workspace") header.magic = 0;
                if (release_fault == "workspace_read_failure") fail_device_read = &header;
                if (release_fault == "qp_metadata_read_failure") fail_device_read = &queue;
                if (release_fault == "qp_counter_read_failure")
                    fail_device_read = reinterpret_cast<const void *>(queue.cq.tail);
                const auto allocations = mappings.size();
                const auto frees = device_free_calls;
                const auto bootstrap_devices = rdma_fixture::bootstrap_devices;
                assert(comm_release_domain_windows(domain.handle.get(), 1, 2, rank) == COMM_RECLAMATION_UNCONFIRMED);
                assert(mappings.size() == allocations && device_free_calls == frees);
                assert(rdma_fixture::providers == 1 && rdma_fixture::bootstrap_devices == bootstrap_devices);
                assert(domain.handle->domain_allocations.count(1) == 1);
                const auto &retained = *domain.handle->domain_allocations.at(1);
                assert(retained.rdma_port_fd >= 0 && retained.device_ctx == reinterpret_cast<void *>(domain.context));
                assert(retained.rdma_window == reinterpret_cast<void *>(domain.window));
                assert(retained.rdma_workspace.addr == reinterpret_cast<void *>(workspace.addr));
                assert(!std::filesystem::exists(
                    barrier_marker_path(domain.handle->rootinfo_path, 7, domain_barrier_tag(1, "release"), rank)
                ));
                assert(comm_destroy(domain.handle.get()) == COMM_RECLAMATION_UNCONFIRMED);
                assert(mappings.size() == allocations && device_free_calls == frees);
                fail_device_read = nullptr;
                header = saved_header;
                queue = saved_queue;
                rdma_fixture::counter_value(queue.sq.tail) = 9;
                rdma_fixture::counter_value(queue.cq.tail) = 9;
            }
            assert(comm_release_domain_windows(domain.handle.get(), 1, 2, rank) == 0);
        }
        assert(mappings.empty() && rdma_fixture::providers == 0);
        _exit(0);
    }
    for (const auto pid : children) {
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}

void test_retire_marker_cleanup_failure() {
    TestDomain domain;
    const std::string rootinfo = domain.handle->rootinfo_path;
    const uint64_t token = domain.handle->run_token;
    std::array<pid_t, 2> children{};
    for (int rank = 0; rank < 2; ++rank) {
        children[rank] = fork();
        assert(children[rank] >= 0);
        if (children[rank] != 0) continue;
        domain.handle->rank = rank;
        domain.handle->nranks = 2;
        domain.handle->hccl_comm = reinterpret_cast<HcclComm>(uintptr_t(rank + 1));
        const uint32_t ranks[]{0, 1};
        CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED, 2U, 0, {}};
        std::snprintf(config.rdma_local_ip, sizeof(config.rdma_local_ip), "2001:db8::%d", rank + 1);
        assert(
            comm_alloc_domain_windows(
                domain.handle.get(), 1, ranks, 2, rank, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA),
                &domain.context, &domain.window, &domain.size, &config
            ) == 0
        );
        const auto armed = file_marker_handshake::marker_path(rootinfo, token, "alloc_1_cleanup_fault_armed", 0);
        if (rank == 0) {
            const auto blocked = file_marker_handshake::marker_path(rootinfo, token, "alloc_1_ipc_announce", 0);
            assert(std::filesystem::create_directory(blocked));
            std::ofstream(blocked + "/entry") << "occupied";
            assert(file_marker_handshake::publish_marker(armed));
        } else {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!std::filesystem::exists(armed)) {
                assert(std::chrono::steady_clock::now() < deadline);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        const int release_rc = comm_release_domain_windows(domain.handle.get(), 1, 2, rank);
        assert(release_rc == (rank == 0 ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : 0));
        assert(!domain.handle->cleanup_failed);
        assert(domain.handle->domain_allocations.empty());
        assert(mappings.empty() && rdma_fixture::providers == 0);
        assert(!std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));
        if (rank == 0) {
            assert(domain.handle->domain_admission_stopped);
            uint64_t next_ctx = 0, next_window = 0;
            size_t next_size = 0;
            assert(
                comm_alloc_domain_windows(
                    domain.handle.get(), 2, ranks, 2, 0, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA), &next_ctx,
                    &next_window, &next_size, &config
                ) != 0
            );
        }

        const auto frees_after_release = device_free_calls;
        const auto destroys_before = hccl_destroy_calls;
        const int destroy_rc = comm_destroy(domain.handle.release());
        assert(destroy_rc == (rank == 0 ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : 0));
        assert(hccl_destroy_calls == destroys_before + 1);
        assert(device_free_calls == frees_after_release);
        assert(mappings.empty() && rdma_fixture::providers == 0);
        assert(!std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));
        _exit(0);
    }
    bool passed = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (const auto pid : children) {
        int status = 0;
        while (waitpid(pid, &status, WNOHANG) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        passed = passed && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    assert(passed);
}

void test_retire_peer_abort() {
    TestDomain domain;
    const std::string rootinfo = domain.handle->rootinfo_path;
    const uint64_t token = domain.handle->run_token;
    std::array<pid_t, 2> children{};
    for (int rank = 0; rank < 2; ++rank) {
        children[rank] = fork();
        assert(children[rank] >= 0);
        if (children[rank] != 0) continue;
        domain.handle->rank = rank;
        domain.handle->nranks = 2;
        domain.handle->hccl_comm = reinterpret_cast<HcclComm>(uintptr_t(rank + 1));
        const uint32_t ranks[]{0, 1};
        CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED, 2U, 0, {}};
        std::snprintf(config.rdma_local_ip, sizeof(config.rdma_local_ip), "2001:db8::%d", rank + 1);
        assert(
            comm_alloc_domain_windows(
                domain.handle.get(), 1, ranks, 2, rank, 4096, comm_workspace_bit(CommWorkspaceKind::RDMA),
                &domain.context, &domain.window, &domain.size, &config
            ) == 0
        );
        if (rank == 0) {
            const auto start = std::chrono::steady_clock::now();
            const int rc = comm_release_domain_windows(domain.handle.get(), 1, 2, 0);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            assert(rc == COMM_RECLAMATION_UNCONFIRMED);
            assert(elapsed < std::chrono::seconds(2));
            assert(domain.handle->cleanup_failed);
            assert(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));
            assert(mappings.empty() && rdma_fixture::providers == 0);
            const auto destroys_before = hccl_destroy_calls;
            assert(comm_destroy(domain.handle.get()) == COMM_RECLAMATION_UNCONFIRMED);
            assert(hccl_destroy_calls == destroys_before);
        } else {
            assert(
                file_marker_handshake::publish_marker(
                    barrier_marker_path(rootinfo, token, domain_barrier_tag(1, "release"), 1)
                )
            );
            const auto consumed0 = barrier_marker_path(rootinfo, token, "alloc_1_release_consumed", 0);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!std::filesystem::exists(consumed0)) {
                assert(std::chrono::steady_clock::now() < deadline);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            comm_notify_cleanup_failed(domain.handle.get());
            assert(domain.handle->cleanup_failed);
            assert(domain.handle->domain_admission_stopped);
        }
        _exit(0);
    }
    bool passed = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (const auto pid : children) {
        int status = 0;
        while (waitpid(pid, &status, WNOHANG) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        passed = passed && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    assert(passed);
}

}  // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string scenario = argv[1];
    unsetenv("ASCEND_RT_VISIBLE_DEVICES");
    if (scenario == "device_only_counters" || scenario == "counter_device_remap" ||
        scenario == "device_only_read_failure") {
        rdma_fixture::device_only_counters = true;
        if (scenario == "counter_device_remap") {
            assert(setenv("ASCEND_RT_VISIBLE_DEVICES", "4,9", 1) == 0);
            expected_counter_device = 4;
        }
        test_workspace_metadata(false, scenario == "device_only_read_failure" ? "qp_counter_read_failure" : "");
        return 0;
    }
    if (scenario.rfind("alloc_fail_", 0) == 0) {
        test_failed_allocation_notifies_peer(std::stoi(scenario.substr(11)));
        return 0;
    }
    if (scenario == "invalid_registration") {
        test_failed_allocation_notifies_peer(-1, [](auto &, auto *memory) {
            memory[0].addr += 64;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &, auto *memory) {
            memory[1].addr += 64;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &, auto *memory) {
            memory[0].size -= 64;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &, auto *memory) {
            memory[1].size += 64;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &info, auto *) {
            info.memPtr += 64;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &info, auto *) {
            --info.rankCount;
        });
        test_failed_allocation_notifies_peer(-1, [](auto &, auto *memory) {
            fail_device_read = memory;
        });
        return 0;
    }
    if (scenario == "exchange") {
        test_exchange();
        return 0;
    }
    if (scenario == "workspace_metadata" || scenario == "metadata_mismatch") {
        test_workspace_metadata(scenario == "metadata_mismatch");
        return 0;
    }
    if (scenario == "retire_marker_cleanup_failure") {
        test_retire_marker_cleanup_failure();
        return 0;
    }
    if (scenario == "retire_peer_abort") {
        test_retire_peer_abort();
        return 0;
    }
    if (scenario == "pending_qp" || scenario == "pending_sq" || scenario == "pending_cq" || scenario == "qp_error" ||
        scenario == "invalid_queue_counter" || scenario == "invalid_workspace" ||
        scenario == "workspace_read_failure" || scenario == "qp_metadata_read_failure" ||
        scenario == "qp_counter_read_failure") {
        test_workspace_metadata(false, scenario);
        return 0;
    }
    TestDomain first;
    if (scenario == "initialization") {
        rdma_fixture::fail_initialization = true;
        assert(first.allocate() == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(first.context == 0 && first.window == 0 && !mappings.empty());
        assert(rdma_fixture::providers == 1);
        assert(first.release(true) == 0);
    } else if (scenario == "discovery_failure") {
        rdma_fixture::fail_discovery = true;
        assert(first.allocate() == COMM_INITIALIZATION_ABORT_REQUIRED);
        assert(first.context == 0 && first.window == 0 && rdma_fixture::providers == 0);
        assert(first.release(true) == 0);
    } else {
        assert(first.allocate() == 0);
        assert(first.size == 4096 && first.context != 0 && first.window != 0);
        const auto *context = reinterpret_cast<const CommContext *>(first.context);
        assert(context->windowsIn[0] == first.window && context->windowsOut[0] == first.window);
        assert(comm_workspace<CommWorkspaceKind::RDMA>(*context).addr != 0);
        assert(rdma_fixture::providers == 1);
        size_t count = 0;
        assert(comm_query_domain_allocation(first.handle.get(), 1, nullptr, 0, &count) == 0);
        assert(count == 2);
        std::vector<CommAllocationSpan> views(count);
        assert(comm_query_domain_allocation(first.handle.get(), 1, views.data(), views.size(), &count) == 0);
        assert(views[0].addr == first.context && views[0].bytes == sizeof(CommContext));
        assert(views[1].addr == first.window && views[1].bytes == first.size);
        if (scenario == "gm_cleanup" || scenario == "ctx_cleanup") {
            fail_device_free_call = device_free_calls + (scenario == "gm_cleanup" ? 1 : 3);
            assert(first.release() == COMM_RECLAMATION_UNCONFIRMED);
            const auto freed = device_free_calls;
            assert(first.handle->domain_allocations.count(1) == 1);
            assert(first.handle->domain_allocations.at(1)->release_failed);
            assert(first.handle->domain_allocations.at(1)->rdma_port_fd >= 0);
            assert(first.release() == COMM_RECLAMATION_UNCONFIRMED);
            assert(device_free_calls == freed);
            assert(comm_destroy(first.handle.get()) == COMM_RECLAMATION_UNCONFIRMED);
            return 0;
        }
        if (scenario == "port") {
            TestDomain second;
            const auto port = first.handle->domain_allocations.at(1)->rdma_port;
            assert(second.allocate(port) == COMM_INITIALIZATION_ABORT_REQUIRED);
            assert(rdma_fixture::providers == 1);
            assert(second.release(true) == 0);
        }
        assert(first.release() == 0);
    }
    assert(
        mappings.empty() && rdma_fixture::providers == 0 && rdma_fixture::bootstrap_devices == 0 &&
        first.handle->domain_allocations.empty()
    );
}
