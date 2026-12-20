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
#include <vector>
#include "comm_hccl.cpp"  // NOLINT(bugprone-suspicious-include): exercise allocation owners with fake ACL

extern "C" aclError aclrtUnmapMem(void *) { return ACL_SUCCESS; }
extern "C" aclError aclrtReleaseMemAddress(void *) { return ACL_SUCCESS; }
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle) { return ACL_SUCCESS; }
extern "C" aclError aclrtFree(void *) { return ACL_SUCCESS; }
extern "C" aclError aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }

static void check_global_views(CommHandle local) {
    // Direct MPI domain IDs and local allocation IDs are independent namespaces.
    constexpr uint64_t id = 77;
    size_t count = 99;
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    auto &owner = global_domain_allocations.emplace(id, std::make_unique<DomainAllocation>()).first->second;
    owner->rank = 1;
    owner->nranks = 2;
    owner->local_window.base = reinterpret_cast<void *>(0x50000);
    owner->local_window.size = 4096;
    auto &peer = owner->peer_windows.emplace_back();
    peer.base = reinterpret_cast<void *>(0x60000);
    peer.size = 4096;
    owner->device_ctx = reinterpret_cast<CommContext *>(0x70000);
    // A failed import can leave the context allocated before its device copy succeeds.
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    owner->initialized = true;
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) == 0 && count == 3);
    std::vector<CommAllocationSpan> views(count);
    assert(comm_query_global_domain_allocation(id, views.data(), views.size(), &count) == 0 && count == 3);
    assert(views[0].addr == 0x70000 && views[0].bytes == sizeof(CommContext));
    assert(views[1].addr == 0x50000 && views[1].bytes == 4096);
    assert(views[2].addr == 0x60000 && views[2].bytes == 4096);
    assert(comm_query_domain_allocation(local, id, views.data(), views.size(), &count) == 0 && count == 3);
    assert(views[0].addr == 0x40000 && views[1].addr == 0x10000 && views[2].addr == 0x20000);

    assert(comm_query_global_domain_allocation(id, views.data(), 1, &count) != 0);
    assert(count == 3 && views[0].addr == 0x40000);
    assert(comm_query_global_domain_allocation(id, nullptr, 1, &count) != 0 && count == 0);
    assert(comm_query_global_domain_allocation(id, nullptr, 0, nullptr) != 0);
    owner->release_failed = true;
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    owner->release_failed = false;
    peer.size = 0;
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    peer.size = 4096;
    assert(comm_global_domain_unmap(id) == 0);
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    assert(comm_global_domain_release(id) == 0);
    assert(comm_query_global_domain_allocation(id, nullptr, 0, &count) != 0 && count == 0);
    assert(comm_query_domain_allocation(local, id, nullptr, 0, &count) == 0 && count == 3);
}

int main() {
    CommHandle_ handle{};
    auto allocation = std::make_unique<DomainAllocation>();
    allocation->rank = 0;
    allocation->nranks = 2;
    allocation->device_ctx = reinterpret_cast<CommContext *>(0x40000);
    allocation->local_window.base = reinterpret_cast<void *>(0x10000);
    allocation->local_window.size = 4096;
    VmmWindow peer;
    peer.base = reinterpret_cast<void *>(0x20000);
    peer.size = 8192;
    allocation->peer_windows.push_back(std::move(peer));
    auto *owner = allocation.get();
    handle.domain_allocations.emplace(77, std::move(allocation));
    size_t count = 99;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
    owner->initialized = true;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) == 0 && count == 3);
    std::vector<CommAllocationSpan> views(count);
    assert(comm_query_domain_allocation(&handle, 77, views.data(), views.size(), &count) == 0);
    assert(views[0].addr == 0x40000 && views[0].bytes == sizeof(CommContext));
    assert(views[1].addr == 0x10000 && views[1].bytes == 4096);
    assert(views[2].addr == 0x20000 && views[2].bytes == 8192);
    check_global_views(&handle);
    CommAllocationSpan sentinel{123, 456};
    assert(comm_query_domain_allocation(&handle, 77, &sentinel, 1, &count) != 0);
    assert(count == 3 && sentinel.addr == 123 && sentinel.bytes == 456);
    owner->release_failed = true;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
    owner->release_failed = false;
    owner->local_window.size = 0;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
    owner->local_window.size = 4096;
    assert(comm_query_domain_allocation(nullptr, 77, nullptr, 0, &count) != 0 && count == 0);
    assert(comm_query_domain_allocation(&handle, 78, nullptr, 0, &count) != 0 && count == 0);
    owner->host_window_size = 4096;
    owner->rank = 1;
    owner->host_windows.resize(2);
    auto &local = owner->host_windows[1];
    local.registered = true;
    local.device_base = 0x80000;
    assert(comm_query_domain_allocation(&handle, 77, views.data(), views.size(), &count) == 0);
    assert(count == 2 && views[0].addr == 0x40000 && views[1].addr == local.device_base);
    assert(views[1].bytes == owner->host_window_size);

    auto &remote = owner->host_windows[0];
    remote.registered = true;
    remote.device_base = 0xa0000;
    assert(comm_query_domain_allocation(&handle, 77, views.data(), views.size(), &count) == 0);
    assert(count == 3 && views[1].addr == remote.device_base && views[2].addr == local.device_base);
    remote.device_base = 0;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
    remote.registered = false;
    local.registered = false;
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
    handle.domain_allocations.erase(77);
    assert(comm_query_domain_allocation(&handle, 77, nullptr, 0, &count) != 0 && count == 0);
}
