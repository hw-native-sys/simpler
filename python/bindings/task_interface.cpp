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
/**
 * Nanobind Python extension for task_interface headers.
 *
 * Wraps DataType, ChipTensor, ChipStorageTaskArgs, TaskArgs (unified
 * vector-backed builder with per-tensor TensorArgType tags), TensorArgType,
 * ArgDirection, CoreCallable, ChipCallable, and helper functions from
 * data_type.h / tensor.h / task_args.h / task_args_wire.h / arg_direction.h /
 * callable.h.
 */

#include <nanobind/nanobind.h>
#include <nanobind/stl/bind_map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "arg_direction.h"
#include "comm_teardown_error.h"
#include "call_argument_snapshot.h"
#include "callable.h"
#include "callable_protocol.h"
#include "chip_run_lane.h"
#include "chip_worker.h"
#include "comm_context.h"
#include "host/caller_device_buffers.h"
#include "host/raii_scope_guard.h"
#include "native_storage.h"
#include "native_submission_bind.h"
#include "common/acl_hal_device.h"
#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "common/log_clock.h"
#include "common/unified_log.h"
#include "host_log.h"
#include "data_type.h"
#include "worker_chip_orch_comm.h"
#include "worker_bind.h"
#include "wse/chip_arg_limits.h"
#include "group_task_args.h"
#include "task_args_wire.h"
#include "tensor.h"

namespace nb = nanobind;
using WseCallArgumentSnapshot = BasicCallArgumentSnapshot<wse::ChipArgs>;

static ChipArgsView chip_args_view(nb::handle args) {
    if (nb::isinstance<wse::ChipArgs>(args)) return nb::cast<const wse::ChipArgs &>(args);
    return nb::cast<const ChipStorageTaskArgs &>(args);
}

struct PyChipCallable {
    std::vector<uint8_t> buffer_;
    const ChipCallable &get() const { return *reinterpret_cast<const ChipCallable *>(buffer_.data()); }
};

// A concurrent append under the GIL forks the plan while native readers
// still own a snapshot. Uncontended submissions share the descriptor storage.
struct GroupTaskArgsBuilder {
    std::shared_ptr<GroupTaskArgs> plan = std::make_shared<GroupTaskArgs>();

    std::optional<LocalGroupTemplate> prepare_local(
        std::vector<int32_t> workers, GroupTaskArgs::Contexts contexts, std::string token, const PyChipCallable *chip,
        GroupRequirements needs, const LocalGroupTemplate::BufferVisitor &visit_buffer
    ) const {
        return LocalGroupTemplate::prepare_snapshot(
            plan, std::move(workers), std::move(contexts), std::move(token), chip ? &chip->get() : nullptr,
            visit_buffer, needs
        );
    }

    GroupTaskArgs &edit() {
        if (!plan.unique()) plan = std::make_shared<GroupTaskArgs>(*plan);
        return *plan;
    }
};

namespace {

/**
 * Build one run's provenance from the values the chip child already holds.
 *
 * `owner_instance_id` is the submitting Worker's nonce, carried as `bytes`
 * because it is `os.urandom` output: it may hold NUL and is not text, so it is
 * copied verbatim and never decoded. Anything other than exactly
 * `OWNER_INSTANCE_ID_BYTES` of it — including the empty `bytes` a caller passes
 * when it has no Worker identity — leaves the nonce all-zero, which is this
 * structure's "nothing stated" value and the only state a reader refuses to
 * match on. A short or long nonce is therefore declined rather than padded into
 * something that looks like an identity.
 *
 * Reads the Python object, so every caller builds the whole POD before it
 * releases the GIL.
 */
NativeRunProvenance make_run_provenance(
    const nb::bytes &owner_instance_id, uint32_t chip_rank, uint32_t capture_index, uint32_t task_slot,
    uint32_t group_index, uint32_t group_size
) {
    NativeRunProvenance provenance{};
    if (owner_instance_id.size() != OWNER_INSTANCE_ID_BYTES) return provenance;
    std::memcpy(provenance.owner_instance_id, owner_instance_id.c_str(), OWNER_INSTANCE_ID_BYTES);
    provenance.chip_rank = chip_rank;
    provenance.capture_index = capture_index;
    provenance.task_slot = task_slot;
    provenance.group_index = group_index;
    provenance.group_size = group_size;
    return provenance;
}

struct LocalAclMemLocation {
    uint32_t id{0};
    int type{0};
};

struct LocalAclPhysicalMemProp {
    int handleType{0};
    int allocationType{0};
    int memAttr{0};
    LocalAclMemLocation location{};
    uint64_t reserve{0};
};

struct LocalAclMemAccessDesc {
    int flags{0};
    LocalAclMemLocation location{};
    uint8_t rsv[12]{};
};

void append_cleanup_error(std::string &cleanup_error, const std::string &message);

using FabricHandle = std::array<uint8_t, 128>;

class FabricUnsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class AclRuntimeApi {
public:
    AclRuntimeApi() = default;
    // Intentionally no aclFinalize/dlclose here: finalizing ACL during static
    // destruction triggers std::bad_alloc in onboard teardown. The ACL context
    // and library handle are deliberately leaked at process exit.
    ~AclRuntimeApi() = default;

    AclRuntimeApi(const AclRuntimeApi &) = delete;
    AclRuntimeApi &operator=(const AclRuntimeApi &) = delete;

    int (*aclInit)(const char *){nullptr};
    int (*aclrtSetDevice)(int){nullptr};
    int (*aclrtGetDevice)(int *){nullptr};
    int (*aclrtGetCurrentContext)(void **){nullptr};
    int (*aclrtSetCurrentContext)(void *){nullptr};
    int (*aclrtMemcpy)(void *, size_t, const void *, size_t, int){nullptr};
    int (*aclrtMemGetAllocationGranularity)(LocalAclPhysicalMemProp *, int, size_t *){nullptr};
    int (*aclrtMallocPhysical)(void **, size_t, const LocalAclPhysicalMemProp *, uint64_t){nullptr};
    int (*aclrtFreePhysical)(void *){nullptr};
    int (*aclrtReserveMemAddress)(void **, size_t, size_t, void *, uint64_t){nullptr};
    int (*aclrtReleaseMemAddress)(void *){nullptr};
    int (*aclrtMapMem)(void *, size_t, size_t, void *, uint64_t){nullptr};
    int (*aclrtUnmapMem)(void *){nullptr};
    int (*aclrtMemSetAccess)(void *, size_t, LocalAclMemAccessDesc *, size_t){nullptr};
    int (*aclrtGetDeviceInfo)(uint32_t, int, int64_t *){nullptr};
    int (*aclrtMemMapSetLink)(void *, int){nullptr};
    int (*aclrtMemExportToShareableHandle)(void *, int, uint64_t, uint64_t *){nullptr};
    int (*aclrtMemImportFromShareableHandle)(uint64_t, int32_t, void **){nullptr};

    void load() {
        lib_ = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
        if (lib_ == nullptr) {
            lib_ = dlopen("libascendcl.so.1", RTLD_NOW | RTLD_LOCAL);
        }
        if (lib_ == nullptr && dlsym(RTLD_DEFAULT, "aclrtMemcpy") == nullptr) {
            throw std::runtime_error(std::string("failed to load libascendcl.so: ") + dlerror());
        }
        aclInit = reinterpret_cast<int (*)(const char *)>(resolve_symbol("aclInit"));
        aclrtSetDevice = reinterpret_cast<int (*)(int)>(resolve_symbol("aclrtSetDevice"));
        aclrtGetDevice = reinterpret_cast<int (*)(int *)>(resolve_symbol("aclrtGetDevice"));
        aclrtGetCurrentContext = reinterpret_cast<int (*)(void **)>(resolve_symbol("aclrtGetCurrentContext"));
        aclrtSetCurrentContext = reinterpret_cast<int (*)(void *)>(resolve_symbol("aclrtSetCurrentContext"));
        aclrtMemcpy =
            reinterpret_cast<int (*)(void *, size_t, const void *, size_t, int)>(resolve_symbol("aclrtMemcpy"));
        aclrtMemGetAllocationGranularity = reinterpret_cast<int (*)(LocalAclPhysicalMemProp *, int, size_t *)>(
            resolve_symbol("aclrtMemGetAllocationGranularity")
        );
        aclrtMallocPhysical = reinterpret_cast<int (*)(void **, size_t, const LocalAclPhysicalMemProp *, uint64_t)>(
            resolve_symbol("aclrtMallocPhysical")
        );
        aclrtFreePhysical = reinterpret_cast<int (*)(void *)>(resolve_symbol("aclrtFreePhysical"));
        aclrtReserveMemAddress = reinterpret_cast<int (*)(void **, size_t, size_t, void *, uint64_t)>(
            resolve_symbol("aclrtReserveMemAddress")
        );
        aclrtReleaseMemAddress = reinterpret_cast<int (*)(void *)>(resolve_symbol("aclrtReleaseMemAddress"));
        aclrtMapMem =
            reinterpret_cast<int (*)(void *, size_t, size_t, void *, uint64_t)>(resolve_symbol("aclrtMapMem"));
        aclrtUnmapMem = reinterpret_cast<int (*)(void *)>(resolve_symbol("aclrtUnmapMem"));
        aclrtMemSetAccess = reinterpret_cast<int (*)(void *, size_t, LocalAclMemAccessDesc *, size_t)>(
            find_symbol("aclrtMemSetAccess")
        );
        aclrtGetDeviceInfo = reinterpret_cast<int (*)(uint32_t, int, int64_t *)>(find_symbol("aclrtGetDeviceInfo"));
        aclrtMemMapSetLink = reinterpret_cast<int (*)(void *, int)>(find_symbol("aclrtMemMapSetLink"));
        aclrtMemExportToShareableHandle = reinterpret_cast<int (*)(void *, int, uint64_t, uint64_t *)>(
            find_symbol("aclrtMemExportToShareableHandle")
        );
        aclrtMemImportFromShareableHandle =
            reinterpret_cast<int (*)(uint64_t, int32_t, void **)>(find_symbol("aclrtMemImportFromShareableHandle"));
    }

    void init() {
        // load() throws when aclInit cannot be resolved, so it is always set here.
        if (initialized_) {
            return;
        }
        int rc = aclInit(nullptr);
        if (rc != kAclSuccess && rc != kAclRepeatInitialize) {
            throw std::runtime_error("aclInit failed with code " + std::to_string(rc));
        }
        initialized_ = true;
    }

    void bind_device_with_check(int device_id) const { acl_check(aclrtSetDevice(device_id), "aclrtSetDevice"); }

    void *current_context_with_check(int device_id) const {
        const int current_device = current_device_with_check();
        if (current_device != device_id) {
            throw std::invalid_argument(
                "buffer import device mismatch: expected " + std::to_string(device_id) + ", got " +
                std::to_string(current_device)
            );
        }
        void *context = nullptr;
        acl_check(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
        if (context == nullptr) throw std::invalid_argument("buffer requires a current ACL context");
        return context;
    }

    void set_context_with_check(void *context) const {
        acl_check(aclrtSetCurrentContext(context), "aclrtSetCurrentContext");
    }

    int current_device_with_check() const {
        int device_id = -1;
        acl_check(aclrtGetDevice(&device_id), "aclrtGetDevice");
        return device_id;
    }

    void memcpy_h2d_with_check(void *dst, size_t dst_size, const void *src, size_t count) const {
        acl_check(aclrtMemcpy(dst, dst_size, src, count, kAclMemcpyHostToDevice), "aclrtMemcpy H2D");
    }

    void memcpy_d2h_with_check(void *dst, size_t dst_size, const void *src, size_t count) const {
        acl_check(aclrtMemcpy(dst, dst_size, src, count, kAclMemcpyDeviceToHost), "aclrtMemcpy D2H");
    }

    int64_t shareable_superpod(int device_id) const {
        if (!aclrtGetDeviceInfo || !find_symbol("aclrtMemExportToShareableHandleV2") ||
            !find_symbol("aclrtMemImportFromShareableHandleV2")) {
            return -1;
        }
        return superpod(device_id);
    }

    int64_t superpod(int device_id) const {
        if (!aclrtGetDeviceInfo) return -1;
        int64_t pod = -1;
        const int rc = aclrtGetDeviceInfo(device_id, kAclDevAttrSuperPodId, &pod);
        if (unsupported(rc)) return -1;
        acl_check(rc, "aclrtGetDeviceInfo SuperPoD");
        if (pod == -1 || pod == UINT32_MAX) return -1;
        if (pod < 0 || pod > UINT32_MAX) throw std::runtime_error("invalid ACL SuperPoD ID");
        return pod;
    }

    FabricHandle export_fabric(void *handle) const {
        auto issue = reinterpret_cast<int (*)(void *, uint64_t, int, void *)>(
            resolve_symbol("aclrtMemExportToShareableHandleV2")
        );
        FabricHandle fabric{};
        allocation_check(
            issue(handle, kAclRtVmmExportFlagDisablePidValidation, kAclMemShareHandleTypeFabric, fabric.data()),
            "aclrtMemExportToShareableHandleV2", true
        );
        return fabric;
    }

    static LocalAclPhysicalMemProp vmm_prop(int device_id, bool fabric) {
        LocalAclPhysicalMemProp prop{};
        prop.handleType = kAclMemHandleTypeNone;
        prop.allocationType = kAclMemAllocationTypePinned;
        prop.memAttr = fabric ? kAclHbmMemHuge : kAclHbmMemNormal;
        prop.location.id = static_cast<uint32_t>(device_id);
        prop.location.type = kAclMemLocationTypeDevice;
        return prop;
    }

    uint64_t vmm_granularity_with_check(int device_id, bool fabric = false) const {
        auto prop = vmm_prop(device_id, fabric);
        size_t granularity = 0;
        allocation_check(
            aclrtMemGetAllocationGranularity(&prop, kAclRtMemAllocGranularityMinimum, &granularity),
            "aclrtMemGetAllocationGranularity", fabric
        );
        return static_cast<uint64_t>(granularity);
    }

    void *vmm_malloc_physical_with_check(uint64_t bytes, int device_id, bool fabric) const {
        auto prop = vmm_prop(device_id, fabric);
        void *handle = nullptr;
        allocation_check(
            aclrtMallocPhysical(&handle, static_cast<size_t>(bytes), &prop, 0), "aclrtMallocPhysical", fabric
        );
        return handle;
    }

    void *vmm_reserve_with_check(uint64_t bytes, bool huge_pages = false) const {
        void *va = nullptr;
        allocation_check(
            aclrtReserveMemAddress(&va, static_cast<size_t>(bytes), 0, nullptr, huge_pages ? kAclHugePageType : 0),
            "aclrtReserveMemAddress", huge_pages
        );
        return va;
    }

    void vmm_map_with_check(void *va, uint64_t bytes, void *handle, bool fabric = false) const {
        allocation_check(aclrtMapMem(va, static_cast<size_t>(bytes), 0, handle, 0), "aclrtMapMem", fabric);
    }

    bool try_vmm_set_host_access(void *va, uint64_t bytes) const {
        if (aclrtMemSetAccess == nullptr) return false;
        LocalAclMemAccessDesc access{};
        access.flags = kAclRtMemAccessReadwrite;
        access.location.type = kAclMemLocationTypeHost;
        const int rc = aclrtMemSetAccess(va, static_cast<size_t>(bytes), &access, 1);
        LOG_INFO("aclrtMemSetAccess Host returned %d", rc);
        return rc == kAclSuccess;
    }

    bool uses_ub(int device_id) const {
        if (aclrtGetDeviceInfo == nullptr) return false;
        int64_t type = -1;
        const int rc = aclrtGetDeviceInfo(static_cast<uint32_t>(device_id), kAclDevAttrHdConnectType, &type);
        LOG_INFO("Host-device connection for device %d: rc=%d type=%lld", device_id, rc, static_cast<long long>(type));
        return rc == kAclSuccess && type == kHdConnectUb;
    }

    bool try_set_ub_map_link(void *handle) const {
        if (aclrtMemMapSetLink == nullptr) return false;
        // The driver checks availability for this imported memory before setting the route.
        int rc = aclrtMemMapSetLink(handle, kAclUbOnePortPath);
        LOG_INFO("aclrtMemMapSetLink UB single-port returned %d", rc);
        if (rc == kAclLinkTypeNotSupported) {
            rc = aclrtMemMapSetLink(handle, kAclUbMultiPortPath);
            LOG_INFO("aclrtMemMapSetLink UB multi-port returned %d", rc);
        }
        return rc == kAclSuccess;
    }

    uint64_t vmm_export_shareable_with_check(void *handle) const {
        if (!aclrtMemExportToShareableHandle || !aclrtMemImportFromShareableHandle) {
            throw std::runtime_error("ACL IPC sharing is unavailable");
        }
        uint64_t shareable = 0;
        acl_check(
            aclrtMemExportToShareableHandle(
                handle, kAclMemHandleTypeNone, kAclRtVmmExportFlagDisablePidValidation, &shareable
            ),
            "aclrtMemExportToShareableHandle"
        );
        return shareable;
    }

    void *vmm_import_shareable_with_check(uint64_t shareable, int device_id) const {
        if (!aclrtMemImportFromShareableHandle) throw std::runtime_error("ACL IPC import is unavailable");
        void *handle = nullptr;
        acl_check(
            aclrtMemImportFromShareableHandle(shareable, device_id, &handle), "aclrtMemImportFromShareableHandle"
        );
        return handle;
    }

    void *vmm_import_fabric_with_check(std::string_view fabric) const {
        FabricHandle mutable_handle{};
        if (fabric.size() != mutable_handle.size()) {
            throw std::invalid_argument("invalid ACL fabric handle size");
        }
        std::memcpy(mutable_handle.data(), fabric.data(), mutable_handle.size());
        auto import = reinterpret_cast<int (*)(void *, int, uint64_t, void **)>(
            resolve_symbol("aclrtMemImportFromShareableHandleV2")
        );
        void *physical_handle = nullptr;
        acl_check(
            import(mutable_handle.data(), kAclMemShareHandleTypeFabric, 0, &physical_handle),
            "aclrtMemImportFromShareableHandleV2"
        );
        return physical_handle;
    }

    int vmm_unmap(void *va) const { return aclrtUnmapMem(va); }
    void vmm_unmap_with_check(void *va) const { acl_check(vmm_unmap(va), "aclrtUnmapMem"); }

    int vmm_release_address(void *va) const { return aclrtReleaseMemAddress(va); }
    int vmm_free_physical(void *handle) const { return aclrtFreePhysical(handle); }

    void vmm_zero_bytes(void *va, uint64_t offset, uint64_t nbytes) const {
        std::vector<uint8_t> zeros(static_cast<size_t>(nbytes), 0);
        void *dst = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(va) + static_cast<uintptr_t>(offset));
        memcpy_h2d_with_check(dst, static_cast<size_t>(nbytes), zeros.data(), static_cast<size_t>(nbytes));
    }

private:
    static constexpr int kAclSuccess = 0;
    static constexpr int kAclRepeatInitialize = 100002;
    static constexpr int kAclMemcpyHostToDevice = 1;
    static constexpr int kAclMemcpyDeviceToHost = 2;
    static constexpr int kAclMemHandleTypeNone = 0;
    static constexpr int kAclMemAllocationTypePinned = 0;
    static constexpr int kAclDevAttrSuperPodId = 405;
    static constexpr int kAclHbmMemHuge = 4;
    static constexpr int kAclHbmMemNormal = 5;
    static constexpr int kAclMemLocationTypeHost = 0;
    static constexpr int kAclMemLocationTypeDevice = 1;
    static constexpr int kAclRtMemAllocGranularityMinimum = 0;
    static constexpr int kAclRtMemAccessReadwrite = 0x3;
    static constexpr int kAclMemShareHandleTypeFabric = 0x2;
    static constexpr uint64_t kAclHugePageType = 1;
    static constexpr int kAclDevAttrHdConnectType = 408;
    static constexpr int64_t kHdConnectUb = 2;
    static constexpr int kAclUbOnePortPath = 2;
    static constexpr int kAclUbMultiPortPath = 3;
    static constexpr int kAclLinkTypeNotSupported = 207021;
    // ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION and the Fabric V2 IPC flag both use bit 0.
    static constexpr uint64_t kAclRtVmmExportFlagDisablePidValidation = 0x1ULL;

    void *lib_{nullptr};
    bool initialized_{false};

    void *find_symbol(const char *name) const {
        void *sym = dlsym(RTLD_DEFAULT, name);
        if (sym == nullptr && lib_ != nullptr) {
            sym = dlsym(lib_, name);
        }
        return sym;
    }

    void *resolve_symbol(const char *name) const {
        void *sym = find_symbol(name);
        if (sym == nullptr) {
            throw std::runtime_error(std::string("CANN ACL symbol not found: ") + name);
        }
        return sym;
    }

    static bool unsupported(int rc) {
        constexpr int kAclErrorApiNotSupport = 200001;
        constexpr int kAclErrorFeatureUnsupported = 200006;
        constexpr int kAclErrorRtFeatureNotSupport = 207000;
        return rc == kAclErrorApiNotSupport || rc == kAclErrorFeatureUnsupported || rc == kAclErrorRtFeatureNotSupport;
    }

    static void allocation_check(int rc, const char *op, bool fabric) {
        if (fabric && unsupported(rc)) {
            throw FabricUnsupported(std::string(op) + " is unsupported, code " + std::to_string(rc));
        }
        acl_check(rc, op);
    }

    static void acl_check(int rc, const char *op) {
        if (rc != kAclSuccess) {
            throw std::runtime_error(std::string(op) + " failed with code " + std::to_string(rc));
        }
    }
};

AclRuntimeApi &acl_api() {
    static std::once_flag once;
    // Intentionally process-lifetime: late Python finalizers may still need
    // the initialized ACL dispatch table after ordinary static destruction
    // begins, so deleting it would reintroduce a destruction-order use-after-free.
    static AclRuntimeApi *api{nullptr};
    std::call_once(once, []() {
        auto candidate = std::make_unique<AclRuntimeApi>();
        candidate->load();
        candidate->init();
        api = candidate.release();
    });
    return *api;
}

std::string region_shm_name_for_open(const std::string &token) {
    if (token.empty()) {
        throw std::invalid_argument("mapped-region sim backing shm token must be non-empty");
    }
    if (token[0] == '/') {
        return token;
    }
    return "/" + token;
}

WorkerChipOrchNotifyOp checked_region_notify_op(int op) {
    auto typed = static_cast<WorkerChipOrchNotifyOp>(op);
    if (!worker_chip_orch_comm::valid_notify_op(typed)) {
        throw std::invalid_argument("region counter notify op is invalid");
    }
    return typed;
}

WorkerChipOrchWaitCmp checked_region_wait_cmp(int cmp) {
    auto typed = static_cast<WorkerChipOrchWaitCmp>(cmp);
    if (!worker_chip_orch_comm::valid_wait_cmp(typed)) {
        throw std::invalid_argument("region counter wait comparison is invalid");
    }
    return typed;
}

class RegionCleanupErrors {
public:
    void record(const std::string &owner_token, const std::string &message) noexcept {
        try {
            std::lock_guard<std::mutex> lk(mu_);
            append_cleanup_error(errors_[owner_token], message);
        } catch (...) {}
    }

    std::string take(const std::string &owner_token) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = errors_.find(owner_token);
        if (it == errors_.end()) {
            return {};
        }
        std::string error = std::move(it->second);
        errors_.erase(it);
        return error;
    }

    std::string peek(const std::string &owner_token) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = errors_.find(owner_token);
        return it == errors_.end() ? std::string{} : it->second;
    }

    void acknowledge(const std::string &owner_token, const std::string &observed) {
        if (observed.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = errors_.find(owner_token);
        if (it == errors_.end()) {
            return;
        }
        if (it->second == observed) {
            errors_.erase(it);
            return;
        }
        if (it->second.size() > observed.size() + 2 && it->second.compare(0, observed.size(), observed) == 0 &&
            it->second.compare(observed.size(), 2, "; ") == 0) {
            it->second.erase(0, observed.size() + 2);
        }
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::string> errors_;
};

RegionCleanupErrors &region_cleanup_errors() {
    static auto *errors = new RegionCleanupErrors();
    return *errors;
}

enum class RegionMappingProfile { SimPosixShm, OnboardVmm };

class RegionMapping {
public:
    RegionMapping() = default;
    RegionMapping(const RegionMapping &) = delete;
    RegionMapping &operator=(const RegionMapping &) = delete;

    ~RegionMapping() noexcept {
        try {
            std::string cleanup_error;
            close_collecting(cleanup_error);
            if (!cleanup_error.empty()) {
                region_cleanup_errors().record(owner_token, cleanup_error);
            }
        } catch (...) {
            region_cleanup_errors().record(owner_token, "mapped-region cleanup failed with an unknown error");
        }
    }

    std::string owner_token;
    RegionMappingProfile profile{RegionMappingProfile::SimPosixShm};
    int fd{-1};
    uint64_t device_addr{0};
    int device_id{-1};
    uint64_t shareable_handle{0};
    void *vmm_handle{nullptr};
    uint64_t mapping_bytes{0};
    void *borrowed_context{nullptr};
    bool vmm_mapped{false};
    uint64_t host_counter_addr{0};
    bool copy_counter{false};

    void close() {
        std::string cleanup_error;
        close_collecting(cleanup_error);
        if (!cleanup_error.empty()) {
            throw std::runtime_error(cleanup_error);
        }
    }

    void close_buffer_mapping() {
        if (device_addr == 0 && vmm_handle == nullptr) return;
        bind_acl_device();
        auto &api = acl_api();
        if (vmm_mapped) {
            api.vmm_unmap_with_check(reinterpret_cast<void *>(device_addr));
            vmm_mapped = false;
            host_counter_addr = 0;
        }
        // After unmap the two resources are independent. Only failed releases need a retry.
        std::string cleanup_error;
        if (vmm_handle != nullptr) {
            const int rc = api.vmm_free_physical(vmm_handle);
            if (rc == 0) {
                vmm_handle = nullptr;
            } else {
                append_cleanup_error(cleanup_error, "aclrtFreePhysical failed with code " + std::to_string(rc));
            }
        }
        if (device_addr != 0) {
            const int rc = api.vmm_release_address(reinterpret_cast<void *>(device_addr));
            if (rc == 0) {
                device_addr = 0;
            } else {
                append_cleanup_error(cleanup_error, "aclrtReleaseMemAddress failed with code " + std::to_string(rc));
            }
        }
        if (!cleanup_error.empty()) {
            throw std::runtime_error(cleanup_error);
        }
    }

    void bind_acl_device() const {
        if (borrowed_context != nullptr) {
            acl_api().set_context_with_check(borrowed_context);
            return;
        }
        if (device_id < 0) {
            throw std::runtime_error("onboard mapped-region handle has no device id");
        }
        acl_api().bind_device_with_check(device_id);
    }

    void validate_mapping_range_or_throw(uint64_t offset, uint64_t nbytes) const {
        if (nbytes == 0 || offset > mapping_bytes || nbytes > mapping_bytes - offset) {
            throw std::out_of_range("mapped-region byte access is out of range");
        }
    }

    void copy_to(uint64_t offset, const void *host_ptr, uint64_t nbytes) const {
        validate_mapping_range_or_throw(offset, nbytes);
        if (profile == RegionMappingProfile::SimPosixShm) {
            auto *dst = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(device_addr));
            std::memcpy(dst + offset, host_ptr, static_cast<size_t>(nbytes));
            return;
        }
        bind_acl_device();
        void *dst = reinterpret_cast<void *>(static_cast<uintptr_t>(device_addr + offset));
        acl_api().memcpy_h2d_with_check(dst, static_cast<size_t>(nbytes), host_ptr, static_cast<size_t>(nbytes));
    }

    void copy_from(void *host_ptr, uint64_t offset, uint64_t nbytes) const {
        validate_mapping_range_or_throw(offset, nbytes);
        if (profile == RegionMappingProfile::SimPosixShm) {
            const auto *src = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(device_addr));
            std::memcpy(host_ptr, src + offset, static_cast<size_t>(nbytes));
            return;
        }
        bind_acl_device();
        const void *src = reinterpret_cast<const void *>(static_cast<uintptr_t>(device_addr + offset));
        acl_api().memcpy_d2h_with_check(host_ptr, static_cast<size_t>(nbytes), src, static_cast<size_t>(nbytes));
    }

    int32_t load_counter(uint64_t offset) const {
        if (copy_counter) {
            int32_t value = 0;
            copy_from(&value, offset, sizeof(value));
            return value;
        }
        int32_t value = __atomic_load_n(counter_address(offset), __ATOMIC_ACQUIRE);
        counter_fence();
        return value;
    }

    void store_counter(uint64_t offset, int32_t value) const {
        if (copy_counter) {
            copy_to(offset, &value, sizeof(value));
            return;
        }
        volatile int32_t *address = counter_address(offset);
        counter_fence();
        __atomic_store_n(address, value, __ATOMIC_RELEASE);
        counter_fence();
    }

    void notify_counter(uint64_t offset, int32_t value, WorkerChipOrchNotifyOp op) const {
        if (offset % sizeof(int32_t) != 0) {
            throw std::invalid_argument("region counter offset must be 4-byte aligned");
        }
        if (!worker_chip_orch_comm::valid_notify_op(op)) {
            throw std::invalid_argument("region counter notify op is invalid");
        }
        if (op == WorkerChipOrchNotifyOp::Add) {
            value = static_cast<int32_t>(static_cast<uint32_t>(load_counter(offset)) + static_cast<uint32_t>(value));
        }
        store_counter(offset, value);
    }

    std::tuple<bool, int32_t> test_counter(uint64_t offset, int32_t operand, WorkerChipOrchWaitCmp cmp) const {
        if (offset % sizeof(int32_t) != 0) {
            throw std::invalid_argument("region counter offset must be 4-byte aligned");
        }
        if (!worker_chip_orch_comm::valid_wait_cmp(cmp)) {
            throw std::invalid_argument("region counter wait comparison is invalid");
        }
        int32_t observed = load_counter(offset);
        return std::make_tuple(worker_chip_orch_comm::compare_counter(observed, operand, cmp), observed);
    }

    std::tuple<int, int, int32_t, bool, std::string>
    wait_counter(uint64_t offset, int32_t operand, WorkerChipOrchWaitCmp cmp, uint64_t timeout_ns) const {
        if (offset % sizeof(int32_t) != 0) {
            throw std::invalid_argument("region counter offset must be 4-byte aligned");
        }
        if (!worker_chip_orch_comm::valid_wait_cmp(cmp)) {
            throw std::invalid_argument("region counter wait comparison is invalid");
        }
        const auto start = std::chrono::steady_clock::now();
        const auto timeout = std::chrono::duration<uint64_t, std::nano>(timeout_ns);
        while (true) {
            int32_t observed = load_counter(offset);
            bool matched = worker_chip_orch_comm::compare_counter(observed, operand, cmp);
            if (matched) {
                return std::make_tuple(kWaitStatusOk, kWaitErrorNone, observed, true, std::string{});
            }
            if (std::chrono::steady_clock::now() - start >= timeout) {
                return std::make_tuple(
                    kWaitStatusTimeout, kWaitErrorSignalTimeout, observed, false, std::string{"SIGNAL_WAIT timed out"}
                );
            }
            std::this_thread::sleep_for(std::chrono::microseconds(copy_counter ? 50 : 5));
        }
    }

private:
    volatile int32_t *counter_address(uint64_t offset) const {
        validate_mapping_range_or_throw(offset, sizeof(int32_t));
        uint64_t base = profile == RegionMappingProfile::SimPosixShm ? device_addr : host_counter_addr;
        if (base == 0) {
            throw std::runtime_error("region COUNTER has no Host mapping");
        }
        return reinterpret_cast<volatile int32_t *>(static_cast<uintptr_t>(base + offset));
    }

    static void counter_fence() {
#if defined(__aarch64__)
        __asm__ volatile("dsb sy" ::: "memory");
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }

    void close_collecting(std::string &cleanup_error) {
        if (profile == RegionMappingProfile::OnboardVmm && device_addr == 0 && vmm_handle == nullptr) {
            return;
        }
        if (borrowed_context != nullptr) {
            try {
                auto &api = acl_api();
                void *previous = nullptr;
                if (api.aclrtGetCurrentContext(&previous) != 0 || previous == nullptr) {
                    throw std::runtime_error("buffer cleanup requires a current ACL context");
                }
                auto restore = RAIIScopeGuard([&] {
                    try {
                        api.set_context_with_check(previous);
                    } catch (const std::exception &error) {
                        append_cleanup_error(cleanup_error, error.what());
                    }
                });
                close_buffer_mapping();
            } catch (const std::exception &error) {
                append_cleanup_error(cleanup_error, error.what());
            }
            return;
        }
        if (profile == RegionMappingProfile::OnboardVmm) {
            try {
                close_buffer_mapping();
            } catch (const std::exception &error) {
                append_cleanup_error(cleanup_error, error.what());
            }
            return;
        }
        if (device_addr != 0) {
            if (munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(device_addr)), mapping_bytes) == 0) {
                device_addr = 0;
                mapping_bytes = 0;
            } else {
                int err = errno;
                append_cleanup_error(
                    cleanup_error, std::string("sim mapped-region munmap failed: ") + std::strerror(err)
                );
            }
        }
        int mapped_fd = std::exchange(fd, -1);
        if (mapped_fd >= 0 && ::close(mapped_fd) != 0) {
            int err = errno;
            append_cleanup_error(cleanup_error, std::string("sim mapped-region close failed: ") + std::strerror(err));
        }
    }

    static constexpr int kWaitStatusOk = 0;
    static constexpr int kWaitStatusTimeout = -1;
    static constexpr int kWaitErrorNone = 0;
    static constexpr int kWaitErrorSignalTimeout = 7;
};

class RegionEntry {
public:
    explicit RegionEntry(std::unique_ptr<RegionMapping> mapping) :
        mapping_(std::move(mapping)) {}

    void finish_initialization(bool success) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            state_ = success ? State::OPEN : State::CLEANUP_PENDING;
        }
        idle_.notify_all();
    }

    void acquire() {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ != State::OPEN) {
            throw std::runtime_error("mapped-region handle is closed or unknown");
        }
        active_leases_ += 1;
    }

    void release() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_leases_ == 0) {
            return;
        }
        active_leases_ -= 1;
        if (active_leases_ == 0) {
            idle_.notify_all();
        }
    }

    RegionMapping &mapping() { return *mapping_; }
    const std::string &owner_token() const { return mapping_->owner_token; }

    size_t active_leases() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_leases_;
    }

    bool closing() const {
        std::lock_guard<std::mutex> lk(mu_);
        return state_ == State::CLOSING;
    }

    bool waiting_for_initialization() const {
        std::lock_guard<std::mutex> lk(mu_);
        return initialization_waiters_ != 0;
    }

    void close(bool require_current_context = false) {
        std::shared_ptr<CloseAttempt> attempt;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (state_ == State::INITIALIZING) {
                ++initialization_waiters_;
                idle_.wait(lk, [this]() {
                    return state_ != State::INITIALIZING;
                });
                --initialization_waiters_;
            }
            if (state_ == State::CLOSED) {
                return;
            }
            if (require_current_context &&
                acl_api().current_context_with_check(mapping_->device_id) != mapping_->borrowed_context) {
                throw std::invalid_argument("buffer mapping belongs to another ACL context");
            }
            if (state_ == State::CLOSING) {
                attempt = close_attempt_;
                idle_.wait(lk, [&]() {
                    return attempt->done;
                });
                if (attempt->error != nullptr) {
                    std::rethrow_exception(attempt->error);
                }
                return;
            }
            attempt = std::make_shared<CloseAttempt>();
            close_attempt_ = attempt;
            state_ = State::CLOSING;
            idle_.wait(lk, [this]() {
                return active_leases_ == 0;
            });
        }

        std::exception_ptr error;
        try {
            if (require_current_context) {
                mapping_->close_buffer_mapping();
            } else {
                mapping_->close();
            }
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            attempt->error = error;
            attempt->done = true;
            state_ = error == nullptr ? State::CLOSED : State::CLEANUP_PENDING;
        }
        idle_.notify_all();
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }

private:
    enum class State { INITIALIZING, OPEN, CLOSING, CLEANUP_PENDING, CLOSED };

    struct CloseAttempt {
        std::exception_ptr error;
        bool done{false};
    };

    std::unique_ptr<RegionMapping> mapping_;
    mutable std::mutex mu_;
    std::condition_variable idle_;
    std::shared_ptr<CloseAttempt> close_attempt_;
    size_t active_leases_{0};
    size_t initialization_waiters_{0};
    State state_{State::INITIALIZING};
};

class RegionLease {
public:
    explicit RegionLease(std::shared_ptr<RegionEntry> entry) :
        entry_(std::move(entry)) {
        entry_->acquire();
    }
    RegionLease(const RegionLease &) = delete;
    RegionLease &operator=(const RegionLease &) = delete;
    RegionLease(RegionLease &&) noexcept = default;
    RegionLease &operator=(RegionLease &&) = delete;
    ~RegionLease() {
        if (entry_ != nullptr) {
            entry_->release();
        }
    }

    RegionMapping *operator->() { return &entry_->mapping(); }

private:
    std::shared_ptr<RegionEntry> entry_;
};

class RegionRegistry {
public:
    uint64_t emplace(const std::shared_ptr<RegionEntry> &entry) {
        std::lock_guard<std::mutex> lk(mu_);
        if (std::exchange(fail_next_insert_for_test_, false)) {
            throw std::runtime_error("injected mapped-region registry insertion failure");
        }
        uint64_t handle = next_handle_;
        auto result = regions_.emplace(handle, entry);
        if (!result.second) {
            throw std::overflow_error("mapped-region handle space is exhausted");
        }
        next_handle_ += 1;
        if (next_handle_ == 0) {
            next_handle_ = 1;
        }
        return handle;
    }

    RegionLease lease(uint64_t handle) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = regions_.find(handle);
        if (it == regions_.end()) {
            throw std::runtime_error("mapped-region handle is closed or unknown");
        }
        return RegionLease(it->second);
    }

    size_t active_leases(uint64_t handle) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = regions_.find(handle);
        if (it == regions_.end()) {
            throw std::runtime_error("mapped-region handle is closed or unknown");
        }
        return it->second->active_leases();
    }

    bool closing(uint64_t handle) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = regions_.find(handle);
        if (it == regions_.end()) {
            throw std::runtime_error("mapped-region handle is closed or unknown");
        }
        return it->second->closing();
    }

    void close(uint64_t handle, bool require_current_context = false) {
        std::shared_ptr<RegionEntry> entry;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = regions_.find(handle);
            if (it == regions_.end()) {
                return;
            }
            entry = it->second;
        }

        entry->close(require_current_context);

        std::lock_guard<std::mutex> lk(mu_);
        auto it = regions_.find(handle);
        if (it != regions_.end() && it->second == entry) {
            regions_.erase(it);
        }
    }

    bool owner_waiting_for_initialization(const std::string &owner_token) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto &[handle, entry] : regions_) {
            if (entry->owner_token() == owner_token && entry->waiting_for_initialization()) {
                return true;
            }
        }
        return false;
    }

    void close_owner(const std::string &owner_token) {
        std::vector<uint64_t> handles;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto &[handle, entry] : regions_) {
                if (entry->owner_token() == owner_token) {
                    handles.push_back(handle);
                }
            }
        }
        for (uint64_t handle : handles) {
            close(handle);
        }
    }

    void fail_next_insert_for_test() {
        std::lock_guard<std::mutex> lk(mu_);
        fail_next_insert_for_test_ = true;
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::shared_ptr<RegionEntry>> regions_;
    uint64_t next_handle_{1};
    bool fail_next_insert_for_test_{false};
};

RegionRegistry &region_registry() {
    static auto *registry = new RegionRegistry();
    return *registry;
}

void close_region(uint64_t handle) { region_registry().close(handle); }

class RegionHandle {
public:
    explicit RegionHandle(uint64_t handle, std::string owner_token) :
        handle_(handle),
        owner_token_(std::move(owner_token)) {}
    RegionHandle(const RegionHandle &) = delete;
    RegionHandle &operator=(const RegionHandle &) = delete;
    RegionHandle(RegionHandle &&other) noexcept :
        handle_(std::exchange(other.handle_, 0)),
        owner_token_(std::move(other.owner_token_)) {}
    RegionHandle &operator=(RegionHandle &&) = delete;

    ~RegionHandle() noexcept {
        if (handle_ == 0) {
            return;
        }
        try {
            close_region(handle_);
        } catch (const std::exception &exc) {
            region_cleanup_errors().record(owner_token_, exc.what());
        } catch (...) {
            region_cleanup_errors().record(owner_token_, "mapped-region owner cleanup failed with an unknown error");
        }
    }

    uint64_t value() const { return handle_; }

    const char *counter_access() const {
        auto mapping = region_registry().lease(handle_);
        if (mapping->copy_counter) return "copy";
        return mapping->host_counter_addr == 0 ? "none" : "map";
    }

private:
    uint64_t handle_{0};
    std::string owner_token_;
};

template <typename Init>
RegionHandle import_region_mapping(std::unique_ptr<RegionMapping> mapping, Init initialize) {
    std::string owner_token = mapping->owner_token;
    bool borrowed_context = mapping->borrowed_context != nullptr;
    auto entry = std::make_shared<RegionEntry>(std::move(mapping));
    uint64_t handle = region_registry().emplace(entry);
    RegionHandle owner(handle, std::move(owner_token));
    try {
        initialize(entry->mapping());
    } catch (const std::exception &error) {
        try {
            if (borrowed_context) {
                auto finish = RAIIScopeGuard([&]() {
                    entry->finish_initialization(false);
                });
                entry->mapping().close_buffer_mapping();
            } else {
                entry->finish_initialization(false);
            }
            region_registry().close(handle);
        } catch (const std::exception &cleanup) {
            nb::gil_scoped_acquire gil;
            nb::object failure =
                nb::module_::import_("builtins")
                    .attr("RuntimeError")(std::string(error.what()) + "; import cleanup: " + cleanup.what());
            failure.attr(borrowed_context ? "_buffer_mapping_handle" : "_region_mapping_handle") =
                nb::cast(std::move(owner));
            PyErr_SetObject(PyExc_RuntimeError, failure.ptr());
            throw nb::python_error();
        }
        throw;
    } catch (...) {
        entry->finish_initialization(false);
        throw;
    }
    entry->finish_initialization(true);
    return owner;
}

RegionHandle import_sim_region(
    const std::string &token, uint64_t mapping_bytes, const std::string &owner_token, const char *size_error,
    const char *owner_error, const char *open_error, const char *mmap_error
) {
    if (mapping_bytes == 0 || mapping_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument(size_error);
    }
    if (owner_token.empty()) {
        throw std::invalid_argument(owner_error);
    }
    std::string name = region_shm_name_for_open(token);
    auto mapping = std::make_unique<RegionMapping>();
    mapping->owner_token = owner_token;
    mapping->mapping_bytes = mapping_bytes;
    return import_region_mapping(std::move(mapping), [&](RegionMapping &region) {
        region.fd = shm_open(name.c_str(), O_RDWR, 0);
        if (region.fd < 0) {
            throw std::runtime_error(open_error);
        }
        void *base =
            mmap(nullptr, static_cast<size_t>(mapping_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, region.fd, 0);
        if (base == MAP_FAILED) {
            int err = errno;
            throw std::runtime_error(std::string(mmap_error) + std::strerror(err));
        }
        region.device_addr = reinterpret_cast<uint64_t>(base);
    });
}

RegionHandle import_onboard_region(
    int device_id, uint64_t shareable_handle, uint64_t mapping_bytes, const std::string &owner_token,
    const char *device_error, const char *size_error, const char *owner_error, void *borrowed_context = nullptr,
    std::string_view fabric_handle = {}, bool map_counters = false, bool copy_counter = false
) {
    if (map_counters && copy_counter) {
        throw std::invalid_argument("counter import must select one access mode");
    }
    if (device_id < 0) {
        throw std::invalid_argument(device_error);
    }
    if (mapping_bytes == 0 || mapping_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument(size_error);
    }
    if (owner_token.empty()) {
        throw std::invalid_argument(owner_error);
    }
    auto mapping = std::make_unique<RegionMapping>();
    mapping->owner_token = owner_token;
    mapping->profile = RegionMappingProfile::OnboardVmm;
    mapping->copy_counter = copy_counter;
    mapping->borrowed_context = borrowed_context;
    mapping->device_id = device_id;
    mapping->mapping_bytes = mapping_bytes;
    return import_region_mapping(std::move(mapping), [&](RegionMapping &region) {
        region.bind_acl_device();
        auto &api = acl_api();
        region.shareable_handle = shareable_handle;
        const bool fabric = !fabric_handle.empty();
        const bool probe_ub = map_counters && api.uses_ub(device_id);
        auto import_and_map = [&](bool select_ub_link) {
            region.vmm_handle = fabric ? api.vmm_import_fabric_with_check(fabric_handle) :
                                         api.vmm_import_shareable_with_check(shareable_handle, device_id);
            const bool explicit_link = select_ub_link && api.try_set_ub_map_link(region.vmm_handle);
            if (select_ub_link && !explicit_link) region.copy_counter = true;

            void *mapped_addr = api.vmm_reserve_with_check(mapping_bytes, fabric);
            region.device_addr = reinterpret_cast<uint64_t>(mapped_addr);
            try {
                api.vmm_map_with_check(mapped_addr, mapping_bytes, region.vmm_handle);
            } catch (const std::runtime_error &error) {
                if (!explicit_link) throw;
                LOG_INFO("Explicit UB mapping failed (%s); retrying with the default link", error.what());
                return false;
            }
            // MapMem already grants device access, which is sufficient for ACL copies.
            region.vmm_mapped = true;
            if (map_counters && !region.copy_counter) {
                if (api.try_vmm_set_host_access(mapped_addr, mapping_bytes)) {
                    region.host_counter_addr = region.device_addr;
                } else {
                    region.copy_counter = true;
                    return !explicit_link;
                }
            }
            return true;
        };
        if (!import_and_map(probe_ub)) {
            // A successful SetLink remains attached to the imported handle.
            region.close_buffer_mapping();
            region.copy_counter = true;
            import_and_map(false);
        }
        if (map_counters || copy_counter) {
            LOG_INFO("Counter access for device %d: %s", device_id, region.copy_counter ? "copy" : "map");
        }
    });
}

uint64_t align_vmm_bytes(uint64_t bytes, uint64_t granularity) {
    if (bytes == 0 || bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument("L3-L2 onboard VMM region requires a positive mapping size");
    }
    if (granularity == 0) {
        return bytes;
    }
    uint64_t remainder = bytes % granularity;
    if (remainder == 0) {
        return bytes;
    }
    uint64_t bump = granularity - remainder;
    if (bytes > std::numeric_limits<uint64_t>::max() - bump) {
        throw std::overflow_error("L3-L2 onboard VMM mapping size overflowed");
    }
    return bytes + bump;
}

void append_cleanup_error(std::string &cleanup_error, const std::string &message) {
    if (!cleanup_error.empty()) {
        cleanup_error += "; ";
    }
    cleanup_error += message;
}

enum class RegionVmmStage {
    None = 0,
    PhysicalAlloc,
    VaReserve,
    Map,
    Export,
    Unmap,
    VaRelease,
    PhysicalFree,
    ZeroBytes,
    BindDevice,
};

enum class RegionVmmFailWhen { Before, After, Driver };

class RegionVmmReleaseUnconfirmed : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class RegionVmmUnmapClass { Success, AlreadyGone, Failed };

struct RegionVmmExport {
    FabricHandle fabric_handle{};
    int64_t superpod_id{-1};
    uint64_t device_addr{0};
    uint64_t mapping_bytes{0};
    uint64_t shareable_handle{0};
    uint64_t registry_handle{0};
};

struct RegionVmmInspect {
    bool present{false};
    int device_id{-1};
    uint64_t device_addr{0};
    uint64_t mapping_bytes{0};
    uint64_t shareable_handle{0};
    uint64_t physical_handle{0};
    bool physical_allocated{false};
    bool va_reserved{false};
    bool mapped{false};
    bool exported{false};
    bool unmap_attempted{false};
    bool unmap_complete{false};
    bool va_release_attempted{false};
    bool va_release_complete{false};
    bool physical_free_attempted{false};
    bool physical_free_complete{false};
    bool release_once_done{false};
    std::string first_cleanup_failure;
    std::vector<std::string> local_cleanup_details;
};

struct RegionVmmAllocation {
    int64_t superpod_id{-1};
    void *borrowed_context{nullptr};
    int device_id{-1};
    void *physical_handle{nullptr};
    void *va{nullptr};
    uint64_t mapping_bytes{0};
    uint64_t shareable_handle{0};
    bool physical_allocated{false};
    bool va_reserved{false};
    bool mapped{false};
    bool exported{false};
    bool unmap_attempted{false};
    bool unmap_complete{false};
    bool va_release_attempted{false};
    bool va_release_complete{false};
    bool physical_free_attempted{false};
    bool physical_free_complete{false};
    bool va_release_issued{false};
    bool physical_free_issued{false};
    bool release_once_done{false};
    std::string first_cleanup_failure;
    std::vector<std::string> local_cleanup_details;
};

struct RegionVmmTestHooks {
    bool use_fake{false};
    std::vector<std::pair<RegionVmmStage, RegionVmmFailWhen>> failures;
    bool unmap_already_gone{false};
    std::vector<std::string> issued_ops;
    uint64_t fake_granularity{64};
    uint64_t next_fake_id{1};
    uint64_t next_shareable{1};
    std::unordered_map<uint64_t, std::vector<uint8_t>> fake_va_bytes;
};

std::mutex &region_vmm_mu() {
    static auto *mu = new std::mutex();
    return *mu;
}

RegionVmmTestHooks &region_vmm_test_hooks() {
    static auto *hooks = new RegionVmmTestHooks();
    return *hooks;
}

std::unordered_map<uint64_t, RegionVmmAllocation> &g_region_vmm_allocations() {
    static auto *allocations = new std::unordered_map<uint64_t, RegionVmmAllocation>();
    return *allocations;
}

uint64_t &region_vmm_next_handle() {
    static auto *next = new uint64_t(1);
    return *next;
}

const char *region_vmm_stage_name(RegionVmmStage stage) {
    switch (stage) {
    case RegionVmmStage::PhysicalAlloc:
        return "physical_alloc";
    case RegionVmmStage::VaReserve:
        return "va_reserve";
    case RegionVmmStage::Map:
        return "map";
    case RegionVmmStage::Export:
        return "export";
    case RegionVmmStage::Unmap:
        return "unmap";
    case RegionVmmStage::VaRelease:
        return "va_release";
    case RegionVmmStage::PhysicalFree:
        return "physical_free";
    case RegionVmmStage::ZeroBytes:
        return "zero_bytes";
    case RegionVmmStage::BindDevice:
        return "bind_device";
    case RegionVmmStage::None:
        return "none";
    }
    return "none";
}

RegionVmmStage region_vmm_parse_stage(const std::string &name) {
    if (name == "physical_alloc") {
        return RegionVmmStage::PhysicalAlloc;
    }
    if (name == "va_reserve") {
        return RegionVmmStage::VaReserve;
    }
    if (name == "map") {
        return RegionVmmStage::Map;
    }
    if (name == "export") {
        return RegionVmmStage::Export;
    }
    if (name == "unmap") {
        return RegionVmmStage::Unmap;
    }
    if (name == "va_release") {
        return RegionVmmStage::VaRelease;
    }
    if (name == "physical_free") {
        return RegionVmmStage::PhysicalFree;
    }
    if (name == "zero_bytes") {
        return RegionVmmStage::ZeroBytes;
    }
    if (name == "bind_device") {
        return RegionVmmStage::BindDevice;
    }
    throw std::invalid_argument("unknown region VMM stage: " + name);
}

void region_vmm_record_issued(const char *op) { region_vmm_test_hooks().issued_ops.emplace_back(op); }

bool region_vmm_consume_fail(RegionVmmStage stage, RegionVmmFailWhen when) {
    RegionVmmTestHooks &hooks = region_vmm_test_hooks();
    auto found = std::find(hooks.failures.begin(), hooks.failures.end(), std::make_pair(stage, when));
    if (found == hooks.failures.end()) return false;
    hooks.failures.erase(found);
    return true;
}

void region_vmm_throw_stage_failure(RegionVmmStage stage, const char *when) {
    throw std::runtime_error(
        std::string("injected region VMM ") + when + " " + region_vmm_stage_name(stage) + " failure"
    );
}

void *region_vmm_next_fake_ptr() {
    RegionVmmTestHooks &hooks = region_vmm_test_hooks();
    uint64_t id = hooks.next_fake_id++;
    return reinterpret_cast<void *>(static_cast<uintptr_t>(id) << 12);
}

void region_vmm_bind_device(int device_id) {
    region_vmm_record_issued("bind_device");
    if (region_vmm_consume_fail(RegionVmmStage::BindDevice, RegionVmmFailWhen::Before)) {
        region_vmm_throw_stage_failure(RegionVmmStage::BindDevice, "before");
    }
    if (region_vmm_test_hooks().use_fake) {
        if (device_id < 0) {
            throw std::runtime_error("region VMM fake driver requires a non-negative device id");
        }
        return;
    }
    acl_api().bind_device_with_check(device_id);
}

uint64_t region_vmm_granularity_under_lock(int device_id, bool fabric = false) {
    region_vmm_record_issued("granularity");
    if (region_vmm_test_hooks().use_fake) {
        return region_vmm_test_hooks().fake_granularity;
    }
    return acl_api().vmm_granularity_with_check(device_id, fabric);
}

uint64_t region_vmm_query_granularity(int device_id) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    return region_vmm_granularity_under_lock(device_id);
}

void *region_vmm_malloc_physical(uint64_t bytes, int device_id, bool fabric) {
    region_vmm_record_issued("physical_alloc");
    if (region_vmm_test_hooks().use_fake) {
        (void)bytes;
        (void)device_id;
        return region_vmm_next_fake_ptr();
    }
    return acl_api().vmm_malloc_physical_with_check(bytes, device_id, fabric);
}

void *region_vmm_reserve(uint64_t bytes, bool fabric) {
    region_vmm_record_issued("va_reserve");
    if (region_vmm_test_hooks().use_fake) {
        void *va = region_vmm_next_fake_ptr();
        region_vmm_test_hooks().fake_va_bytes[reinterpret_cast<uint64_t>(va)] =
            std::vector<uint8_t>(static_cast<size_t>(bytes), 0xff);
        return va;
    }
    return acl_api().vmm_reserve_with_check(bytes, fabric);
}

void region_vmm_map(void *va, uint64_t bytes, void *handle, bool fabric) {
    region_vmm_record_issued("map");
    if (region_vmm_test_hooks().use_fake) {
        (void)va;
        (void)bytes;
        (void)handle;
        return;
    }
    acl_api().vmm_map_with_check(va, bytes, handle, fabric);
}

uint64_t region_vmm_export_shareable(void *handle) {
    region_vmm_record_issued("export");
    if (region_vmm_test_hooks().use_fake) {
        (void)handle;
        return region_vmm_test_hooks().next_shareable++;
    }
    return acl_api().vmm_export_shareable_with_check(handle);
}

int region_vmm_unmap(void *va) {
    region_vmm_record_issued("unmap");
    RegionVmmTestHooks &hooks = region_vmm_test_hooks();
    if (hooks.use_fake) {
        (void)va;
        if (std::exchange(hooks.unmap_already_gone, false)) {
            return 2;
        }
        return 0;
    }
    return acl_api().vmm_unmap(va);
}

int region_vmm_release_address(void *va) {
    region_vmm_record_issued("va_release");
    if (region_vmm_test_hooks().use_fake) {
        if (region_vmm_consume_fail(RegionVmmStage::VaRelease, RegionVmmFailWhen::Driver)) {
            return -1;
        }
        region_vmm_test_hooks().fake_va_bytes.erase(reinterpret_cast<uint64_t>(va));
        return 0;
    }
    return acl_api().vmm_release_address(va);
}

int region_vmm_free_physical(void *handle) {
    region_vmm_record_issued("physical_free");
    if (region_vmm_test_hooks().use_fake) {
        (void)handle;
        return region_vmm_consume_fail(RegionVmmStage::PhysicalFree, RegionVmmFailWhen::Driver) ? -1 : 0;
    }
    return acl_api().vmm_free_physical(handle);
}

void region_vmm_zero_bytes(void *va, uint64_t offset, uint64_t nbytes) {
    region_vmm_record_issued("zero_bytes");
    if (region_vmm_test_hooks().use_fake) {
        auto &backing = region_vmm_test_hooks().fake_va_bytes;
        auto it = backing.find(reinterpret_cast<uint64_t>(va));
        if (it == backing.end()) {
            throw std::runtime_error("region VMM fake zero_bytes has no reserved VA");
        }
        uint64_t end = offset + nbytes;
        if (end < offset || end > static_cast<uint64_t>(it->second.size())) {
            throw std::invalid_argument("region VMM fake zero_bytes range exceeds mapping");
        }
        std::fill(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(end), static_cast<uint8_t>(0)
        );
        return;
    }
    acl_api().vmm_zero_bytes(va, offset, nbytes);
}

RegionVmmUnmapClass region_vmm_classify_unmap(int rc) {
    if (rc == 0) {
        return RegionVmmUnmapClass::Success;
    }
    if (region_vmm_test_hooks().use_fake && rc == 2) {
        return RegionVmmUnmapClass::AlreadyGone;
    }
    return RegionVmmUnmapClass::Failed;
}

void region_vmm_note_cleanup_failure(RegionVmmAllocation &record, const std::string &detail) {
    record.local_cleanup_details.push_back(detail);
    if (record.first_cleanup_failure.empty()) {
        record.first_cleanup_failure = detail;
    }
}

bool region_vmm_cleanup_complete(const RegionVmmAllocation &record) {
    if (record.mapped && !record.unmap_complete) {
        return false;
    }
    if (record.va_reserved && !record.va_release_complete) {
        return false;
    }
    if (record.physical_allocated && !record.physical_free_complete) {
        return false;
    }
    return record.first_cleanup_failure.empty();
}

RegionVmmInspect region_vmm_inspect_record(uint64_t handle, const RegionVmmAllocation *record) {
    RegionVmmInspect inspect{};
    if (record == nullptr) {
        return inspect;
    }
    inspect.present = true;
    inspect.device_id = record->device_id;
    inspect.device_addr = reinterpret_cast<uint64_t>(record->va);
    inspect.mapping_bytes = record->mapping_bytes;
    inspect.shareable_handle = record->shareable_handle;
    inspect.physical_handle = reinterpret_cast<uint64_t>(record->physical_handle);
    inspect.physical_allocated = record->physical_allocated;
    inspect.va_reserved = record->va_reserved;
    inspect.mapped = record->mapped;
    inspect.exported = record->exported;
    inspect.unmap_attempted = record->unmap_attempted;
    inspect.unmap_complete = record->unmap_complete;
    inspect.va_release_attempted = record->va_release_attempted;
    inspect.va_release_complete = record->va_release_complete;
    inspect.physical_free_attempted = record->physical_free_attempted;
    inspect.physical_free_complete = record->physical_free_complete;
    inspect.release_once_done = record->release_once_done;
    inspect.first_cleanup_failure = record->first_cleanup_failure;
    inspect.local_cleanup_details = record->local_cleanup_details;
    (void)handle;
    return inspect;
}

uint64_t region_vmm_begin(int device_id) {
    if (device_id < 0) {
        throw std::invalid_argument("region VMM begin requires a non-negative device id");
    }
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    uint64_t handle = region_vmm_next_handle();
    if (handle == 0) {
        throw std::overflow_error("region VMM handle space is exhausted");
    }
    RegionVmmAllocation record{};
    record.device_id = device_id;
    auto inserted = g_region_vmm_allocations().emplace(handle, record);
    if (!inserted.second) {
        throw std::overflow_error("region VMM handle space is exhausted");
    }
    region_vmm_next_handle() = handle + 1;
    return handle;
}

void region_vmm_run_allocate_stage(
    RegionVmmStage stage, const std::function<void()> &issue, const std::function<void()> &commit
) {
    if (region_vmm_consume_fail(stage, RegionVmmFailWhen::Before)) {
        region_vmm_throw_stage_failure(stage, "before");
    }
    issue();
    commit();
    if (region_vmm_consume_fail(stage, RegionVmmFailWhen::After)) {
        region_vmm_throw_stage_failure(stage, "after");
    }
}

RegionVmmExport region_vmm_allocate_export(uint64_t handle, uint64_t logical_bytes) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    auto it = g_region_vmm_allocations().find(handle);
    if (it == g_region_vmm_allocations().end()) {
        throw std::runtime_error("region VMM allocate_export handle is unknown");
    }
    RegionVmmAllocation &record = it->second;
    if (record.physical_allocated || record.va_reserved || record.mapped || record.exported) {
        throw std::runtime_error("region VMM allocate_export already has partial or complete state");
    }
    if (record.borrowed_context != nullptr) {
        acl_api().set_context_with_check(record.borrowed_context);
    } else {
        region_vmm_bind_device(record.device_id);
    }
    const bool fabric = record.superpod_id >= 0;
    uint64_t mapping_bytes =
        align_vmm_bytes(logical_bytes, region_vmm_granularity_under_lock(record.device_id, fabric));
    record.mapping_bytes = mapping_bytes;

    region_vmm_run_allocate_stage(
        RegionVmmStage::PhysicalAlloc,
        [&]() {
            record.physical_handle = region_vmm_malloc_physical(mapping_bytes, record.device_id, fabric);
        },
        [&]() {
            record.physical_allocated = true;
        }
    );
    region_vmm_run_allocate_stage(
        RegionVmmStage::VaReserve,
        [&]() {
            record.va = region_vmm_reserve(mapping_bytes, fabric);
        },
        [&]() {
            record.va_reserved = true;
        }
    );
    region_vmm_run_allocate_stage(
        RegionVmmStage::Map,
        [&]() {
            region_vmm_map(record.va, mapping_bytes, record.physical_handle, fabric);
        },
        [&]() {
            record.mapped = true;
        }
    );
    // MapMem grants read/write access to the device that owns the physical
    // handle; this allocation relies on that owner grant and issues no
    // explicit access grant.
    RegionVmmExport exported{};
    region_vmm_run_allocate_stage(
        RegionVmmStage::Export,
        [&]() {
            if (fabric) {
                exported.fabric_handle = acl_api().export_fabric(record.physical_handle);
            } else {
                record.shareable_handle = region_vmm_export_shareable(record.physical_handle);
            }
        },
        [&]() {
            record.exported = true;
        }
    );

    exported.device_addr = reinterpret_cast<uint64_t>(record.va);
    exported.mapping_bytes = record.mapping_bytes;
    exported.shareable_handle = record.shareable_handle;
    exported.superpod_id = record.superpod_id;
    exported.registry_handle = handle;
    return exported;
}

bool region_vmm_run_cleanup_stage(
    RegionVmmAllocation &record, RegionVmmStage stage, bool &attempted, bool &complete,
    const std::function<int()> &issue, const std::function<void()> &commit_success
) {
    attempted = true;
    if (region_vmm_consume_fail(stage, RegionVmmFailWhen::Before)) {
        region_vmm_note_cleanup_failure(
            record, std::string("injected region VMM before ") + region_vmm_stage_name(stage) + " failure"
        );
        return false;
    }
    int rc = issue();
    if (stage == RegionVmmStage::Unmap) {
        RegionVmmUnmapClass classified = region_vmm_classify_unmap(rc);
        if (classified == RegionVmmUnmapClass::Failed) {
            region_vmm_note_cleanup_failure(record, std::string("unmap failed with code ") + std::to_string(rc));
            return false;
        }
        commit_success();
        complete = true;
        if (region_vmm_consume_fail(stage, RegionVmmFailWhen::After)) {
            region_vmm_note_cleanup_failure(
                record, std::string("injected region VMM after ") + region_vmm_stage_name(stage) + " failure"
            );
        }
        return true;
    }
    if (rc != 0) {
        region_vmm_note_cleanup_failure(
            record, std::string(region_vmm_stage_name(stage)) + " failed with code " + std::to_string(rc)
        );
        return false;
    }
    commit_success();
    complete = true;
    if (region_vmm_consume_fail(stage, RegionVmmFailWhen::After)) {
        region_vmm_note_cleanup_failure(
            record, std::string("injected region VMM after ") + region_vmm_stage_name(stage) + " failure"
        );
        return false;
    }
    return true;
}

void region_vmm_release(uint64_t handle, bool retry_safe_only = false) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    auto it = g_region_vmm_allocations().find(handle);
    if (it == g_region_vmm_allocations().end()) {
        return;
    }
    RegionVmmAllocation &record = it->second;
    record.first_cleanup_failure.clear();
    if (retry_safe_only) {
        record.local_cleanup_details.clear();
    }
    record.release_once_done = true;
    try {
        if (record.borrowed_context != nullptr) {
            void *current = nullptr;
            if (acl_api().aclrtGetCurrentContext(&current) != 0 || current != record.borrowed_context) {
                throw std::runtime_error("shared buffer release requires its allocation context");
            }
        } else {
            region_vmm_bind_device(record.device_id);
        }
    } catch (const std::exception &exc) {
        region_vmm_note_cleanup_failure(record, std::string("bind_device failed: ") + exc.what());
        throw std::runtime_error(record.first_cleanup_failure);
    }

    bool unmap_ok = true;
    if (record.mapped) {
        unmap_ok = region_vmm_run_cleanup_stage(
            record, RegionVmmStage::Unmap, record.unmap_attempted, record.unmap_complete,
            [&]() {
                return region_vmm_unmap(record.va);
            },
            [&]() {
                record.mapped = false;
            }
        );
    }

    if (record.mapped && !unmap_ok) {
        throw std::runtime_error(record.first_cleanup_failure);
    }

    if (record.va_reserved && retry_safe_only && record.va_release_issued) {
        region_vmm_note_cleanup_failure(record, "VA release outcome remains unconfirmed");
    } else if (record.va_reserved) {
        region_vmm_run_cleanup_stage(
            record, RegionVmmStage::VaRelease, record.va_release_attempted, record.va_release_complete,
            [&]() {
                record.va_release_issued = true;
                return region_vmm_release_address(record.va);
            },
            [&]() {
                record.va_reserved = false;
                record.va = nullptr;
            }
        );
    }
    if (record.physical_allocated && retry_safe_only && record.physical_free_issued) {
        region_vmm_note_cleanup_failure(record, "physical free outcome remains unconfirmed");
    } else if (record.physical_allocated) {
        region_vmm_run_cleanup_stage(
            record, RegionVmmStage::PhysicalFree, record.physical_free_attempted, record.physical_free_complete,
            [&]() {
                record.physical_free_issued = true;
                return region_vmm_free_physical(record.physical_handle);
            },
            [&]() {
                record.physical_allocated = false;
                record.physical_handle = nullptr;
            }
        );
    }

    if (region_vmm_cleanup_complete(record)) {
        g_region_vmm_allocations().erase(it);
        return;
    }
    if ((record.va_reserved && record.va_release_issued) ||
        (record.physical_allocated && record.physical_free_issued)) {
        throw RegionVmmReleaseUnconfirmed(record.first_cleanup_failure);
    }
    throw std::runtime_error(
        record.first_cleanup_failure.empty() ? "region VMM release left uncleared ledger state" :
                                               record.first_cleanup_failure
    );
}

int release_shared_vmm(void *storage, void *) noexcept {
    auto *handle = static_cast<uint64_t *>(storage);
    try {
        if (*handle != 0) region_vmm_release(*handle);
        delete handle;
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

RegionVmmExport allocate_shared_backing(ChipWorker &worker, uint64_t nbytes, void *context, int64_t pod) {
    auto storage = std::make_unique<uint64_t>(0);
    worker.retain_pending_storage(release_shared_vmm, storage.get());
    auto *owned = storage.release();
    try {
        const auto handle = *owned = region_vmm_begin(worker.device_id());
        {
            std::lock_guard<std::mutex> lock(region_vmm_mu());
            auto &record = g_region_vmm_allocations().at(handle);
            record.borrowed_context = context;
            record.superpod_id = pod;
        }
        auto result = region_vmm_allocate_export(handle, nbytes);
        worker.adopt_shared_buffer(result.device_addr, nbytes, result.mapping_bytes, release_shared_vmm, owned);
        return result;
    } catch (const std::exception &error) {
        try {
            worker.release_pending_storage(owned);
        } catch (const std::exception &cleanup) {
            std::string detail = cleanup.what();
            {
                std::lock_guard<std::mutex> lock(region_vmm_mu());
                auto found = g_region_vmm_allocations().find(*owned);
                if (found != g_region_vmm_allocations().end()) detail += ": " + found->second.first_cleanup_failure;
            }
            throw std::runtime_error(std::string(error.what()) + "; rollback retained by Worker: " + detail);
        }
        throw;
    }
}

RegionVmmExport allocate_shared_buffer(ChipWorker &worker, uint64_t nbytes, bool require_fabric) {
    if (!worker.supports_shareable_storage()) {
        throw std::invalid_argument("VMM storage requires an initialized onboard ChipWorker");
    }
    worker.validate_new_memory_request();
    auto &api = acl_api();
    void *context = api.current_context_with_check(worker.device_id());
    const auto pod = api.shareable_superpod(worker.device_id());
    if (pod >= 0) {
        try {
            return allocate_shared_backing(worker, nbytes, context, pod);
        } catch (const FabricUnsupported &error) {
            if (require_fabric) throw std::runtime_error(std::string("Fabric required: ") + error.what());
            // Only a fully rolled-back attempt reaches here. IPC needs a fresh normal-page allocation.
        }
    } else if (require_fabric) {
        throw std::runtime_error("Fabric required for cross-host sharing but unavailable");
    }
    return allocate_shared_backing(worker, nbytes, context, -1);
}

// One receipt per registration. Native transitions precede delivery of pending
// Python signals, even when the caller never receives the return value.
struct StorageReceipt {
    enum class State { EMPTY, LIVE, RELEASING, RELEASED };
    std::shared_ptr<std::atomic<State>> state = std::make_shared<std::atomic<State>>(State::EMPTY);
    ChipWorker *registrar = nullptr;
    uint64_t base = 0;

    bool live() const { return state->load() == State::LIVE; }
    bool inactive() const {
        const auto current = state->load();
        return current == State::EMPTY || current == State::RELEASED;
    }

    void release(ChipWorker &worker) {
        if (registrar != &worker) throw std::invalid_argument("native storage belongs to another worker");
        if (inactive()) return;
        State expected = State::LIVE;
        if (!state->compare_exchange_strong(expected, State::RELEASING))
            throw std::runtime_error("native storage release is unconfirmed");
        try {
            worker.free(base);
        } catch (const DeviceBufferInUse &) {
            state->store(State::LIVE);
            throw;
        } catch (const ExecutionContextRefused &) {
            state->store(State::LIVE);
            throw;
        }
        if (!inactive()) throw std::runtime_error("native storage release is unconfirmed");
    }
};

void adopt_device_storage(
    ChipWorker &worker, nb::handle capsule, uint64_t address, uint64_t nbytes, StorageReceipt &receipt
) {
    if (receipt.base) throw std::invalid_argument("native storage receipt already used");
    if (!PyCapsule_IsValid(capsule.ptr(), SIMPLER_NATIVE_STORAGE_CAPSULE))
        throw std::invalid_argument("expected a simpler.NativeStorage capsule");
    const auto &storage =
        *static_cast<const SimplerNativeStorage *>(PyCapsule_GetPointer(capsule.ptr(), SIMPLER_NATIVE_STORAGE_CAPSULE));
    const auto environment = worker.execution_environment();
    if (!environment || !environment->borrowed || environment->process_id != storage.process_id ||
        environment->device_id != storage.device_id || environment->context_generation != storage.context_generation ||
        !address || !nbytes || address != storage.address || nbytes != storage.nbytes || !storage.context ||
        !storage.retain || !storage.release)
        throw std::invalid_argument("native storage does not match the borrowed context or allocation");

    // The capsule can disappear immediately after registration. Transfer a
    // separate native reference only when the allocation table accepts it.
    struct Owner {
        SimplerNativeStorage api;
        std::shared_ptr<std::atomic<StorageReceipt::State>> state;
        Owner(const SimplerNativeStorage &value, const StorageReceipt &receipt) :
            api(value),
            state(receipt.state) {
            api.retain(api.context);
        }
        ~Owner() {
            api.release(api.context);
            state->store(StorageReceipt::State::RELEASED);
        }
        Owner(const Owner &) = delete;
        Owner &operator=(const Owner &) = delete;
    };
    receipt.registrar = &worker;
    receipt.base = address;
    auto owner = std::make_unique<Owner>(storage, receipt);
    auto release = [](void *value, void *) noexcept {
        delete static_cast<Owner *>(value);
        return 0;
    };
    worker.adopt_shared_buffer(address, nbytes, nbytes, release, owner.get());
    owner.release();
    auto expected = StorageReceipt::State::EMPTY;
    receipt.state->compare_exchange_strong(expected, StorageReceipt::State::LIVE);
}

void region_vmm_zero_range(uint64_t handle, uint64_t offset, uint64_t nbytes) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    auto it = g_region_vmm_allocations().find(handle);
    if (it == g_region_vmm_allocations().end()) {
        throw std::runtime_error("region VMM zero_bytes handle is unknown");
    }
    RegionVmmAllocation &record = it->second;
    if (!record.mapped || record.va == nullptr) {
        throw std::runtime_error("region VMM zero_bytes requires a mapped VA");
    }
    uint64_t end = offset + nbytes;
    if (end < offset || end > record.mapping_bytes) {
        throw std::invalid_argument("region VMM zero_bytes range exceeds mapping_bytes");
    }
    if (record.borrowed_context != nullptr) {
        acl_api().set_context_with_check(record.borrowed_context);
    } else {
        region_vmm_bind_device(record.device_id);
    }
    if (region_vmm_consume_fail(RegionVmmStage::ZeroBytes, RegionVmmFailWhen::Before)) {
        region_vmm_throw_stage_failure(RegionVmmStage::ZeroBytes, "before");
    }
    region_vmm_zero_bytes(record.va, offset, nbytes);
    if (region_vmm_consume_fail(RegionVmmStage::ZeroBytes, RegionVmmFailWhen::After)) {
        region_vmm_throw_stage_failure(RegionVmmStage::ZeroBytes, "after");
    }
}

RegionVmmInspect region_vmm_inspect(uint64_t handle) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    auto it = g_region_vmm_allocations().find(handle);
    if (it == g_region_vmm_allocations().end()) {
        return RegionVmmInspect{};
    }
    return region_vmm_inspect_record(handle, &it->second);
}

std::vector<uint64_t> region_vmm_live_handles() {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    std::vector<uint64_t> handles;
    handles.reserve(g_region_vmm_allocations().size());
    for (const auto &entry : g_region_vmm_allocations()) {
        handles.push_back(entry.first);
    }
    return handles;
}

std::vector<uint8_t> region_vmm_test_fake_bytes(uint64_t handle) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    if (!region_vmm_test_hooks().use_fake) {
        throw std::runtime_error("region VMM fake bytes require the fake driver");
    }
    auto it = g_region_vmm_allocations().find(handle);
    if (it == g_region_vmm_allocations().end() || it->second.va == nullptr) {
        throw std::runtime_error("region VMM fake bytes require a reserved VA");
    }
    auto bytes_it = region_vmm_test_hooks().fake_va_bytes.find(reinterpret_cast<uint64_t>(it->second.va));
    if (bytes_it == region_vmm_test_hooks().fake_va_bytes.end()) {
        throw std::runtime_error("region VMM fake bytes have no reserved VA backing");
    }
    return bytes_it->second;
}

std::vector<std::string> region_vmm_issued_ops() {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    return region_vmm_test_hooks().issued_ops;
}

void region_vmm_test_use_fake_driver() {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    region_vmm_test_hooks().use_fake = true;
}

void region_vmm_test_reset_hooks() {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    RegionVmmTestHooks &hooks = region_vmm_test_hooks();
    hooks.failures.clear();
    hooks.unmap_already_gone = false;
    hooks.issued_ops.clear();
}

void region_vmm_test_fail_stage(const std::string &stage, const std::string &when) {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    RegionVmmTestHooks &hooks = region_vmm_test_hooks();
    const auto failure_stage = region_vmm_parse_stage(stage);
    if (when == "before") {
        hooks.failures.emplace_back(failure_stage, RegionVmmFailWhen::Before);
    } else if (when == "after") {
        hooks.failures.emplace_back(failure_stage, RegionVmmFailWhen::After);
    } else if (when == "driver" && hooks.use_fake &&
               (failure_stage == RegionVmmStage::VaRelease || failure_stage == RegionVmmStage::PhysicalFree)) {
        hooks.failures.emplace_back(failure_stage, RegionVmmFailWhen::Driver);
    } else {
        throw std::invalid_argument("region VMM fail when must be before, after, or a supported fake driver failure");
    }
}

void region_vmm_test_set_unmap_already_gone() {
    std::lock_guard<std::mutex> lk(region_vmm_mu());
    region_vmm_test_hooks().unmap_already_gone = true;
}

// The int wire value of a dtype given either a DataType enumerator or its int value. The nanobind
// DataType enum is not arithmetic, so a caller holding one has only `.value`; accept both forms.
// Exact Python int and DataType are checked before `hasattr`, which raises and clears an
// AttributeError on plain ints.
uint8_t datatype_wire_value(nb::handle dtype) {
    if (PyLong_CheckExact(dtype.ptr())) return nb::cast<uint8_t>(dtype);
    if (nb::isinstance<DataType>(dtype)) return static_cast<uint8_t>(nb::cast<DataType>(dtype));
    if (nb::hasattr(dtype, "value")) return nb::cast<uint8_t>(nb::getattr(dtype, "value"));
    return nb::cast<uint8_t>(dtype);
}

// Write a view's `ndims` / `shapes` / `strides` into `t`. A `strides` of None is contiguous
// (row-major): strides[i] = prod(shapes[i+1:]). The two ways to build a Tensor from Python — the
// constructor and `BufferDescriptor.tensor` — share this so a view means the same thing in both.
// Bounds only; `validate_tensor` is the gate on the finished Tensor.
void fill_view(Tensor *t, nb::handle shapes, nb::handle strides) {
    // PySequence_Fast hands back a tuple or list unchanged, so the common call reads its elements
    // straight out of the caller's own object.
    PyObject *raw_shapes = PySequence_Fast(shapes.ptr(), "Tensor shapes must be a sequence");
    if (raw_shapes == nullptr) throw nb::python_error();
    nb::object shapes_fast = nb::steal(raw_shapes);
    const Py_ssize_t ndims = PySequence_Fast_GET_SIZE(raw_shapes);
    if (ndims == 0 || ndims > static_cast<Py_ssize_t>(MAX_WIRE_TENSOR_DIMS)) {
        throw std::invalid_argument(
            "Tensor ndims must be in [1, " + std::to_string(MAX_WIRE_TENSOR_DIMS) + "], got " + std::to_string(ndims)
        );
    }
    PyObject **shape_items = PySequence_Fast_ITEMS(raw_shapes);
    t->ndims = static_cast<uint32_t>(ndims);
    for (Py_ssize_t i = 0; i < ndims; ++i)
        t->shapes[i] = nb::cast<uint32_t>(nb::handle(shape_items[i]));

    if (strides.is_none()) {
        // A stride is a u32 field, so a suffix product that does not fit one names no representable
        // view: rejecting is what keeps a wrapped-small stride from passing validate_tensor's extent
        // check while the view really spans past the backing. The accumulator is u64 and bounded
        // before every further multiply, so it cannot wrap either.
        uint64_t acc = 1;
        for (Py_ssize_t i = ndims; i-- > 0;) {
            t->strides[i] = static_cast<uint32_t>(acc);
            acc *= t->shapes[i];
            if (i > 0 && acc > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::invalid_argument(
                    "Tensor contiguous stride does not fit in uint32: prod(shapes[" + std::to_string(i) + ":]) is " +
                    std::to_string(acc)
                );
            }
        }
        return;
    }
    PyObject *raw_strides = PySequence_Fast(strides.ptr(), "Tensor strides must be a sequence");
    if (raw_strides == nullptr) throw nb::python_error();
    nb::object strides_fast = nb::steal(raw_strides);
    if (PySequence_Fast_GET_SIZE(raw_strides) != ndims) {
        throw std::invalid_argument("Tensor shapes and strides must have equal length");
    }
    PyObject **stride_items = PySequence_Fast_ITEMS(raw_strides);
    for (Py_ssize_t i = 0; i < ndims; ++i)
        t->strides[i] = nb::cast<uint32_t>(nb::handle(stride_items[i]));
}

Tensor make_tensor_view(
    const BufferDescriptor &buffer, nb::handle shapes, nb::handle dtype, nb::handle strides, uint64_t byte_offset
) {
    Tensor result{};
    result.buffer = buffer;
    result.byte_offset = byte_offset;
    result.dtype = static_cast<DataType>(datatype_wire_value(dtype));
    fill_view(&result, shapes, strides);
    validate_tensor(result);
    return result;
}

// Integer indices consume an axis. Slices and implicit full axes keep the parent's
// element strides. All selected coordinates lie inside the validated source view.
Tensor index_tensor(const Tensor &src, nb::handle key) {
    Tensor out{};
    out.buffer = src.buffer;
    out.dtype = src.dtype;
    const bool tuple = PyTuple_Check(key.ptr());
    const Py_ssize_t count = tuple ? PyTuple_GET_SIZE(key.ptr()) : 1;
    uint32_t axis = 0;
    uint64_t offset = 0;
    auto keep_axis = [&] {
        out.shapes[out.ndims] = src.shapes[axis];
        out.strides[out.ndims++] = src.strides[axis++];
    };
    bool ellipsis = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *item = tuple ? PyTuple_GET_ITEM(key.ptr(), i) : key.ptr();
        if (item == Py_Ellipsis) {
            if (ellipsis) throw nb::index_error("Tensor index accepts only one ellipsis");
            ellipsis = true;
            const Py_ssize_t end = static_cast<Py_ssize_t>(src.ndims) - (count - i - 1);
            while (axis < end)
                keep_axis();
            continue;
        }
        if (axis >= src.ndims) throw nb::index_error("too many indices for Tensor");
        const Py_ssize_t size = src.shapes[axis];
        const uint32_t stride = src.strides[axis];
        Py_ssize_t start;
        if (PySlice_Check(item)) {
            Py_ssize_t stop, step;
            if (PySlice_Unpack(item, &start, &stop, &step) < 0) throw nb::python_error();
            if (step < 0) throw nb::value_error("Tensor slice step must be positive");
            const auto length = PySlice_AdjustIndices(size, &start, &stop, step);
            if (length == 0) throw nb::value_error("Tensor cannot represent an empty slice");
            if (static_cast<uint64_t>(step) > UINT32_MAX / stride)
                throw nb::value_error("Tensor slice stride does not fit in uint32");
            out.shapes[out.ndims] = static_cast<uint32_t>(length);
            out.strides[out.ndims++] = stride * static_cast<uint32_t>(step);
        } else {
            if (PyBool_Check(item) || !PyIndex_Check(item))
                throw nb::type_error("Tensor indices must be integers, slices or an ellipsis");
            start = PyNumber_AsSsize_t(item, PyExc_IndexError);
            if (start == -1 && PyErr_Occurred()) throw nb::python_error();
            if (start < 0) start += size;
            if (start < 0 || start >= size) throw nb::index_error("Tensor index out of range");
        }
        offset += static_cast<uint64_t>(start) * stride;
        ++axis;
    }
    while (axis < src.ndims)
        keep_axis();
    if (out.ndims == 0) throw nb::index_error("Tensor indexing must retain at least one dimension");
    out.byte_offset = src.byte_offset + offset * get_element_size(src.dtype);
    validate_tensor(out);
    return out;
}

void add_group_tensor(
    GroupTaskArgsBuilder &self, nb::handle tensor, TensorArgType tag, nb::handle shape, nb::handle strides,
    int64_t offset_bytes, int64_t rank_stride_bytes, std::optional<TensorTransfer> transfer, std::string name,
    bool no_dep
) {
    validate_tensor_tag(tag);
    if (shape.is_none() != strides.is_none()) {
        throw std::invalid_argument("GroupTaskArgs requires shape and strides together");
    }
    const bool per_rank = nb::isinstance<nb::list>(tensor) || nb::isinstance<nb::tuple>(tensor);
    GroupTaskArgs::TensorSlot slot{{},    per_rank, tag, transfer, offset_bytes, rank_stride_bytes, std::move(name),
                                   no_dep};
    if (per_rank) {
        if (!nb::try_cast(tensor, slot.sources)) {
            throw nb::type_error("GroupTaskArgs expects a sequence of Tensor views");
        }
    } else {
        if (!nb::isinstance<Tensor>(tensor)) {
            throw nb::type_error("GroupTaskArgs expects a Tensor, list of Tensors or tuple of Tensors");
        }
        slot.sources.push_back(nb::cast<const Tensor &>(tensor));
    }
    if (!shape.is_none()) {
        Tensor layout{};
        fill_view(&layout, shape, strides);
        for (auto &view : slot.sources) {
            view.ndims = layout.ndims;
            // A HOST source can have up to eight axes. All slots past the selected view's ndims must be zero.
            std::copy_n(layout.shapes, MAX_WIRE_TENSOR_DIMS, view.shapes);
            std::copy_n(layout.strides, MAX_WIRE_TENSOR_DIMS, view.strides);
        }
    }
    auto &plan = self.edit();
    if (!plan.scalars.empty()) throw std::logic_error("GroupTaskArgs: cannot add tensor after scalar");
    plan.tensors.push_back(std::move(slot));
}

void add_dependencies(TaskArgs &args, const nb::args &deps, bool retain) {
    const std::string name = retain ? "TaskArgs.add_dep" : "TaskArgs.add_dep_wait";
    if (deps.size() == 0) throw std::invalid_argument(name + " requires at least one TaskHandle");
    for (nb::handle dep : deps) {
        if (!nb::isinstance<TaskHandle>(dep)) {
            throw nb::type_error((name + " arguments must be TaskHandle objects").c_str());
        }
    }
    for (nb::handle dep : deps) {
        const auto &handle = nb::cast<const TaskHandle &>(dep);
        if (retain) args.add_dep(handle);
        else args.add_dep_wait(handle);
    }
}

// The leading `ndims` entries of a wire shapes[] / strides[] array as a Python tuple. The trailing
// entries are unused padding, so exposing them would invent dimensions the tensor does not have.
nb::tuple dims_tuple(const uint32_t *dims, uint32_t ndims) {
    if (ndims > static_cast<uint32_t>(MAX_WIRE_TENSOR_DIMS)) ndims = static_cast<uint32_t>(MAX_WIRE_TENSOR_DIMS);
    nb::list out;
    for (uint32_t i = 0; i < ndims; ++i)
        out.append(dims[i]);
    return nb::tuple(out);
}

// `ctypes._SimpleCData` is the common base of every ctypes scalar. Cached after the first
// lookup: importing `ctypes` and walking its attributes on every add_scalar call would cost far
// more than the check it guards.
PyObject *ctypes_simple_cdata_type() {
    static PyObject *cached = nb::module_::import_("ctypes").attr("_SimpleCData").inc_ref().ptr();
    return cached;
}

// A ctypes scalar's buffer format is a byte-order prefix plus one `struct` format character
// ("<I", ">d"). Both halves decide whether it can encode, which is why the buffer's format
// answers this rather than the type's `_type_`: `_type_` carries the character alone.
//
// **The prefix is the scalar's actual byte order**, and ctypes spells it out even for a native
// type, so admission is a match against the host's. `ctypes.c_uint32.__ctype_be__` is an
// ordinary `_SimpleCData` subclass whose `_type_` is `'I'`, indistinguishable from `c_uint32`,
// but whose format is `">I"` and whose bytes for the value 1 are `00 00 00 01`. Copying those
// raw would store `0x01000000` where `to_u64(uint32_t{1})` is `0x1`. A reversed-order scalar has
// no native C++ counterpart to agree with, so it is refused rather than byte-swapped into one.
//
// **The character decides whether the value is a number at all**: the integer widths, `f`, `d`
// and `?` encode. The pointer and character types (`P`, `z`, `Z`, `c`, `u`) and long double
// (`g`) do not — they name no number a slot can carry, and encoding a host pointer into a
// device-bound slot is a defect wherever it happens. A subclass inherits its base's format, so
// it is admitted with the base, which dispatching on the type's `__name__` would not do.
enum class CtypesFormat { Encodable, ForeignByteOrder, NotNumeric };

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
constexpr char NATIVE_BYTE_ORDER = '>';
#else
constexpr char NATIVE_BYTE_ORDER = '<';
#endif

CtypesFormat classify_ctypes_format(const char *format) {
    // ctypes always emits the prefix, so a format without one did not come from one of its
    // scalars and is refused rather than guessed at.
    if (format == nullptr || (format[0] != '<' && format[0] != '>')) {
        return CtypesFormat::NotNumeric;
    }
    if (format[1] == '\0' || format[2] != '\0') {
        return CtypesFormat::NotNumeric;
    }
    switch (format[1]) {
    case 'b':
    case 'B':
    case 'h':
    case 'H':
    case 'i':
    case 'I':
    case 'l':
    case 'L':
    case 'q':
    case 'Q':
    case 'f':
    case 'd':
    case '?':
        return format[0] == NATIVE_BYTE_ORDER ? CtypesFormat::Encodable : CtypesFormat::ForeignByteOrder;
    default:
        return CtypesFormat::NotNumeric;
    }
}

void validate_chip_bindings(const TaskArgs &args, size_t binding_count) {
    if (!args.callable_refs().empty()) throw std::invalid_argument("chip arguments cannot carry callable references");
    if (binding_count != static_cast<size_t>(args.tensor_count()))
        throw std::invalid_argument("materialize: argument binding count mismatch");
}

// Build directly in Python-owned storage. Returning this fixed-size POD by value
// would make nanobind move the entire array, including all unoccupied slots.
template <typename Storage>
nb::typed<nb::object, Storage> allocate_chip_args() {
    auto result = nb::inst_alloc(nb::type<Storage>());
    if (!result.is_valid()) throw nb::python_error();
    ::new (nb::inst_ptr<void>(result)) Storage;
    nb::inst_mark_ready(result);
    return nb::steal<nb::typed<nb::object, Storage>>(result.release());
}

// Each binding belongs to one argument, including aliases with different access requests.
ChipTensor materialize_one(
    const Tensor &r, TensorArgType tag, TensorTransfer request, uint64_t base, int space_value, int transfer_value
) {
    validate_tensor(r);
    if (!access_permits(r.buffer, tag)) {
        throw std::invalid_argument("materialize: access grant does not cover TaskArgs direction");
    }
    if (r.ndims > MAX_TENSOR_DIMS) {
        throw std::invalid_argument(
            "materialize: ChipTensor supports at most " + std::to_string(MAX_TENSOR_DIMS) + " dimensions, got " +
            std::to_string(r.ndims) + ". Slice the Tensor before chip dispatch."
        );
    }
    if ((space_value != static_cast<int>(AddressSpace::HOST) &&
         space_value != static_cast<int>(AddressSpace::DEVICE)) ||
        (transfer_value != static_cast<int>(TensorTransfer::NONE) &&
         transfer_value != static_cast<int>(TensorTransfer::H2D))) {
        throw std::invalid_argument("materialize: invalid execution placement or transfer");
    }
    const auto space = static_cast<AddressSpace>(space_value);
    const auto transfer = static_cast<TensorTransfer>(transfer_value);
    const bool mapped = request == TensorTransfer::MAP;
    if (mapped) {
        if (r.buffer.address_space != static_cast<uint8_t>(AddressSpace::HOST) || space != AddressSpace::DEVICE ||
            transfer != TensorTransfer::NONE) {
            throw std::invalid_argument("materialize: MAP requires a prepared DEVICE/NONE binding");
        }
    } else if (space != static_cast<AddressSpace>(r.buffer.address_space) || transfer != request) {
        throw std::invalid_argument("materialize: native binding differs from the argument request");
    }
    if (const char *error = tensor_transfer_error(space, transfer)) throw std::invalid_argument(error);
    const uint64_t extent = tensor_extent_bytes(r);
    if (!base || base > UINT64_MAX - r.byte_offset || base + r.byte_offset > UINT64_MAX - extent) {
        throw std::invalid_argument("materialize: invalid address range");
    }
    auto tensor = make_tensor_strided(
        reinterpret_cast<void *>(static_cast<uintptr_t>(base + r.byte_offset)), r.shapes, r.strides, r.ndims, r.dtype,
        space, transfer
    );
    tensor.tag = tag;
    return tensor;
}

ChipTensor materialize_one(const Tensor &r, TensorArgType tag, TensorTransfer request, nb::tuple binding) {
    if (binding.size() != 3) throw std::invalid_argument("materialize: expected base, address space and transfer");
    return materialize_one(
        r, tag, request, nb::cast<uint64_t>(binding[0]), nb::cast<int>(binding[1]), nb::cast<int>(binding[2])
    );
}

// Read an exact PyLong as the 64-bit pattern a slot stores, accepting the whole two's-complement
// range: signed first, then unsigned for anything above INT64_MAX. Out of that range is an error
// rather than a silent truncation to the low 64 bits.
uint64_t encode_python_int(PyObject *long_ptr) {
    int64_t signed_value = PyLong_AsLongLong(long_ptr);
    if (signed_value == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        unsigned long long unsigned_value = PyLong_AsUnsignedLongLong(long_ptr);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            throw std::overflow_error("add_scalar: integer value out of 64-bit range");
        }
        return static_cast<uint64_t>(unsigned_value);
    }
    return static_cast<uint64_t>(signed_value);
}

// The one place a Python scalar becomes the uint64_t a wire slot stores. Its output must match
// C++ `to_u64` bit for bit for the same value, so that a slot written from Python and one written
// from orchestration read back identically.
//
// Three encodings, in the order checked:
//
// - A Python int is read as a 64-bit quantity, which is what `to_u64(int64_t)` / `to_u64(uint64_t)`
//   also produce. PyLong_CheckExact short-circuits the common case; the general branch further
//   down goes through __index__ (PyIndex_Check), not PyLong_Check, so bool, IntEnum members, and
//   numpy integer scalars are admitted -- none of which are actual `int` instances -- while every
//   float type, numpy's included, is still rejected, since none of them define __index__.
// - A ctypes scalar is read through the buffer protocol and **zero-extended** into the slot, which
//   is exactly what to_u64's union does. Reading `.value` instead would sign-extend a narrow
//   signed type (c_int8(-1) -> 0xFFFF'FFFF'FFFF'FFFF where to_u64(int8_t{-1}) is 0xFF), and
//   dispatching on the type's __name__ to find the float types would miss their subclasses and
//   silently narrow a c_double subclass to single precision. One buffer read has neither problem,
//   and its format answers admission and byte order in the same step -- see classify_ctypes_format.
// - A native Python float narrows to IEEE-754 single precision, matching to_u64(float). Out of
//   single-precision range is an error, not an infinity: a finite input that narrowed to inf would
//   be stored as a different number. This is the one encoding that cannot align with its C++
//   counterpart by construction, because a Python float carries no width: to_u64(1.5) in
//   orchestration is a double. ctypes.c_double is the spelling for full precision, and the
//   docstrings say so.
uint64_t encode_scalar(nb::handle value) {
    PyObject *ptr = value.ptr();

    if (PyLong_CheckExact(ptr)) {
        return encode_python_int(ptr);
    }

    // PyObject_IsInstance answers -1 on error, which is truthy -- test for it explicitly rather
    // than walking into the ctypes branch with a Python exception already set.
    int is_ctypes = PyObject_IsInstance(ptr, ctypes_simple_cdata_type());
    if (is_ctypes < 0) {
        throw nb::python_error();
    }
    if (is_ctypes) {
        // One buffer request answers both questions: its format decides admission and byte
        // order, its length decides the width. Taking the width from the buffer rather than
        // inferring it from the format character is what keeps a subclass whose format
        // disagrees with its layout from reading past its own storage.
        Py_buffer view;
        if (PyObject_GetBuffer(ptr, &view, PyBUF_FORMAT) != 0) {
            throw std::invalid_argument("add_scalar: ctypes scalar does not support the buffer protocol");
        }
        CtypesFormat verdict = classify_ctypes_format(view.format);
        size_t width = static_cast<size_t>(view.len);
        uint64_t bits = 0;
        if (verdict == CtypesFormat::Encodable && width <= sizeof(uint64_t)) {
            std::memcpy(&bits, view.buf, width);
        }
        PyBuffer_Release(&view);

        if (verdict == CtypesFormat::ForeignByteOrder) {
            throw std::invalid_argument(
                "add_scalar: ctypes scalar is not in host byte order (e.g. c_uint32.__ctype_be__ on a "
                "little-endian host); its bytes would encode to a different number than the same value "
                "written from orchestration"
            );
        }
        if (verdict == CtypesFormat::NotNumeric) {
            throw std::invalid_argument(
                "add_scalar: ctypes scalar must be an integer width (c_int8..c_uint64), c_float, "
                "c_double or c_bool -- a pointer or character type carries no value a slot can hold"
            );
        }
        if (width > sizeof(uint64_t)) {
            throw std::invalid_argument("add_scalar: ctypes scalar is wider than the 8-byte slot");
        }
        return bits;
    }

    if (PyFloat_Check(ptr)) {
        double d = PyFloat_AsDouble(ptr);
        if (d == -1.0 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        float f = static_cast<float>(d);
        // A finite value that narrows to an infinity is out of single-precision range, and
        // storing that infinity would silently be a different number. An input that is already
        // infinite or NaN passes through as itself.
        if (std::isfinite(d) && !std::isfinite(f)) {
            throw std::overflow_error(
                "add_scalar: float value out of IEEE-754 single-precision range; pass ctypes.c_double "
                "for full precision"
            );
        }
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint64_t>(bits);
    }

    if (PyIndex_Check(ptr)) {
        // Normalize through __index__ into an exact PyLong first: PyLong_As* is only
        // guaranteed against one, and ptr may be a numpy integer scalar or an IntEnum member,
        // neither of which is a PyLong itself.
        nb::object as_long = nb::steal<nb::object>(PyNumber_Index(ptr));
        if (!as_long.is_valid()) {
            throw nb::python_error();
        }
        return encode_python_int(as_long.ptr());
    }

    throw std::invalid_argument("add_scalar: value must be int, float, bool, or a ctypes scalar");
}

void add_group_scalar(GroupTaskArgsBuilder &self, nb::handle value) {
    if (!nb::isinstance<nb::list>(value) && !nb::isinstance<nb::tuple>(value)) {
        const auto bits = encode_scalar(value);
        self.edit().scalars.emplace_back(bits);
        return;
    }
    // An element's __index__ may mutate the input list. Snapshot references before encoding
    // and publish the slot only after every member has been converted successfully.
    const nb::tuple values(value);
    std::vector<uint64_t> bits;
    bits.reserve(values.size());
    for (nb::handle item : values) {
        bits.push_back(encode_scalar(item));
    }
    self.edit().scalars.emplace_back(std::move(bits));
}

// Which device allocations a dispatch's operands may name: the private snapshot of every live
// child allocation, keyed by the identity that resolves it. The owner-side Python registry is the
// source of truth for lifetime; this mirror exists so the per-argument dispatch check reads the
// registered descriptor without materializing one Python object per argument.
struct ProvenanceEntry {
    BufferDescriptor descriptor;
    int32_t owner_worker_id;
    std::vector<int32_t> mapped_workers;
    bool domain_member;
};

constexpr int PROV_NOT_LIVE = 0;
constexpr int PROV_DESCRIPTOR_MISMATCH = 1;

// A run holds every backing it used until its fence. Repeated views of one
// allocation share a lifetime, even when their target permissions differ.
struct RunBufferUses {
    BufferIndex<std::monostate> ids;

    bool contains(const CanonicalIdentity &id) const { return ids.find(id) != nullptr; }
};

struct ProvenanceTable {
    std::unordered_map<CanonicalIdentity, ProvenanceEntry, BufferIdentityHash> entries;

    // Every occurrence needs its own target and descriptor check. The run's
    // lifetime set does not authorize a dispatch.
    int check(const BufferDescriptor &d, int32_t target, bool &domain_member) const {
        const auto kind = static_cast<BackendKind>(d.backend_kind);
        if (kind != BackendKind::DEVICE_MALLOC && kind != BackendKind::VMM_WINDOW) return -1;
        auto it = entries.find(d.identity);
        if (it == entries.end()) return PROV_NOT_LIVE;
        const auto &entry = it->second;
        if (entry.owner_worker_id != target &&
            std::find(entry.mapped_workers.begin(), entry.mapped_workers.end(), target) == entry.mapped_workers.end())
            return PROV_NOT_LIVE;
        if (d != entry.descriptor) return PROV_DESCRIPTOR_MISMATCH;
        domain_member = entry.domain_member;
        return -1;
    }

    bool include(const BufferDescriptor &d, int32_t worker, const RunBufferUses &run, RunBufferUses &pending) const {
        bool domain_member = false;
        if (check(d, worker, domain_member) >= 0) return false;
        // Recheck domain readiness even if the backing already belongs to this run.
        if (domain_member || static_cast<BackendKind>(d.backend_kind) == BackendKind::REMOTE_SIDECAR ||
            !run.contains(d.identity))
            pending.ids.insert(d.identity);
        return true;
    }

    std::optional<RunBufferUses>
    check_group(const nb::list &members, const std::vector<int32_t> &workers, const RunBufferUses &run) const {
        if (workers.size() != members.size())
            throw std::invalid_argument("group member count differs from worker count");
        RunBufferUses pending;
        size_t rank = 0;
        for (nb::handle member : members) {
            const auto &args = nb::cast<const TaskArgs &>(member);
            for (int32_t i = 0; i < args.tensor_count(); ++i) {
                const auto &d = args.tensor(i).buffer;
                if (!include(d, workers[rank], run, pending)) return std::nullopt;
            }
            ++rank;
        }
        return pending;
    }
};

// The same rule the submit point enforces, applied early so a mistake surfaces at the offending
// add_tensor call rather than at submit. A tag can change afterwards, which is why submit re-checks.
void check_access_subset(const BufferDescriptor &buffer, TensorArgType tag) {
    if (!access_permits(buffer, tag)) {
        throw std::invalid_argument("TaskArgs.add_tensor: arg TensorArgType requires access not granted by the buffer");
    }
}

inline void store_le_u8(uint8_t *dst, uint8_t v) { dst[0] = v; }
inline void store_le_u16(uint8_t *dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v);
    dst[1] = static_cast<uint8_t>(v >> 8);
}
inline void store_le_u32(uint8_t *dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v);
    dst[1] = static_cast<uint8_t>(v >> 8);
    dst[2] = static_cast<uint8_t>(v >> 16);
    dst[3] = static_cast<uint8_t>(v >> 24);
}
inline void store_le_u64(uint8_t *dst, uint64_t v) {
    store_le_u32(dst, static_cast<uint32_t>(v));
    store_le_u32(dst + 4, static_cast<uint32_t>(v >> 32));
}
inline uint8_t load_le_u8(const uint8_t *src) { return src[0]; }
inline uint16_t load_le_u16(const uint8_t *src) {
    return static_cast<uint16_t>(src[0] | (static_cast<uint16_t>(src[1]) << 8));
}
inline uint32_t load_le_u32(const uint8_t *src) {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
}
inline uint64_t load_le_u64(const uint8_t *src) {
    return static_cast<uint64_t>(load_le_u32(src)) | (static_cast<uint64_t>(load_le_u32(src + 4)) << 32);
}

// Fieldwise 88-byte BufferDescriptor codec. Structural padding and unused body tail stay zero
// because encoding starts from a zero-initialized buffer and never copies the native struct.
std::array<uint8_t, sizeof(BufferDescriptor)> encode_buffer_descriptor_wire(const BufferDescriptor &desc) {
    std::array<uint8_t, sizeof(BufferDescriptor)> wire{};
    store_le_u16(wire.data() + offsetof(BufferDescriptor, magic), desc.magic);
    store_le_u8(wire.data() + offsetof(BufferDescriptor, address_space), desc.address_space);
    store_le_u8(wire.data() + offsetof(BufferDescriptor, access), desc.access);
    store_le_u8(wire.data() + offsetof(BufferDescriptor, backend_kind), desc.backend_kind);
    std::memcpy(
        wire.data() + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, owner_instance_id),
        desc.identity.owner_instance_id, OWNER_INSTANCE_ID_BYTES
    );
    store_le_u64(
        wire.data() + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, buffer_id),
        desc.identity.buffer_id
    );
    store_le_u32(
        wire.data() + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, generation),
        desc.identity.generation
    );
    store_le_u64(wire.data() + offsetof(BufferDescriptor, nbytes), desc.nbytes);
    store_le_u32(wire.data() + offsetof(BufferDescriptor, owner_worker_path_id), desc.owner_worker_path_id);
    store_le_u16(wire.data() + offsetof(BufferDescriptor, body_len), desc.body_len);
    std::memcpy(wire.data() + offsetof(BufferDescriptor, body), desc.body, DESC_MAX_BYTES);
    return wire;
}

BufferDescriptor decode_buffer_descriptor_wire(const uint8_t *raw, size_t size) {
    if (size != sizeof(BufferDescriptor)) {
        throw std::invalid_argument(
            "BufferDescriptor wire must be exactly " + std::to_string(sizeof(BufferDescriptor)) + " bytes, got " +
            std::to_string(size)
        );
    }
    BufferDescriptor desc{};
    desc.magic = load_le_u16(raw + offsetof(BufferDescriptor, magic));
    desc.address_space = load_le_u8(raw + offsetof(BufferDescriptor, address_space));
    desc.access = load_le_u8(raw + offsetof(BufferDescriptor, access));
    desc.backend_kind = load_le_u8(raw + offsetof(BufferDescriptor, backend_kind));
    std::memcpy(
        desc.identity.owner_instance_id,
        raw + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, owner_instance_id),
        OWNER_INSTANCE_ID_BYTES
    );
    desc.identity.buffer_id =
        load_le_u64(raw + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, buffer_id));
    desc.identity.generation =
        load_le_u32(raw + offsetof(BufferDescriptor, identity) + offsetof(CanonicalIdentity, generation));
    desc.nbytes = load_le_u64(raw + offsetof(BufferDescriptor, nbytes));
    desc.owner_worker_path_id = load_le_u32(raw + offsetof(BufferDescriptor, owner_worker_path_id));
    desc.body_len = load_le_u16(raw + offsetof(BufferDescriptor, body_len));
    std::memcpy(desc.body, raw + offsetof(BufferDescriptor, body), DESC_MAX_BYTES);
    validate_buffer_descriptor(desc);
    return desc;
}

nb::list matching_tensor_slots(const TaskArgs &args, bool TaskArgs::TensorUsage::*field) {
    nb::list slots;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        TaskArgs::TensorUsage usage;
        usage.include(args.tensor(i), args.transfer(i));
        if (usage.*field) slots.append(i);
    }
    return slots;
}

}  // namespace

// ============================================================================
// Module definition
// ============================================================================

#ifndef SIMPLER_BUILD_COMMIT
#define SIMPLER_BUILD_COMMIT ""
#endif

NB_MODULE(_task_interface, m) {
    m.doc() = "Nanobind bindings for task_interface (DataType, Buffer/Tensor wire ABI, ChipTensor, TaskArgs variants)";

    // Source commit this extension was compiled from; "" when git was
    // unavailable at build time. simpler.task_interface compares it against the
    // working tree so a binding built from other sources cannot be used
    // silently — struct layouts differ and fields read as garbage.
    m.attr("__build_commit__") = SIMPLER_BUILD_COMMIT;
    m.attr("_debug_submit_checks") = TaskArgs::kFullValidation;

    nb::exception<DeviceBufferInUse>(m, "_DeviceBufferInUse", PyExc_RuntimeError);
    nb::exception<ExecutionContextRefused>(m, "ExecutionContextRefused", PyExc_RuntimeError);
    nb::exception<CoreSwimlaneCaptureFailed>(m, "CoreSwimlaneCaptureFailed", PyExc_RuntimeError);
    nb::exception<UnadmittedAllocationError>(m, "_UnadmittedAllocationError", PyExc_MemoryError);
    nb::exception<RunPreparationRefused>(m, "RunPreparationRefused", PyExc_RuntimeError);
    nb::exception<ChipRunCancelledBeforeLaunch>(m, "_ChipRunCancelledBeforeLaunch", PyExc_RuntimeError);
    nb::exception<CommMarkerCleanupError>(m, "CommMarkerCleanupError", PyExc_RuntimeError);
    nb::exception<CommTeardownDeferred>(m, "CommTeardownDeferred", PyExc_RuntimeError);
    nb::exception<RegionVmmReleaseUnconfirmed>(m, "_RegionVmmReleaseUnconfirmed", PyExc_RuntimeError);

    // --- DataType enum ---
    nb::enum_<DataType>(m, "DataType")
        .value("FLOAT32", DataType::FLOAT32)
        .value("FLOAT16", DataType::FLOAT16)
        .value("INT32", DataType::INT32)
        .value("INT16", DataType::INT16)
        .value("INT8", DataType::INT8)
        .value("UINT8", DataType::UINT8)
        .value("BFLOAT16", DataType::BFLOAT16)
        .value("INT64", DataType::INT64)
        .value("UINT64", DataType::UINT64)
        .value("UINT16", DataType::UINT16)
        .value("UINT32", DataType::UINT32)
        .value("FP8E4M3FN", DataType::FP8E4M3FN)  // A5 only
        .value("FP8E8M0", DataType::FP8E8M0)      // A5 only
        .value("FP4E2M1", DataType::FP4E2M1)      // A5 only
        .value("FP8E5M2", DataType::FP8E5M2);     // A5 only

    // --- Free functions ---
    m.def(
        "get_element_size", &get_element_size, nb::arg("dtype"),
        "Return the byte size of a single element of the given DataType."
    );

    m.def(
        "get_dtype_name",
        [](DataType dt) -> std::string {
            return get_dtype_name(dt);
        },
        nb::arg("dtype"), "Return the string name of a DataType."
    );

    // --- Constants ---
    m.attr("_DEFAULT_RUN_RESOURCE_SETS") = kDefaultRunResourceSets;
    m.attr("WSE_CHIP_MAX_TENSOR_ARGS") = wse::ChipArgLimits::kMaxTensorArgs;
    m.attr("WSE_CHIP_MAX_SCALAR_ARGS") = wse::ChipArgLimits::kMaxScalarArgs;
    m.attr("WSE_CHIP_MAX_SIGNATURE_ARGS") = wse::ChipArgLimits::kMaxSignatureArgs;
    m.attr("MAX_TENSOR_DIMS") = MAX_TENSOR_DIMS;
    m.attr("MAX_WIRE_TENSOR_DIMS") = MAX_WIRE_TENSOR_DIMS;
    m.attr("COMM_CONTEXT_ABI") = nb::make_tuple(
        sizeof(CommContext), offsetof(CommContext, rankId), offsetof(CommContext, windowsIn),
        offsetof(CommContext, windowsOut)
    );
    m.attr("MAX_REGISTERED_CALLABLE_IDS") = MAX_REGISTERED_CALLABLE_IDS;
    m.attr("RUNTIME_ENV_RING_COUNT") = RUNTIME_ENV_RING_COUNT;
#if SIMPLER_HOST_STRACE
    m.attr("HOST_STRACE_ENABLED") = true;
#else
    m.attr("HOST_STRACE_ENABLED") = false;
#endif
    m.def(
        "_host_spans_active",
        [] {
            return simpler::host_trace::enabled();
        },
        "Return whether this extension currently emits TIMING-level host spans."
    );
    m.def(
        "_driver_visible_device_id",
        [](int64_t logical_id) {
            return pto::try_acl_to_hal_device_id(logical_id, /*report=*/false);
        },
        "Map an ACL index without opening a device. Return None if the visible list cannot resolve it."
    );
    m.def(
        "_monotonic_now_ns",
        [] {
            return simpler::log::monotonic_now_ns();
        },
        "Read the clock every host record is stamped with, so a Python-timed span shares one clock with the C++ "
        "spans by construction rather than by both platforms happening to map their monotonic clock the same way."
    );
    m.def(
        "_host_log_directory",
        [] {
            const char *bound = HostLogger::get_instance().log_directory();
            return bound == nullptr ? std::string() : std::string(bound);
        },
        "The directory this process's host log is written to, or an empty string while it writes to stderr."
    );
    m.def(
        "_emit_host_log",
        [](int level, const std::string &func, const std::string &message) {
            if (!simpler::log::is_valid_level(level)) return false;
            HostLogger::get_instance().log(
                static_cast<simpler::log::LogLevel>(level), func.c_str(), "%s", message.c_str()
            );
            return true;
        },
        nb::arg("level"), nb::arg("func"), nb::arg("message"),
        "Emit one already-formatted message through the host logger, so a Python record carries the same envelope, "
        "clock and destination as a C++ one. Returns false for a level outside the ladder."
    );
    m.def(
        "_initialize_host_log",
        [](int level, bool defer_writer) {
            if (!simpler::log::is_valid_level(level)) return false;
            HostLogger &logger = HostLogger::get_instance();
            if (defer_writer && !logger.prepare_to_fork()) return false;
            logger.set_level(static_cast<simpler::log::LogLevel>(level), /*defer_writer=*/true);
            return defer_writer || logger.start_writer();
        },
        nb::arg("level"), nb::arg("defer_writer") = false,
        "Seed the process-owned host-log state. A hierarchical worker defers its writer until after its last fork."
    );
    m.def(
        "_start_host_log_writer",
        [] {
            return HostLogger::get_instance().start_writer();
        },
        "Start this process's bounded host-log writer after its final local fork."
    );
    m.def(
        "_flush_host_log",
        [](uint32_t timeout_ms) {
            return HostLogger::get_instance().flush(timeout_ms);
        },
        nb::arg("timeout_ms") = 1000, nb::call_guard<nb::gil_scoped_release>(),
        "Wait boundedly for all host-log records accepted by this process to be written."
    );
    m.def(
        "_host_log_dropped_records",
        [] {
            return HostLogger::get_instance().dropped_records();
        },
        "Return the number of host-log records rejected by or lost from this process sink."
    );
    m.def(
        "_host_log_dropped_records_by_reason",
        [] {
            const HostLogger &logger = HostLogger::get_instance();
            nb::dict counts;
            counts["queue_full"] = logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL);
            counts["claim_exhausted"] = logger.dropped_records(SIMPLER_HOST_LOG_DROP_CLAIM_EXHAUSTED);
            counts["output_failed"] = logger.dropped_records(SIMPLER_HOST_LOG_DROP_OUTPUT_FAILED);
            counts["not_admitted"] = logger.dropped_records(SIMPLER_HOST_LOG_DROP_NOT_ADMITTED);
            return counts;
        },
        "Return this process's host-log drops attributed by cause. The keys sum to "
        "_host_log_dropped_records(). `queue_full` means the queue is too small for the burst; "
        "`claim_exhausted` means the lock-free claim budget lost to contention with room still "
        "in the queue; `output_failed` means the destination rejected the write; `not_admitted` "
        "means there was no sink to submit to. They call for different fixes, which is why the "
        "total alone is not actionable."
    );
    m.def(
        "_host_log_pending_records",
        [] {
            return HostLogger::get_instance().pending_records();
        },
        "Return the number of accepted host-log records not yet written by this process sink."
    );
    m.def(
        "_set_host_log_directory",
        [](const std::string &path) {
            HostLogger::get_instance().set_log_directory(path.c_str());
            const char *bound = HostLogger::get_instance().log_directory();
            return bound == nullptr ? std::string() : std::string(bound);
        },
        nb::arg("path"),
        "Write this process's host log to <path>/host.<pid>.log instead of stderr, and return the directory "
        "actually in effect. Applies to every record this logger writes, including the host spans Python emits. "
        "The first non-empty path in a process wins; an empty path leaves the logger on stderr."
    );
    m.def(
        "_set_host_span_level_prefix",
        [](const std::string &word) {
            simpler::host_trace::set_level_prefix(word.c_str());
#if SIMPLER_HOST_STRACE
            return std::string(simpler::host_trace::level_prefix());
#else
            return word;
#endif
        },
        nb::arg("word"),
        "Bind this process's level word for host-scheduler span names, and return what is now bound. "
        "Python owns the level -> word mapping (simpler.worker_level); this pushes the resolved word so "
        "the C++ emit sites and Python agree on one derivation."
    );
    m.def(
        "_emit_host_span",
        [](const std::string &name, uint64_t invocation_id, uint64_t callable_hash, int32_t depth, int64_t timestamp_ns,
           int64_t duration_ns, const std::string &attributes) {
            simpler::host_trace::emit(
                name.c_str(), invocation_id, callable_hash, depth, timestamp_ns, duration_ns, attributes.c_str()
            );
        },
        nb::arg("name"), nb::arg("invocation_id"), nb::arg("callable_hash"), nb::arg("depth"), nb::arg("timestamp_ns"),
        nb::arg("duration_ns"), nb::arg("attributes") = "",
        "Emit one explicitly timed host span through this extension's bound logger sink."
    );
    // Byte size of a ChipTensor and the offset of its address_space field within it.
    // A task-args blob stores ChipTensors as a raw memcpy array, so a Python-side
    // blob walker locates tensor i's fields at i * CHIP_TENSOR_STRIDE_BYTES without
    // reimplementing the struct layout.
    m.attr("CHIP_TENSOR_STRIDE_BYTES") = static_cast<int>(sizeof(ChipTensor));
    m.attr("CHIP_TENSOR_ADDRESS_SPACE_OFFSET") = static_cast<int>(offsetof(ChipTensor, address_space));

    // Width of the opaque per-incarnation nonce, so the owner can draw one of the right size.
    // Public Python still has no `.pack()`: the only byte path is the module-private 88-byte
    // codec below, which writes fieldwise into zero-initialized storage.
    m.attr("OWNER_INSTANCE_ID_BYTES") = static_cast<int>(OWNER_INSTANCE_ID_BYTES);

    // --- Buffer ABI enums ---
    // nb::is_arithmetic makes these IntEnums, so a wire value and an enumerator compare and
    // int()-convert interchangeably — the descriptor stores them as raw u8.
    nb::enum_<AddressSpace>(m, "AddressSpace", nb::is_arithmetic())
        .value("HOST", AddressSpace::HOST)
        .value("DEVICE", AddressSpace::DEVICE);
    nb::enum_<TensorTransfer>(m, "TensorTransfer", nb::is_arithmetic())
        .value("NONE", TensorTransfer::NONE)
        .value("H2D", TensorTransfer::H2D)
        .value("D2H", TensorTransfer::D2H)
        .value("MAP", TensorTransfer::MAP);

    nb::enum_<AccessMode>(m, "AccessMode", nb::is_arithmetic())
        .value("READ", AccessMode::READ)
        .value("WRITE", AccessMode::WRITE)
        .value("READWRITE", AccessMode::READWRITE);

    nb::enum_<BackendKind>(m, "BackendKind", nb::is_arithmetic())
        .value("FORK_SHM", BackendKind::FORK_SHM)
        .value("POSIX_SHM", BackendKind::POSIX_SHM)
        .value("VMM_WINDOW", BackendKind::VMM_WINDOW)
        .value("REMOTE_SIDECAR", BackendKind::REMOTE_SIDECAR)
        .value("DEVICE_MALLOC", BackendKind::DEVICE_MALLOC)
        .value("FORK_COW", BackendKind::FORK_COW)
        .value("VMM_SHAREABLE", BackendKind::VMM_SHAREABLE)
        .value("SHARED_FD_SLICE", BackendKind::SHARED_FD_SLICE)
        .value("POSIX_SHM_WINDOW", BackendKind::POSIX_SHM_WINDOW)
        .value("FORK_SHM_WINDOW", BackendKind::FORK_SHM_WINDOW)
        .value("OWNER_HOST", BackendKind::OWNER_HOST);

    // --- CanonicalIdentity ---
    // Equality and hashing fold exactly the three meaningful fields, so a decode with dirty wire
    // padding keys identically to a clean one — two views of a backing never split across buckets.
    // There is deliberately no `pack()`: the only correct key for this type is the value itself, and
    // exposing its bytes is what once let a registry key on padding and split one backing in two.
    nb::class_<CanonicalIdentity>(m, "CanonicalIdentity")
        .def(
            "__init__",
            [](CanonicalIdentity *self, nb::bytes owner_instance_id, uint64_t buffer_id, uint32_t generation) {
                if (owner_instance_id.size() != OWNER_INSTANCE_ID_BYTES) {
                    throw std::invalid_argument(
                        "owner_instance_id must be " + std::to_string(OWNER_INSTANCE_ID_BYTES) + " bytes, got " +
                        std::to_string(owner_instance_id.size())
                    );
                }
                new (self) CanonicalIdentity{};
                std::memcpy(self->owner_instance_id, owner_instance_id.c_str(), OWNER_INSTANCE_ID_BYTES);
                self->buffer_id = buffer_id;
                self->generation = generation;
            },
            nb::arg("owner_instance_id"), nb::arg("buffer_id"), nb::arg("generation") = 1
        )

        .def_prop_ro(
            "owner_instance_id",
            [](const CanonicalIdentity &self) {
                return nb::bytes(reinterpret_cast<const char *>(self.owner_instance_id), OWNER_INSTANCE_ID_BYTES);
            },
            "The opaque per-incarnation nonce (bytewise-compared, no integer meaning)."
        )
        .def_ro("buffer_id", &CanonicalIdentity::buffer_id)
        .def_ro("generation", &CanonicalIdentity::generation)

        .def(
            "__eq__",
            [](const CanonicalIdentity &a, const CanonicalIdentity &b) {
                return a == b;
            }
        )
        .def(
            "__ne__",
            [](const CanonicalIdentity &a, const CanonicalIdentity &b) {
                return a != b;
            }
        )
        .def(
            "__hash__",
            [](const CanonicalIdentity &self) {
                return CanonicalIdentityHash{}(self);
            }
        )
        .def("__repr__", [](const CanonicalIdentity &self) -> std::string {
            std::ostringstream os;
            os << "CanonicalIdentity(owner_instance_id=0x" << std::hex;
            for (uint32_t i = 0; i < OWNER_INSTANCE_ID_BYTES; ++i) {
                os << std::setw(2) << std::setfill('0') << static_cast<int>(self.owner_instance_id[i]);
            }
            os << std::dec << ", buffer_id=" << self.buffer_id << ", generation=" << self.generation << ")";
            return os.str();
        });

    // --- BufferDescriptor ---
    // Construction runs validate_buffer_descriptor, so an unsupported address_space x backend_kind
    // or an over-long backend body is refused before the descriptor can reach a Tensor or the wire.
    nb::class_<BufferDescriptor>(m, "BufferDescriptor")
        .def(
            "__init__",
            [](BufferDescriptor *self, const CanonicalIdentity &identity, AddressSpace address_space, AccessMode access,
               BackendKind backend_kind, uint64_t nbytes, nb::bytes body, uint32_t owner_worker_path_id) {
                if (body.size() > DESC_MAX_BYTES) {
                    throw std::invalid_argument(
                        "backend body exceeds DESC_MAX_BYTES (" + std::to_string(DESC_MAX_BYTES) + "), got " +
                        std::to_string(body.size())
                    );
                }
                new (self) BufferDescriptor{};
                self->magic = BUFFER_DESCRIPTOR_MAGIC;
                self->address_space = static_cast<uint8_t>(address_space);
                self->access = static_cast<uint8_t>(access);
                self->backend_kind = static_cast<uint8_t>(backend_kind);
                self->identity = identity;
                self->nbytes = nbytes;
                self->owner_worker_path_id = owner_worker_path_id;
                self->body_len = static_cast<uint16_t>(body.size());
                std::memcpy(self->body, body.c_str(), body.size());
                validate_buffer_descriptor(*self);
            },
            nb::arg("identity"), nb::arg("address_space"), nb::arg("access"), nb::arg("backend_kind"),
            nb::arg("nbytes"), nb::arg("body") = nb::bytes(""), nb::arg("owner_worker_path_id") = 0
        )

        .def_ro("identity", &BufferDescriptor::identity)
        .def_prop_ro(
            "address_space",
            [](const BufferDescriptor &self) {
                return static_cast<AddressSpace>(self.address_space);
            }
        )
        .def_prop_ro(
            "access",
            [](const BufferDescriptor &self) {
                return static_cast<AccessMode>(self.access);
            }
        )
        .def_prop_ro(
            "backend_kind",
            [](const BufferDescriptor &self) {
                return static_cast<BackendKind>(self.backend_kind);
            }
        )
        .def_ro("nbytes", &BufferDescriptor::nbytes)
        .def_prop_ro("window_origin", &host_window_origin)
        .def_ro("owner_worker_path_id", &BufferDescriptor::owner_worker_path_id)
        .def_prop_ro(
            "body",
            [](const BufferDescriptor &self) {
                return nb::bytes(self.body, self.body_len);
            },
            "The per-backend materialization payload (shm name, base VA, ...), body_len bytes."
        )

        .def(
            "__eq__",
            [](const BufferDescriptor &a, const BufferDescriptor &b) {
                return a == b;
            }
        )
        .def(
            "__ne__",
            [](const BufferDescriptor &a, const BufferDescriptor &b) {
                return a != b;
            }
        )
        .def(
            "tensor",
            [](const BufferDescriptor &self, nb::object shapes, nb::object dtype, nb::object strides,
               uint64_t byte_offset) -> Tensor {
                return make_tensor_view(self, shapes, dtype, strides, byte_offset);
            },
            nb::arg("shapes"), nb::arg("dtype"), nb::arg("strides") = nb::none(), nb::arg("byte_offset") = 0,
            "A Tensor viewing this backing. `strides` default to contiguous (row-major) element strides."
        )

        .def("__repr__", [](const BufferDescriptor &self) -> std::string {
            std::ostringstream os;
            os << "BufferDescriptor(buffer_id=" << self.identity.buffer_id
               << ", generation=" << self.identity.generation << ", address_space=" << int(self.address_space)
               << ", access=" << int(self.access) << ", backend_kind=" << int(self.backend_kind)
               << ", nbytes=" << self.nbytes << ", body_len=" << self.body_len << ")";
            return os.str();
        });

    m.def(
        "_encode_buffer_descriptor_wire",
        [](const BufferDescriptor &desc) {
            const auto wire = encode_buffer_descriptor_wire(desc);
            return nb::bytes(reinterpret_cast<const char *>(wire.data()), wire.size());
        },
        nb::arg("desc"),
        "Module-private 88-byte BufferDescriptor encoding. Fieldwise, zero-padded; not a public pack API."
    );
    m.def(
        "_decode_buffer_descriptor_wire",
        [](nb::bytes raw) {
            return decode_buffer_descriptor_wire(reinterpret_cast<const uint8_t *>(raw.c_str()), raw.size());
        },
        nb::arg("raw"), "Module-private 88-byte BufferDescriptor decoding. Exact size, then canonical validation."
    );

    // --- Tensor ---
    // The L3+ task argument: a strided view over a buffer, carrying that buffer's descriptor whole
    // and no address. Construction runs validate_tensor, the same gate blob decode runs, so a view
    // that does not fit its backing cannot be built in the first place.
    //
    // No bytes cross this binding in either direction. Python builds a Tensor from its fields and
    // receives one already decoded; turning mailbox bytes into a Tensor is task_args_wire.h's job,
    // and keeping that the only decode path is what makes validate_tensor a gate rather than a habit.
    nb::class_<Tensor>(m, "Tensor")
        .def(
            "__init__",
            [](Tensor *self, const BufferDescriptor &buffer, uint64_t byte_offset, nb::sequence shapes,
               nb::sequence strides, nb::object dtype) {
                new (self) Tensor(make_tensor_view(buffer, shapes, dtype, strides, byte_offset));
            },
            nb::arg("buffer"), nb::arg("byte_offset"), nb::arg("shapes"), nb::arg("strides"), nb::arg("dtype")
        )

        .def(
            "__init__",
            [buffer_type_ref = std::make_shared<nb::object>()](
                Tensor *self, nb::object buffer, nb::object shapes, nb::object dtype, nb::object strides,
                uint64_t byte_offset
            ) {
                if (!nb::isinstance<BufferDescriptor>(buffer)) {
                    // simpler.buffer imports this extension; resolving Buffer during module initialization cycles.
                    // The callable owns only a weak reference: Buffer's module also references Tensor.
                    nb::object buffer_type = *buffer_type_ref ? (*buffer_type_ref)() : nb::none();
                    if (buffer_type.is_none()) {
                        buffer_type = nb::module_::import_("simpler.buffer").attr("Buffer");
                        *buffer_type_ref = nb::weakref(buffer_type);
                    }
                    const int is_buffer = PyObject_IsInstance(buffer.ptr(), buffer_type.ptr());
                    if (is_buffer < 0) throw nb::python_error();
                    if (!is_buffer) {
                        throw nb::type_error("Tensor requires a Buffer or BufferDescriptor");
                    }
                    buffer = buffer.attr("to_descriptor")();
                }
                new (self)
                    Tensor(make_tensor_view(nb::cast<BufferDescriptor>(buffer), shapes, dtype, strides, byte_offset));
            },
            nb::arg("buffer"), nb::kw_only(), nb::arg("shapes"), nb::arg("dtype"), nb::arg("strides") = nb::none(),
            nb::arg("byte_offset") = 0,
            "A validated view of a Buffer. Construction copies its descriptor without accessing storage."
        )

        .def(
            "__getitem__", &index_tensor, nb::arg("key"),
            "Return a view over the same Buffer using integer indices, positive-step slices and ellipsis."
        )
        .def_ro("buffer", &Tensor::buffer)
        .def_ro("byte_offset", &Tensor::byte_offset)
        .def_ro("ndims", &Tensor::ndims)
        .def_prop_ro(
            "shapes",
            [](const Tensor &self) {
                return dims_tuple(self.shapes, self.ndims);
            }
        )
        .def_prop_ro(
            "strides",
            [](const Tensor &self) {
                return dims_tuple(self.strides, self.ndims);
            }
        )
        .def_prop_ro(
            "dtype",
            [](const Tensor &self) {
                return static_cast<int>(self.dtype);
            },
            "The dtype's int wire value (a DataType enumerator's .value)."
        )

        .def(
            "__eq__",
            [](const Tensor &a, const Tensor &b) {
                if (!(a.buffer == b.buffer) || a.byte_offset != b.byte_offset || a.ndims != b.ndims ||
                    a.dtype != b.dtype) {
                    return false;
                }
                for (uint32_t i = 0; i < a.ndims; ++i) {
                    if (a.shapes[i] != b.shapes[i] || a.strides[i] != b.strides[i]) return false;
                }
                return true;
            }
        )
        .def("__repr__", [](const Tensor &self) -> std::string {
            std::ostringstream os;
            os << "Tensor(buffer_id=" << self.buffer.identity.buffer_id << ", byte_offset=" << self.byte_offset
               << ", shapes=(";
            for (uint32_t i = 0; i < self.ndims; ++i) {
                if (i) os << ", ";
                os << self.shapes[i];
            }
            os << "), strides=(";
            for (uint32_t i = 0; i < self.ndims; ++i) {
                if (i) os << ", ";
                os << self.strides[i];
            }
            os << "), dtype=" << get_dtype_name(self.dtype) << ")";
            return os.str();
        });

    // --- TensorArgType enum ---
    nb::enum_<TensorArgType>(m, "TensorArgType")
        .value("INPUT", TensorArgType::INPUT)
        .value("OUTPUT", TensorArgType::OUTPUT)
        .value("INOUT", TensorArgType::INOUT)
        .value("OUTPUT_EXISTING", TensorArgType::OUTPUT_EXISTING);

    // --- ChipTensor ---
    // The unified strided tensor descriptor. Constructed contiguous via make()
    // (row-major strides, start_offset == 0); see src/common/task_interface/tensor.h.
    nb::class_<ChipTensor>(m, "ChipTensor")
        .def(nb::init<>())

        .def_static(
            "make",
            [](uint64_t data, nb::tuple shapes, DataType dtype, nb::object child_memory,
               nb::object address_space) -> ChipTensor {
                if (!child_memory.is_none() && !address_space.is_none()) {
                    throw std::invalid_argument("ChipTensor.make: child_memory cannot be combined with address_space");
                }
                const auto space =
                    address_space.is_none() ?
                        ((!child_memory.is_none() && nb::cast<bool>(child_memory)) ? AddressSpace::DEVICE :
                                                                                     AddressSpace::HOST) :
                        nb::cast<AddressSpace>(address_space);
                const auto request = legacy_tensor_transfer(space);
                if (const char *error = tensor_transfer_error(space, request)) {
                    throw std::invalid_argument(std::string("ChipTensor.make: ") + error);
                }
                size_t n = nb::len(shapes);
                if (n == 0 || n > MAX_TENSOR_DIMS)
                    throw std::invalid_argument("ChipTensor.make: shapes length must be in [1, MAX_TENSOR_DIMS]");
                uint32_t shp[MAX_TENSOR_DIMS];
                for (size_t i = 0; i < n; ++i)
                    shp[i] = nb::cast<uint32_t>(shapes[i]);
                // make_tensor_external yields a contiguous ChipTensor: row-major strides,
                // start_offset == 0, buffer.size == numel * element_size.
                return make_tensor_external(
                    reinterpret_cast<void *>(static_cast<uintptr_t>(data)), shp, static_cast<uint32_t>(n), dtype, space,
                    request
                );
            },
            nb::arg("data"), nb::arg("shapes"), nb::arg("dtype"), nb::arg("child_memory") = nb::none(), nb::kw_only(),
            nb::arg("address_space") = nb::none(),
            "Create a contiguous ChipTensor. child_memory=False/omitted means HOST; True means DEVICE. "
            "Transfer requests belong to add_tensor(), whose defaults are HOST/H2D and DEVICE/NONE."
        )

        // `data` is the tensor's memory address — i.e. ChipTensor::buffer.addr.
        .def_prop_rw(
            "data",
            [](const ChipTensor &self) -> uint64_t {
                return self.buffer.addr;
            },
            [](ChipTensor &self, uint64_t v) {
                self.buffer.addr = v;
            }
        )

        .def_prop_rw(
            "shapes",
            [](const ChipTensor &self) -> nb::tuple {
                uint32_t n = self.ndims;
                if (n > MAX_TENSOR_DIMS) n = MAX_TENSOR_DIMS;
                nb::list lst;
                for (uint32_t i = 0; i < n; ++i)
                    lst.append(self.shapes[i]);
                return nb::tuple(lst);
            },
            [](ChipTensor &self, nb::tuple t) {
                size_t n = nb::len(t);
                if (n == 0 || n > MAX_TENSOR_DIMS)
                    throw std::invalid_argument(
                        "shapes tuple length must be in [1, MAX_TENSOR_DIMS] (" + std::to_string(MAX_TENSOR_DIMS) + ")"
                    );
                uint32_t shp[MAX_TENSOR_DIMS];
                for (size_t i = 0; i < n; ++i)
                    shp[i] = nb::cast<uint32_t>(t[i]);
                uint64_t numel = 1;
                for (size_t i = 0; i < n; ++i)
                    numel *= shp[i];
                // Re-establish a contiguous layout over the same buffer base.
                self.init_external(
                    reinterpret_cast<void *>(self.buffer.addr), numel * get_element_size(self.dtype), shp,
                    static_cast<uint32_t>(n), self.dtype, self.address_space, self.transfer
                );
            }
        )

        // Read-only: a raw `ndims` write would desync shapes/strides/buffer.size
        // and could index past the fixed MAX_TENSOR_DIMS arrays. Rank changes go
        // through the `shapes` setter, which rebuilds a valid contiguous layout.
        .def_prop_ro(
            "ndims",
            [](const ChipTensor &self) -> uint32_t {
                return self.ndims;
            }
        )

        .def_prop_rw(
            "dtype",
            [](const ChipTensor &self) -> DataType {
                return self.dtype;
            },
            [](ChipTensor &self, DataType dt) {
                self.dtype = dt;
                self.buffer.size = self.numel() * get_element_size(dt);
            }
        )

        .def_prop_rw(
            "child_memory",
            [](const ChipTensor &self) -> bool {
                return self.is_device_memory();
            },
            [](ChipTensor &self, bool v) {
                self.address_space = v ? AddressSpace::DEVICE : AddressSpace::HOST;
                self.transfer = legacy_tensor_transfer(self.address_space);
            }
        )

        .def_ro("address_space", &ChipTensor::address_space)
        .def_prop_ro(
            "_buffer_size",
            [](const ChipTensor &self) -> uint64_t {
                return self.buffer.size;
            }
        )

        // Read-only views of the strided metadata (always contiguous for make()).
        .def_prop_ro(
            "strides",
            [](const ChipTensor &self) -> nb::tuple {
                nb::list lst;
                for (uint32_t i = 0; i < self.ndims && i < MAX_TENSOR_DIMS; ++i)
                    lst.append(self.strides[i]);
                return nb::tuple(lst);
            }
        )
        .def_prop_ro(
            "start_offset",
            [](const ChipTensor &self) -> uint64_t {
                return self.start_offset;
            }
        )
        .def_prop_ro(
            "is_contiguous",
            [](const ChipTensor &self) -> bool {
                return self.is_contiguous();
            }
        )

        .def(
            "nbytes",
            [](const ChipTensor &self) -> uint64_t {
                return self.nbytes();
            },
            "Compute total bytes (product of shapes * element_size)."
        )

        .def("__repr__", [](const ChipTensor &self) -> std::string {
            std::ostringstream os;
            os << "ChipTensor(data=0x" << std::hex << self.buffer.addr << std::dec << ", shapes=(";
            const uint32_t count = std::min<uint32_t>(self.ndims, MAX_TENSOR_DIMS);
            for (uint32_t i = 0; i < count; ++i) {
                if (i) os << ", ";
                os << self.shapes[i];
            }
            os << "), dtype=" << get_dtype_name(self.dtype);
            if (self.is_device_memory()) os << ", child_memory=True";
            os << ")";
            return os.str();
        });

    // --- ChipStorageTaskArgs (fixed-size TaskArgs) ---
    nb::class_<ChipStorageTaskArgs>(m, "ChipStorageTaskArgs")
        .def(nb::init<>())

        .def(
            "add_tensor",
            [](ChipStorageTaskArgs &self, const ChipTensor &t, TensorArgType tag, nb::object transfer) {
                ChipTensor arg = t;
                arg.tag = tag;
                arg.transfer =
                    transfer.is_none() ? legacy_tensor_transfer(t.address_space) : nb::cast<TensorTransfer>(transfer);
                if (const char *error = tensor_transfer_error(arg.address_space, arg.transfer)) {
                    throw std::invalid_argument(error);
                }
                self.add_tensor(arg);
            },
            nb::arg("t"), nb::arg("tag") = TensorArgType::INPUT, nb::kw_only(), nb::arg("transfer") = nb::none(),
            "Add a ChipTensor with the invocation direction and transfer request."
        )
        .def(
            "tag",
            [](const ChipStorageTaskArgs &self, int32_t i) {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("tag index out of range");
                return self.tensor(i).tag;
            }
        )
        .def(
            "direction",
            [](const ChipStorageTaskArgs &self, int32_t i) {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("direction index out of range");
                return self.tensor(i).direction();
            }
        )
        .def(
            "transfer",
            [](const ChipStorageTaskArgs &self, int32_t i) {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("transfer index out of range");
                return self.tensor(i).transfer;
            },
            nb::arg("i"), "Return the transfer request for argument i."
        )

        .def(
            "add_scalar",
            [](ChipStorageTaskArgs &self, nb::object value) {
                self.add_scalar(encode_scalar(value));
            },
            nb::arg("s"),
            "Add a scalar -- Python int, float, bool, or a ctypes scalar (c_int8..c_uint64, "
            "c_float, c_double, c_bool; a pointer or character type, and any scalar not in host "
            "byte order, is refused). Bit-encoded exactly like scalar_to_uint64(), which matches "
            "C++ to_u64(): a ctypes scalar zero-extends from its own width, and a native float "
            "narrows to IEEE-754 single precision -- a finite value out of that range raises "
            "rather than becoming an infinity, so use ctypes.c_double for full precision. "
            "After this, add_tensor() is no longer allowed."
        )

        .def(
            "tensor",
            [](const ChipStorageTaskArgs &self, int32_t i) -> const ChipTensor & {
                if (i < 0 || i >= self.tensor_count())
                    throw std::out_of_range("ChipStorageTaskArgs tensor index out of range");
                return self.tensor(i);
            },
            nb::arg("i"), nb::rv_policy::reference_internal, "Return the ChipTensor at index i."
        )

        .def(
            "scalar",
            [](const ChipStorageTaskArgs &self, int32_t i) -> uint64_t {
                if (i < 0 || i >= self.scalar_count())
                    throw std::out_of_range("ChipStorageTaskArgs scalar index out of range");
                return self.scalar(i);
            },
            nb::arg("i"), "Return the scalar at index i."
        )

        .def("tensor_count", &ChipStorageTaskArgs::tensor_count)
        .def("scalar_count", &ChipStorageTaskArgs::scalar_count)

        .def("clear", &ChipStorageTaskArgs::clear)

        .def(
            "__len__",
            [](const ChipStorageTaskArgs &self) {
                return self.tensor_count() + self.scalar_count();
            },
            "Return total number of arguments (tensors + scalars)."
        )

        .def(
            "__ptr__",
            [](const ChipStorageTaskArgs &self) -> uint64_t {
                return reinterpret_cast<uint64_t>(&self);
            },
            "Return the memory address of the underlying C++ object."
        )

        .def_static(
            "sizeof",
            []() -> size_t {
                return sizeof(ChipStorageTaskArgs);
            },
            "Return sizeof(ChipStorageTaskArgs) in bytes."
        )
        .def(
            "_set_tensor_data_addr",
            [](ChipStorageTaskArgs &self, int32_t i, uint64_t addr) {
                if (i < 0 || i >= self.tensor_count()) {
                    throw std::out_of_range("ChipStorageTaskArgs tensor index out of range");
                }
                self.tensor(i).buffer.addr = addr;
            },
            nb::arg("i"), nb::arg("addr"),
            "Update tensor i's buffer address in place for L3 probe argument reconstruction."
        )
        .def(
            "_set_tensor_view_backing",
            [](ChipStorageTaskArgs &self, int32_t i, uint64_t addr, uint64_t buffer_size, uint64_t start_offset) {
                if (i < 0 || i >= self.tensor_count()) {
                    throw std::out_of_range("ChipStorageTaskArgs tensor index out of range");
                }
                ChipTensor &t = self.tensor(i);
                t.buffer.addr = addr;
                t.buffer.size = buffer_size;
                t.start_offset = start_offset;
            },
            nb::arg("i"), nb::arg("addr"), nb::arg("buffer_size"), nb::arg("start_offset"),
            "Update tensor i's buffer backing and start_offset for L3 probe view slicing."
        )
        .def(
            "_to_bytes",
            [](const ChipStorageTaskArgs &self) -> nb::bytes {
                static_assert(std::is_trivially_copyable_v<ChipTensor>);
                const int32_t tc = self.tensor_count();
                const int32_t sc = self.scalar_count();
                if (tc < 0 || static_cast<size_t>(tc) > CHIP_MAX_TENSOR_ARGS || sc < 0 ||
                    static_cast<size_t>(sc) > CHIP_MAX_SCALAR_ARGS) {
                    throw std::invalid_argument("ChipStorageTaskArgs._to_bytes: count out of range");
                }
                const size_t total =
                    8 + static_cast<size_t>(tc) * sizeof(ChipTensor) + static_cast<size_t>(sc) * sizeof(uint64_t);
                std::string out(total, '\0');
                std::memcpy(out.data(), &tc, sizeof(tc));
                std::memcpy(out.data() + 4, &sc, sizeof(sc));
                if (tc > 0) {
                    std::memcpy(out.data() + 8, self.tensor_data(), static_cast<size_t>(tc) * sizeof(ChipTensor));
                }
                if (sc > 0) {
                    std::memcpy(
                        out.data() + 8 + static_cast<size_t>(tc) * sizeof(ChipTensor), self.scalar_data(),
                        static_cast<size_t>(sc) * sizeof(uint64_t)
                    );
                }
                return nb::bytes(out.data(), out.size());
            },
            "Serialize active tensors and scalars for local L3 heap-probe control frames."
        )
        .def_static(
            "_from_bytes",
            [](nb::bytes data) -> ChipStorageTaskArgs {
                static_assert(std::is_trivially_copyable_v<ChipTensor>);
                if (data.size() < 8) {
                    throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: truncated header");
                }
                int32_t tc = 0;
                int32_t sc = 0;
                std::memcpy(&tc, data.c_str(), sizeof(tc));
                std::memcpy(&sc, data.c_str() + 4, sizeof(sc));
                if (tc < 0 || static_cast<size_t>(tc) > CHIP_MAX_TENSOR_ARGS || sc < 0 ||
                    static_cast<size_t>(sc) > CHIP_MAX_SCALAR_ARGS) {
                    throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: count out of range");
                }
                const size_t expected =
                    8 + static_cast<size_t>(tc) * sizeof(ChipTensor) + static_cast<size_t>(sc) * sizeof(uint64_t);
                if (data.size() != expected) {
                    throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: payload length mismatch");
                }
                ChipStorageTaskArgs out;
                const uint8_t *ptr = reinterpret_cast<const uint8_t *>(data.c_str()) + 8;
                for (int32_t i = 0; i < tc; ++i) {
                    ChipTensor t{};
                    std::memcpy(&t, ptr + static_cast<size_t>(i) * sizeof(ChipTensor), sizeof(ChipTensor));
                    if (t.ndims == 0 || t.ndims > MAX_TENSOR_DIMS) {
                        throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: tensor ndims out of range");
                    }
                    if (t.direction() == ArgDirection::SCALAR) {
                        throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: tensor tag out of range");
                    }
                    if (static_cast<uint32_t>(t.dtype) >= static_cast<uint32_t>(DataType::DATA_TYPE_NUM)) {
                        throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: invalid tensor dtype");
                    }
                    if (t.address_space != AddressSpace::HOST && t.address_space != AddressSpace::DEVICE) {
                        throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: invalid address_space");
                    }
                    if (t.transfer != TensorTransfer::NONE && t.transfer != TensorTransfer::H2D &&
                        t.transfer != TensorTransfer::D2H && t.transfer != TensorTransfer::MAP) {
                        throw std::invalid_argument("ChipStorageTaskArgs._from_bytes: invalid tensor transfer");
                    }
                    out.add_tensor(t);
                }
                const uint8_t *sptr = ptr + static_cast<size_t>(tc) * sizeof(ChipTensor);
                for (int32_t i = 0; i < sc; ++i) {
                    uint64_t s = 0;
                    std::memcpy(&s, sptr + static_cast<size_t>(i) * sizeof(uint64_t), sizeof(uint64_t));
                    out.add_scalar(s);
                }
                return out;
            },
            nb::arg("data"), "Deserialize a ChipStorageTaskArgs serialized by _to_bytes."
        );

    nb::class_<TaskHandle>(m, "TaskHandle");

    // Check exactly the descriptors that will be dispatched, including explicit groups.
    m.def("_group_host_sources", [](const nb::list &members) {
        nb::list named;
        size_t rank = 0;
        for (nb::handle member : members) {
            const auto &args = nb::cast<const TaskArgs &>(member);
            for (int32_t i = 0; i < args.tensor_count(); ++i) {
                const auto &desc = args.tensor(i).buffer;
                const auto kind = static_cast<BackendKind>(desc.backend_kind);
                if (kind == BackendKind::POSIX_SHM || kind == BackendKind::SHARED_FD_SLICE) {
                    named.append(nb::make_tuple(rank, i, nb::cast(desc, nb::rv_policy::copy)));
                }
            }
            ++rank;
        }
        return named;
    });

    nb::class_<LocalGroupTemplate>(m, "_LocalGroupTemplate");
    nb::class_<GroupTaskArgsBuilder>(m, "GroupTaskArgs")
        .def(
            "_local_group",
            [](const GroupTaskArgsBuilder &self, std::vector<int32_t> workers, GroupTaskArgs::Contexts contexts,
               std::string token, const PyChipCallable *chip, const ProvenanceTable &registry, const RunBufferUses &run,
               const Orchestrator *orch) -> nb::object {
                nb::list host;
                RunBufferUses pending;
                if (run.ids.empty()) pending.ids.reserve(self.plan->tensors.size() * workers.size());
                bool valid = true;
                auto group = self.prepare_local(
                    std::move(workers), std::move(contexts), std::move(token), chip,
                    orch ? orch->group_requirements() : GroupRequirements{},
                    [&](size_t rank, size_t i, int32_t worker, const BufferDescriptor &source) {
                        const auto kind = static_cast<BackendKind>(source.backend_kind);
                        if (kind == BackendKind::POSIX_SHM || kind == BackendKind::SHARED_FD_SLICE)
                            host.append(nb::make_tuple(rank, i, nb::cast(source, nb::rv_policy::copy)));
                        if (!registry.include(source, worker, run, pending)) valid = false;
                    }
                );
                if (!group) return nb::none();
                // Preserve Host-source diagnostics before the per-member Device fallback.
                return nb::make_tuple(std::move(*group), host, valid ? nb::cast(std::move(pending)) : nb::none());
            },
            nb::arg("workers"), nb::arg("contexts"), nb::arg("token"), nb::arg("chip").none(), nb::arg("registry"),
            nb::arg("touched"), nb::arg("orch").none()
        )
        .def(nb::init<>())
        .def(
            "add_tensor", &add_group_tensor, nb::arg("tensor"), nb::arg("tag") = TensorArgType::INPUT, nb::kw_only(),
            nb::arg("shape") = nb::none(), nb::arg("strides") = nb::none(), nb::arg("offset_bytes") = 0,
            nb::arg("rank_stride_bytes") = 0, nb::arg("transfer") = nb::none(), nb::arg("name") = "",
            nb::arg("no_dep") = false,
            "Snapshot a shared Tensor or one per logical rank. Strides count elements and offsets count bytes."
        )
        .def(
            "add_scalar", &add_group_scalar, nb::arg("value"),
            "Append one scalar slot. A list or tuple supplies one value per worker in submission order. "
            "A single value is broadcast to every worker."
        )
        .def(
            "_add_domain_index",
            [](GroupTaskArgsBuilder &self, size_t index) {
                self.edit().scalars.emplace_back(GroupTaskArgs::DomainIndex{index});
            }
        )
        .def(
            "_snapshot",
            [](const GroupTaskArgsBuilder &self) {
                return self;
            }
        )
        .def(
            "_has_host_tensors",
            [](const GroupTaskArgsBuilder &self) {
                for (const auto &slot : self.plan->tensors) {
                    for (const auto &source : slot.sources) {
                        if (source.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST)) return true;
                    }
                }
                return false;
            }
        )
        .def(
            "_domain_slots",
            [](const GroupTaskArgsBuilder &self) {
                std::vector<std::pair<size_t, size_t>> slots;
                const auto &scalars = self.plan->scalars;
                for (size_t i = 0; i < scalars.size(); ++i) {
                    if (const auto *domain = std::get_if<GroupTaskArgs::DomainIndex>(&scalars[i])) {
                        slots.emplace_back(i, domain->value);
                    }
                }
                return slots;
            }
        )
        .def(
            "_tensor_name",
            [](const GroupTaskArgsBuilder &self, size_t index) {
                return self.plan->tensors.at(index).name;
            }
        )
        .def(
            "add_dep",
            [](GroupTaskArgsBuilder &self, nb::args deps) {
                add_dependencies(self.edit().dependencies, deps, true);
            },
            "Retain each producer until group completion."
        )
        .def(
            "add_dep_wait",
            [](GroupTaskArgsBuilder &self, nb::args deps) {
                add_dependencies(self.edit().dependencies, deps, false);
            },
            "Add ordering dependencies on producers."
        );

    nb::class_<GroupArgsExpander>(m, "_GroupArgsExpander")
        .def(nb::init<>())
        .def(
            "expand", [](GroupArgsExpander &pool, const GroupTaskArgsBuilder &args, const std::vector<int32_t> &workers,
                         const GroupTaskArgs::Contexts &contexts) {
                const std::shared_ptr<const GroupTaskArgs> snapshot = args.plan;
                nb::gil_scoped_release release;
                return pool.expand(*snapshot, workers, contexts);
            }
        );

    // Held as a weakref so the module globals own the Python callback without forming a
    // C++-captured reference cycle across TaskArgs and simpler.task_interface.
    auto remote_add_tensor_hook = std::make_shared<nb::object>();
    m.def(
        "_register_remote_add_tensor_hook",
        [remote_add_tensor_hook](nb::handle hook) {
            if (!hook.is_none() && !PyCallable_Check(hook.ptr())) {
                throw nb::type_error("_register_remote_add_tensor_hook requires a callable or None");
            }
            *remote_add_tensor_hook = hook.is_none() ? nb::object() : nb::weakref(hook);
        },
        nb::arg("hook").none(), "Register the Python handler invoked by TaskArgs.add_tensor for non-Tensor arguments."
    );

    // --- TaskArgs (unified vector-backed builder with per-tensor TensorArgType tags) ---
    nb::class_<TaskArgs>(m, "TaskArgs", nb::is_weak_referenceable())
        .def(nb::init<>())
        .def(
            "_copy_for_submit",
            [](const TaskArgs &self) {
                return self;
            }
        )
        .def(
            "_with_callable_refs",
            [](const TaskArgs &self, nb::list entries) {
                if (entries.size() > MAX_CALLABLE_REFERENCES)
                    throw std::invalid_argument("too many callable references");
                std::vector<CallableReference> refs;
                refs.reserve(entries.size());
                for (nb::handle entry : entries) {
                    const auto bytes = nb::cast<nb::bytes>(entry);
                    CallableReference ref;
                    if (bytes.size() != ref.size()) throw std::invalid_argument("invalid callable reference length");
                    std::memcpy(ref.data(), bytes.c_str(), ref.size());
                    refs.push_back(ref);
                }
                TaskArgs result = self;
                result.set_callable_refs(std::move(refs));
                return result;
            }
        )
        .def(
            "_callable_refs",
            [](const TaskArgs &self) {
                nb::list result;
                for (const auto &ref : self.callable_refs())
                    result.append(nb::bytes(ref.data(), ref.size()));
                return result;
            }
        )
        .def("_with_scalar_values", &TaskArgs::with_scalar_values, nb::arg("values"))
        .def("_validate_mpi_subworker", &RemoteL3Endpoint::validate_sub_task_args)
        .def(
            "_with_storage_references",
            [](const TaskArgs &self, const nb::dict &references) {
                TaskArgs result = self;
                for (auto [key, value] : references) {
                    const auto reference = nb::cast<nb::tuple>(value);
                    if (reference.size() != 4) throw std::invalid_argument("storage reference requires four fields");
                    result.set_storage_reference(
                        nb::cast<size_t>(key), nb::cast<CanonicalIdentity>(reference[0]),
                        nb::cast<int32_t>(reference[1]), nb::cast<uint64_t>(reference[2]),
                        nb::cast<uint64_t>(reference[3])
                    );
                }
                return result;
            },
            nb::arg("references")
        )
        .def(
            "_with_tensor_views",
            [](const TaskArgs &self, const nb::dict &views) {
                TaskArgs result = self;
                for (auto [key, value] : views) {
                    const size_t index = nb::cast<size_t>(key);
                    if (index >= static_cast<size_t>(self.tensor_count()))
                        throw std::out_of_range("TaskArgs tensor index");
                    const auto view = nb::cast<Tensor>(value);
                    validate_tensor(view);
                    check_access_subset(view.buffer, self.tag(static_cast<int32_t>(index)));
                    result.set_tensor(index, view);
                }
                return result;
            },
            nb::arg("views")
        )
        .def(
            "with_ccu_bindings",
            [](const TaskArgs &self, nb::list entries) {
                TaskArgs result = self;
                std::vector<CcuTaskBinding> bindings;
                for (auto entry : entries) {
                    const auto tuple = nb::cast<nb::tuple>(entry);
                    if (tuple.size() != 3) throw std::invalid_argument("CCU binding requires three fields");
                    bindings.push_back(
                        {nb::cast<uint64_t>(tuple[0]), nb::cast<uint64_t>(tuple[1]), nb::cast<uint32_t>(tuple[2]), 0}
                    );
                }
                result.set_ccu_bindings(std::move(bindings));
                return result;
            }
        )
        .def(
            "ccu_bindings",
            [](const TaskArgs &self) {
                nb::list result;
                for (const auto &entry : self.ccu_bindings())
                    result.append(nb::make_tuple(entry.allocation_id, entry.registration_id, entry.ccu_id));
                return result;
            }
        )

        .def(
            "add_tensor",
            [remote_add_tensor_hook](
                nb::handle self_obj, nb::handle tensor_obj, TensorArgType tag, nb::handle transfer, bool no_dep
            ) {
                TaskArgs *self = nullptr;
                if (!nb::try_cast<TaskArgs *>(self_obj, self) || self == nullptr) {
                    throw nb::type_error("TaskArgs.add_tensor requires a TaskArgs instance");
                }
                const Tensor *t = nullptr;
                if (!tensor_obj.is_none() && nb::try_cast<const Tensor *>(tensor_obj, t) && t != nullptr) {
                    // Python Tensor construction and mailbox decoding validate the read-only view.
                    if constexpr (TaskArgs::kFullValidation) validate_tensor(*t);
                    check_access_subset(t->buffer, tag);
                    const auto request =
                        transfer.is_none() ?
                            legacy_tensor_transfer(static_cast<AddressSpace>(t->buffer.address_space)) :
                            nb::cast<TensorTransfer>(transfer);
                    self->add_tensor(*t, tag, request, no_dep);
                    return;
                }
                nb::object hook = *remote_add_tensor_hook ? (*remote_add_tensor_hook)() : nb::none();
                if (!hook.is_none()) {
                    hook(self_obj, tensor_obj, tag, transfer, no_dep);
                    return;
                }
                throw nb::type_error("TaskArgs.add_tensor requires a Tensor");
            },
            nb::arg("tensor").none(), nb::arg("tag") = TensorArgType::INPUT, nb::kw_only(),
            nb::arg("transfer") = nb::none(), nb::arg("no_dep") = false,
            "no_dep=True skips automatic dependency inference while preserving the access direction. "
            "Add a Tensor arg (the self-describing wire view built by Buffer.tensor) or RemoteTensorRef with an "
            "optional TensorArgType tag (default INPUT) and transfer (default HOST/H2D, DEVICE/NONE)."
        )

        .def(
            "add_scalar",
            [](TaskArgs &self, nb::object value) {
                self.add_scalar(encode_scalar(value));
            },
            nb::arg("s"),
            "Add a scalar -- Python int, float, bool, or a ctypes scalar (c_int8..c_uint64, "
            "c_float, c_double, c_bool; a pointer or character type, and any scalar not in host "
            "byte order, is refused). Bit-encoded exactly like scalar_to_uint64(), which matches "
            "C++ to_u64(): a ctypes scalar zero-extends from its own width, and a native float "
            "narrows to IEEE-754 single precision -- a finite value out of that range raises "
            "rather than becoming an infinity, so use ctypes.c_double for full precision. "
            "After this, add_tensor() is no longer allowed."
        )

        .def(
            "add_dep",
            [](TaskArgs &self, nb::args deps) {
                add_dependencies(self, deps, true);
            },
            "Add dependencies that retain each producer until this task completes."
        )

        .def(
            "add_dep_wait",
            [](TaskArgs &self, nb::args deps) {
                add_dependencies(self, deps, false);
            },
            "Add one or more ordering-only dependencies returned by an Orchestrator submit."
        )

        .def(
            "tensor",
            [](const TaskArgs &self, int32_t i) -> Tensor {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("TaskArgs tensor index out of range");
                return self.tensor(i);
            },
            nb::arg("i"), "Return the Tensor at index i."
        )

        .def(
            "scalar",
            [](const TaskArgs &self, int32_t i) -> uint64_t {
                if (i < 0 || i >= self.scalar_count()) throw std::out_of_range("TaskArgs scalar index out of range");
                return self.scalar(i);
            },
            nb::arg("i"), "Return the scalar at index i."
        )

        .def(
            "tag",
            [](const TaskArgs &self, int32_t i) -> TensorArgType {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("TaskArgs tag index out of range");
                return self.tag(i);
            },
            nb::arg("i"), "Return the TensorArgType tag for the tensor at index i."
        )

        .def(
            "set_tag",
            [](TaskArgs &self, int32_t i, TensorArgType tag) {
                if (i < 0 || i >= self.tensor_count()) throw std::out_of_range("TaskArgs set_tag index out of range");
                self.set_tag(i, tag);
            },
            nb::arg("i"), nb::arg("tag"), "Set the TensorArgType tag for the tensor at index i."
        )

        .def("no_dep", &TaskArgs::no_dep, nb::arg("i"))
        .def("direction", &TaskArgs::direction, nb::arg("i"))
        .def("transfer", &TaskArgs::transfer, nb::arg("i"), "Return the per-call transfer request.")
        .def(
            "tensor_count",
            [](const TaskArgs &self) {
                return self.tensor_count();
            }
        )
        .def(
            "scalar_count",
            [](const TaskArgs &self) {
                return self.scalar_count();
            }
        )

        .def(
            "identities",
            [](const TaskArgs &self) {
                const int32_t n = self.tensor_count();
                nb::list out;
                for (int32_t i = 0; i < n; ++i)
                    out.append(nb::cast(self.tensor(i).buffer.identity));
                return out;
            },
            "Every tensor arg's buffer identity, in argument order."
        )

        .def(
            "has_device_backed_tensor",
            [](const TaskArgs &self) {
                return self.tensor_usage().device_allocation;
            },
            "Whether any arg names memory behind a chip boundary, which a dispatch must authorize."
        )
        .def(
            "_has_device_reference",
            [](const TaskArgs &self) {
                return self.tensor_usage().device_reference;
            }
        )
        .def(
            "_has_map",
            [](const TaskArgs &self) {
                return self.tensor_usage().map;
            }
        )
        .def(
            "_has_host_control",
            [](const TaskArgs &self) {
                return self.tensor_usage().host_control;
            }
        )

        .def(
            "_host_control_slots",
            [](const TaskArgs &self) {
                return matching_tensor_slots(self, &TaskArgs::TensorUsage::host_control);
            }
        )
        .def(
            "_device_reference_slots",
            [](const TaskArgs &self) {
                return matching_tensor_slots(self, &TaskArgs::TensorUsage::device_reference);
            }
        )
        .def("clear", &TaskArgs::clear)
        .def(
            "snapshot_for_replay",
            [](const TaskArgs &args) -> std::optional<TaskArgs> {
                if (args.explicit_dep_count() != 0 || !args.ccu_bindings().empty() || !args.callable_refs().empty() ||
                    args.has_storage_references())
                    return std::nullopt;
                for (int32_t i = 0; i < args.tensor_count(); ++i) {
                    const auto backend = static_cast<BackendKind>(args.tensor(i).buffer.backend_kind);
                    if (args.transfer(i) == TensorTransfer::MAP || backend == BackendKind::REMOTE_SIDECAR ||
                        backend == BackendKind::SHARED_FD_SLICE || backend == BackendKind::VMM_SHAREABLE) {
                        return std::nullopt;
                    }
                }
                return args;
            },
            "Copy local argument descriptors for replay, or return None for unsupported metadata."
        )

        .def(
            "__len__",
            [](const TaskArgs &self) {
                return self.tensor_count() + self.scalar_count();
            },
            "Return total number of arguments (tensors + scalars)."
        );

    m.def(
        "_snapshot_local_task_args",
        [](const TaskArgs &args) {
            std::vector<TaskArgs> snapshot{args};
            validate_submit_access(snapshot);
            validate_write_overlaps(snapshot);
            return std::move(snapshot.front());
        },
        nb::arg("args"),
        "Copy and validate one local submission's views, tags, requests and scalar values before binding."
    );

    nb::class_<wse::ChipArgs>(m, "_WseChipArgs");
    nb::class_<WseCallArgumentSnapshot>(m, "_WseCallArgumentSnapshot")
        .def(nb::init<const wse::ChipArgs &>())
        .def_prop_ro("args", &WseCallArgumentSnapshot::args, nb::rv_policy::reference_internal);

    nb::class_<CallArgumentSnapshot>(m, "_CallArgumentSnapshot")
        .def(nb::init<const ChipStorageTaskArgs &>())
        .def_prop_ro("args", &CallArgumentSnapshot::args, nb::rv_policy::reference_internal);

    // --- ProvenanceTable ---
    // The Worker mirrors live child allocations here for check_dispatch and _check_group.
    m.attr("PROV_NOT_LIVE") = PROV_NOT_LIVE;
    m.attr("PROV_DESCRIPTOR_MISMATCH") = PROV_DESCRIPTOR_MISMATCH;

    nb::class_<RunBufferUses>(m, "_RunBufferUses")
        .def(nb::init<>())
        .def(
            "__len__",
            [](const RunBufferUses &self) {
                return self.ids.size();
            }
        )
        .def("__contains__", &RunBufferUses::contains)
        .def(
            "__eq__",
            [](const RunBufferUses &self, nb::handle other) {
                if (nb::isinstance<RunBufferUses>(other)) {
                    const auto &rhs = nb::cast<const RunBufferUses &>(other);
                    return self.ids.size() == rhs.ids.size() &&
                           std::all_of(self.ids.begin(), self.ids.end(), [&](const auto &entry) {
                               return rhs.contains(entry.first);
                           });
                }
                if (!PySet_Check(other.ptr()) || nb::len(other) != self.ids.size()) return false;
                for (nb::handle id : nb::borrow<nb::iterable>(other))
                    if (!self.contains(nb::cast<CanonicalIdentity>(id))) return false;
                return true;
            }
        )
        .def(
            "add",
            [](RunBufferUses &self, const CanonicalIdentity &id) {
                self.ids.insert(id);
            }
        )
        .def(
            "update",
            [](RunBufferUses &self, nb::iterable ids) {
                for (nb::handle id : ids)
                    self.ids.insert(nb::cast<CanonicalIdentity>(id));
            }
        )
        .def(
            "isdisjoint",
            [](const RunBufferUses &self, nb::iterable ids) {
                if (self.ids.empty()) return true;
                if (PySet_Check(ids.ptr()) && self.ids.size() < nb::len(ids)) {
                    const auto members = nb::borrow<nb::set>(ids);
                    for (const auto &entry : self.ids)
                        if (members.contains(nb::cast(entry.first, nb::rv_policy::copy))) return false;
                    return true;
                }
                for (nb::handle id : ids)
                    if (self.contains(nb::cast<CanonicalIdentity>(id))) return false;
                return true;
            }
        )
        .def("merge", [](RunBufferUses &self, RunBufferUses &pending) {
            if (self.ids.empty()) std::swap(self.ids, pending.ids);
            else {
                for (const auto &entry : pending.ids)
                    self.ids.insert(entry.first);
            }
        });

    nb::class_<ProvenanceTable>(m, "ProvenanceTable")
        .def(nb::init<>())

        .def(
            "insert",
            [](ProvenanceTable &self, const BufferDescriptor &descriptor, int32_t owner_worker_id, bool domain_member) {
                self.entries[descriptor.identity] = ProvenanceEntry{descriptor, owner_worker_id, {}, domain_member};
            },
            nb::arg("descriptor"), nb::arg("owner_worker_id"), nb::arg("domain_member") = false,
            "Register one allocation, keyed by its descriptor's identity."
        )

        .def(
            "allow_mapped_worker",
            [](ProvenanceTable &self, const CanonicalIdentity &identity, int32_t worker) {
                auto &entry = self.entries.at(identity);
                if (std::find(entry.mapped_workers.begin(), entry.mapped_workers.end(), worker) ==
                    entry.mapped_workers.end())
                    entry.mapped_workers.push_back(worker);
            },
            nb::arg("identity"), nb::arg("worker")
        )
        .def(
            "erase",
            [](ProvenanceTable &self, const CanonicalIdentity &identity) {
                self.entries.erase(identity);
            },
            nb::arg("identity"), "Revoke one allocation; absent identities are ignored."
        )

        .def(
            "clear",
            [](ProvenanceTable &self) {
                self.entries.clear();
            }
        )

        .def(
            "__len__",
            [](const ProvenanceTable &self) {
                return self.entries.size();
            }
        )

        .def(
            "__contains__",
            [](const ProvenanceTable &self, const CanonicalIdentity &identity) {
                return self.entries.find(identity) != self.entries.end();
            }
        )

        .def(
            "group_identities",
            [](const ProvenanceTable &, const nb::list &members) {
                nb::list identities;
                for (nb::handle member : members) {
                    const auto &args = nb::cast<const TaskArgs &>(member);
                    for (int32_t i = 0; i < args.tensor_count(); ++i)
                        identities.append(nb::cast(args.tensor(i).buffer.identity, nb::rv_policy::copy));
                }
                PyObject *result = PyFrozenSet_New(identities.ptr());
                if (result == nullptr) throw nb::python_error();
                return nb::steal<nb::object>(result);
            },
            nb::arg("members"), "Return a frozenset of all Buffer identities in the group without validating targets."
        )

        .def(
            "_check_group", &ProvenanceTable::check_group, nb::arg("members"), nb::arg("workers"), nb::arg("run"),
            "Return new and domain identities for a valid group, or None for per-member diagnostics."
        )

        .def(
            "check_dispatch",
            [](const ProvenanceTable &self, const TaskArgs &args, int32_t target_worker_id) -> nb::object {
                const int32_t n = args.tensor_count();
                for (int32_t i = 0; i < n; ++i) {
                    const BufferDescriptor &d = args.tensor(i).buffer;
                    bool domain_member = false;
                    const auto reason = self.check(d, target_worker_id, domain_member);
                    if (reason >= 0) return nb::make_tuple(i, reason);
                }
                return nb::none();
            },
            nb::arg("args"), nb::arg("target_worker_id"),
            "None when every device arg is live on target_worker_id, else (arg_index, reason)."
        );

    // --- ArgDirection enum ---
    nb::enum_<ArgDirection>(m, "ArgDirection")
        .value("SCALAR", ArgDirection::SCALAR)
        .value("IN", ArgDirection::IN)
        .value("OUT", ArgDirection::OUT)
        .value("INOUT", ArgDirection::INOUT);

    m.def("_validate_call_direction", [](const PyChipCallable &target, int32_t i, TensorArgType tag) {
        if (i < 0) throw std::out_of_range("negative argument index");
        validate_call_direction(&target.get(), i, tag);
    });
    m.def(
        "_validate_chip_directions",
        [](const PyChipCallable *target, const TaskArgs &args) {
            const auto *chip = target ? &target->get() : nullptr;
            for (int32_t i = 0; i < args.tensor_count(); ++i) {
                validate_call_direction(chip, i, args.tag(i));
                const auto &buffer = args.tensor(i).buffer;
                if (!access_permits(buffer, args.tag(i)))
                    throw std::invalid_argument(
                        "argument " + std::to_string(i) + ": access grant does not cover TaskArgs direction " +
                        arg_direction_name(args.direction(i))
                    );
            }
        },
        nb::arg("target").none(), nb::arg("args")
    );

    m.def(
        "arg_direction_name",
        [](ArgDirection d) -> std::string {
            return arg_direction_name(d);
        },
        nb::arg("direction"), "Return the string name of an ArgDirection."
    );

    // --- PyCoreCallable wrapper ---
    struct PyCoreCallable {
        std::vector<uint8_t> buffer_;
        const CoreCallable &get() const { return *reinterpret_cast<const CoreCallable *>(buffer_.data()); }
    };

    nb::class_<PyCoreCallable>(m, "CoreCallable")
        .def_static(
            "build",
            [](std::vector<ArgDirection> signature, nb::bytes binary) -> PyCoreCallable {
                if (binary.size() > std::numeric_limits<uint32_t>::max())
                    throw std::invalid_argument("CoreCallable binary exceeds wire size limit");
                uint32_t binary_align = CALLABLE_BINARY_ALIGN_UNKNOWN;
                if (!PyBytes_CheckExact(binary.ptr())) {
                    const nb::object extracted_type =
                        nb::module_::import_("simpler_setup.elf_parser").attr("ExtractedText");
                    if (reinterpret_cast<PyObject *>(Py_TYPE(binary.ptr())) == extracted_type.ptr()) {
                        binary_align = nb::cast<uint32_t>(nb::getattr(binary, "alignment"));
                    }
                }
                auto bin_ptr = reinterpret_cast<const void *>(binary.c_str());
                auto bin_size = static_cast<uint32_t>(binary.size());
                auto buf = make_callable<CORE_MAX_TENSOR_ARGS>(
                    signature.data(), static_cast<int32_t>(signature.size()), bin_ptr, bin_size, binary_align
                );
                return PyCoreCallable{std::move(buf)};
            },
            nb::arg("signature"), nb::arg("binary"),
            "Build a CoreCallable from a signature list and binary bytes. Hardware kernels require the result of "
            "extract_text_section(); simulator shared libraries use plain bytes. "
            "The dump maps signature entry i to payload slot i positionally."
        )

        .def(
            "sig",
            [](const PyCoreCallable &self, int32_t i) -> ArgDirection {
                return self.get().sig(i);
            },
            nb::arg("i"), "Return the ArgDirection at signature index i."
        )

        .def_prop_ro(
            "sig_count",
            [](const PyCoreCallable &self) -> int32_t {
                return self.get().sig_count();
            },
            "Number of signature entries."
        )

        .def_prop_ro(
            "binary_size",
            [](const PyCoreCallable &self) -> uint32_t {
                return self.get().binary_size();
            },
            "Size of the binary payload in bytes."
        )

        .def_prop_ro(
            "binary_align",
            [](const PyCoreCallable &self) -> uint32_t {
                return self.get().binary_align();
            },
            "Effective hardware code alignment in bytes, or 0 for input without extracted alignment."
        )

        .def(
            "buffer_ptr",
            [](const PyCoreCallable &self) -> uint64_t {
                return reinterpret_cast<uint64_t>(self.buffer_.data());
            },
            "Return the memory address of the underlying buffer."
        )

        .def(
            "buffer_size",
            [](const PyCoreCallable &self) -> size_t {
                return self.buffer_.size();
            },
            "Return the total size of the underlying buffer in bytes."
        )

        .def("__repr__", [](const PyCoreCallable &self) -> std::string {
            const auto &c = self.get();
            std::ostringstream os;
            os << "CoreCallable(sig_count=" << c.sig_count() << ", binary_size=" << c.binary_size()
               << ", binary_align=" << c.binary_align() << ")";
            return os.str();
        });

    nb::class_<PyChipCallable>(m, "ChipCallable")
        .def_prop_ro_static(
            "MAX_CHILDREN",
            [](nb::handle) {
                return ChipCallable::MAX_CHILDREN;
            },
            "Maximum number of child kernels in a ChipCallable."
        )
        .def_static(
            "build",
            [](std::vector<ArgDirection> signature, std::string func_name, nb::bytes binary,
               std::vector<std::tuple<int32_t, PyCoreCallable>> children, std::string config_name,
               std::vector<nb::bytes> ccu_modules, const std::string &platform) -> PyChipCallable {
                const bool wse_target = platform == "wsesim";
                if (wse_target)
                    wse::ChipArgLimits::validate_signature(
                        signature.size(), std::count(signature.begin(), signature.end(), ArgDirection::SCALAR)
                    );
                if (binary.size() > std::numeric_limits<uint32_t>::max())
                    throw std::invalid_argument("ChipCallable binary exceeds wire size limit");
                auto bin_ptr = reinterpret_cast<const void *>(binary.c_str());
                auto bin_size = static_cast<uint32_t>(binary.size());
                auto child_count = static_cast<int32_t>(children.size());

                std::vector<int32_t> func_ids(children.size());
                std::vector<std::vector<uint8_t>> child_bufs(children.size());
                for (size_t i = 0; i < children.size(); ++i) {
                    func_ids[i] = std::get<0>(children[i]);
                    child_bufs[i] = std::get<1>(children[i]).buffer_;
                }

                std::vector<std::vector<uint8_t>> module_bytes;
                module_bytes.reserve(ccu_modules.size());
                for (const auto &module : ccu_modules) {
                    const auto *begin = reinterpret_cast<const uint8_t *>(module.c_str());
                    module_bytes.emplace_back(begin, begin + module.size());
                }

                auto buf = make_chip_callable(
                    signature.data(), static_cast<int32_t>(signature.size()), func_name.c_str(), bin_ptr, bin_size,
                    func_ids.data(), child_bufs.data(), child_count, config_name.c_str(), module_bytes,
                    wse_target ? wse::ChipArgLimits::kMaxSignatureArgs : CHIP_MAX_SIGNATURE_ARGS
                );
                return PyChipCallable{std::move(buf)};
            },
            nb::arg("signature"), nb::arg("func_name"), nb::arg("binary"), nb::arg("children"),
            nb::arg("config_name") = "", nb::arg("ccu_modules") = std::vector<nb::bytes>{}, nb::kw_only(),
            nb::arg("platform") = "",
            "Build a ChipCallable from signature, func_name, binary, and list of (func_id, CoreCallable) children."
        )

        .def_static(
            "from_bytes",
            [](nb::bytes raw) -> PyChipCallable {
                // Reconstruct a ChipCallable wrapper from the contiguous
                // serialised representation produced by `buffer_ptr()` /
                // `buffer_size()`. Used by the L4 cascade in
                // _child_worker_loop, which receives CTRL_REGISTER bytes
                // through shared memory and needs a typed ChipCallable for
                // digest-owned registration on the child Worker; see
                // docs/callable-identity-registration.md.
                std::vector<uint8_t> buf(
                    reinterpret_cast<const uint8_t *>(raw.c_str()),
                    reinterpret_cast<const uint8_t *>(raw.c_str()) + raw.size()
                );
                validate_chip_callable_buffer(buf.data(), buf.size(), wse::ChipArgLimits::kMaxSignatureArgs);
                const auto *chip = reinterpret_cast<const ChipCallable *>(buf.data());
                if (chip->signature_capacity() == wse::ChipArgLimits::kMaxSignatureArgs)
                    wse::ChipArgLimits::validate_signature(chip->sig_count(), chip->scalar_count());
                return PyChipCallable{std::move(buf)};
            },
            nb::arg("raw"),
            "Reconstruct a ChipCallable from the contiguous bytes that "
            "buffer_ptr() points to (size buffer_size()). Inverse of the "
            "serialisation used to ship a ChipCallable across the L4 "
            "cascade IPC channel."
        )

        .def(
            "_with_calendar_pgo_disabled",
            [](const PyChipCallable &self) {
                auto copy = self;
                reinterpret_cast<ChipCallable *>(copy.buffer_.data())->disable_calendar_pgo();
                return copy;
            }
        )

        .def(
            "_with_input_cache_proofs",
            [](const PyChipCallable &self, nb::callable annotate) {
                std::optional<PyChipCallable> copy;
                const auto &parent = self.get();
                for (int32_t i = 0; i < parent.child_count(); ++i) {
                    const auto &child = parent.child(i);
                    const size_t size = child.binary_size();
                    const void *text = child.binary_data();
                    if (size == 0 || core_input_cache_proof_matches_text(child.input_cache_proof(), text, size))
                        continue;
                    const auto artifact = nb::cast<nb::bytes>(annotate(nb::bytes(text, size)));
                    if (artifact.size() != size + sizeof(CoreInputCacheProof) ||
                        std::memcmp(artifact.c_str(), text, size) != 0)
                        continue;
                    CoreInputCacheProof proof;
                    std::memcpy(&proof, artifact.c_str() + size, sizeof(proof));
                    if (!core_input_cache_proof_matches_text(proof, text, size)) continue;
                    if (!copy) copy.emplace(self);
                    const size_t offset =
                        offsetof(ChipCallable, storage_) + parent.child_offset(i) + offsetof(CoreCallable, storage_);
                    std::memcpy(copy->buffer_.data() + offset, &proof, sizeof(proof));
                }
                return copy;
            }
        )

        .def_prop_ro(
            "ccu_modules",
            [](const PyChipCallable &self) {
                nb::list result;
                for (const auto &module : self.get().ccu_modules())
                    result.append(nb::bytes(reinterpret_cast<const char *>(module.data()), module.size()));
                return result;
            },
            "Exact native CCU Host module bytes packaged with this callable."
        )

        .def_prop_ro(
            "ccu_module_count",
            [](const PyChipCallable &self) {
                return self.get().ccu_module_count();
            },
            "Number of native CCU Host modules packaged with this callable."
        )

        .def(
            "sig",
            [](const PyChipCallable &self, int32_t i) -> ArgDirection {
                return self.get().sig(i);
            },
            nb::arg("i"), "Return the ArgDirection at signature index i."
        )

        .def_prop_ro(
            "sig_count",
            [](const PyChipCallable &self) -> int32_t {
                return self.get().sig_count();
            },
            "Number of signature entries."
        )

        .def_prop_ro(
            "binary_size",
            [](const PyChipCallable &self) -> uint32_t {
                return self.get().binary_size();
            },
            "Size of the binary payload in bytes."
        )

        .def_prop_ro(
            "func_name",
            [](const PyChipCallable &self) -> std::string {
                const auto &c = self.get();
                return std::string(c.func_name(), c.func_name_len());
            },
            "The orchestration function name."
        )

        .def_prop_ro(
            "config_name",
            [](const PyChipCallable &self) -> std::string {
                const auto &c = self.get();
                return std::string(c.config_name(), c.config_name_len());
            },
            "The optional orchestration config function name."
        )

        .def_prop_ro(
            "scalar_count",
            [](const PyChipCallable &self) -> int32_t {
                return self.get().scalar_count();
            },
            "Number of SCALAR entries in the orchestration signature."
        )

        .def_prop_ro(
            "child_count",
            [](const PyChipCallable &self) -> int32_t {
                return self.get().child_count();
            },
            "Number of child callables."
        )

        .def(
            "child_func_id",
            [](const PyChipCallable &self, int32_t i) -> int32_t {
                return self.get().child_func_id(i);
            },
            nb::arg("i"), "Return the func_id for child at index i."
        )

        .def(
            "child",
            [](const PyChipCallable &self, int32_t i) -> PyCoreCallable {
                const auto &parent = self.get();
                const auto &c = parent.child(i);
                // Reconstruct a PyCoreCallable by copying the child's raw bytes
                auto offset = parent.child_offset(i);
                const uint8_t *child_start = reinterpret_cast<const uint8_t *>(parent.storage_ + offset);
                const size_t child_size = CoreCallable::binary_data_offset() + c.binary_size();
                std::vector<uint8_t> child_buf(child_start, child_start + child_size);
                return PyCoreCallable{std::move(child_buf)};
            },
            nb::arg("i"), "Return the CoreCallable child at index i."
        )

        .def(
            "child_offset",
            [](const PyChipCallable &self, int32_t i) -> uint32_t {
                return self.get().child_offset(i);
            },
            nb::arg("i"),
            "Return the byte offset of child i's CoreCallable object from the start of ChipCallable storage."
        )

        .def(
            "buffer_ptr",
            [](const PyChipCallable &self) -> uint64_t {
                return reinterpret_cast<uint64_t>(self.buffer_.data());
            },
            "Return the memory address of the underlying buffer."
        )

        .def(
            "buffer_size",
            [](const PyChipCallable &self) -> size_t {
                return self.buffer_.size();
            },
            "Return the total size of the underlying buffer in bytes."
        )

        .def("__repr__", [](const PyChipCallable &self) -> std::string {
            const auto &c = self.get();
            std::ostringstream os;
            os << "ChipCallable(func_name=\"" << std::string(c.func_name(), c.func_name_len()) << "\", config_name=\""
               << std::string(c.config_name(), c.config_name_len()) << "\", sig_count=" << c.sig_count()
               << ", binary_size=" << c.binary_size() << ", child_count=" << c.child_count() << ")";
            return os.str();
        });

    // Capacities are copied when the worker initializes.
    // Each ring resource is exposed as ONE property that accepts either an int
    // (broadcast to every ring) or a list of RUNTIME_ENV_RING_COUNT ints
    // (per-ring). The value always reads back as a list. RuntimeEnv stores a
    // four-entry array, so a broadcast scalar is stored as [v, v, v, v].
    auto get_ring_values = [](const uint64_t values[RUNTIME_ENV_RING_COUNT]) -> std::vector<uint64_t> {
        std::vector<uint64_t> out;
        out.reserve(RUNTIME_ENV_RING_COUNT);
        for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
            out.push_back(values[i]);
        }
        return out;
    };
    auto set_ring_values = [](uint64_t values[RUNTIME_ENV_RING_COUNT], nb::handle obj, const char *name) {
        uint64_t scalar = 0;
        if (nb::try_cast<uint64_t>(obj, scalar)) {  // int -> broadcast to every ring
            for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
                values[i] = scalar;
            }
            return;
        }
        std::vector<uint64_t> input;
        if (nb::try_cast<std::vector<uint64_t>>(obj, input)) {  // list -> per-ring
            if (input.size() != RUNTIME_ENV_RING_COUNT) {
                throw std::invalid_argument(
                    std::string("RuntimeEnv.") + name + " list must contain exactly " +
                    std::to_string(RUNTIME_ENV_RING_COUNT) + " entries"
                );
            }
            for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
                values[i] = input[static_cast<size_t>(i)];
            }
            return;
        }
        throw std::invalid_argument(
            std::string("RuntimeEnv.") + name + " must be an int (broadcast) or a list of " +
            std::to_string(RUNTIME_ENV_RING_COUNT) + " ints"
        );
    };
    auto append_ring_values = [](std::ostringstream &os, const char *name, bool leading_comma,
                                 const uint64_t values[RUNTIME_ENV_RING_COUNT]) {
        if (leading_comma) {
            os << ", ";
        }
        os << name << "=[";
        for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
            if (i != 0) {
                os << ", ";
            }
            os << values[i];
        }
        os << "]";
    };

    nb::class_<RuntimeEnv>(m, "RuntimeEnv")
        .def(
            "__init__",
            [set_ring_values](RuntimeEnv *self, nb::handle window, nb::handle heap, nb::handle deps) {
                RuntimeEnv env{};
                set_ring_values(env.ring_task_window, window, "ring_task_window");
                set_ring_values(env.ring_heap, heap, "ring_heap");
                set_ring_values(env.ring_dep_pool, deps, "ring_dep_pool");
                new (self) RuntimeEnv(env);
            },
            nb::kw_only(), nb::arg("ring_task_window") = 0, nb::arg("ring_heap") = 0, nb::arg("ring_dep_pool") = 0
        )
        .def(nb::init<const RuntimeEnv &>())
        .def("validate", &RuntimeEnv::validate)
        .def_prop_rw(
            "ring_task_window",
            [get_ring_values](const RuntimeEnv &self) {
                return get_ring_values(self.ring_task_window);
            },
            [set_ring_values](RuntimeEnv &self, nb::handle value) {
                set_ring_values(self.ring_task_window, value, "ring_task_window");
            }
        )
        .def_prop_rw(
            "ring_heap",
            [get_ring_values](const RuntimeEnv &self) {
                return get_ring_values(self.ring_heap);
            },
            [set_ring_values](RuntimeEnv &self, nb::handle value) {
                set_ring_values(self.ring_heap, value, "ring_heap");
            }
        )
        .def_prop_rw(
            "ring_dep_pool",
            [get_ring_values](const RuntimeEnv &self) {
                return get_ring_values(self.ring_dep_pool);
            },
            [set_ring_values](RuntimeEnv &self, nb::handle value) {
                set_ring_values(self.ring_dep_pool, value, "ring_dep_pool");
            }
        )
        .def("__repr__", [append_ring_values](const RuntimeEnv &self) -> std::string {
            std::ostringstream os;
            os << "RuntimeEnv(";
            append_ring_values(os, "ring_task_window", false, self.ring_task_window);
            append_ring_values(os, "ring_heap", true, self.ring_heap);
            append_ring_values(os, "ring_dep_pool", true, self.ring_dep_pool);
            os << ")";
            return os.str();
        });

    // --- CallConfig ---
    nb::class_<CallConfig>(m, "CallConfig")
        .def(nb::init<>())
        .def_prop_rw(
            "enable_chip_swimlane",
            [](const CallConfig &c) {
                return c.enable_chip_swimlane;
            },
            // Accept either an int perf_level (0-4) or a Python bool. `True` maps to
            // level 4 (full collection) to preserve the pre-perf_level semantics for
            // callers that still pass a boolean; `False` maps to 0.
            [](CallConfig &c, nb::object v) {
                if (PyBool_Check(v.ptr())) {
                    c.enable_chip_swimlane = nb::cast<bool>(v) ? 4 : 0;
                } else {
                    int level = nb::cast<int>(v);
                    c.enable_chip_swimlane = (level < 0) ? 0 : (level > 4) ? 4 : level;
                }
            }
        )
        .def_prop_rw(
            "enable_core_swimlane",
            [](const CallConfig &c) {
                return static_cast<bool>(c.enable_core_swimlane);
            },
            [](CallConfig &c, bool v) {
                c.enable_core_swimlane = v ? 1 : 0;
            }
        )
        .def_prop_rw(
            "core_swimlane_ring_size_mib",
            [](const CallConfig &c) {
                return c.core_swimlane_ring_size_mib;
            },
            [](CallConfig &c, int32_t value) {
                CallConfig::validate_core_swimlane_ring_size_mib(value);
                c.core_swimlane_ring_size_mib = value;
            },
            "Core Swimlane ring size in MiB per physical subcore (0 leaves it unspecified)."
        )
        .def_prop_rw(
            "calendar_pgo_mode",
            [](const CallConfig &c) {
                return c.calendar_pgo_mode;
            },
            [](CallConfig &c, nb::object v) {
                if (PyBool_Check(v.ptr())) {
                    throw std::invalid_argument(
                        "calendar_pgo_mode: expected 'default' / 'graph_only' / 'disabled' or int 0..2, not bool"
                    );
                }
                if (nb::isinstance<nb::str>(v)) {
                    const std::string name = nb::cast<std::string>(v);
                    if (name == "default") {
                        c.calendar_pgo_mode = CallConfig::kCalendarPgoDefault;
                    } else if (name == "graph_only") {
                        c.calendar_pgo_mode = CallConfig::kCalendarPgoGraphOnly;
                    } else if (name == "disabled") {
                        c.calendar_pgo_mode = CallConfig::kCalendarPgoDisabled;
                    } else {
                        throw std::invalid_argument(
                            "calendar_pgo_mode: unknown mode '" + name + "' (default / graph_only / disabled)"
                        );
                    }
                    return;
                }
                const int32_t mode = nb::cast<int32_t>(v);
                CallConfig::validate_calendar_pgo_mode(mode);
                c.calendar_pgo_mode = mode;
            },
            "A5 and A6 HBG training on calendar cache misses: 0/'default' trains both scopes, "
            "1/'graph_only' trains Graphs, 2/'disabled' caches static plans. All modes reuse cached plans."
        )
        // Accepts the mode's name ("off" / "partial" / "hybrid" / "full"), a
        // Python bool (`True` == "partial", the mode a bare `--dump-args`
        // selects), or the raw int. Reads back as the int, which is what the
        // CallConfig wire codecs pack.
        //
        // An out-of-range int raises rather than clamping: the values are a
        // superset ladder, so clamping a too-large value to the numeric maximum
        // would silently hand back a different mode than the caller asked for
        // if that ladder ever changes shape.
        .def_prop_rw(
            "enable_dump_args",
            [](const CallConfig &c) {
                return c.enable_dump_args;
            },
            [](CallConfig &c, nb::object v) {
                if (PyBool_Check(v.ptr())) {
                    c.enable_dump_args = nb::cast<bool>(v) ? 1 : 0;
                    return;
                }
                if (nb::isinstance<nb::str>(v)) {
                    const std::string name = nb::cast<std::string>(v);
                    if (name == "off") {
                        c.enable_dump_args = 0;
                    } else if (name == "partial") {
                        c.enable_dump_args = 1;
                    } else if (name == "hybrid") {
                        c.enable_dump_args = 2;
                    } else if (name == "full") {
                        c.enable_dump_args = 3;
                    } else {
                        throw std::invalid_argument(
                            "enable_dump_args: unknown mode '" + name + "' (off / partial / hybrid / full)"
                        );
                    }
                    return;
                }
                int level = nb::cast<int>(v);
                if (level < 0 || level > 3) {
                    throw std::invalid_argument(
                        "enable_dump_args: " + std::to_string(level) +
                        " is out of range (0=off, 1=partial, 2=hybrid, 3=full)"
                    );
                }
                c.enable_dump_args = level;
            }
        )
        .def_rw("enable_pmu", &CallConfig::enable_pmu)
        .def("validate", &CallConfig::validate)
        .def_prop_rw(
            "enable_dep_gen",
            [](const CallConfig &c) {
                return static_cast<bool>(c.enable_dep_gen);
            },
            [](CallConfig &c, bool v) {
                c.enable_dep_gen = v ? 1 : 0;
            }
        )
        .def_prop_rw(
            "enable_scope_stats",
            [](const CallConfig &c) {
                return static_cast<bool>(c.enable_scope_stats);
            },
            [](CallConfig &c, bool v) {
                c.enable_scope_stats = v ? 1 : 0;
            }
        )
        .def_prop_rw(
            "output_prefix",
            [](const CallConfig &c) -> std::string {
                return std::string(c.output_prefix, ::strnlen(c.output_prefix, sizeof(c.output_prefix)));
            },
            [](CallConfig &c, const std::string &s) {
                if (s.size() >= sizeof(c.output_prefix)) {
                    throw std::invalid_argument(
                        "CallConfig.output_prefix length " + std::to_string(s.size()) + " exceeds buffer (" +
                        std::to_string(sizeof(c.output_prefix) - 1) + " bytes)"
                    );
                }
                std::memset(c.output_prefix, 0, sizeof(c.output_prefix));
                std::memcpy(c.output_prefix, s.data(), s.size());
            }
        )
        .def("__repr__", [](const CallConfig &self) -> std::string {
            std::ostringstream os;
            os << "CallConfig(enable_chip_swimlane=" << self.enable_chip_swimlane
               << ", enable_core_swimlane=" << (self.enable_core_swimlane ? "True" : "False")
               << ", core_swimlane_ring_size_mib=" << self.core_swimlane_ring_size_mib
               << ", enable_dump_args=" << self.enable_dump_args << ", enable_pmu=" << self.enable_pmu
               << ", enable_dep_gen=" << (self.enable_dep_gen ? "True" : "False")
               << ", enable_scope_stats=" << (self.enable_scope_stats ? "True" : "False");
            if (self.calendar_pgo_mode != CallConfig::kCalendarPgoDefault) {
                os << ", calendar_pgo_mode=" << self.calendar_pgo_mode;
            }
            if (self.output_prefix_set()) {
                os << ", output_prefix='" << self.output_prefix << "'";
            }
            os << ")";
            return os.str();
        });

    // Log default constant — single source. Mirrored in
    // src/common/log/include/common/log_level.h::simpler::log::kDefaultThreshold; if you change
    // one, change the other.
    m.attr("DEFAULT_LOG_THRESHOLD") = 25;  // TIMING

    // Per-stage run timing (host wall, on-NPU device wall + AICPU phase
    // breakdown) is no longer returned from run(); the platform emits it as
    // `[STRACE]` log markers — parse with simpler_setup.tools.strace_timing.

    nb::class_<DeviceMemoryInfo>(m, "DeviceMemoryInfo")
        .def_ro("free_bytes", &DeviceMemoryInfo::free_bytes)
        .def_ro("total_bytes", &DeviceMemoryInfo::total_bytes)
        .def(
            "__iter__",
            [](const DeviceMemoryInfo &self) {
                return nb::make_tuple(self.free_bytes, self.total_bytes).attr("__iter__")();
            }
        )
        .def("__repr__", [](const DeviceMemoryInfo &self) {
            return "DeviceMemoryInfo(free_bytes=" + std::to_string(self.free_bytes) +
                   ", total_bytes=" + std::to_string(self.total_bytes) + ")";
        });

    nb::class_<SimplerHeapProbeReport>(m, "HeapProbeReport")
        .def(
            nb::new_([](uint64_t required_heap_bytes, uint64_t planned_heap_bytes, uint64_t raw_heap_bytes,
                        uint64_t configured_heap_bytes, uint64_t committed_heap_bytes, int32_t total_tasks,
                        bool fell_back_to_raw) {
                SimplerHeapProbeReport report{};
                report.schema = HEAP_PROBE_REPORT_SCHEMA;
                report.fell_back_to_raw = fell_back_to_raw ? 1u : 0u;
                report.total_tasks = total_tasks;
                report.raw_heap_bytes = raw_heap_bytes;
                report.planned_heap_bytes = planned_heap_bytes;
                report.required_heap_bytes = required_heap_bytes;
                report.configured_heap_bytes = configured_heap_bytes;
                report.committed_heap_bytes = committed_heap_bytes;
                return report;
            }),
            nb::arg("required_heap_bytes"), nb::arg("planned_heap_bytes"), nb::arg("raw_heap_bytes"),
            nb::arg("configured_heap_bytes"), nb::arg("committed_heap_bytes"), nb::arg("total_tasks"),
            nb::arg("fell_back_to_raw") = false
        )
        .def_ro("required_heap_bytes", &SimplerHeapProbeReport::required_heap_bytes)
        .def_ro("planned_heap_bytes", &SimplerHeapProbeReport::planned_heap_bytes)
        .def_ro("raw_heap_bytes", &SimplerHeapProbeReport::raw_heap_bytes)
        .def_ro("configured_heap_bytes", &SimplerHeapProbeReport::configured_heap_bytes)
        .def_ro("committed_heap_bytes", &SimplerHeapProbeReport::committed_heap_bytes)
        .def_ro("total_tasks", &SimplerHeapProbeReport::total_tasks)
        .def_prop_ro(
            "fell_back_to_raw",
            [](const SimplerHeapProbeReport &self) -> bool {
                return self.fell_back_to_raw != 0;
            }
        )
        .def(
            "__eq__",
            [](const SimplerHeapProbeReport &self, const SimplerHeapProbeReport &other) {
                return self.required_heap_bytes == other.required_heap_bytes &&
                       self.planned_heap_bytes == other.planned_heap_bytes &&
                       self.raw_heap_bytes == other.raw_heap_bytes &&
                       self.configured_heap_bytes == other.configured_heap_bytes &&
                       self.committed_heap_bytes == other.committed_heap_bytes &&
                       self.total_tasks == other.total_tasks &&
                       (self.fell_back_to_raw != 0) == (other.fell_back_to_raw != 0);
            },
            nb::is_operator()
        )
        .def("__repr__", [](const SimplerHeapProbeReport &self) {
            return "HeapProbeReport(required_heap_bytes=" + std::to_string(self.required_heap_bytes) +
                   ", planned_heap_bytes=" + std::to_string(self.planned_heap_bytes) +
                   ", raw_heap_bytes=" + std::to_string(self.raw_heap_bytes) +
                   ", configured_heap_bytes=" + std::to_string(self.configured_heap_bytes) +
                   ", committed_heap_bytes=" + std::to_string(self.committed_heap_bytes) +
                   ", total_tasks=" + std::to_string(self.total_tasks) +
                   ", fell_back_to_raw=" + std::string(self.fell_back_to_raw != 0 ? "True" : "False") + ")";
        });

    nb::class_<ChipWorkerNativeRun>(m, "_ChipWorkerNativeRun")
        .def_prop_ro("slot_id", &ChipWorkerNativeRun::slot_id)
        .def_prop_ro("generation", &ChipWorkerNativeRun::generation)
        .def_prop_ro("run_id", &ChipWorkerNativeRun::run_id)
        .def_prop_ro("dispatch_id", &ChipWorkerNativeRun::dispatch_id);

    nb::enum_<ChipRunPreparationDisposition>(m, "_ChipRunPreparationDisposition")
        .value("VALIDATED_ONLY", ChipRunPreparationDisposition::VALIDATED_ONLY)
        .value("NATIVE_PREPARED", ChipRunPreparationDisposition::NATIVE_PREPARED);

    nb::class_<ChipRunCancelFlag>(m, "_ChipRunCancelFlag")
        .def(nb::init<>())
        .def("request", &ChipRunCancelFlag::request);

    nb::class_<ChipRun>(m, "_ChipRun")
        .def("done", &ChipRun::done)
        .def_static(
            "_progress_mailbox",
            [](nb::list requests) {
                std::vector<ChipRun::MailboxItem> batch;
                batch.reserve(nb::len(requests));
                for (auto entry : requests) {
                    const auto request = nb::cast<nb::tuple>(entry);
                    if (nb::len(request) != 3) throw nb::value_error("expected (chip run, observe, launch published)");
                    batch.push_back(
                        {nb::cast<ChipRun>(request[0]), nb::cast<bool>(request[1]), nb::cast<bool>(request[2])}
                    );
                }
                {
                    nb::gil_scoped_release release;
                    ChipRun::progress_mailbox(batch);
                }
                nb::list results;
                for (const auto &item : batch)
                    results.append(nb::make_tuple(item.native_prepared, item.launched, item.ended, item.terminal));
                return results;
            }
        )
        .def("_prepare_front", &ChipRun::prepare_front)
        .def("activate", &ChipRun::activate)
        .def("_enqueue_held", &ChipRun::enqueue_held, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "bind_peer_cancel",
            [](ChipRun &self, uint64_t address) {
                self.bind_peer_cancel(reinterpret_cast<const int32_t *>(address));
            }
        )
        .def("abandon", &ChipRun::abandon, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("launched", &ChipRun::launched)
        .def_prop_ro("_runtime_buffer_addr", &ChipRun::runtime_buffer_addr)
        .def_prop_ro("lane_poisoned", &ChipRun::lane_poisoned)
        .def_prop_ro("_owner_recovery_required", &ChipRun::owner_recovery_required)
        .def_prop_ro("preparation_disposition", &ChipRun::preparation_disposition)
        .def(
            "wait",
            [](ChipRun &self, double timeout) {
                // NaN compares false against everything, so it reaches the cast
                // unless it is rejected by name. Converting a non-finite or
                // out-of-range double to the clock's integral rep is undefined,
                // and this timeout comes straight from Python.
                if (std::isnan(timeout)) throw std::invalid_argument("ChipRun.wait timeout must not be NaN");
                if (timeout < 0) return self.wait_until(ChipRun::Deadline::max());
                const std::chrono::duration<double> requested(timeout);
                const auto limit =
                    std::chrono::duration_cast<std::chrono::duration<double>>(ChipRun::Clock::duration::max());
                // Saturate rather than reject: a caller asking to wait longer
                // than the clock can express means "effectively forever", and
                // the unbounded path is the one that blocks on the device
                // instead of polling.
                if (requested >= limit) return self.wait_until(ChipRun::Deadline::max());
                return self.wait_until(
                    ChipRun::Clock::now() + std::chrono::duration_cast<ChipRun::Clock::duration>(requested)
                );
            },
            nb::arg("timeout") = -1.0, nb::call_guard<nb::gil_scoped_release>(),
            "Wait for this run's completion fence. A negative timeout waits without a deadline and blocks on the "
            "device rather than polling, as does one past the clock's range. Rejects NaN. Returns whether the run "
            "reached terminal; raises the run's error."
        )
        .def(
            "_raise_if_failed",
            [](ChipRun &self) {
                if (!self.done()) throw std::logic_error("ChipRun is not terminal");
                (void)self.wait_until(ChipRun::Deadline::max());
            },
            nb::call_guard<nb::gil_scoped_release>()
        );

    // --- ChipWorker ---
    bind_native_submission(m);
    nb::class_<StorageReceipt>(m, "_StorageReceipt")
        .def(nb::init<>())
        .def_prop_ro("live", &StorageReceipt::live)
        .def_prop_ro("inactive", &StorageReceipt::inactive)
        .def("release", &StorageReceipt::release);

    nb::class_<ChipWorker>(m, "_ChipWorker")
        .def_prop_ro("_wse_runtime", &ChipWorker::is_wse_runtime)
        .def(nb::new_([] {
            return std::make_shared<ChipWorker>();
        }))
        .def_static("_for_device_group", &ChipWorker::for_device_group, nb::arg("directory"), nb::arg("device_ids"))
        .def(
            "init",
            [](ChipWorker &self, const std::string &host_lib_path, const std::string &aicpu_path,
               const std::string &aicore_path, const std::string &dispatcher_path, int device_id,
               std::optional<RuntimeEnv> runtime_env, const std::string &sim_context_path,
               const std::string &sdma_warmup_path, bool collect_across_runs, uint64_t workspace_budget_bytes,
               bool manage_workspace, uint32_t slot_directory_size, std::optional<uint64_t> borrowed_context_generation,
               bool disable_pgo, uint32_t required_a5_calendar_host_contract) {
                self.init(
                    host_lib_path, aicpu_path, aicore_path, dispatcher_path, device_id,
                    runtime_env ? &*runtime_env : nullptr, sim_context_path, sdma_warmup_path, collect_across_runs,
                    workspace_budget_bytes, manage_workspace, slot_directory_size, borrowed_context_generation,
                    disable_pgo, required_a5_calendar_host_contract
                );
            },
            nb::arg("host_lib_path"), nb::arg("aicpu_path"), nb::arg("aicore_path"), nb::arg("dispatcher_path"),
            nb::arg("device_id"), nb::arg("runtime_env") = nb::none(), nb::arg("sim_context_path") = "",
            nb::arg("sdma_warmup_path") = "", nb::arg("collect_across_runs") = false,
            nb::arg("workspace_budget_bytes") = 0, nb::arg("manage_workspace") = false,
            nb::arg("slot_directory_size") = 0, nb::kw_only(), nb::arg("borrowed_context_generation") = nb::none(),
            nb::arg("disable_pgo") = false, nb::arg("required_a5_calendar_host_contract") = 0,
            // Release the GIL for the (potentially long) native device attach so
            // another Python thread can run during it — e.g. a concurrent close()
            // observing INITIALIZING and failing fast (a GIL held for the whole
            // attach would block it until init returned). This does not make
            // ChipWorker cross-thread-safe: init/finalize still run on the owning
            // thread (enforced by Worker.close()).
            nb::call_guard<nb::gil_scoped_release>(),
            "Bind the runtime library and attach to device_id. The runtime_env capacity "
            "is fixed for the lifetime of this worker. "
            "Owned A2/A3 and A5 program contexts provision SDMA during initialization. "
            "borrowed_context_generation selects the already-current caller RTS context; it must be nonzero. "
            "The caller keeps that context current and alive through successful finalize. Failed rollback "
            "retains the binding for explicit finalize and prevents reinitialization. "
            "required_a5_calendar_host_contract enforces the A5 Calendar host contract version on the loaded "
            "host runtime library when nonzero. "
            "disable_pgo=True disables A5 and A6 HBG online Calendar PGO for temporary DFX use. "
            "Its use is discouraged in production releases."
        )
        .def("finalize", &ChipWorker::finalize)
        .def("_validate_execution_context", &ChipWorker::validate_execution_context)
        .def(
            "_validate_caller_stream",
            [](ChipWorker &self, uintptr_t caller_stream) {
                self.validate_caller_stream(reinterpret_cast<void *>(caller_stream));
            },
            nb::arg("caller_stream"),
            "Check caller context, stream ownership and eager capture state before submission."
        )
        .def_prop_ro(
            "_execution_environment",
            [](const ChipWorker &self) -> nb::object {
                const auto environment = self.execution_environment();
                if (!environment) return nb::none();
                return nb::make_tuple(
                    environment->process_id, environment->incarnation, environment->context_generation,
                    environment->device_id, environment->borrowed
                );
            }
        )
        .def(
            "flush_diagnostics", &ChipWorker::flush_diagnostics, nb::arg("timeout_ms") = 30000,
            nb::call_guard<nb::gil_scoped_release>(),
            "Publish every diagnostic run this chip has closed. Raises when a promised file is missing. "
            "A no-op unless the worker was initialized with collect_across_runs=True."
        )
        .def(
            "register_callable",
            [](ChipWorker &self, const PyChipCallable &callable) {
                return self.register_callable(callable.buffer_.data(), callable.buffer_.size());
            },
            nb::arg("callable"), nb::call_guard<nb::gil_scoped_release>(),
            "Register on an initialized worker and return a runtime-assigned ID. "
            "Supports owned and borrowed contexts; retire users before unregistering."
        )
        .def(
            "register_callable",
            [](ChipWorker &self, int32_t callable_id, const PyChipCallable &callable) {
                self.register_callable(callable_id, callable.buffer_.data());
            },
            nb::arg("callable_id"), nb::arg("callable"), nb::call_guard<nb::gil_scoped_release>(),
            "Stage a ChipCallable under callable_id for cheap repeated launches "
            "via run. Variants without per-callable_id support raise."
        )
        .def(
            "register_callable_from_blob",
            [](ChipWorker &self, int32_t callable_id, uint64_t blob_ptr) {
                self.register_callable(callable_id, reinterpret_cast<const void *>(blob_ptr));
            },
            nb::arg("callable_id"), nb::arg("blob_ptr"), nb::call_guard<nb::gil_scoped_release>(),
            "Stage a ChipCallable from a raw contiguous-buffer pointer (used by "
            "post-fork dynamic register handlers that receive the ChipCallable "
            "bytes via shared memory; see docs/callable-identity-registration.md). "
            "Equivalent to register_callable(callable_id, ChipCallable) but accepts the "
            "ChipCallable layout pointer directly so chip-child loops can prepare "
            "from shm without rebuilding a PyChipCallable wrapper."
        )
        .def(
            "run",
            [](ChipWorker &self, int32_t callable_id, nb::handle args, const CallConfig &config) {
                self.run(callable_id, chip_args_view(args), config);
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"),
            "Launch a callable_id previously staged via register_callable. Returns "
            "None; per-stage timing is emitted as `[STRACE]` log markers."
        )
        .def(
            "_run_with_pipeline_lease",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config, uint32_t slot_id,
               uint64_t generation) {
                self.run_with_lease(
                    callable_id, chip_args_view(raw_args), config, PipelineSlotLease{slot_id, 0, generation}
                );
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::arg("slot_id"), nb::arg("generation"),
            "Internal generation-safe pipeline-slot launch. Takes the runtime.so-ABI POD, "
            "which is what every lease caller already holds."
        )
        .def(
            "_prepare_native_run_with_pipeline_lease",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config, uint32_t slot_id,
               uint64_t generation) {
                const auto args = chip_args_view(raw_args);
                nb::gil_scoped_release release;
                return self.prepare_native_run(callable_id, args, config, PipelineSlotLease{slot_id, 0, generation});
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::arg("slot_id"), nb::arg("generation"),
            "Prepare a native run from pre-encoded task args after lease admission."
        )
        .def(
            "_submit_chip_run_materialized",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config, uint32_t slot_id,
               uint64_t generation, uint64_t run_id, uint64_t dispatch_id, uint64_t accepted_state_addr,
               int32_t accepted_value, bool activated, nb::bytes owner_instance_id, uint32_t chip_rank,
               uint32_t capture_index, uint32_t task_slot, uint32_t group_index, uint32_t group_size) {
                const auto args = chip_args_view(raw_args);
                const NativeRunProvenance provenance = make_run_provenance(
                    owner_instance_id, chip_rank, capture_index, task_slot, group_index, group_size
                );
                nb::gil_scoped_release release;
                return self.submit_chip_run(
                    callable_id, args, config, PipelineSlotLease{slot_id, 0, generation}, run_id, dispatch_id,
                    reinterpret_cast<volatile int32_t *>(accepted_state_addr), accepted_value, activated, provenance
                );
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::arg("slot_id"), nb::arg("generation"),
            nb::arg("run_id"), nb::arg("dispatch_id"), nb::arg("accepted_state_addr"), nb::arg("accepted_value"),
            nb::arg("activated"), nb::arg("owner_instance_id") = nb::bytes(""), nb::arg("chip_rank") = 0,
            nb::arg("capture_index") = 0, nb::arg("task_slot") = 0, nb::arg("group_index") = 0,
            nb::arg("group_size") = 0,
            "Submit materialized task args to the chip native-run lane. The provenance arguments name the "
            "submission a diagnostic artifact belongs to; an empty owner_instance_id states none. The nonce is "
            "copied into the POD under the GIL, which the submission itself then releases."
        )
        .def(
            "_observe_framework_submissions", &ChipWorker::observe_framework_submissions,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "_close_chip_run_lane", &ChipWorker::close_chip_run_lane, nb::arg("report_run_error") = true,
            nb::call_guard<nb::gil_scoped_release>(),
            "Drain active native ownership, abandon unlaunched work, and close the chip run lane."
        )
        .def("_fence_chip_run_lane", &ChipWorker::fence_chip_run_lane, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "_stop_chip_run_lane_admission", &ChipWorker::stop_chip_run_lane_admission,
            nb::call_guard<nb::gil_scoped_release>(),
            "Stop the run lane admitting anything further and finish every not-yet-launched run without "
            "launching it. For a caller that has established nothing more may reach the device; the ordinary "
            "close cannot serve that, because a drain launches before it waits."
        )
        .def(
            "_prepare_chip_submission",
            [](ChipWorker &self, int32_t callable_id, const CallArgumentSnapshot &values, const CallConfig &config,
               uintptr_t caller_stream) {
                return self.prepare_chip_submission(
                    callable_id, values, config, reinterpret_cast<void *>(caller_stream)
                );
            },
            nb::arg("callable_id"), nb::arg("values"), nb::arg("config"), nb::kw_only(), nb::arg("caller_stream"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "_submit_chip_run_direct",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config,
               uintptr_t caller_stream, std::shared_ptr<ChipRunCancelFlag> peer_cancel, bool defer_launch) {
                const auto args = chip_args_view(raw_args);
                nb::gil_scoped_release release;
                return self.submit_chip_run(
                    callable_id, args, config, nullptr, 0, reinterpret_cast<void *>(caller_stream), nullptr, false,
                    std::move(peer_cancel), defer_launch
                );
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::kw_only(), nb::arg("caller_stream") = 0,
            nb::arg("peer_cancel").none() = nb::none(), nb::arg("defer_launch") = false,
            "Submit materialized task args to the chip native-run lane without a pipeline lease and return the live "
            "run. The lane follows the runtime PipelineContract: compatible runs admit one active plus one prepared "
            "successor. With defer_launch=True, unavailable successor capacity raises RunPreparationRefused instead "
            "of draining the predecessor. Activate a deferred run explicitly or abandon it. Consecutive borrowed "
            "DEVICE/NONE Kernel submissions without diagnostics also refuse pressure without waiting. "
            "Other direct submissions can drain for admission. With caller_stream, "
            "success means both kernels and the caller exit wait are enqueued; launch failures throw. "
            "The caller keeps its stream and buffers alive through retirement. Host copy-back still requires wait."
        )
        .def(
            "_prepare_native_run_materialized",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config, uint32_t slot_id,
               uint64_t generation, uint64_t run_id, uint64_t dispatch_id, uint64_t accepted_state_addr,
               int32_t accepted_value) {
                const auto args = chip_args_view(raw_args);
                nb::gil_scoped_release release;
                return self.prepare_native_run(
                    callable_id, args, config, PipelineSlotLease{slot_id, 0, generation}, run_id, dispatch_id,
                    reinterpret_cast<volatile int32_t *>(accepted_state_addr), accepted_value
                );
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::arg("slot_id"), nb::arg("generation"),
            nb::arg("run_id") = 0, nb::arg("dispatch_id") = 0, nb::arg("accepted_state_addr") = 0,
            nb::arg("accepted_value") = 0, "Prepare a native run from materialized task args after lease admission."
        )
        .def(
            "_launch_native_run",
            [](ChipWorker &self, const ChipWorkerNativeRun &run) {
                // A capacity decline is the one non-failure result, and this
                // raw entry has no queue to defer into: the caller asked for
                // this run to go now, so a refusal is reported as one.
                if (self.launch_native_run(run) == ChipWorker::NativeLaunch::DiagnosticCreditFull) {
                    throw std::runtime_error(
                        "native run was not admitted: a diagnostic collector had no capacity free"
                    );
                }
            },
            nb::arg("run"), nb::call_guard<nb::gil_scoped_release>(),
            "Launch a prepared native run and return after its real device launch fence."
        )
        .def(
            "_poll_native_run", &ChipWorker::poll_native_run, nb::arg("run"),
            "Return whether a launched native run has reached its completion fence."
        )
        .def(
            "_wait_native_run", &ChipWorker::wait_native_run, nb::arg("run"), nb::call_guard<nb::gil_scoped_release>(),
            "Wait for a launched native run's completion fence."
        )
        .def(
            "_finalize_native_run", &ChipWorker::finalize_native_run, nb::arg("run"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Validate, copy back, emit diagnostics, and destroy a prepared native run."
        )
        .def(
            "_probe_run_retention",
            [](ChipWorker &self, const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &successor,
               uint64_t successor_gate_addr, bool launch_successor, uint32_t boundary_timeout_ms,
               uint32_t successor_start_timeout_ms, bool use_retained_sync) {
                RunRetentionProbeConfig config{};
                config.successor_gate_addr = successor_gate_addr;
                config.launch_successor = launch_successor ? 1u : 0u;
                config.boundary_timeout_ms = boundary_timeout_ms;
                config.successor_start_timeout_ms = successor_start_timeout_ms;
                config.use_retained_sync = use_retained_sync ? 1u : 0u;
                RunRetentionProbeReport report{};
                {
                    nb::gil_scoped_release unlocked;
                    report = self.probe_run_retention(run, successor, config);
                }
                // A dict rather than a bound struct: the report is a flat set of
                // measurements read once by one test, so a type would add a
                // second place to keep in step with the C one.
                nb::dict out;
                out["launch_rc"] = report.launch_rc;
                out["boundary_wait_rc"] = report.boundary_wait_rc;
                out["pair_retire_rc"] = report.pair_retire_rc;
                out["successor_launch_rc"] = report.successor_launch_rc;
                out["successor_start_rc"] = report.successor_start_rc;
                out["successor_drain_rc"] = report.successor_drain_rc;
                out["retained_sync_rc"] = report.retained_sync_rc;
                out["execution_state"] = report.execution_state;
                out["execution_code"] = report.execution_code;
                out["execution_source"] = report.execution_source;
                out["execution_reason"] = report.execution_reason;
                out["successor_completion_before_read"] = report.successor_completion_before_read;
                out["successor_completion_after_read"] = report.successor_completion_after_read;
                out["successor_gate_rc"] = report.successor_gate_rc;
                out["successor_started"] = report.successor_started != 0;
                out["boundary_wait_ns"] = report.boundary_wait_ns;
                out["successor_start_ns"] = report.successor_start_ns;
                out["record_read_ns"] = report.record_read_ns;
                out["decision_ns"] = report.decision_ns;
                out["candidate_drain_ns"] = report.candidate_drain_ns;
                out["reference_sync_ns"] = report.reference_sync_ns;
                out["successor_drain_ns"] = report.successor_drain_ns;
                return out;
            },
            nb::arg("run"), nb::arg("successor"), nb::arg("successor_gate_addr"), nb::arg("launch_successor") = true,
            nb::arg("boundary_timeout_ms") = 0, nb::arg("successor_start_timeout_ms") = 0,
            nb::arg("use_retained_sync") = false,
            "Run #2267's late-read retention fixture over a launched predecessor and a prepared successor."
        )
        .def(
            "run_materialized",
            [](ChipWorker &self, int32_t callable_id, nb::handle raw_args, const CallConfig &config,
               uint64_t accepted_state_addr, int32_t accepted_value, uint32_t pipeline_slot,
               uint64_t pipeline_generation, uint64_t run_id, uint64_t dispatch_id, nb::bytes owner_instance_id,
               uint32_t chip_rank, uint32_t capture_index, uint32_t task_slot, uint32_t group_index,
               uint32_t group_size) {
                // Resolve the bound POD and copy the Python-owned id under the GIL.
                const auto args = chip_args_view(raw_args);
                const NativeRunProvenance provenance = make_run_provenance(
                    owner_instance_id, chip_rank, capture_index, task_slot, group_index, group_size
                );
                // Released for the whole submission. The run's own wait blocks
                // on the device and, when a diagnostic owner's capacity is
                // exhausted, on that capacity coming back — both are waits of
                // unbounded length to this thread, and holding the interpreter
                // across either stops every other Python thread, including the
                // ones whose progress could end the wait.
                nb::gil_scoped_release release;
                if (pipeline_generation == 0) {
                    self.run(
                        callable_id, args, config, reinterpret_cast<volatile int32_t *>(accepted_state_addr),
                        accepted_value
                    );
                } else {
                    self.run_with_lease(
                        callable_id, args, config, PipelineSlotLease{pipeline_slot, 0, pipeline_generation},
                        reinterpret_cast<volatile int32_t *>(accepted_state_addr), accepted_value, run_id, dispatch_id,
                        provenance
                    );
                }
            },
            nb::arg("callable_id"), nb::arg("args"), nb::arg("config"), nb::arg("accepted_state_addr") = 0,
            nb::arg("accepted_value") = 0, nb::arg("pipeline_slot") = 0, nb::arg("pipeline_generation") = 0,
            nb::arg("run_id") = 0, nb::arg("dispatch_id") = 0, nb::arg("owner_instance_id") = nb::bytes(""),
            nb::arg("chip_rank") = 0, nb::arg("capture_index") = 0, nb::arg("task_slot") = 0,
            nb::arg("group_index") = 0, nb::arg("group_size") = 0,
            "Launch a callable_id from the runtime.so-ABI POD built by ImportRegistry._materialize_chip_args "
            "in the chip-child mailbox loop. The identity and "
            "provenance arguments name the submission a diagnostic artifact belongs to; an empty "
            "owner_instance_id states none."
        )
        .def(
            "unregister_callable",
            [](ChipWorker &self, int32_t callable_id) {
                self.unregister_callable(callable_id);
            },
            nb::arg("callable_id"),
            "Drop the prepared state for callable_id; releases the per-id share "
            "of the device orch SO buffer (kernel binaries stay resident until "
            "finalize)."
        )
        .def_prop_ro("device_id", &ChipWorker::device_id)
        .def_prop_ro("initialized", &ChipWorker::initialized)
        .def(
            "teardown_report_bytes",
            [](const ChipWorker &self) -> nb::object {
                SimplerTeardownReport report{};
                if (!self.teardown_report(&report)) return nb::none();
                return nb::bytes(reinterpret_cast<const char *>(&report), sizeof(report));
            },
            "The first captured finalize()'s teardown observation as its exact wire bytes, or "
            "None when this worker captured none. Observation only: no field asserts that device "
            "work has stopped or that an old device pointer may be reused."
        )
        .def(
            "workspace_report",
            [](const ChipWorker &self) -> nb::object {
                SimplerWorkspaceReport report{};
                const ChipWorker::WorkspaceReportStatus status = self.workspace_report(&report);
                if (status == ChipWorker::WorkspaceReportStatus::Disabled) {
                    return nb::make_tuple(nb::str("disabled"), nb::none());
                }
                if (status == ChipWorker::WorkspaceReportStatus::Unavailable) {
                    return nb::make_tuple(nb::str("unavailable"), nb::none());
                }
                nb::dict d;
                d["budget_enforced"] = report.budget_enforced;
                d["coverage_is_partial"] = report.coverage_is_partial;
                d["live_blocked"] = report.live_blocked;
                d["limit_bytes"] = report.limit_bytes;
                d["reserved_bytes"] = report.reserved_bytes;
                d["relinquished_bytes"] = report.relinquished_bytes;
                d["quarantined_mapped_bytes"] = report.quarantined_mapped_bytes;
                d["release_unconfirmed_blocks"] = report.release_unconfirmed_blocks;
                d["quarantined_blocks"] = report.quarantined_blocks;
                d["proof_unavailable"] = report.proof_unavailable;
                d["blocks_published"] = report.blocks_published;
                d["foreign_release_failures"] = report.foreign_release_failures;
                d["last_foreign_release_rc"] = report.last_foreign_release_rc;
                return nb::make_tuple(nb::str("available"), d);
            },
            "This context's workspace accounting as (status, fields). status is \"disabled\" when this "
            "context manages no workspace, \"unavailable\" when it does but its accounting could not be "
            "read, and \"available\" otherwise. The two failure statuses are distinct on purpose: a "
            "caller protecting teardown must refuse on \"unavailable\" rather than treat it as "
            "unmanaged. limit_bytes covers HOST argument staging and the pooled arena "
            "regions only (coverage_is_partial is always 1), so it is not a device-wide ceiling."
        )
        .def_prop_ro("_run_slot_grant", &ChipWorker::runtime_slot_count)
        .def_prop_ro(
            "automatic_admission", &ChipWorker::automatic_admission,
            "Whether this worker's context sizes its own run concurrency."
        )
        .def_prop_ro(
            "_admissible_run_resource_sets", &ChipWorker::admissible_run_resource_sets,
            "Capacity report for the parent worker's admission queue."
        )
        .def_prop_ro(
            "supports_concurrent_native_prepare", &ChipWorker::supports_concurrent_native_prepare,
            "Whether non-diagnostic native preparation may overlap one active run in another slot."
        )
        .def_prop_ro("_host_ddr_mapping_supported", &ChipWorker::host_ddr_mapping_supported)
        .def("_map_host_ddr", &ChipWorker::map_host_ddr, nb::call_guard<nb::gil_scoped_release>())
        .def("_unmap_host_ddr", &ChipWorker::unmap_host_ddr, nb::call_guard<nb::gil_scoped_release>())
        .def("_quiesce_host_uses", &ChipWorker::quiesce_host_uses, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro(
            "supports_joined_native_launch", &ChipWorker::supports_joined_native_launch,
            "Whether this worker may order one run's native submission behind another's right now. "
            "Both a runtime capability and a moment-to-moment fact about the device streams."
        )
        .def(
            "set_exported_device_regions_live", &ChipWorker::set_exported_device_regions_live, nb::arg("live"),
            "Declare whether this worker's host side still owns exported device regions. While it "
            "does, no run is ordered behind another: those regions are released before the child's "
            "device reset."
        )
        .def(
            "runtime_buffer_addr", &ChipWorker::runtime_buffer_addr, nb::arg("run"),
            "Snapshot of the native run's host storage address, or zero when unavailable."
        )
        .def(
            "retained_temp_addr", &ChipWorker::retained_temp_addr, nb::arg("slot_id"),
            "Retained temporary-buffer address held for one pipeline slot, or 0 "
            "while that slot holds none."
        )
        .def(
            "arena_bank_gm_heap_base", &ChipWorker::arena_bank_gm_heap_base, nb::arg("bank_id"),
            "Committed GM heap base of one arena bank on the bound runner, or 0 "
            "when that bank has never been committed."
        )
        .def_prop_ro(
            "aicpu_dlopen_count", &ChipWorker::aicpu_dlopen_count,
            "Number of distinct callable entries the AICPU has dlopened for on the "
            "bound device. Equals 0 when not initialized or the runtime "
            "variant lacks prepared-callable registration. Tests assert this to verify "
            "register_callable + repeated run do not redundantly dlopen."
        )
        .def_prop_ro(
            "host_dlopen_count", &ChipWorker::host_dlopen_count,
            "Number of host-side dlopens triggered by register_callable on "
            "host_build_graph variants. Mirrors aicpu_dlopen_count for the "
            "host-orchestration path; 0 on device-orch variants."
        )
        .def_prop_ro(
            "run_stream_set_create_count", &ChipWorker::run_stream_set_create_count,
            "Cumulative successful AICore stream creations in the runner's pool. "
            "Each new pair or replacement of a stale or retired AICore stream adds one. "
            "Reuse and bootstrap streams do not count. Simulation reports zero."
        )
        .def_prop_ro(
            "scheduler_runtime_mode", &ChipWorker::last_scheduler_runtime_mode,
            "Which device-side scheduler the most recent bind selected, as a "
            "SCHEDULER_RUNTIME_MODE_* value: 1 = resident pending, 2 = resident "
            "ready, 3 = legacy (graph task present), 4 = legacy (unsupported task "
            "shape). 0 means no selection was ever published -- which is the "
            "value every runtime other than the a5 host_build_graph one reports, "
            "because only it selects between schedulers. Latched by the runner: "
            "the runtime's own copy is cleared when a run releases its bindings."
        )
        .def_prop_ro(
            "scheduler_mode_publish_count", &ChipWorker::scheduler_mode_publish_count,
            "How many times this worker's binds have published a scheduler "
            "selection. Tells 'this bind selected again' apart from 'the latch "
            "still holds an earlier run's value', which the mode alone cannot."
        )
        .def_prop_ro(
            "unobserved_completed_run_count", &ChipWorker::unobserved_completed_run_count,
            "Calls whose completion this worker has recorded and whose result "
            "has not been delivered yet, including one a finalization already "
            "owns. Each call retains its native carrier until finalization "
            "releases it. The count can exceed the pipeline depth because an "
            "execution slot can be reused before result collection. A poll or "
            "wait must record the completion before the call counts."
        )
        .def_prop_ro(
            "unobserved_completed_run_high_water", &ChipWorker::unobserved_completed_run_high_water,
            "Largest unobserved_completed_run_count this worker has sampled. "
            "Sampled at every preparation and at every read of either property, "
            "so a backlog that grows and drains entirely between two samples is "
            "not recorded. Monotonic, which is what makes it usable as a test "
            "discriminator where the instantaneous count races the drain."
        )
        .def_prop_ro(
            "committed_device_memory", &ChipWorker::committed_device_memory,
            "Total device HBM (bytes) currently committed by this worker's "
            "MemoryAllocator (user tensors + pooled arenas + runtime buffers). "
            "Excludes HCCL/VMM comm windows. 0 when not "
            "initialized. Lets downstream runtimes subtract simpler's own HBM "
            "from their cache budget (it may be invisible to aclrtGetMemInfo)."
        )
        .def(
            "device_memory_info",
            [](const ChipWorker &self) {
                try {
                    return self.device_memory_info();
                } catch (const UnsupportedRuntimeOperation &e) {
                    PyErr_SetString(PyExc_NotImplementedError, e.what());
                    throw nb::python_error();
                }
            },
            "Return the ACL_HBM_MEM free/total byte snapshot for this worker's device."
        )
        .def_prop_ro(
            "supports_heap_sizing", &ChipWorker::supports_heap_sizing,
            "Whether this initialized runtime supports host-only HBG heap probing and pre-commit heap sizing."
        )
        .def(
            "_require_heap_sizing_supported",
            [](const ChipWorker &self, const std::string &op) {
                try {
                    nb::gil_scoped_release release;
                    self.require_heap_sizing_supported(op.c_str());
                } catch (const UnsupportedRuntimeOperation &e) {
                    PyErr_SetString(PyExc_NotImplementedError, e.what());
                    throw nb::python_error();
                }
            },
            nb::arg("op"), "Verify process/context/lifecycle readiness and that this runtime supports HBG heap sizing."
        )
        .def(
            "probe_heap",
            [](const ChipWorker &self, int32_t callable_id, const ChipStorageTaskArgs &args) {
                try {
                    nb::gil_scoped_release release;
                    return self.probe_heap(callable_id, &args);
                } catch (const UnsupportedRuntimeOperation &e) {
                    PyErr_SetString(PyExc_NotImplementedError, e.what());
                    throw nb::python_error();
                }
            },
            nb::arg("callable_id"), nb::arg("args"),
            "Run host-only HBG orchestration and heap planning without allocating or committing the device heap."
        )
        .def(
            "set_heap_capacity",
            [](ChipWorker &self, uint64_t heap_bytes) {
                try {
                    nb::gil_scoped_release release;
                    self.set_heap_capacity(heap_bytes);
                } catch (const UnsupportedRuntimeOperation &e) {
                    PyErr_SetString(PyExc_NotImplementedError, e.what());
                    throw nb::python_error();
                }
            },
            nb::arg("heap_bytes"), "Configure the HBG GM heap capacity before the first run commits the pool."
        )
        .def_prop_ro("has_fixed_memory_windows", &ChipWorker::has_fixed_memory_windows)
        .def(
            "get_fixed_memory_window",
            [](const ChipWorker &self, int32_t core_id, int32_t device_id) {
                try {
                    return self.get_fixed_memory_window(core_id, device_id);
                } catch (const UnsupportedRuntimeOperation &e) {
                    PyErr_SetString(PyExc_NotImplementedError, e.what());
                    throw nb::python_error();
                }
            },
            nb::arg("core_id"), nb::arg("device_id") = -1
        )
        .def("import_gm_range", &ChipWorker::import_gm_range)
        .def("release_gm_range", &ChipWorker::release_gm_range)
        .def("_adopt_device_storage", &adopt_device_storage)
        .def("_malloc_shareable", &allocate_shared_buffer, nb::arg("nbytes"), nb::arg("require_fabric") = false)
        .def(
            "_vmm_borrow",
            [](ChipWorker &worker, uint64_t base, uint64_t bytes, uint64_t token, bool retain) {
                if (token < CallerDeviceBuffers::EXTERNAL_BORROW_MIN_ID) {
                    throw std::invalid_argument("external buffer borrow token must have its high bit set");
                }
                if (retain) {
                    const ChipWorker::CallerDeviceSpan span{base, bytes};
                    if (!worker.borrow_caller_device_spans(token, &span, 1)) {
                        throw std::runtime_error("buffer is not a live owner allocation");
                    }
                } else {
                    worker.release_caller_device_borrow(token, false);
                }
            }
        )
        .def("malloc", &ChipWorker::malloc, nb::arg("size"))
        .def("free", &ChipWorker::free, nb::arg("ptr"))
        .def("copy_to", &ChipWorker::copy_to, nb::arg("dst"), nb::arg("src"), nb::arg("size"))
        .def("copy_from", &ChipWorker::copy_from, nb::arg("dst"), nb::arg("src"), nb::arg("size"))
        .def(
            "comm_init", &ChipWorker::comm_init, nb::arg("rank"), nb::arg("nranks"), nb::arg("rootinfo_path"),
            "Initialize a communicator for this rank.  ChipWorker owns ACL + stream "
            "lifetime internally (onboard drives ensure_acl_ready + aclrtCreateStream; "
            "sim ignores both).  Pair with comm_destroy for cleanup."
        )
        .def(
            "comm_alloc_windows", &ChipWorker::comm_alloc_windows, nb::arg("comm_handle"), nb::arg("win_size"),
            "Allocate per-rank windows and return the device CommContext pointer."
        )
        .def(
            "comm_get_local_window_base", &ChipWorker::comm_get_local_window_base, nb::arg("comm_handle"),
            "Return this rank's local window base address."
        )
        .def(
            "comm_get_window_size", &ChipWorker::comm_get_window_size, nb::arg("comm_handle"),
            "Return the actual per-rank window size (may differ from the hint)."
        )
        .def(
            "comm_derive_context", &ChipWorker::comm_derive_context, nb::arg("comm_handle"), nb::arg("rank_ids"),
            nb::arg("domain_rank"), nb::arg("window_offset"), nb::arg("window_size"),
            "Derive a domain-local CommContext from an allocated base communicator."
        )
        .def(
            "comm_alloc_domain_windows",
            [](ChipWorker &self, uint64_t comm_handle, uint64_t allocation_id, const std::vector<uint32_t> &rank_ids,
               uint32_t domain_rank, size_t window_size, uint64_t commit_flag_address, uint32_t workspace_mask,
               const std::string &host_shm_name, uint32_t urma_jetties_per_aiv, uint32_t urma_sq_depth,
               uint32_t ccu_mode, uint32_t rdma_qp_num, uint32_t rdma_base_port, const std::string &rdma_local_ip,
               bool retain_after_run) {
                if (commit_flag_address == 0 || commit_flag_address % alignof(uint64_t) != 0) {
                    throw std::invalid_argument("comm_alloc_domain_windows: commit flag address is invalid");
                }
                if (rdma_local_ip.size() >= 64 || rdma_local_ip.find('\0') != std::string::npos) {
                    throw std::invalid_argument("rdma_local_ip must fit the NUL-terminated workspace configuration");
                }
                CommWorkspaceConfig config{urma_jetties_per_aiv, urma_sq_depth,  ccu_mode,
                                           rdma_qp_num,          rdma_base_port, {}};
                std::memcpy(config.rdma_local_ip, rdma_local_ip.data(), rdma_local_ip.size());
                auto [device_ctx, local_window_base, actual_window_size] = self.comm_alloc_domain_windows(
                    comm_handle, allocation_id, rank_ids, domain_rank, window_size, workspace_mask,
                    reinterpret_cast<uint64_t *>(static_cast<uintptr_t>(commit_flag_address)), host_shm_name, &config,
                    retain_after_run
                );
                return nb::make_tuple(device_ctx, local_window_base, actual_window_size);
            },
            nb::arg("comm_handle"), nb::arg("allocation_id"), nb::arg("rank_ids"), nb::arg("domain_rank"),
            nb::arg("window_size"), nb::arg("commit_flag_address"), nb::arg("workspace_mask") = 0,
            nb::arg("host_shm_name") = "", nb::arg("urma_jetties_per_aiv") = 1, nb::arg("urma_sq_depth") = 0,
            nb::arg("ccu_mode") = uint32_t{COMM_CCU_MODE_SCHED}, nb::arg("rdma_qp_num") = 1,
            nb::arg("rdma_base_port") = 0, nb::arg("rdma_local_ip") = "", nb::arg("retain_after_run") = false,
            "Collectively allocate a fresh per-rank pool for a subset; returns "
            "(device_ctx, local_window_base, actual_window_size) for this rank. The ownership reply is 1 for retained "
            "resources or 2 for a confirmed rejection without resources; zero means no reply. Ownership does not "
            "imply a usable context."
        )
        .def("communication_cleanup_confirmed", &ChipWorker::communication_cleanup_confirmed)
        .def(
            "reclaim_stopped_ccu_owners", &ChipWorker::reclaim_stopped_ccu_owners,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("control_ccu_terminal", &ChipWorker::control_ccu_terminal, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "register_ccu_callable",
            [](ChipWorker &self, uint64_t comm_handle, uint64_t collective_id, int32_t callable_id,
               const std::vector<uint32_t> &rank_ids, uint32_t domain_rank, const nb::bytes &sdk_build_id,
               const nb::bytes &pto_isa_build_id, uint32_t workspace_mask, uint64_t allocation_id, uint32_t ccu_id) {
                if (sdk_build_id.size() != SIMPLER_CCU_BUILD_ID_SIZE ||
                    pto_isa_build_id.size() != SIMPLER_CCU_BUILD_ID_SIZE) {
                    throw std::invalid_argument("CCU build identities must each contain exactly 32 bytes");
                }
                simpler::ccu::ExpectedBuildIdentity identity{};
                std::memcpy(identity.sdk.data(), sdk_build_id.c_str(), identity.sdk.size());
                std::memcpy(identity.pto_isa.data(), pto_isa_build_id.c_str(), identity.pto_isa.size());
                return self.register_ccu_callable(
                    comm_handle, collective_id, callable_id, rank_ids, domain_rank, identity, workspace_mask,
                    allocation_id, ccu_id
                );
            },
            nb::arg("comm_handle"), nb::arg("collective_id"), nb::arg("callable_id"), nb::arg("rank_ids"),
            nb::arg("domain_rank"), nb::arg("sdk_build_id"), nb::arg("pto_isa_build_id"), nb::arg("workspace_mask") = 0,
            nb::arg("allocation_id") = 0, nb::arg("ccu_id") = UINT32_MAX
        )
        .def(
            "prepare_ccu_run_set", &ChipWorker::prepare_ccu_run_set, nb::arg("comm_handle"), nb::arg("registrations"),
            nb::arg("generation"), nb::arg("dispatch_id")
        )
        .def(
            "control_ccu_run_set", &ChipWorker::control_ccu_run_set, nb::arg("comm_handle"), nb::arg("run_set_id"),
            nb::arg("operation")
        )
        .def(
            "release_ccu_registration", &ChipWorker::release_ccu_registration, nb::arg("comm_handle"),
            nb::arg("registration_id")
        )
        .def(
            "prepare_ccu_run", &ChipWorker::prepare_ccu_run, nb::arg("comm_handle"), nb::arg("registration_id"),
            nb::arg("generation"), nb::arg("dispatch_id"), nb::arg("allocation_id")
        )
        .def(
            "control_ccu_run", &ChipWorker::control_ccu_run, nb::arg("comm_handle"), nb::arg("allocation_id"),
            nb::arg("operation"), nb::arg("generation")
        )
        .def(
            "comm_release_domain_windows", &ChipWorker::comm_release_domain_windows, nb::arg("comm_handle"),
            nb::arg("allocation_id"), nb::arg("rank_count"), nb::arg("domain_rank"),
            "Pair to comm_alloc_domain_windows: collectively release the per-rank pool."
        )
        .def(
            "comm_query_domain_fabric_handle",
            [](ChipWorker &self, uint64_t comm_handle, uint64_t allocation_id) {
                const auto handle = self.comm_query_domain_fabric_handle(comm_handle, allocation_id);
                return nb::bytes(handle.empty() ? "" : reinterpret_cast<const char *>(handle.data()), handle.size());
            },
            nb::arg("comm_handle"), nb::arg("allocation_id")
        )
        .def(
            "comm_abort_domain_windows", &ChipWorker::comm_abort_domain_windows, nb::arg("comm_handle"),
            nb::arg("allocation_id"), nb::arg("rank_count"), nb::arg("domain_rank"),
            "Locally roll back a domain the coordinating owner has never published to device users."
        )
        .def(
            "comm_global_domain_prepare",
            [](ChipWorker &self, uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size,
               uint32_t profile) {
                auto [descriptor, local_window_base, actual_window_size] =
                    self.comm_global_domain_prepare(domain_id, domain_rank, rank_count, window_size, profile);
                return nb::make_tuple(
                    nb::bytes(reinterpret_cast<const char *>(descriptor.data()), descriptor.size()), local_window_base,
                    actual_window_size
                );
            },
            nb::arg("domain_id"), nb::arg("domain_rank"), nb::arg("rank_count"), nb::arg("window_size"),
            nb::arg("profile"), "Create a Global CommDomain local window and return its transport descriptor."
        )
        .def(
            "comm_global_domain_import",
            [](ChipWorker &self, uint64_t domain_id, nb::bytes descriptors) {
                std::vector<uint8_t> descriptor_bytes(
                    reinterpret_cast<const uint8_t *>(descriptors.c_str()),
                    reinterpret_cast<const uint8_t *>(descriptors.c_str()) + descriptors.size()
                );
                return self.comm_global_domain_import(domain_id, descriptor_bytes);
            },
            nb::arg("domain_id"), nb::arg("descriptors"),
            "Import a rank-ordered Global CommDomain descriptor table and return the device context."
        )
        .def(
            "comm_global_domain_release", &ChipWorker::comm_global_domain_release, nb::arg("domain_id"),
            "Release the owner window after the coordinator confirms unmap on every participating rank."
        )
        .def(
            "comm_global_domain_unmap", &ChipWorker::comm_global_domain_unmap, nb::arg("domain_id"),
            "Revoke peer imports after tasks using the domain have stopped, retaining the owner window."
        )
        .def("comm_barrier", &ChipWorker::comm_barrier, nb::arg("comm_handle"), "Synchronize all ranks.")
        .def(
            "comm_destroy", &ChipWorker::comm_destroy, nb::arg("comm_handle"),
            "Destroy the communicator and release its resources."
        )
        .def("comm_destroy_all", &ChipWorker::comm_destroy_all, "Destroy all owned communicators in LIFO order.");

    // --- Standalone blob helpers ---

    m.def(
        "scalar_to_uint64", &encode_scalar, nb::arg("value"),
        "Bit-encode a Python int, float, bool, or ctypes scalar into the uint64 a scalar slot "
        "stores, matching C++ to_u64() bit for bit. A ctypes scalar is read at its own width and "
        "zero-extended, so ctypes.c_int8(-1) is 0xFF rather than a sign-extended 0xFF..FF; the "
        "admitted ctypes types are c_int8..c_uint64, c_float, c_double and c_bool in host byte "
        "order, and a pointer type, a character type, or a byte-order-qualified variant such as "
        "c_uint32.__ctype_be__ is refused. A native Python float narrows to IEEE-754 single "
        "precision and zero-extends, and a finite value out of single-precision range raises "
        "rather than becoming an infinity; pass ctypes.c_double for full precision, or another "
        "ctypes scalar for exact width."
    );

    // ImportRegistry owns this table under its lock. Its values are the live Python
    // ImportedBuffer objects, so changing or removing a mapping takes effect immediately.
    using RegisteredImports = std::unordered_map<CanonicalIdentity, nb::object, CanonicalIdentityHash>;
    nb::bind_map<RegisteredImports, nb::rv_policy::copy>(m, "_RegisteredImports")
        .def(
            "get",
            [](const RegisteredImports &live, const CanonicalIdentity &key) -> nb::object {
                auto found = live.find(key);
                if (found == live.end()) return nb::none();
                return found->second;
            }
        )
        .def(
            "materialize",
            [](const RegisteredImports &live, const TaskArgs &args, bool host_mappings, nb::callable resolve,
               bool wse) -> nb::object {
                const nb::str descriptor_key("descriptor"), base_key("base"), space_key("address_space");
                auto fill = [&](auto &out) {
                    std::exception_ptr conversion_error;
                    const int32_t count = args.tensor_count();
                    for (int32_t i = 0; i < count; ++i) {
                        // Resolver callbacks can resize the argument vector and invalidate its references.
                        const auto tensor = args.tensor(i);
                        const auto request = args.transfer(i);
                        nb::object imported;
                        const bool host_fd =
                            static_cast<BackendKind>(tensor.buffer.backend_kind) == BackendKind::SHARED_FD_SLICE;
                        if (request != TensorTransfer::MAP && !(host_mappings && host_fd)) {
                            auto found = live.find(tensor.buffer.identity);
                            if (found != live.end()) {
                                auto desc = nb::getattr(found->second, descriptor_key);
                                if (!desc.is_none() && nb::cast<const BufferDescriptor &>(desc) == tensor.buffer)
                                    imported = found->second;
                            }
                        }

                        // A miss can insert a new entry. No iterator survives a call to the resolver.
                        nb::object binding;
                        if (!imported.is_valid()) {
                            binding = resolve(nb::cast(tensor, nb::rv_policy::copy), request);
                            validate_chip_bindings(args, static_cast<size_t>(count));
                        }
                        // Import errors take precedence over conversion errors, including for later arguments.
                        if (conversion_error) continue;
                        try {
                            if (imported.is_valid()) {
                                out.add_tensor(materialize_one(
                                    tensor, args.tag(i), request, nb::cast<uint64_t>(nb::getattr(imported, base_key)),
                                    nb::cast<int>(nb::getattr(imported, space_key)), static_cast<int>(request)
                                ));
                            } else {
                                out.add_tensor(
                                    materialize_one(tensor, args.tag(i), request, nb::cast<nb::tuple>(binding))
                                );
                            }
                        } catch (...) {
                            conversion_error = std::current_exception();
                        }
                    }
                    validate_chip_bindings(args, static_cast<size_t>(count));
                    if (conversion_error) std::rethrow_exception(conversion_error);
                    for (int32_t i = 0; i < args.scalar_count(); ++i)
                        out.add_scalar(args.scalar(i));
                };
                if (wse) {
                    auto result = allocate_chip_args<wse::ChipArgs>();
                    fill(*nb::inst_ptr<wse::ChipArgs>(result));
                    return result;
                }
                auto result = allocate_chip_args<ChipStorageTaskArgs>();
                fill(*nb::inst_ptr<ChipStorageTaskArgs>(result));
                return result;
            },
            nb::arg("args"), nb::arg("host_mappings"), nb::arg("resolve"), nb::arg("wse") = false
        );

    m.def(
        "materialize_task_args",
        [](const TaskArgs &args, nb::list resolved) {
            validate_chip_bindings(args, resolved.size());
            auto result = allocate_chip_args<ChipStorageTaskArgs>();
            auto &out = *nb::inst_ptr<ChipStorageTaskArgs>(result);
            for (int32_t i = 0; i < args.tensor_count(); i++) {
                out.add_tensor(
                    materialize_one(args.tensor(i), args.tag(i), args.transfer(i), nb::cast<nb::tuple>(resolved[i]))
                );
            }
            for (int32_t i = 0; i < args.scalar_count(); i++) {
                out.add_scalar(args.scalar(i));
            }
            return result;
        },
        nb::arg("args"), nb::arg("resolved"),
        "Materialize TaskArgs into the default ChipStorageTaskArgs layout for A2/A3, A5 and A6. "
        "Each tensor is bound through the corresponding resolved list entry "
        "(base, address_space, execution_transfer). "
        "MAP entries require DEVICE/NONE; native requests preserve placement and transfer. "
        "The caller retains the validated registration and backing through execution. "
        "The byte offset is applied once, and strided views retain their geometry."
    );

    m.def("_read_group_member", [](nb::handle data, size_t rank, size_t count, uint64_t generation) {
        PyBufferView view(data);
        return read_group_member(static_cast<const uint8_t *>(view.data()), view.size(), rank, count, generation);
    });

    auto reconstruct_task_args = [](const TaskArgsView &view) -> TaskArgs {
        TaskArgs args;
        args.reserve(view.tensor_count, view.scalar_count);
        for (int32_t i = 0; i < view.tensor_count; i++) {
            TensorTransfer request;
            TensorArgType tag;
            const Tensor tensor = view.tensors(i, &request, &tag);
            args.add_tensor(tensor, tag, request);
        }
        for (int32_t i = 0; i < view.scalar_count; i++) {
            args.add_scalar(view.scalars[i]);
        }
        std::vector<CcuTaskBinding> bindings;
        for (uint32_t i = 0; i < view.ccu_binding_count; ++i)
            bindings.push_back(view.ccu_binding(i));
        args.set_ccu_bindings(std::move(bindings));
        std::vector<CallableReference> refs;
        refs.reserve(view.callable_ref_count);
        for (uint32_t i = 0; i < view.callable_ref_count; ++i)
            refs.push_back(view.callable_ref(i));
        args.set_callable_refs(std::move(refs));
        return args;
    };

    m.def(
        "_write_args_to_bytes",
        [](const TaskArgs &args) -> nb::bytes {
            const size_t size = task_args_blob_size(args);
            std::string out(size, '\0');
            write_blob(reinterpret_cast<uint8_t *>(out.data()), args);
            return nb::bytes(out.data(), out.size());
        },
        nb::arg("args"), "Serialize a TaskArgs into the wire blob format used by read_args_from_blob."
    );

    m.def(
        "_read_args_from_bytes",
        [reconstruct_task_args](nb::bytes data) -> TaskArgs {
            TaskArgsView view = read_blob(reinterpret_cast<const uint8_t *>(data.c_str()), data.size());
            return reconstruct_task_args(view);
        },
        nb::arg("data"), "Reconstruct a TaskArgs from bytes serialized by _write_args_to_bytes."
    );

    m.def(
        "read_args_from_blob",
        [reconstruct_task_args](uint64_t blob_ptr, size_t capacity) -> TaskArgs {
            TaskArgsView view = read_blob(reinterpret_cast<const uint8_t *>(blob_ptr), capacity);
            return reconstruct_task_args(view);
        },
        nb::arg("blob_ptr"), nb::arg("capacity"),
        "Reconstruct a TaskArgs from the length-prefixed blob at blob_ptr. `capacity` bounds how far "
        "the reader may walk and belongs to the caller's mapping — the mailbox frame's args region, "
        "or the length of a buffer the caller owns. Every element is gated by validate_tensor on the "
        "way out. Tags are not preserved (the wire format strips them)."
    );

    nb::class_<RegionVmmExport>(m, "_RegionVmmExport")
        .def_ro("device_addr", &RegionVmmExport::device_addr)
        .def_ro("mapping_bytes", &RegionVmmExport::mapping_bytes)
        .def_ro("shareable_handle", &RegionVmmExport::shareable_handle)
        .def_ro("superpod_id", &RegionVmmExport::superpod_id)
        .def_prop_ro(
            "fabric_handle",
            [](const RegionVmmExport &v) {
                return nb::bytes(v.fabric_handle.data(), v.fabric_handle.size());
            }
        )
        .def_ro("registry_handle", &RegionVmmExport::registry_handle);

    nb::class_<RegionVmmInspect>(m, "_RegionVmmInspect")
        .def_ro("present", &RegionVmmInspect::present)
        .def_ro("device_id", &RegionVmmInspect::device_id)
        .def_ro("device_addr", &RegionVmmInspect::device_addr)
        .def_ro("mapping_bytes", &RegionVmmInspect::mapping_bytes)
        .def_ro("shareable_handle", &RegionVmmInspect::shareable_handle)
        .def_ro("physical_handle", &RegionVmmInspect::physical_handle)
        .def_ro("physical_allocated", &RegionVmmInspect::physical_allocated)
        .def_ro("va_reserved", &RegionVmmInspect::va_reserved)
        .def_ro("mapped", &RegionVmmInspect::mapped)
        .def_ro("exported", &RegionVmmInspect::exported)
        .def_ro("unmap_attempted", &RegionVmmInspect::unmap_attempted)
        .def_ro("unmap_complete", &RegionVmmInspect::unmap_complete)
        .def_ro("va_release_attempted", &RegionVmmInspect::va_release_attempted)
        .def_ro("va_release_complete", &RegionVmmInspect::va_release_complete)
        .def_ro("physical_free_attempted", &RegionVmmInspect::physical_free_attempted)
        .def_ro("physical_free_complete", &RegionVmmInspect::physical_free_complete)
        .def_ro("release_once_done", &RegionVmmInspect::release_once_done)
        .def_ro("first_cleanup_failure", &RegionVmmInspect::first_cleanup_failure)
        .def_ro("local_cleanup_details", &RegionVmmInspect::local_cleanup_details);

    nb::class_<RegionHandle>(m, "_RegionHandle")
        .def("__int__", &RegionHandle::value)
        .def_prop_ro(
            "counter_access", &RegionHandle::counter_access,
            "Return the effective onboard counter access: 'map', 'copy', or 'none' for other imports."
        );

    m.def("_buffer_import_vmm", [](int device, uint64_t shareable, uint64_t size, const std::string &token) {
        void *context = acl_api().current_context_with_check(device);
        return import_onboard_region(
            device, shareable, size, token, "invalid buffer device", "invalid mapping size",
            "missing buffer export identity", context
        );
    });
    m.def("_fabric_import_device", [](int64_t superpod_id) {
        auto &api = acl_api();
        const int device = api.current_device_with_check();
        if (api.superpod(device) != superpod_id) throw std::invalid_argument("Fabric SuperPoD mismatch");
        return device;
    });
    m.def("_buffer_import_fabric", [](int device, const nb::bytes &shareable, uint64_t size, const std::string &token) {
        if (shareable.size() == 0) throw std::invalid_argument("empty ACL fabric handle");
        void *context = acl_api().current_context_with_check(device);
        return import_onboard_region(
            device, 0, size, token, "invalid domain window device", "invalid window mapping size",
            "missing domain window lease identity", context, {shareable.c_str(), shareable.size()}
        );
    });
    m.def("_buffer_mapped_base", [](uint64_t handle) {
        auto lease = region_registry().lease(handle);
        if (acl_api().current_context_with_check(lease->device_id) != lease->borrowed_context) {
            throw std::invalid_argument("buffer mapping belongs to another ACL context");
        }
        if (!lease->vmm_mapped) {
            throw std::runtime_error("buffer mapping is partially closed; finish cleanup before releasing the lease");
        }
        return lease->device_addr;
    });
    m.def(
        "_buffer_close_vmm",
        [](uint64_t handle) {
            region_registry().close(handle, true);
        },
        nb::arg("handle"), nb::call_guard<nb::gil_scoped_release>(),
        "Close an imported buffer without discarding unfinished cleanup."
    );

    m.def(
        "_region_import_sim",
        [](const std::string &token, uint64_t mapping_bytes, const std::string &owner_token) -> RegionHandle {
            return import_sim_region(
                token, mapping_bytes, owner_token, "mapped-region sim import requires a positive mapping size",
                "mapped-region import requires a non-empty owner token", "mapped-region sim import shm_open failed",
                "mapped-region sim import mmap failed: "
            );
        },
        nb::arg("token"), nb::arg("mapping_bytes"), nb::arg("owner_token"), nb::call_guard<nb::gil_scoped_release>(),
        "Import a sim POSIX shm mapped region."
    );
    m.def(
        "_region_import_onboard",
        [](int device_id, uint64_t shareable_handle, uint64_t mapping_bytes, const std::string &owner_token,
           bool map_counters, bool copy_counter) -> RegionHandle {
            return import_onboard_region(
                device_id, shareable_handle, mapping_bytes, owner_token,
                "onboard mapped-region import requires a non-negative device id",
                "onboard mapped-region import requires a positive mapping size",
                "mapped-region import requires a non-empty owner token", nullptr, {}, map_counters, copy_counter
            );
        },
        nb::arg("device_id"), nb::arg("shareable_handle"), nb::arg("mapping_bytes"), nb::arg("owner_token"),
        nb::arg("map_counters") = false, nb::arg("copy_counter") = false, nb::call_guard<nb::gil_scoped_release>(),
        "Import a VMM range for payload copies or counter access. "
        "With map_counters, try direct Host access and fall back to four-byte copies."
    );
    m.def(
        "_region_close",
        [](uint64_t handle) {
            close_region(handle);
        },
        nb::arg("handle"), nb::call_guard<nb::gil_scoped_release>(), "Close a mapped-region handle."
    );
    m.def(
        "_region_active_leases",
        [](uint64_t handle) {
            return region_registry().active_leases(handle);
        },
        nb::arg("handle"), "Return the number of in-flight native operations holding this mapped region."
    );
    m.def(
        "_region_closing_for_test",
        [](uint64_t handle) {
            return region_registry().closing(handle);
        },
        nb::arg("handle"), "Report whether close is waiting for mapped-region leases."
    );
    m.def(
        "_region_take_cleanup_error",
        [](const std::string &owner_token) {
            if (owner_token.empty()) {
                throw std::invalid_argument("cleanup-error lookup requires a non-empty owner token");
            }
            return region_cleanup_errors().take(owner_token);
        },
        nb::arg("owner_token"), "Take a mapped-region cleanup error for one owner."
    );
    m.def(
        "_region_peek_cleanup_error",
        [](const std::string &owner_token) {
            if (owner_token.empty()) {
                throw std::invalid_argument("cleanup-error lookup requires a non-empty owner token");
            }
            return region_cleanup_errors().peek(owner_token);
        },
        nb::arg("owner_token"), "Read one mapped-region cleanup error without consuming it."
    );
    m.def(
        "_region_ack_cleanup_error",
        [](const std::string &owner_token, const std::string &observed) {
            if (owner_token.empty()) {
                throw std::invalid_argument("cleanup-error acknowledgement requires an owner token");
            }
            region_cleanup_errors().acknowledge(owner_token, observed);
        },
        nb::arg("owner_token"), nb::arg("observed"), "Acknowledge a mapped-region cleanup error."
    );
    m.def(
        "_region_record_cleanup_error_for_test",
        [](const std::string &owner_token, const std::string &message) {
            if (owner_token.empty()) {
                throw std::invalid_argument("cleanup-error injection requires a non-empty owner token");
            }
            region_cleanup_errors().record(owner_token, message);
        },
        nb::arg("owner_token"), nb::arg("message"), "Inject one owner-scoped mapped-region cleanup error."
    );
    m.def(
        "_region_fail_next_registry_insert_for_test",
        []() {
            region_registry().fail_next_insert_for_test();
        },
        "Inject one mapped-region registry insertion failure before opening or mapping the backing."
    );
    m.def(
        "_host_vmm_copy_to",
        [](uint64_t handle, uint64_t mapping_offset, uint64_t host_ptr, uint64_t nbytes) {
            if (host_ptr == 0) {
                throw std::invalid_argument("host_vmm_copy_to host_ptr must be nonzero");
            }
            RegionLease mapping = region_registry().lease(handle);
            mapping->copy_to(mapping_offset, reinterpret_cast<const void *>(static_cast<uintptr_t>(host_ptr)), nbytes);
        },
        nb::arg("handle"), nb::arg("mapping_offset"), nb::arg("host_ptr"), nb::arg("nbytes"),
        nb::call_guard<nb::gil_scoped_release>(), "Copy host bytes into an imported mapped-region byte range."
    );
    m.def(
        "_host_vmm_copy_to_with_delay_for_test",
        [](uint64_t handle, uint64_t mapping_offset, uint64_t host_ptr, uint64_t nbytes, uint64_t delay_ms) {
            if (host_ptr == 0) {
                throw std::invalid_argument("host_vmm_copy_to host_ptr must be nonzero");
            }
            RegionLease mapping = region_registry().lease(handle);
            mapping->copy_to(mapping_offset, reinterpret_cast<const void *>(static_cast<uintptr_t>(host_ptr)), nbytes);
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        },
        nb::arg("handle"), nb::arg("mapping_offset"), nb::arg("host_ptr"), nb::arg("nbytes"), nb::arg("delay_ms"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Copy host bytes into an imported mapped-region byte range while holding the native lease for tests."
    );
    m.def(
        "_host_vmm_copy_from",
        [](uint64_t handle, uint64_t mapping_offset, uint64_t host_ptr, uint64_t nbytes) {
            if (host_ptr == 0) {
                throw std::invalid_argument("host_vmm_copy_from host_ptr must be nonzero");
            }
            RegionLease mapping = region_registry().lease(handle);
            mapping->copy_from(reinterpret_cast<void *>(static_cast<uintptr_t>(host_ptr)), mapping_offset, nbytes);
        },
        nb::arg("handle"), nb::arg("mapping_offset"), nb::arg("host_ptr"), nb::arg("nbytes"),
        nb::call_guard<nb::gil_scoped_release>(), "Copy imported mapped-region bytes into host memory."
    );
    m.def(
        "_region_counter_notify",
        [](uint64_t handle, uint64_t counter_offset, int32_t value, int op) {
            RegionLease mapping = region_registry().lease(handle);
            mapping->notify_counter(counter_offset, value, checked_region_notify_op(op));
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("value"), nb::arg("op"),
        nb::call_guard<nb::gil_scoped_release>(), "Store or add one imported signal counter."
    );
    m.def(
        "_region_counter_test",
        [](uint64_t handle, uint64_t counter_offset, int32_t operand, int cmp) -> std::tuple<bool, int32_t> {
            RegionLease mapping = region_registry().lease(handle);
            return mapping->test_counter(counter_offset, operand, checked_region_wait_cmp(cmp));
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("operand"), nb::arg("cmp"),
        nb::call_guard<nb::gil_scoped_release>(), "Load and compare one imported signal counter."
    );
    m.def(
        "_region_counter_wait",
        [](uint64_t handle, uint64_t counter_offset, int32_t operand, int cmp,
           uint64_t timeout_ns) -> std::tuple<int, int, int32_t, bool, std::string> {
            RegionLease mapping = region_registry().lease(handle);
            return mapping->wait_counter(counter_offset, operand, checked_region_wait_cmp(cmp), timeout_ns);
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("operand"), nb::arg("cmp"), nb::arg("timeout_ns"),
        nb::call_guard<nb::gil_scoped_release>(), "Poll one imported signal counter until match or timeout."
    );

    m.def(
        "_worker_host_mapped_region_import_sim",
        [](const std::string &token, uint64_t mapping_bytes, const std::string &owner_token) -> RegionHandle {
            return import_sim_region(
                token, mapping_bytes, owner_token,
                "L3-L2 sim L3 Host mapped-region import requires a positive mapping size",
                "L3-L2 mapped-region import requires a non-empty Worker owner token",
                "L3-L2 sim L3 Host mapped-region import shm_open failed",
                "L3-L2 sim L3 Host mapped-region import mmap failed: "
            );
        },
        nb::arg("token"), nb::arg("mapping_bytes"), nb::arg("owner_token"), nb::call_guard<nb::gil_scoped_release>(),
        "Import a sim L3-L2 POSIX shm region for L3 Host mapped-region access."
    );
    m.def(
        "_worker_host_counter_map_supported",
        [](int device_id) {
            try {
                return device_id >= 0 && acl_api().aclrtMemSetAccess != nullptr;
            } catch (const std::runtime_error &) {
                // Planning can run without an installed or initialized CANN runtime.
                return false;
            }
        },
        nb::arg("device_id"), nb::call_guard<nb::gil_scoped_release>(),
        "Check whether the runtime exposes aclrtMemSetAccess for a Host counter grant attempt."
    );
    m.def(
        "_worker_host_mapped_region_bind_device",
        [](int device_id) {
            acl_api().bind_device_with_check(device_id);
        },
        nb::arg("device_id"), nb::call_guard<nb::gil_scoped_release>(),
        "Bind the Host device context before provider allocation."
    );
    m.def(
        "_worker_host_mapped_region_import_onboard",
        [](int device_id, uint64_t shareable_handle, uint64_t mapping_bytes, const std::string &owner_token,
           bool map_counters, bool copy_counter) -> RegionHandle {
            return import_onboard_region(
                device_id, shareable_handle, mapping_bytes, owner_token,
                "L3-L2 onboard mapped-region import requires a non-negative device id",
                "L3-L2 onboard mapped-region import requires a positive mapping size",
                "L3-L2 mapped-region import requires a non-empty Worker owner token", nullptr, {}, map_counters,
                copy_counter
            );
        },
        nb::arg("device_id"), nb::arg("shareable_handle"), nb::arg("mapping_bytes"), nb::arg("owner_token"),
        nb::arg("map_counters") = false, nb::arg("copy_counter") = false, nb::call_guard<nb::gil_scoped_release>(),
        "Import an L2-owned VMM range for payload copies or counter access. "
        "With map_counters, the link and Host grant results determine the effective counter access."
    );
    m.def(
        "_worker_host_mapped_region_close",
        [](uint64_t handle) {
            close_region(handle);
        },
        nb::arg("handle"), nb::call_guard<nb::gil_scoped_release>(), "Close an L3 Host mapped-region handle."
    );
    m.def(
        "_worker_host_mapped_region_close_owner",
        [](const std::string &owner_token) {
            region_registry().close_owner(owner_token);
            region_cleanup_errors().take(owner_token);
        },
        nb::arg("owner_token"), nb::call_guard<nb::gil_scoped_release>(),
        "Close mappings whose import did not return a handle to the Region owner."
    );
    m.def(
        "_worker_host_mapped_region_owner_waiting_for_initialization_for_test",
        [](const std::string &owner_token) {
            return region_registry().owner_waiting_for_initialization(owner_token);
        },
        nb::arg("owner_token"), "Report whether owner close is waiting for a native import."
    );
    m.def(
        "_worker_host_mapped_region_mapped_base",
        [](uint64_t handle) -> uint64_t {
            RegionLease mapping = region_registry().lease(handle);
            return mapping->device_addr;
        },
        nb::arg("handle"), "Return the mapped base VA for one L3 Host mapped-region handle."
    );
    m.def(
        "_worker_host_mapped_region_active_leases",
        [](uint64_t handle) {
            return region_registry().active_leases(handle);
        },
        nb::arg("handle"), "Return the number of in-flight native operations holding this mapped region."
    );
    m.def(
        "_worker_host_mapped_region_closing_for_test",
        [](uint64_t handle) {
            return region_registry().closing(handle);
        },
        nb::arg("handle"), "Report whether close is waiting for L3 Host mapped-region leases."
    );
    m.def(
        "_worker_host_mapped_region_take_cleanup_error",
        [](const std::string &owner_token) {
            if (owner_token.empty()) {
                throw std::invalid_argument("L3-L2 cleanup-error lookup requires a non-empty Worker owner token");
            }
            return region_cleanup_errors().take(owner_token);
        },
        nb::arg("owner_token"),
        "Take a cleanup error recorded by an unadopted native mapped-region owner for one Worker."
    );
    m.def(
        "_worker_host_mapped_region_peek_cleanup_error",
        [](const std::string &owner_token) {
            if (owner_token.empty()) {
                throw std::invalid_argument("L3-L2 cleanup-error lookup requires a non-empty Worker owner token");
            }
            return region_cleanup_errors().peek(owner_token);
        },
        nb::arg("owner_token"), "Read one Worker's mapped-region cleanup error without consuming it."
    );
    m.def(
        "_worker_host_mapped_region_ack_cleanup_error",
        [](const std::string &owner_token, const std::string &observed) {
            if (owner_token.empty()) {
                throw std::invalid_argument("L3-L2 cleanup-error acknowledgement requires a Worker owner token");
            }
            region_cleanup_errors().acknowledge(owner_token, observed);
        },
        nb::arg("owner_token"), nb::arg("observed"),
        "Acknowledge the mapped-region cleanup error already published by one Worker."
    );
    m.def(
        "_worker_host_mapped_region_record_cleanup_error_for_test",
        [](const std::string &owner_token, const std::string &message) {
            if (owner_token.empty()) {
                throw std::invalid_argument("L3-L2 cleanup-error injection requires a non-empty Worker owner token");
            }
            region_cleanup_errors().record(owner_token, message);
        },
        nb::arg("owner_token"), nb::arg("message"), "Inject one Worker-owned mapped-region cleanup error."
    );
    m.def(
        "_worker_host_mapped_region_fail_next_registry_insert_for_test",
        []() {
            region_registry().fail_next_insert_for_test();
        },
        "Inject one mapped-region registry insertion failure before opening or mapping the backing."
    );
    m.def(
        "_worker_host_mapped_payload_write",
        [](uint64_t handle, uint64_t payload_offset, uint64_t host_ptr, uint64_t nbytes) {
            if (host_ptr == 0) {
                throw std::invalid_argument("L3-L2 payload_write host_ptr must be nonzero");
            }
            RegionLease mapping = region_registry().lease(handle);
            mapping->copy_to(payload_offset, reinterpret_cast<const void *>(static_cast<uintptr_t>(host_ptr)), nbytes);
        },
        nb::arg("handle"), nb::arg("payload_offset"), nb::arg("host_ptr"), nb::arg("nbytes"),
        nb::call_guard<nb::gil_scoped_release>(), "Copy L3 Host bytes into an imported L3-L2 payload range."
    );
    m.def(
        "_worker_host_mapped_payload_read",
        [](uint64_t handle, uint64_t payload_offset, uint64_t host_ptr, uint64_t nbytes) {
            if (host_ptr == 0) {
                throw std::invalid_argument("L3-L2 payload_read host_ptr must be nonzero");
            }
            RegionLease mapping = region_registry().lease(handle);
            mapping->copy_from(reinterpret_cast<void *>(static_cast<uintptr_t>(host_ptr)), payload_offset, nbytes);
        },
        nb::arg("handle"), nb::arg("payload_offset"), nb::arg("host_ptr"), nb::arg("nbytes"),
        nb::call_guard<nb::gil_scoped_release>(), "Copy imported L3-L2 payload bytes into L3 Host memory."
    );
    m.def(
        "_worker_host_mapped_counter_notify",
        [](uint64_t handle, uint64_t counter_offset, int32_t value, int op) {
            RegionLease mapping = region_registry().lease(handle);
            mapping->notify_counter(counter_offset, value, checked_region_notify_op(op));
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("value"), nb::arg("op"),
        nb::call_guard<nb::gil_scoped_release>(), "Store or add one L3 Host-side L3-L2 signal counter."
    );
    m.def(
        "_worker_host_mapped_counter_test",
        [](uint64_t handle, uint64_t counter_offset, int32_t operand, int cmp) -> std::tuple<bool, int32_t> {
            RegionLease mapping = region_registry().lease(handle);
            return mapping->test_counter(counter_offset, operand, checked_region_wait_cmp(cmp));
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("operand"), nb::arg("cmp"),
        nb::call_guard<nb::gil_scoped_release>(), "Load and compare one L3 Host-side L3-L2 signal counter."
    );
    m.def(
        "_worker_host_mapped_counter_wait",
        [](uint64_t handle, uint64_t counter_offset, int32_t operand, int cmp,
           uint64_t timeout_ns) -> std::tuple<int, int, int32_t, bool, std::string> {
            RegionLease mapping = region_registry().lease(handle);
            return mapping->wait_counter(counter_offset, operand, checked_region_wait_cmp(cmp), timeout_ns);
        },
        nb::arg("handle"), nb::arg("counter_offset"), nb::arg("operand"), nb::arg("cmp"), nb::arg("timeout_ns"),
        nb::call_guard<nb::gil_scoped_release>(), "Poll one L3 Host-side L3-L2 signal counter until match or timeout."
    );
    m.def(
        "_region_vmm_granularity",
        [](int device_id) -> uint64_t {
            return region_vmm_query_granularity(device_id);
        },
        nb::arg("device_id"), nb::call_guard<nb::gil_scoped_release>(),
        "Provider/consumer runtime VMM granularity for one device."
    );
    m.def(
        "_region_vmm_begin",
        [](int device_id) -> uint64_t {
            return region_vmm_begin(device_id);
        },
        nb::arg("device_id"), nb::call_guard<nb::gil_scoped_release>(),
        "Insert an empty native VMM owner record with no physical side effect."
    );
    m.def(
        "_region_vmm_allocate_export",
        [](uint64_t handle, uint64_t logical_bytes) -> RegionVmmExport {
            return region_vmm_allocate_export(handle, logical_bytes);
        },
        nb::arg("handle"), nb::arg("logical_bytes"), nb::call_guard<nb::gil_scoped_release>(),
        "Physically allocate, map, and export one native VMM record without rollback."
    );
    m.def(
        "_region_vmm_release",
        [](uint64_t handle, bool retry_safe_only) {
            region_vmm_release(handle, retry_safe_only);
        },
        nb::arg("handle"), nb::arg("retry_safe_only") = false, nb::call_guard<nb::gil_scoped_release>(),
        "Make one dependency-aware cleanup pass and delete the record only after complete success."
    );
    m.def(
        "_region_vmm_zero_bytes",
        [](uint64_t handle, uint64_t offset, uint64_t nbytes) {
            region_vmm_zero_range(handle, offset, nbytes);
        },
        nb::arg("handle"), nb::arg("offset"), nb::arg("nbytes"), nb::call_guard<nb::gil_scoped_release>(),
        "Zero a mapped native VMM byte range."
    );
    m.def(
        "_region_vmm_inspect",
        [](uint64_t handle) -> RegionVmmInspect {
            return region_vmm_inspect(handle);
        },
        nb::arg("handle"), "Inspect one native VMM ledger record."
    );
    m.def(
        "_region_vmm_test_use_fake_driver",
        []() {
            region_vmm_test_use_fake_driver();
        },
        "Route native VMM physical calls through the in-process fake driver."
    );
    m.def(
        "_region_vmm_test_reset_hooks",
        []() {
            region_vmm_test_reset_hooks();
        },
        "Clear native VMM fail-injection and issued-op logs without dropping live records."
    );
    m.def(
        "_region_vmm_test_fail_stage",
        [](const std::string &stage, const std::string &when) {
            region_vmm_test_fail_stage(stage, when);
        },
        nb::arg("stage"), nb::arg("when"),
        "Fail one native VMM stage before issue, after commit, or in the fake driver."
    );
    m.def(
        "_region_vmm_test_set_unmap_already_gone",
        []() {
            region_vmm_test_set_unmap_already_gone();
        },
        "Make the next fake unmap report a backend-defined already-gone outcome."
    );
    m.def(
        "_region_vmm_test_issued_ops",
        []() -> std::vector<std::string> {
            return region_vmm_issued_ops();
        },
        "Return native VMM driver operations issued since the last hook reset."
    );
    m.def(
        "_region_vmm_test_live_handles",
        []() -> std::vector<uint64_t> {
            return region_vmm_live_handles();
        },
        "Return currently retained native VMM registry handles."
    );
    m.def(
        "_region_vmm_test_fake_bytes",
        [](uint64_t handle) -> std::vector<uint8_t> {
            return region_vmm_test_fake_bytes(handle);
        },
        nb::arg("handle"), "Return fake-driver VA backing bytes for one native VMM record."
    );
    m.attr("_HBG_MIN_HEAP_BYTES") = static_cast<uint64_t>(SIMPLER_HBG_MIN_HEAP_BYTES);
    m.attr("_HBG_MAX_HEAP_BYTES") = static_cast<uint64_t>(SIMPLER_HBG_MAX_HEAP_BYTES);
    bind_worker(m);
}
