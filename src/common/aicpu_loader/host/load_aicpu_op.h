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
 * @file load_aicpu_op.h
 * @brief Host-side AICPU operation loader.
 *
 * Three-phase architecture:
 *
 *   1. BootstrapDispatcher (per-DeviceRunner): bundles dispatcher
 *      SO bytes + runtime SO bytes into a single
 *      `rtAicpuKernelLaunchExWithArgs` (kernel_type =
 *      `KERNEL_TYPE_AICPU_KFC`) targeting libaicpu_extend_kernels. Our
 *      dispatcher then writes the runtime SO to
 *      `<preinstall>/<hostPid>_<localDeviceId>/simpler_inner_<fp>_<device_id>.so`
 *      using sched-thread (HwHiAiUser) write permission. The dispatcher SO
 *      bootstrap load is managed by CANN.
 *
 *   2. Init (per-DeviceRunner): JSON-registers the runtime SO via
 *      `rtsBinaryLoadFromFile` (cpuKernelMode=0, kernelSo points at the
 *      preinstall basename), then resolves runtime SO entry points such as
 *      `simpler_aicpu_exec_abi2`, `simpler_aicpu_init`, `simpler_aicpu_finalize`,
 *      and `simpler_aicpu_register_callable` to `rtFuncHandle`s via
 *      `rtsFuncGetByName`. JSON uses `/tmp/simpler_inner_<fp>_<device>_<pid>.json`;
 *      device-scoped loaders use a stable per-process descriptor path.
 *
 *   3. LaunchBuiltInOp (per-task): `rtsLaunchCpuKernel` on the cached
 *      `rtFuncHandle`. No per-launch string marshalling, no global op
 *      registry lookups.
 *
 * See common/aicpu_loader/device/aicpu_dispatcher.h for the bootstrap protocol
 * details (extended DeviceArgs with inner_so_bin/inner_so_len,
 * fingerprint-named preinstall files).
 */

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/kernel_args.h"
#include "runtime/runtime/rts/rts_kernel.h"
#include "runtime/rt.h"

namespace host {

/**
 * @brief AICPU operation configuration for JSON descriptor generation.
 */
struct AicpuOpConfig {
    std::string functionName;
    std::string kernelSo;
    std::string opKernelLib;
    std::string computeCost = "100";
    std::string engine = "DNN_VM_AICPU";
    std::string flagAsync = "False";
    std::string flagPartial = "False";
    std::string userDefined = "False";
    std::string opType;
};

/**
 * @brief Host-side AICPU operation loader.
 *
 * One instance per DeviceRunner; manages bootstrap (dispatcher upload) +
 * JSON registration of the runtime SO + per-task launches via the runtime
 * SO's direct rtFuncHandles.
 */
class LoadAicpuOp {
public:
    LoadAicpuOp() = default;
    ~LoadAicpuOp();

    LoadAicpuOp(const LoadAicpuOp &) = delete;
    LoadAicpuOp &operator=(const LoadAicpuOp &) = delete;
    LoadAicpuOp(LoadAicpuOp &&) = delete;
    LoadAicpuOp &operator=(LoadAicpuOp &&) = delete;

    /**
     * @brief One-shot bootstrap: upload runtime SO to preinstall via dispatcher.
     *
     * @param dispatcher_so_data  Dispatcher SO bytes (caller-owned, must outlive call)
     * @param dispatcher_so_len   Dispatcher SO size
     * @param inner_so_data       Runtime SO bytes (caller-owned, must outlive call)
     * @param inner_so_len        Runtime SO size
     * @param stream              Stream on which to enqueue the bootstrap
     * @param device_id           ACL device ordinal; suffixed onto the preinstall
     *                            basename (simpler_inner_<fp>_<device_id>.so) so
     *                            paired dies sharing the filesystem do not write
     *                            and execute the same on-disk SO.
     * @return 0 on success, error code on failure
     */
    int BootstrapDispatcher(
        const void *dispatcher_so_data, size_t dispatcher_so_len, const void *inner_so_data, size_t inner_so_len,
        rtStream_t stream, int device_id
    );

    /**
     * @brief JSON-register the runtime SO and resolve its entry handles.
     *
     * @param extra_symbols  Runtime-specific AICPU entry symbols beyond the base
     *                       set ({RunName, InitName, FinalizeName}, exported by every runtime).
     *                       Each runtime's host part reports what it additionally
     *                       exports — e.g. TMARB adds RegisterCallableName, while
     *                       host_build_graph reports none. This keeps the common
     *                       loader free of any runtime-specific symbol knowledge.
     */
    int Init(const std::vector<std::string> &extra_symbols);

    /**
     * @brief Acknowledge backend callable cleanup, then unload RTS registration.
     *
     * The caller proves supported eager runs have retired and supplies their
     * still-live control stream. CANN may retain the immutable runtime image.
     * A failed cleanup/wait/copy/free keeps the request, binary, entry handles
     * and descriptor for an explicit close retry on the original stream.
     *
     * Registration unload is idempotent once it has succeeded. A failing
     * `rtsBinaryUnload` leaves the loader in its loaded state — handle, entry
     * handles and JSON descriptor all retained — and returns the error, so the
     * binary keeps an owner able to retry the unload. Clearing the handle over
     * a failed unload would leave the device-side binary loaded with nothing
     * naming it.
     *
     * @return 0 when logical resources have retired; otherwise the cleanup,
     *         wait, copy, free or registration-unload error.
     */
    int Finalize(rtStream_t control_stream = nullptr);

    /**
     * @brief Whether a device-side binary is still loaded under this loader.
     *
     * Includes retained bootstrap buffers and cold-close requests, as well as
     * the registration between `Init` and `Finalize`. This makes
     * it true after a failed `Finalize` as well. A context's destruction guard
     * reads this, because a close that released every other owner and failed to
     * unload the binary has not closed the context.
     */
    bool has_live_resources() const {
        return binary_handle_ != nullptr || finalize_result_ != nullptr || !bootstrap_buffers_.empty();
    }

    /**
     * @brief Forget the binary and entry handles without calling rtsBinaryUnload.
     *
     * Two distinct conditions reach this, and only the first ends the binary's
     * life on the device:
     *
     *   - Confirmed retirement. A force reset, or a completed reset on a
     *     healthy close, ended the device generation those handles belonged
     *     to, so a handle retained by a failed unload names a binary that no
     *     longer exists.
     *   - Terminal abandonment. The device is already unusable — where another
     *     runtime teardown request could block waiting for device service — or
     *     its reset did not complete. The binary may well still be resident;
     *     forgetting the handle is what keeps a later implicit unload from
     *     being issued against a device whose state is unconfirmed.
     *
     * Neither is a successful device release, and a caller must not report one.
     */
    void ForgetWithoutUnload();

    /**
     * @brief Launch a runtime SO entry point via rtsLaunchCpuKernel.
     *
     * @param stream       RTS stream
     * @param args         Launch-arg payload (KernelArgs for exec, InitArgs for
     *                     init, RegisterCallableArgs for register_callable)
     * @param args_size    Size of the payload in bytes
     * @param aicpu_num    Number of AICPU threads
     * @param func_name    Lookup key in func_handles_ (KernelNames::*)
     * @param relocations  Validated packet-relative offsets for pointers RTS fills in args
     * @return 0 on success, error code on failure
     */
    int LaunchBuiltInOp(
        rtStream_t stream, void *args, size_t args_size, int aicpu_num, const std::string &func_name,
        const std::vector<rtHostInputInfo_t> &relocations = {}
    );

private:
    void *binary_handle_ = nullptr;
    std::vector<void *> bootstrap_buffers_;
    rtStream_t bootstrap_stream_ = nullptr;
    bool bootstrap_complete_ = false;
    bool initialized_ = false;
    bool bootstrap_acknowledged_ = false;
    bool bootstrap_upload_ok_ = false;
    size_t bootstrap_inner_len_ = 0;
    int FinishBootstrap(bool require_success = false);
    void *finalize_result_ = nullptr;
    rtStream_t finalize_stream_ = nullptr;
    bool finalize_submitted_ = false;
    bool finalize_acknowledged_ = false;
    int FinalizeCallables(rtStream_t control_stream);
    std::unordered_map<std::string, rtFuncHandle> func_handles_;
    std::string json_file_path_;
    uint64_t inner_fp_ = 0;
    int device_id_ = 0;
    std::string inner_so_basename_;
    // Full set of AICPU entry symbols to JSON-register and resolve: the base
    // {RunName, InitName, FinalizeName} plus the runtime-reported extras passed to Init().
    std::vector<std::string> kernel_symbols_;

    bool GenerateAicpuOpJson(const std::string &json_path, const std::string &kernel_so);
    int AicpuKernelLaunch(
        const std::string &func_name, rtStream_t stream, void *args, size_t args_size, int aicpu_num,
        const std::vector<rtHostInputInfo_t> &relocations
    );
};

// Runtime SO's actual exported symbol name. Looked up via the runtime SO's
// own JSON registration (no dispatcher hop at runtime).
namespace KernelNames {
constexpr const char *RunName = "simpler_aicpu_exec_abi2";  // multi-threaded exec
constexpr const char *InitName = "simpler_aicpu_init";      // per-device one-shot invariants
constexpr const char *FinalizeName = "simpler_aicpu_finalize";
constexpr const char *InitInstanceName = "simpler_aicpu_init_instance";
constexpr const char *RegisterCallableName = "simpler_aicpu_register_callable";
}  // namespace KernelNames

}  // namespace host
