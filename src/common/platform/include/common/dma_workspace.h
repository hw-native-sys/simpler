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
 * Async-DMA engine workspace kinds.
 *
 * Kernels obtain Worker workspace addresses via get_dma_workspace(args, kind).
 * DMA_WORKSPACE_KIND_COUNT sizes the slots in InitArgs, the resident AICPU
 * configuration and the kernel-facing context. TMR and A2/A3 HBG use each
 * core's GlobalContext. A5 HBG publishes the slots in PercounterControl before
 * START. An unprovisioned engine reads back 0.
 *
 * simpler-owned and deliberately independent of pto-isa's comm::DmaEngine —
 * the kernel maps this kind to the pto-isa engine tag at the call boundary.
 * Shared by host (provisioning + InitArgs) and device (scheduler + kernels),
 * so it carries no dependencies beyond the enum itself.
 *
 * A Worker provisions an engine only when it both requested that engine and the
 * device supports it (dma_workspace_supported_mask()), so an unrequested or
 * unsupported kind stays 0. SDMA is the only engine anyone declines today, and
 * the only one worth declining: provisioning it is inseparable from holding 48
 * CP-process STARS streams whose post-fault release CANN bounds neither with a
 * completion fence nor with a portable timeout — see
 * docs/investigations/2026-07-a2a3-sdma-fault-teardown.md. A Worker declines it
 * by leaving `enable_sdma` off, which is the default.
 *
 * Current support matrix: the a2a3 onboard PTO-SDMA provider is compiled into
 * every a2a3 onboard host_runtime, so both runtimes there provision SDMA on
 * request — the gate is the platform, not the runtime. Both schedulers copy the
 * provisioned addresses into every core's GlobalContext for get_dma_workspace.
 * The URMA slot is not provisioned by this Worker-level interface.
 * The A2/A3 and A5 simulators supply inert scratch for address injection.
 * They create no SDMA streams and do not model prefetch performance. A5 onboard and
 * builds without the a2a3 PTO-SDMA provider reject Worker-level SDMA requests.
 */

#pragma once

enum DmaWorkspaceKind {
    DMA_WORKSPACE_SDMA = 0,  // PTO-ISA async-SDMA: TPREFETCH_ASYNC / TGET_ASYNC / TPUT_ASYNC
    DMA_WORKSPACE_URMA = 1,  // Reserved; not provisioned by the Worker-level provider
    DMA_WORKSPACE_KIND_COUNT = 2,
};
