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
 * Worker-level DMA workspace kinds. URMA and RDMA workspaces belong to
 * communication domains and are accessed through CommContext.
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
 * Owned program Workers provision the engines returned by dma_workspace_supported_mask()
 * at initialization. A2/A3 and A5 expose SDMA to both runtimes. Their simulators
 * supply inert scratch for address injection without creating SDMA streams.
 */

#pragma once

enum DmaWorkspaceKind {
    DMA_WORKSPACE_SDMA = 0,  // PTO-ISA async-SDMA: TPREFETCH_ASYNC / TGET_ASYNC / TPUT_ASYNC
    DMA_WORKSPACE_KIND_COUNT = 1,
};
