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
 * Owned Program Workers provide an ISA workspace on A2/A3 and A5.
 * Communication domains borrow only the ISA workspace.
 */

#pragma once

enum DmaWorkspaceKind {
    DMA_WORKSPACE_SDMA = 0,  // PTO-ISA async-SDMA: TPREFETCH_ASYNC / TGET_ASYNC / TPUT_ASYNC
    DMA_WORKSPACE_KIND_COUNT = 1,
};

#ifdef __cplusplus
// The first word of this Worker-owned prefix is the private CMO address (zero when disabled).
// The ISA view starts at its usual device alignment and excludes the prefix.
inline constexpr unsigned kA5SdmaPrefixBytes = 512;
#endif
