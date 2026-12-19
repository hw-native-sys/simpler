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
 * The slot identifies the layout shared by Host and device. ISA sessions
 * and CCE prefetch use separate slots and separate queue cursors.
 *
 * Owned Program Workers provide an ISA workspace on A2/A3 and A5. A5 also
 * supports dedicated CMO queues for full-width local prefetch. Only the ISA
 * workspace can be borrowed by a communication domain.
 */

#pragma once

enum DmaWorkspaceKind {
    DMA_WORKSPACE_SDMA = 0,      // PTO-ISA async-SDMA: TPREFETCH_ASYNC / TGET_ASYNC / TPUT_ASYNC
    DMA_WORKSPACE_URMA = 1,      // Reserved; not provisioned by the Worker-level provider
    DMA_WORKSPACE_SDMA_CMO = 2,  // A5 local prefetch with one queue per physical AIV
    DMA_WORKSPACE_KIND_COUNT = 3,
};
