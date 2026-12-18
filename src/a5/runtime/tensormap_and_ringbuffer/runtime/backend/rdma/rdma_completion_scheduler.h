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

#include <cstddef>
#include <cstdint>

#include "aicpu/platform_regs.h"
#include "aicore_completion_mailbox.h"
#include "common/unified_log.h"
#include "completion_token.h"
#include "comm/async/backends/rdma/completion.h"
#include "platform_comm/async/io.h"
#include "runtime_status.h"

namespace pto2::rdma_backend {

namespace isa = pto::comm::rdma;
namespace hns = pto::comm::rdma::hns_1825;
using simpler::comm::async::rdma::is_power_of_two;
using simpler::comm::async::rdma::owner_ready;
using simpler::comm::async::rdma::valid_address;

inline uint32_t load_device_u32_or_zero(uint64_t addr) {
    return valid_address<uint32_t>(addr) ? simpler::comm::async::HostAtomicIo{}.load_u32(addr) : 0;
}

inline void
log_rdma_wq_snapshot(const char *queue_name, const hns::SqContext &wq_ctx, int32_t entry_idx, int32_t cond_idx) {
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] %s wqn=%u depth=%u wqe_size=%u head=%u tail=%u db_sw_be=0x%x "
        "buf=0x%llx head_addr=0x%llx tail_addr=0x%llx db_hw=0x%llx db_sw=0x%llx mtu_shift=%u",
        entry_idx, cond_idx, queue_name, wq_ctx.wqn, wq_ctx.depth, wq_ctx.wqeSize,
        load_device_u32_or_zero(wq_ctx.headAddr), load_device_u32_or_zero(wq_ctx.tailAddr),
        load_device_u32_or_zero(wq_ctx.dbSwAddr), static_cast<unsigned long long>(wq_ctx.bufAddr),
        static_cast<unsigned long long>(wq_ctx.headAddr), static_cast<unsigned long long>(wq_ctx.tailAddr),
        static_cast<unsigned long long>(wq_ctx.dbAddr), static_cast<unsigned long long>(wq_ctx.dbSwAddr),
        static_cast<unsigned>(wq_ctx.mtuShift)
    );
}

inline void log_rdma_mem_snapshot(
    const char *mem_name, const isa::RdmaMemInfo &mem, uint32_t rank, int32_t entry_idx, int32_t cond_idx
) {
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] %s rank=%u addr=0x%llx size=%llu lkey=0x%x rkey=0x%x", entry_idx, cond_idx,
        mem_name, rank, static_cast<unsigned long long>(mem.addr), static_cast<unsigned long long>(mem.size), mem.lkey,
        mem.rkey
    );
}

inline void log_rdma_wqe_snapshot(
    const char *queue_name, const hns::SqContext &wq_ctx, uint32_t wqe_index, int32_t entry_idx, int32_t cond_idx
) {
    if (!valid_address<uint64_t>(wq_ctx.bufAddr) || !is_power_of_two(wq_ctx.depth)) {
        return;
    }
    const uint64_t slot = wqe_index & (wq_ctx.depth - 1);
    const uint64_t wqe_addr = wq_ctx.bufAddr + slot * hns::kWqebbSize;
    auto *wqe = reinterpret_cast<volatile uint64_t *>(static_cast<uintptr_t>(wqe_addr));
    const uint64_t word0 = __atomic_load_n(&wqe[0], __ATOMIC_ACQUIRE);
    const uint64_t word1 = __atomic_load_n(&wqe[1], __ATOMIC_ACQUIRE);
    const uint64_t word2 = __atomic_load_n(&wqe[2], __ATOMIC_ACQUIRE);
    const uint64_t word3 = __atomic_load_n(&wqe[3], __ATOMIC_ACQUIRE);
    const uint64_t word4 = __atomic_load_n(&wqe[4], __ATOMIC_ACQUIRE);
    const uint64_t word5 = __atomic_load_n(&wqe[5], __ATOMIC_ACQUIRE);
    const uint64_t word6 = __atomic_load_n(&wqe[6], __ATOMIC_ACQUIRE);
    const uint64_t word7 = __atomic_load_n(&wqe[7], __ATOMIC_ACQUIRE);
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] %s wqe index=%u addr=0x%llx raw64="
        "0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx",
        entry_idx, cond_idx, queue_name, wqe_index, static_cast<unsigned long long>(wqe_addr),
        static_cast<unsigned long long>(word0), static_cast<unsigned long long>(word1),
        static_cast<unsigned long long>(word2), static_cast<unsigned long long>(word3),
        static_cast<unsigned long long>(word4), static_cast<unsigned long long>(word5),
        static_cast<unsigned long long>(word6), static_cast<unsigned long long>(word7)
    );
}

inline void log_rdma_cqe_snapshot(
    const char *queue_name, const hns::CqContext &cq_ctx, uint32_t cur_tail, uint32_t cqe_size, int32_t entry_idx,
    int32_t cond_idx
) {
    const uint64_t cqe_addr =
        cq_ctx.bufAddr + static_cast<uint64_t>(cqe_size) * static_cast<uint64_t>(cur_tail & (cq_ctx.depth - 1));
    auto *cqe = reinterpret_cast<volatile hns::Cqe *>(static_cast<uintptr_t>(cqe_addr));
    const uint32_t owner_id_qpn = __atomic_load_n(&cqe->owner_id_qpn, __ATOMIC_ACQUIRE);
    const uint32_t op_sr_wqebb = __atomic_load_n(&cqe->op_sr_wqebb, __ATOMIC_ACQUIRE);
    const bool owner = simpler::comm::async::rdma::cqe_owner(owner_id_qpn);
    const uint32_t cqe_type = simpler::comm::async::rdma::cqe_opcode(op_sr_wqebb);
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] %s cqe addr=0x%llx owner=%u ready=%u type=0x%x "
        "owner_id_qpn=0x%x op_sr_wqebb=0x%x syndrome=0x%x",
        entry_idx, cond_idx, queue_name, static_cast<unsigned long long>(cqe_addr), static_cast<unsigned>(owner),
        static_cast<unsigned>(owner_ready(owner, cur_tail, cq_ctx.depth)), cqe_type, owner_id_qpn, op_sr_wqebb,
        static_cast<unsigned>(__atomic_load_n(&cqe->syndrome, __ATOMIC_ACQUIRE))
    );
}

inline void log_rdma_cq_snapshot(
    const char *queue_name, const hns::CqContext &cq_ctx, uint32_t target_head, int32_t entry_idx, int32_t cond_idx
) {
    const uint32_t cqe_size = cq_ctx.cqeSize == 0 ? hns::kDefaultCqeSize : cq_ctx.cqeSize;
    const uint32_t cur_head = load_device_u32_or_zero(cq_ctx.headAddr);
    const uint32_t cur_tail = load_device_u32_or_zero(cq_ctx.tailAddr);
    const bool ctx_valid = simpler::comm::async::rdma::valid_cq_layout(
        cq_ctx.depth, cqe_size, cq_ctx.bufAddr, cq_ctx.tailAddr, cq_ctx.dbSwAddr
    );
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] %s cqn=%u depth=%u cqe_size=%u cur_head=%u cur_tail=%u target_head=%u "
        "db_sw_be=0x%x cq_buf=0x%llx cq_head=0x%llx cq_tail=0x%llx cq_db_sw=0x%llx valid=%u",
        entry_idx, cond_idx, queue_name, cq_ctx.cqn, cq_ctx.depth, cqe_size, cur_head, cur_tail, target_head,
        load_device_u32_or_zero(cq_ctx.dbSwAddr), static_cast<unsigned long long>(cq_ctx.bufAddr),
        static_cast<unsigned long long>(cq_ctx.headAddr), static_cast<unsigned long long>(cq_ctx.tailAddr),
        static_cast<unsigned long long>(cq_ctx.dbSwAddr), static_cast<unsigned>(ctx_valid)
    );
    if (ctx_valid) log_rdma_cqe_snapshot(queue_name, cq_ctx, cur_tail, cqe_size, entry_idx, cond_idx);
}

inline void log_rdma_queue_snapshot(
    uint64_t queue_index, uint32_t target_head, uint64_t workspace_addr, int32_t entry_idx, int32_t cond_idx
) {
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] workspace=0x%llx queue_index=%llu target_head=%u", entry_idx, cond_idx,
        static_cast<unsigned long long>(workspace_addr), static_cast<unsigned long long>(queue_index), target_head
    );

    if (!valid_address<isa::RdmaInfo>(workspace_addr)) {
        return;
    }

    auto *info = reinterpret_cast<volatile isa::RdmaInfo *>(static_cast<uintptr_t>(workspace_addr));
    const uint32_t magic = __atomic_load_n(&info->magic, __ATOMIC_ACQUIRE);
    const uint32_t version = __atomic_load_n(&info->version, __ATOMIC_ACQUIRE);
    pto::comm::RdmaBackend backend_id{};
    __atomic_load(&info->backend, &backend_id, __ATOMIC_ACQUIRE);
    const uint32_t backend = static_cast<uint32_t>(backend_id);
    const uint32_t qp_num = __atomic_load_n(&info->qpNum, __ATOMIC_ACQUIRE);
    const uint32_t rank_count = __atomic_load_n(&info->rankCount, __ATOMIC_ACQUIRE);
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] info magic=0x%x version=%u backend=%u qp_num=%u rank_count=%u", entry_idx,
        cond_idx, magic, version, backend, qp_num, rank_count
    );
    if (!simpler::comm::async::rdma::valid_queue(magic, version, backend, rank_count, qp_num, queue_index)) return;

    const uint64_t sq_ptr = __atomic_load_n(&info->sqPtr, __ATOMIC_ACQUIRE);
    const uint64_t rq_ptr = __atomic_load_n(&info->rqPtr, __ATOMIC_ACQUIRE);
    const uint64_t scq_ptr = __atomic_load_n(&info->scqPtr, __ATOMIC_ACQUIRE);
    const uint64_t rcq_ptr = __atomic_load_n(&info->rcqPtr, __ATOMIC_ACQUIRE);
    const uint64_t mem_ptr = __atomic_load_n(&info->memPtr, __ATOMIC_ACQUIRE);
    LOG_WARN(
        "[ASYNC_WAIT RDMA entry=%d cond=%d] sq=0x%llx rq=0x%llx scq=0x%llx rcq=0x%llx mem=0x%llx", entry_idx, cond_idx,
        static_cast<unsigned long long>(sq_ptr), static_cast<unsigned long long>(rq_ptr),
        static_cast<unsigned long long>(scq_ptr), static_cast<unsigned long long>(rcq_ptr),
        static_cast<unsigned long long>(mem_ptr)
    );
    if (!simpler::comm::async::rdma::valid_queue_bases(sq_ptr, scq_ptr)) {
        LOG_WARN("[ASYNC_WAIT RDMA entry=%d cond=%d] missing or misaligned SQ/SCQ address", entry_idx, cond_idx);
        return;
    }

    const auto &sq_ctx = reinterpret_cast<const hns::SqContext *>(sq_ptr)[queue_index];
    log_rdma_wq_snapshot("sq", sq_ctx, entry_idx, cond_idx);
    if (valid_address<hns::SqContext>(rq_ptr)) {
        log_rdma_wq_snapshot("rq", reinterpret_cast<const hns::SqContext *>(rq_ptr)[queue_index], entry_idx, cond_idx);
    }
    log_rdma_cq_snapshot(
        "scq", reinterpret_cast<const hns::CqContext *>(scq_ptr)[queue_index], target_head, entry_idx, cond_idx
    );
    if (valid_address<hns::CqContext>(rcq_ptr)) {
        log_rdma_cq_snapshot(
            "rcq", reinterpret_cast<const hns::CqContext *>(rcq_ptr)[queue_index], target_head, entry_idx, cond_idx
        );
    }
    if (valid_address<isa::RdmaMemInfo>(mem_ptr)) {
        const uint32_t peer = static_cast<uint32_t>(queue_index / qp_num);
        log_rdma_mem_snapshot(
            "mem", reinterpret_cast<const isa::RdmaMemInfo *>(mem_ptr)[peer], peer, entry_idx, cond_idx
        );
    }
    if (target_head != 0) {
        log_rdma_wqe_snapshot("sq", sq_ctx, 0, entry_idx, cond_idx);
        if (target_head > 1) {
            log_rdma_wqe_snapshot("sq", sq_ctx, target_head - 1, entry_idx, cond_idx);
        }
    }
}

// Error hook for the shared poll. The scanned prefix is drained as soon as the
// tail advances, so the failing CQE has to be reported from inside the poll.
struct LogFailedCqe {
    void operator()(
        const simpler::comm::async::CompletionToken &token, uint64_t cqe_addr, uint32_t tail, uint32_t cq_depth
    ) const {
        auto *cqe = reinterpret_cast<volatile hns::Cqe *>(static_cast<uintptr_t>(cqe_addr));
        LOG_ERROR(
            "RDMA completion invalid: CQE error workspace=0x%llx queue_index=%llu target_head=%u "
            "tail=%u slot=%u cqe=0x%llx owner_id_qpn=0x%x op_sr_wqebb=0x%x byte_cnt=0x%x imm_data=0x%x wqe_num=0x%x "
            "vlan_queue_index=0x%x syndrome=0x%x",
            static_cast<unsigned long long>(token.backend_cookie), static_cast<unsigned long long>(token.addr),
            token.expected_value, tail, cq_depth == 0 ? tail : tail & (cq_depth - 1),
            static_cast<unsigned long long>(cqe_addr), __atomic_load_n(&cqe->owner_id_qpn, __ATOMIC_ACQUIRE),
            __atomic_load_n(&cqe->op_sr_wqebb, __ATOMIC_ACQUIRE), __atomic_load_n(&cqe->byte_cnt, __ATOMIC_ACQUIRE),
            __atomic_load_n(&cqe->imm_data, __ATOMIC_ACQUIRE), __atomic_load_n(&cqe->wqe_num, __ATOMIC_ACQUIRE),
            __atomic_load_n(&cqe->vlan_queue_index, __ATOMIC_ACQUIRE),
            static_cast<unsigned>(__atomic_load_n(&cqe->syndrome, __ATOMIC_ACQUIRE))
        );
    }
};

}  // namespace pto2::rdma_backend
