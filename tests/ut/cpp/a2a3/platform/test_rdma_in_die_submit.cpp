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

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#define PTO_RDMA_SUPPORTED
#define PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
#define PTO_INST_HPP
#define PTO_COMM_COMM_TYPES_HPP
#define PTO_COMM_INST_HPP
#define PTO_COMM_ASYNC_COMMON_ASYNC_EVENT_IMPL_HPP
#define PTO_COMM_ASYNC_RDMA_ASYNC_INTRIN_HPP

#ifndef __gm__
#define __gm__
#endif

#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>
#include <pto/comm/async/rdma/rdma_workspace_types.hpp>
#include <pto/comm/rdma_backend.hpp>

namespace {

struct ScriptHolder {
    bool session_ok{true};
    bool lock_ok{true};
    uint32_t record_count{1};
    std::vector<std::string> device;
    __gm__ uint8_t *record_addr{nullptr};
    uint64_t record_expected{0};
    uint32_t record_kind{4};
    uint64_t local_addr{0};
    uint64_t remote_addr{0};
    uint64_t bytes{0};
    uint32_t opcode{0};
    uint32_t local_rank{0};
    uint32_t qp{0};
    uint32_t sync_id{0};
    uint8_t *staged_scratch{nullptr};
    uint32_t staged_bytes{0};
    uint32_t staged_sync{0};
    uint32_t staged_peer{0};

    void reset() { *this = ScriptHolder{}; }
};

ScriptHolder g_script;

}  // namespace

namespace pto {
template <typename Tensor>
void TASSIGN(Tensor &view, typename Tensor::DType *addr) {
    view.ptr = addr;
}
}  // namespace pto

namespace pto::comm {

// async_kernel_api.h also declares notifications, which RDMA does not use.
enum class NotifyOp : uint8_t;
using Signal = int32_t *;
void TNOTIFY(Signal &, int32_t, NotifyOp);

enum class DmaEngine : uint32_t { SDMA = 0, RDMA = 2 };

enum class CompletionKind : uint32_t { RDMA_IN_DIE_CQE = 4 };

struct AsyncCompletionRecord {
    __gm__ uint8_t *addr{nullptr};
    uint64_t expected{0};
    CompletionKind kind{CompletionKind::RDMA_IN_DIE_CQE};
};

struct AsyncSession {
    DmaEngine engine{DmaEngine::SDMA};
    bool valid{false};
    __gm__ uint8_t *contextGm{nullptr};
    struct {
        struct {
            uint32_t myPe{0};
            RdmaBackend backend{RdmaBackend::IN_DIE};
        } rdma;
    } cfg;
    uint8_t *tmpBufAddr{nullptr};
    uint32_t tmpBufSize{0};
    uint32_t qpIdxBase{0};
    uint32_t syncId{0};
};

struct AsyncEvent {
    uint64_t handle{0};
    bool postFailed{false};

    AsyncEvent() = default;
    AsyncEvent(uint64_t handle_in, DmaEngine) :
        handle(handle_in) {}

    uint32_t CompletionRecordCount(const AsyncSession &) const { return g_script.record_count; }
    AsyncCompletionRecord CompletionRecordAt(const AsyncSession &, uint32_t) const {
        AsyncCompletionRecord record;
        record.addr = g_script.record_addr;
        record.expected = g_script.record_expected;
        record.kind = static_cast<CompletionKind>(g_script.record_kind);
        return record;
    }
};

template <DmaEngine engine, typename Scratch>
bool BuildAsyncSession(
    Scratch &scratch, __gm__ uint8_t *workspace, uint32_t my_pe, AsyncSession &session, uint32_t sync_id,
    uint32_t qp_index = 0
) {
    (void)engine;
    if (!g_script.session_ok) return false;
    session.engine = engine;
    session.valid = true;
    session.contextGm = workspace;
    session.cfg.rdma.myPe = my_pe;
    session.tmpBufAddr = scratch.data;
    session.tmpBufSize = sizeof(scratch.data);
    session.qpIdxBase = qp_index;
    session.syncId = sync_id;
    g_script.local_rank = my_pe;
    g_script.qp = qp_index;
    g_script.sync_id = sync_id;
    g_script.device.push_back("session");
    return true;
}

namespace rdma {

struct RdmaTmpBuffer {
    __gm__ uint8_t *addr{nullptr};
    uint32_t size{0};
};

struct RdmaExecContext {
    __gm__ uint8_t *contextGm{nullptr};
    RdmaBackend backend{RdmaBackend::IN_DIE};
    uint32_t destRankId{0};
    uint32_t qpIdx{0};
    uint32_t myPe{0};
    RdmaTmpBuffer tmpBuf{};
    uint32_t syncId{0};
};

}  // namespace rdma
}  // namespace pto::comm

#define PTO_COMM_ASYNC_RDMA_TYPES_HPP
#ifndef AICORE
#define AICORE
#endif
#include <pto/comm/async/rdma/rdma_device_common.hpp>

namespace pto::comm {
namespace rdma {

inline RdmaExecContext MakeExecContext(const AsyncSession &session, uint32_t peer) {
    RdmaExecContext ctx;
    ctx.contextGm = session.contextGm;
    ctx.destRankId = peer;
    ctx.qpIdx = session.qpIdxBase;
    ctx.myPe = session.cfg.rdma.myPe;
    ctx.backend = session.cfg.rdma.backend;
    ctx.tmpBuf = {session.tmpBufAddr, session.tmpBufSize};
    ctx.syncId = session.syncId;
    return ctx;
}

namespace in_die {

constexpr uint32_t kWrite = 3;
constexpr uint32_t kRead = 5;

struct Transfer {
    uint64_t local;
    uint64_t remote;
    uint64_t bytes;
    uint32_t opcode;
};

inline uint32_t CoreLeaf() { return 0; }

inline uint32_t Load(uint64_t address) {
    uint32_t value = 0;
    std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
    return value;
}

inline bool Lock(Queue *, uint32_t, RdmaTmpBuffer, uint32_t, bool, uint64_t) {
    g_script.device.push_back("lock");
    return g_script.lock_ok;
}

inline void Unlock(Queue *, uint32_t, uint32_t, RdmaTmpBuffer, uint32_t) { g_script.device.push_back("unlock"); }

inline void StageWqe(const RdmaExecContext &ctx, Queue *, uint32_t, const Transfer &transfer, uint32_t, uint32_t) {
    g_script.staged_scratch = ctx.tmpBuf.addr;
    g_script.staged_bytes = ctx.tmpBuf.size;
    g_script.staged_sync = ctx.syncId;
    g_script.staged_peer = ctx.destRankId;
    g_script.device.push_back("stage");
    g_script.local_addr = transfer.local;
    g_script.remote_addr = transfer.remote;
    g_script.bytes = transfer.bytes;
    g_script.opcode = transfer.opcode;
}

template <typename T>
inline void Store(uint64_t address, T value, RdmaTmpBuffer, uint32_t) {
    // Repeated posts must observe the published SQ head, just as the device does.
    std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
    g_script.device.push_back("store");
}

inline Queue *GetQueue(const RdmaInfo *info, uint32_t peer, uint32_t qp) {
    return reinterpret_cast<Queue *>(info->sqPtr) + uint64_t(peer) * info->qpNum + qp;
}

}  // namespace in_die
}  // namespace rdma
}  // namespace pto::comm

#include "comm/async/backends/rdma/submit.h"
#include "platform_comm/comm_context.h"
#include "runtime_status/error_codes.h"

#include "backend/rdma/rdma_completion_kernel.h"

namespace {

using simpler::comm::async::CompletionReservation;
using simpler::comm::async::CompletionToken;
using simpler::comm::async::CompletionType;
using simpler::comm::async::SubmitResult;
using simpler::comm::async::SubmitState;

template <typename Id = TaskId>
AsyncCtx submission_context(DeferredCompletionSlab &slab) {
    if constexpr (std::string_view(SIMPLER_RUNTIME_NAME) == "host_build_graph") {
        return AsyncCtx::make(Id::make_global(1), &slab);
    } else {
        return AsyncCtx::make(Id::make(0, 1), &slab);
    }
}

struct ProtocolWriter {
    uint32_t capacity{4};
    int32_t error{SIMPLER_ERROR_NONE};
    int fail_count{0};
    int publish_count{0};
    uint32_t commits{0};
    bool fail_finish{false};
    int32_t finish_error{SIMPLER_ERROR_NONE};
    std::vector<std::string> steps;
    std::vector<CompletionToken> tokens;

    int32_t error_code() const { return error; }
    void fail(int32_t code) {
        steps.push_back("fail");
        ++fail_count;
        if (error == SIMPLER_ERROR_NONE) error = code;
    }
    bool reserve(uint32_t upper_bound, CompletionReservation &reservation) {
        steps.push_back("reserve");
        reservation = {};
        if (upper_bound == 0 || upper_bound > capacity) {
            fail(upper_bound == 0 ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
            return false;
        }
        reservation.capacity = upper_bound;
        reservation.valid = true;
        return true;
    }
    bool commit(CompletionReservation &reservation, const CompletionToken &token) {
        steps.push_back("commit");
        if (!reservation.valid || commits >= reservation.capacity) return false;
        tokens.push_back(token);
        ++commits;
        return true;
    }
    bool finish(CompletionReservation &reservation, uint32_t actual_count) {
        steps.push_back("finish");
        if (fail_finish) {
            reservation.valid = false;
            if (finish_error != SIMPLER_ERROR_NONE) fail(finish_error);
            return false;
        }
        const bool ok = reservation.valid && actual_count == commits;
        reservation.valid = false;
        return ok;
    }
    void publish() {
        steps.push_back("publish");
        ++publish_count;
    }
};

struct Scratch {
    alignas(32) uint8_t data[256]{};
};

struct WordTensor {
    using DType = uint32_t;
    using RawDType = uint32_t;
    static constexpr int layout = 0;
    uint32_t *ptr;
    int64_t elements;
    int64_t inner_stride{1};

    uint32_t *data() { return ptr; }
    int64_t GetShape(int dim) { return dim == 4 ? elements : 1; }
    int64_t GetStride(int dim) { return dim == 4 ? inner_stride : elements; }
};

template <uint32_t QpCount = 1, uint32_t RankCount = 2>
struct World {
    struct Storage {
        pto::comm::rdma::RdmaInfo info{};
        pto::comm::rdma::in_die::Queue queues[RankCount * QpCount]{};
        pto::comm::rdma::RdmaMemInfo memory[RankCount + 1]{};
    } storage{};
    alignas(128) uint32_t head{1};
    alignas(128) uint32_t tail{0};
    alignas(128) uint32_t sq_tail{0};
    alignas(8) uint64_t sq_doorbell{1};
    alignas(8) uint64_t cq_doorbell{1};
    alignas(64) uint8_t wqe[64]{};
    alignas(32) uint8_t cqe[32]{};
    alignas(64) uint8_t local_window[4096]{};
    alignas(64) uint8_t remote_window[4096]{};
    CommContext context{};
    RdmaTransferArgsV1 args{};

    World() {
        static_assert(offsetof(Storage, queues) == sizeof(pto::comm::rdma::RdmaInfo));
        static_assert(offsetof(Storage, memory) == sizeof(storage.info) + sizeof(storage.queues));
        auto &info = storage.info;
        info.magic = pto::comm::rdma::kRdmaWorkspaceMagic;
        info.version = pto::comm::rdma::kRdmaWorkspaceVersion;
        info.backend = pto::comm::RdmaBackend::IN_DIE;
        info.rankCount = RankCount;
        info.qpNum = QpCount;
        info.sqPtr = reinterpret_cast<uint64_t>(&storage.queues);
        info.scqPtr = info.sqPtr;
        info.memPtr = reinterpret_cast<uint64_t>(&storage.memory);
        for (auto &queue : storage.queues) {
            queue.sq.head = reinterpret_cast<uint64_t>(&head);
            queue.sq.tail = reinterpret_cast<uint64_t>(&sq_tail);
            queue.sq.doorbell = reinterpret_cast<uint64_t>(&sq_doorbell);
            queue.sq.buffer = reinterpret_cast<uint64_t>(wqe);
            queue.sq.depth = 64;
            queue.sq.stride = 64;
            queue.sq.number = 7;
            queue.cq.tail = reinterpret_cast<uint64_t>(&tail);
            queue.cq.doorbell = reinterpret_cast<uint64_t>(&cq_doorbell);
            queue.cq.buffer = reinterpret_cast<uint64_t>(cqe);
            queue.cq.depth = 64;
            queue.cq.stride = 32;
            queue.cq.number = 9;
        }
        storage.memory[0] = {4096, reinterpret_cast<uint64_t>(local_window), 11, 12};
        storage.memory[1] = {4096, reinterpret_cast<uint64_t>(remote_window), 13, 14};
        context.rankId = 0;
        context.rankNum = RankCount;
        context.winSize = 4096;
        context.windowsIn[0] = reinterpret_cast<uint64_t>(local_window);
        set_comm_workspace(context, CommWorkspaceKind::RDMA, reinterpret_cast<uint64_t>(&storage), sizeof(storage));
        args.comm_context = reinterpret_cast<uint64_t>(&context);
        args.peer_rank = 1;
        args.nbytes = 64;
    }

    SubmitResult submit(ProtocolWriter &writer, uint32_t sync_id = 0) {
        Scratch scratch;
        return simpler::comm::async::submit_request(
            writer, simpler::comm::async::rdma::Request<Scratch>{args, scratch, sync_id, true}
        );
    }
};

int doorbell_stores() {
    int count = 0;
    for (const auto &step : g_script.device) {
        if (step == "store") ++count;
    }
    return count;
}

template <uint32_t QpCount, uint32_t RankCount>
void expect_success_record(World<QpCount, RankCount> &world, uint32_t queue_index = 1, uint32_t index = 0) {
    if (index == 0) index = world.head;
    const auto &cq = world.storage.queues[queue_index].cq;
    g_script.record_addr = reinterpret_cast<uint8_t *>(cq.buffer + uint64_t(index & (cq.depth - 1)) * cq.stride);
    g_script.record_expected = (index & cq.depth) == 0 ? 1U : 0U;
    g_script.record_kind = static_cast<uint32_t>(pto::comm::CompletionKind::RDMA_IN_DIE_CQE);
    g_script.record_count = 1;
}

void expect_builtin_rejection(World<> &world) {
    g_script.reset();
    expect_success_record(world);
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_TRUE(g_script.device.empty());
}

}  // namespace

TEST(InDieSubmit, TensorRequestsUseExplicitWorkspaceAndLocalRankOnQueueZero) {
    namespace isa = pto::comm::rdma::in_die;
    World world;
    Scratch scratch;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    for (uint32_t local_rank : {0u, 1u}) {
        const uint32_t peer = 1 - local_rank;
        const uint64_t local_base = world.storage.memory[local_rank].addr;
        const uint64_t peer_base = world.storage.memory[peer].addr;
        WordTensor source{reinterpret_cast<uint32_t *>(local_base + 64), 16};
        WordTensor target{reinterpret_cast<uint32_t *>(local_base + 192), 32};
        const auto peer_src = RdmaPeerTensor(source, workspace, peer, local_rank);
        const auto peer_dst = RdmaPeerTensor(target, workspace, peer, local_rank);
        for (bool put : {true, false}) {
            g_script.reset();
            expect_success_record(world, peer);
            ProtocolWriter writer;
            auto request = put ? RdmaTput(peer_dst, source, scratch, workspace, peer, local_rank) :
                                 RdmaTget(target, peer_src, scratch, workspace, peer, local_rank, 3);
            ASSERT_EQ(simpler::comm::async::submit_request(writer, request).state, SubmitState::ACCEPTED);
            EXPECT_EQ(g_script.local_addr, local_base + (put ? 64 : 192));
            EXPECT_EQ(g_script.remote_addr, peer_base + (put ? 192 : 64));
            EXPECT_EQ(g_script.opcode, put ? isa::kWrite : isa::kRead);
            EXPECT_EQ(g_script.bytes, 64u);
            EXPECT_EQ(g_script.local_rank, local_rank);
            EXPECT_EQ(g_script.qp, 0u);
            EXPECT_EQ(g_script.sync_id, put ? 0u : 3u);
        }
    }
}

TEST(InDieSubmit, InvalidTensorViewsAreRejectedBeforePosting) {
    World world;
    Scratch scratch;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 32};
    WordTensor peer{reinterpret_cast<uint32_t *>(world.remote_window), 32};
    auto reject_put = [&](WordTensor dst, WordTensor src) {
        g_script.reset();
        ProtocolWriter writer;
        const auto request = RdmaTput(dst, src, scratch, workspace, 1, 0);
        const auto result = simpler::comm::async::submit_request(writer, request);
        EXPECT_EQ(result.state, SubmitState::REJECTED);
        EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_TRUE(g_script.device.empty());
        EXPECT_EQ(writer.commits, 0u);
    };
    reject_put({peer.ptr, 16}, local);
    reject_put(peer, {local.ptr, 16, 2});
    reject_put(peer, {local.ptr + 1, 16});
    reject_put(local, peer);
    reject_put({reinterpret_cast<uint32_t *>(world.remote_window + 4032), 32}, local);
    reject_put(peer, {local.ptr, 0});
    reject_put({peer.ptr, INT64_MAX}, {local.ptr, INT64_MAX});
    auto invalid_peer = RdmaPeerTensor(local, workspace, 2, 0);
    EXPECT_EQ(invalid_peer.data(), nullptr);
    reject_put(invalid_peer, local);

    for (const auto &invalid : {
             RdmaTput(peer, local, scratch, nullptr, 1, 0),
             RdmaTput(peer, local, scratch, workspace, 0, 0),
             RdmaTput(peer, local, scratch, workspace, 1, 2),
             RdmaTput(peer, local, scratch, workspace, 2, 0),
             RdmaTput(peer, local, scratch, workspace, 1, 0, 8),
         }) {
        g_script.reset();
        ProtocolWriter writer;
        EXPECT_EQ(simpler::comm::async::submit_request(writer, invalid).state, SubmitState::REJECTED);
        EXPECT_TRUE(g_script.device.empty());
    }
}

TEST(InDieSubmit, ValidationFailurePublishesInvalidAndDoesNotReserve) {
    g_script.reset();
    World world;
    world.context.rankNum = 0;
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"fail", "publish"}));
    EXPECT_TRUE(g_script.device.empty());
}

TEST(InDieSubmit, StandaloneRejectsTruncatedWorkspaceBeforePosting) {
    World world;
    const auto table_end = offsetof(decltype(world.storage), memory) + sizeof(world.storage.memory);
    for (auto bytes : {sizeof(world.storage.info), table_end - 1}) {
        SCOPED_TRACE(bytes);
        comm_workspace<CommWorkspaceKind::RDMA>(world.context).size = bytes;
        expect_builtin_rejection(world);
    }
}

TEST(InDieSubmit, StandaloneRejectsMisplacedWorkspaceTablesBeforePosting) {
    World world;
    auto displaced = world.storage;
    auto &info = world.storage.info;
    info.sqPtr = reinterpret_cast<uint64_t>(displaced.queues);
    expect_builtin_rejection(world);
    info = displaced.info;
    info.scqPtr = reinterpret_cast<uint64_t>(displaced.queues);
    expect_builtin_rejection(world);
    info = displaced.info;
    info.memPtr = reinterpret_cast<uint64_t>(displaced.memory);
    expect_builtin_rejection(world);
}

TEST(InDieSubmit, StandaloneRejectsMismatchedDomainRankCountBeforePosting) {
    World world;
    world.context.rankNum = 3;
    expect_builtin_rejection(world);
}

TEST(InDieSubmit, StandaloneRejectsWrappingDomainWindowsBeforePosting) {
    for (uint32_t rank : {0u, 1u}) {
        SCOPED_TRACE(rank);
        World world;
        world.storage.memory[rank].addr = UINT64_MAX - 127;
        world.context.windowsIn[rank] = world.storage.memory[rank].addr;
        expect_builtin_rejection(world);
    }
}

TEST(InDieSubmit, StandalonePostsWindowOffsetsOnExplicitNonzeroQueue) {
    g_script.reset();
    World<2> world;
    world.args.qp_index = 1;
    world.args.local_offset = 64;
    world.args.remote_offset = 128;
    world.storage.queues[2].error = 3;
    expect_success_record(world, 3);
    ProtocolWriter writer;
    ASSERT_EQ(world.submit(writer).state, SubmitState::ACCEPTED);
    EXPECT_EQ(g_script.local_addr, reinterpret_cast<uint64_t>(world.local_window) + 64);
    EXPECT_EQ(g_script.remote_addr, reinterpret_cast<uint64_t>(world.remote_window) + 128);
    EXPECT_EQ(g_script.qp, 1u);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].addr, (uint64_t{3} << 32) | 2);
}

TEST(InDieSubmit, ZeroCommContextRejectsWithoutRingingTheDoorbell) {
    g_script.reset();
    World world;
    world.args.comm_context = 0;
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(doorbell_stores(), 0);
    EXPECT_TRUE(g_script.device.empty());
}

TEST(InDieSubmit, MisalignedCommContextRejectsWithoutRingingTheDoorbell) {
    g_script.reset();
    World world;
    world.args.comm_context = reinterpret_cast<uint64_t>(&world.context) + 1;
    ASSERT_NE(world.args.comm_context % alignof(CommContext), 0u);
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(doorbell_stores(), 0);
    EXPECT_TRUE(g_script.device.empty());
}

TEST(InDieSubmit, SyncIdAboveSevenRejectsWithoutRingingTheDoorbell) {
    g_script.reset();
    World world;
    ProtocolWriter writer;
    const auto result = world.submit(writer, 8);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(doorbell_stores(), 0);
    EXPECT_TRUE(g_script.device.empty());
}

TEST(InDieSubmit, ExistingWriterErrorRejectsWithoutRingingTheDoorbell) {
    g_script.reset();
    World world;
    ProtocolWriter writer;
    writer.error = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(doorbell_stores(), 0);
    EXPECT_TRUE(g_script.device.empty());
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST(InDieSubmit, FullSlabReservesThenPublishesOverflow) {
    g_script.reset();
    World world;
    ProtocolWriter writer;
    writer.capacity = 0;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "fail", "publish"}));
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"session"}));
}

TEST(InDieSubmit, BusyLockPostsNothingAndDoesNotPublish) {
    g_script.reset();
    g_script.lock_ok = false;
    World world;
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::BUSY);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_FALSE(result.failed());
    EXPECT_EQ(writer.error, SIMPLER_ERROR_NONE);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 0);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "finish"}));
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"session", "lock"}));
}

TEST(InDieSubmit, QueueErrorFailsThePostAndPublishesInvalid) {
    g_script.reset();
    World world;
    world.storage.queues[1].error = 3;
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "finish", "fail", "publish"}));
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"session", "lock", "unlock"}));
}

TEST(InDieSubmit, RecordMismatchPublishesInvalidAfterThePost) {
    g_script.reset();
    g_script.record_addr = nullptr;
    World world;
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 1u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "finish", "fail", "publish"}));
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"session", "lock", "stage", "store", "store", "unlock"}));
}

TEST(InDieSubmit, AcceptedPostCommitsOneInDieToken) {
    g_script.reset();
    World world;
    expect_success_record(world);
    ProtocolWriter writer;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::ACCEPTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_FALSE(result.failed());
    EXPECT_EQ(result.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "commit", "finish", "publish"}));
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"session", "lock", "stage", "store", "store", "unlock"}));
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::RDMA_IN_DIE_EVENT_HANDLE));
    EXPECT_EQ(writer.tokens[0].engine, 1u);
    EXPECT_EQ(writer.tokens[0].expected_value, 0u);
    EXPECT_EQ(writer.tokens[0].addr, (uint64_t{1} << 32) | 2);
    EXPECT_EQ(writer.tokens[0].backend_cookie, reinterpret_cast<uint64_t>(&world.storage));
}

TEST(InDieSubmit, PublicTensorEntryRejectsNonzeroQpEvenWhenAvailable) {
    g_script.reset();
    World<2> world;
    Scratch scratch;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    pto::comm::AsyncSession session;
    ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 3, 1));
    WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 16};
    auto peer = RdmaPeerTensor(local, workspace, 1, 0);
    for (const auto &request : {RdmaTput(peer, local, workspace, 1), RdmaTget(local, peer, workspace, 1)}) {
        g_script.device.clear();
        DeferredCompletionSlab slab{};
        auto ctx = submission_context(slab);
        EXPECT_FALSE(send_request_entry(ctx, request, session));
        EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(slab.count, 0u);
        EXPECT_TRUE(g_script.device.empty());
        EXPECT_EQ(world.head, 1u);
    }
}

TEST(InDieSubmit, SlabAndRequestFailuresShareTheFirstCompletionError) {
    DeferredCompletionSlab slab{};
    auto ctx = submission_context(slab);
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    writer.fail(SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    writer.fail(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.error_code(), SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_FALSE(simpler::rdma::fail_request(ctx));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(slab.count, 0u);
}

TEST(InDieSubmit, PublicEntriesRegisterEachGetAndPutExactlyOnce) {
    for (bool reuse : {false, true}) {
        SCOPED_TRACE(reuse);
        g_script.reset();
        World world;
        Scratch scratch;
        auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
        pto::comm::AsyncSession session;
        if (reuse) {
            ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 3));
        }
        g_script.device.clear();
        DeferredCompletionSlab slab{};
        auto ctx = submission_context(slab);
        WordTensor source{reinterpret_cast<uint32_t *>(world.local_window + 64), 16};
        WordTensor target{reinterpret_cast<uint32_t *>(world.local_window + 192), 16};
        auto peer_src = RdmaPeerTensor(source, workspace, 1, 0);
        auto peer_dst = RdmaPeerTensor(target, workspace, 1, 0);
        for (uint32_t i = 0; i < 4; ++i) {
            const bool put = (i & 1) != 0;
            expect_success_record(world, 1, world.head);
            if (reuse) {
                const auto request =
                    put ? RdmaTput(peer_dst, source, workspace, 1) : RdmaTget(target, peer_src, workspace, 1);
                ASSERT_TRUE(send_request_entry(ctx, request, session));
                EXPECT_EQ(g_script.staged_scratch, scratch.data);
                EXPECT_EQ(g_script.staged_bytes, sizeof(scratch.data));
            } else {
                const auto request = put ? RdmaTput(peer_dst, source, scratch, workspace, 1, 0, 3) :
                                           RdmaTget(target, peer_src, scratch, workspace, 1, 0, 3);
                ASSERT_TRUE(send_request_entry(ctx, request));
            }
            EXPECT_EQ(g_script.staged_sync, 3u);
            ASSERT_EQ(slab.count, i + 1);
            EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
            const auto &entry = slab.entries[i];
            EXPECT_EQ(entry.addr, (uint64_t{1} << 32) | (i + 2));
            EXPECT_EQ(entry.backend_cookie, reinterpret_cast<uint64_t>(workspace));
            EXPECT_EQ(entry.engine, COMPLETION_ENGINE_ROCE);
            EXPECT_EQ(entry.expected_value, 0u);
            EXPECT_EQ(entry.completion_type, static_cast<int32_t>(CompletionType::RDMA_IN_DIE_EVENT_HANDLE));
            EXPECT_EQ(g_script.opcode, put ? pto::comm::rdma::in_die::kWrite : pto::comm::rdma::in_die::kRead);
        }
        EXPECT_EQ(world.head, 5u);
        EXPECT_EQ(world.tail, 0u);
        EXPECT_EQ(world.sq_tail, 0u);
        uint32_t builds = 0;
        for (const auto &step : g_script.device)
            builds += step == "session";
        EXPECT_EQ(builds, reuse ? 0u : 4u);
    }
}

TEST(InDieSubmit, RegistrationReportsOverflowWithoutChangingTheLastEntry) {
    DeferredCompletionSlab slab{};
    auto ctx = submission_context(slab);
    slab.count = MAX_COMPLETIONS_PER_TASK;
    slab.entries[MAX_COMPLETIONS_PER_TASK - 1].addr = 11;
    CompletionToken token{};
    token.addr = 12;
    EXPECT_FALSE(register_completion_condition(ctx, token));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(slab.count, MAX_COMPLETIONS_PER_TASK);
    EXPECT_EQ(slab.entries[MAX_COMPLETIONS_PER_TASK - 1].addr, 11u);
}

TEST(InDieSubmit, InvalidTaskDoesNotPostOrRegister) {
    g_script.reset();
    World world;
    Scratch scratch;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 16};
    auto peer = RdmaPeerTensor(local, workspace, 1, 0);
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(TaskId::invalid(), &slab);
    EXPECT_FALSE(send_request_entry(ctx, RdmaTget(local, peer, scratch, workspace, 1, 0, 3)));
    EXPECT_EQ(slab.count, 0u);
    EXPECT_TRUE(g_script.device.empty());
}

TEST(InDieSubmit, ReusableSessionRejectsInvalidOrMismatchedBindingBeforeReservation) {
    for (int mismatch = 0; mismatch < 9; ++mismatch) {
        SCOPED_TRACE(mismatch);
        g_script.reset();
        World world;
        Scratch scratch;
        auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
        pto::comm::AsyncSession session;
        ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 3));
        if (mismatch == 0) session.valid = false;
        if (mismatch == 1) session.engine = pto::comm::DmaEngine::SDMA;
        if (mismatch == 2) session.contextGm = reinterpret_cast<uint8_t *>(&world.context);
        if (mismatch == 3) session.syncId = 8;
        if (mismatch == 4) session.qpIdxBase = 1;
        if (mismatch == 5) session.cfg.rdma.myPe = 1;
        if (mismatch == 6) session.tmpBufAddr = nullptr;
        if (mismatch == 7) session.tmpBufSize = 63;
        if (mismatch == 8) session.cfg.rdma.backend = pto::comm::RdmaBackend::NONE;
        WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 16};
        auto peer = RdmaPeerTensor(local, workspace, 1, 0);
        g_script.device.clear();
        ProtocolWriter writer;
        const auto result = simpler::comm::async::submit_request(writer, RdmaTget(local, peer, workspace, 1), session);
        EXPECT_EQ(result.state, SubmitState::REJECTED);
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(writer.steps, (std::vector<std::string>{"fail", "publish"}));
        EXPECT_TRUE(g_script.device.empty());
        EXPECT_EQ(world.head, 1u);
    }
}

TEST(InDieSubmit, PublicSessionRejectsBeforePostingOrRegistering) {
    for (int rejected = 0; rejected < 6; ++rejected) {
        SCOPED_TRACE(rejected);
        g_script.reset();
        World world;
        Scratch scratch;
        auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
        pto::comm::AsyncSession session;
        ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 0, 0));
        if (rejected == 0) session.valid = false;
        if (rejected == 1) session.contextGm = nullptr;
        if (rejected == 2) world.head = world.storage.queues[1].cq.depth - 1;
        if (rejected == 4) session.tmpBufAddr = nullptr;
        if (rejected == 5) session.tmpBufSize = 63;
        expect_success_record(world);
        const uint32_t head = world.head;
        g_script.device.clear();
        DeferredCompletionSlab slab{};
        auto ctx = submission_context(slab);
        if (rejected == 3) ctx.completion_capacity = 0;
        WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 16};
        auto peer = RdmaPeerTensor(local, workspace, 1, 0);
        auto request = RdmaTget(local, peer, workspace, 1);
        EXPECT_FALSE(send_request_entry(ctx, request, session));
        EXPECT_EQ(slab.count, 0u);
        EXPECT_EQ(world.head, head);
        EXPECT_EQ(world.tail, 0u);
        EXPECT_EQ(world.sq_tail, 0u);
        EXPECT_EQ(doorbell_stores(), 0);
        EXPECT_EQ(
            slab.error_code, rejected == 2 ? SIMPLER_ERROR_NONE :
                             rejected == 3 ? SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW :
                                             SIMPLER_ERROR_ASYNC_COMPLETION_INVALID
        );
    }
}

TEST(InDieSubmit, PublicSessionRetriesOnlyTheBusyRequestAfterConsumerProgress) {
    g_script.reset();
    World world;
    world.head = 0;
    world.storage.queues[1].sq.depth = world.storage.queues[1].cq.depth = 4;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    Scratch scratch;
    pto::comm::AsyncSession session;
    ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 3));
    DeferredCompletionSlab slab{};
    auto ctx = submission_context(slab);
    WordTensor local{reinterpret_cast<uint32_t *>(world.local_window), 16};
    auto peer = RdmaPeerTensor(local, workspace, 1, 0);
    const auto request = RdmaTput(peer, local, workspace, 1);
    for (uint32_t i = 0; i < 3; ++i) {
        expect_success_record(world);
        ASSERT_TRUE(send_request_entry(ctx, request, session));
        ASSERT_EQ(slab.count, i + 1);
    }
    const auto doorbell = world.sq_doorbell;
    const auto cq_doorbell = world.cq_doorbell;
    DeferredCompletionEntry saved[4];
    std::memcpy(saved, slab.entries, sizeof(saved));
    g_script.device.clear();
    EXPECT_FALSE(send_request_entry(ctx, request, session));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(slab.count, 3u);
    EXPECT_EQ(std::memcmp(saved, slab.entries, sizeof(saved)), 0);
    EXPECT_EQ(g_script.device, (std::vector<std::string>{"lock", "unlock"}));
    EXPECT_EQ(world.head, 3u);
    EXPECT_EQ(world.sq_doorbell, doorbell);
    EXPECT_EQ(world.cq_doorbell, cq_doorbell);
    EXPECT_EQ(world.tail, 0u);
    EXPECT_EQ(world.sq_tail, 0u);

    // Only the consumer releases capacity. The producer retries the fourth PUT once.
    world.tail = world.sq_tail = 1;
    expect_success_record(world);
    ASSERT_TRUE(send_request_entry(ctx, request, session));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
    ASSERT_EQ(slab.count, 4u);
    EXPECT_EQ(std::memcmp(saved, slab.entries, 3 * sizeof(DeferredCompletionEntry)), 0);
    EXPECT_EQ(slab.entries[3].addr, (uint64_t{1} << 32) | 4);
    EXPECT_EQ(slab.entries[3].backend_cookie, reinterpret_cast<uint64_t>(workspace));
    EXPECT_EQ(world.head, 4u);
    EXPECT_EQ(world.tail, 1u);
    EXPECT_EQ(world.sq_tail, 1u);
    EXPECT_EQ(doorbell_stores(), 2);
    EXPECT_NE(world.sq_doorbell, doorbell);
    EXPECT_EQ(world.cq_doorbell, cq_doorbell);
}

TEST(InDieSubmit, OneSessionSelectsEachPeersQueueAndRegisteredWindow) {
    g_script.reset();
    World<2, 3> world;
    auto *workspace = reinterpret_cast<uint8_t *>(&world.storage);
    alignas(64) uint8_t third_window[4096]{};
    world.storage.memory[2] = {4096, reinterpret_cast<uint64_t>(third_window), 15, 16};
    alignas(128) uint32_t other_head = 7;
    alignas(8) uint64_t other_db = 0;
    world.storage.queues[4].sq.head = reinterpret_cast<uint64_t>(&other_head);
    world.storage.queues[4].sq.doorbell = reinterpret_cast<uint64_t>(&other_db);
    Scratch scratch;
    pto::comm::AsyncSession session;
    ASSERT_TRUE(pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, 0, session, 3));
    DeferredCompletionSlab slab{};
    auto ctx = submission_context(slab);
    WordTensor local{reinterpret_cast<uint32_t *>(world.local_window + 64), 16};
    for (uint32_t peer : {1u, 2u, 1u}) {
        auto remote = RdmaPeerTensor(local, workspace, peer, 0);
        const auto request =
            peer == 1 ? RdmaTput(remote, local, workspace, peer) : RdmaTget(local, remote, workspace, peer);
        const uint32_t row = peer * world.storage.info.qpNum;
        const uint32_t head = peer == 1 ? world.head : other_head;
        expect_success_record(world, row, head);
        const uint32_t before = slab.count;
        ASSERT_TRUE(send_request_entry(ctx, request, session));
        ASSERT_EQ(slab.count, before + 1);
        EXPECT_EQ(slab.entries[before].addr, (uint64_t{row} << 32) | (head + 1));
        EXPECT_EQ(slab.entries[before].backend_cookie, reinterpret_cast<uint64_t>(workspace));
        EXPECT_EQ(g_script.staged_peer, peer);
        EXPECT_EQ(g_script.remote_addr, world.storage.memory[peer].addr + 64);
        EXPECT_EQ(g_script.staged_scratch, scratch.data);
        EXPECT_EQ(g_script.staged_sync, 3u);
    }
    EXPECT_EQ(slab.count, 3u);
    EXPECT_EQ(world.head, 3u);
    EXPECT_EQ(other_head, 8u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
}

TEST(InDieSubmit, BusyFinishFailurePublishesRegistrationFailure) {
    g_script.reset();
    g_script.lock_ok = false;
    World world;
    ProtocolWriter writer;
    writer.fail_finish = true;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_NE(result.state, SubmitState::BUSY);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "finish", "fail", "publish"}));
}

TEST(InDieSubmit, BusyFinishFailureKeepsTheWriterError) {
    g_script.reset();
    g_script.lock_ok = false;
    World world;
    ProtocolWriter writer;
    writer.fail_finish = true;
    writer.finish_error = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(result.submitted_count, 0u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
}

TEST(InDieSubmit, FinishAfterCommitFailureIsPartial) {
    g_script.reset();
    World world;
    expect_success_record(world);
    ProtocolWriter writer;
    writer.fail_finish = true;
    const auto result = world.submit(writer);
    EXPECT_EQ(result.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(result.submitted_count, 1u);
    EXPECT_EQ(result.registered_count, 1u);
    EXPECT_EQ(writer.error, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.steps, (std::vector<std::string>{"reserve", "commit", "finish", "fail", "publish"}));
}
