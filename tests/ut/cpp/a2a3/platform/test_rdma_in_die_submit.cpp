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
#include <vector>

#define PTO_RDMA_SUPPORTED
#define PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
#define PTO_INST_HPP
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

enum class DmaEngine : uint32_t { RDMA = 2 };

enum class CompletionKind : uint32_t { RDMA_IN_DIE_CQE = 4 };

struct AsyncCompletionRecord {
    __gm__ uint8_t *addr{nullptr};
    uint64_t expected{0};
    CompletionKind kind{CompletionKind::RDMA_IN_DIE_CQE};
};

struct AsyncSession {
    __gm__ uint8_t *workspace{nullptr};
    uint32_t my_rank{0};
    uint32_t qp{0};
    uint32_t sync_id{0};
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
    Scratch &, __gm__ uint8_t *workspace, uint32_t my_pe, AsyncSession &session, uint32_t sync_id, uint32_t qp_index
) {
    (void)engine;
    if (!g_script.session_ok) return false;
    session.workspace = workspace;
    session.my_rank = my_pe;
    session.qp = qp_index;
    session.sync_id = sync_id;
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
    ctx.contextGm = session.workspace;
    ctx.destRankId = peer;
    ctx.qpIdx = session.qp;
    ctx.myPe = session.my_rank;
    ctx.syncId = session.sync_id;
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

inline void StageWqe(const RdmaExecContext &, Queue *, uint32_t, const Transfer &transfer, uint32_t, uint32_t) {
    g_script.device.push_back("stage");
    g_script.local_addr = transfer.local;
    g_script.remote_addr = transfer.remote;
    g_script.bytes = transfer.bytes;
    g_script.opcode = transfer.opcode;
}

template <typename T>
inline void Store(uint64_t, T, RdmaTmpBuffer, uint32_t) {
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

namespace {

using simpler::comm::async::CompletionReservation;
using simpler::comm::async::CompletionToken;
using simpler::comm::async::CompletionType;
using simpler::comm::async::SubmitResult;
using simpler::comm::async::SubmitState;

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

struct Scratch {};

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

template <uint32_t QpCount = 1>
struct World {
    struct Storage {
        pto::comm::rdma::RdmaInfo info{};
        pto::comm::rdma::in_die::Queue queues[2 * QpCount]{};
        pto::comm::rdma::RdmaMemInfo memory[3]{};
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
        info.rankCount = 2;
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
        context.rankNum = 2;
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

template <uint32_t QpCount>
void expect_success_record(World<QpCount> &world, uint32_t queue_index = 1) {
    const uint32_t index = 1;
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
