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

#include "inner_kernel.h"
#include "runtime_types.h"
#include "async_context.h"
#include "../urma_queue_fixture.h"
#include "../urma_request_fixture.h"
#include "backend/urma/urma_completion_kernel.h"

namespace {

struct RunImage {
    simpler::percounter::PercounterControl control{};
    UrmaRunBinding binding{};
    pto2::resident::AsyncGroupData group{};
    alignas(128) DeferredCompletionEntry entries[MAX_COMPLETIONS_PER_TASK]{};
};

struct PutTrace {
    pto::comm::urma::UrmaQueueStage stages[2]{};
    uint32_t posts{};
    uint32_t last_bytes{};
    uint64_t dst{}, src{};
};

struct TestPutOps {
    using UrmaInfo = pto::comm::urma::UrmaInfo;
    using UrmaWQCtx = pto::comm::urma::UrmaWQCtx;
    static bool load_stages(const pto::comm::AsyncSession &, UrmaInfo *info, pto::comm::urma::UrmaQueueStage *&stages) {
        stages = reinterpret_cast<PutTrace *>(info->gatherRuntimeBase)->stages;
        return info->gatherQueueStageCapacity == 2;
    }

    static const UrmaInfo *
    checked_template(const pto::comm::AsyncSession &, UrmaInfo *info, pto::TestAddress<uint8_t> dst, uint64_t bytes) {
        constexpr uint64_t base = 0x10000;
        constexpr uint64_t length = pto::comm::urma::kUrmaMaxWqeTransferBytes;
        return dst.bytes - base <= length - bytes ? info : nullptr;
    }

    static void post(
        const pto::comm::AsyncSession &, UrmaInfo *info, uint32_t row, const UrmaInfo &, pto::TestAddress<uint8_t> dst,
        pto::TestAddress<uint8_t> src, uint32_t bytes, simpler::urma::UrmaQueuePosition position
    ) {
        auto &trace = *reinterpret_cast<PutTrace *>(info->gatherRuntimeBase);
        ++trace.posts;
        trace.last_bytes = bytes;
        trace.dst = dst.bytes;
        trace.src = src.bytes;
        auto &queue = reinterpret_cast<UrmaWQCtx *>(info->sqPtr)[row];
        queue.bbProducer = position.head + 1;
        queue.submittedWqeCount = position.submitted + 1;
        *reinterpret_cast<uint32_t *>(queue.headAddr) = position.head + 1;
        *reinterpret_cast<uint32_t *>(queue.dbAddr) = position.head + 1;
    }
};

class HbgUrmaRequest : public testing::TestWithParam<UrmaOp> {
protected:
    static constexpr uint32_t row = 4;  // First row for peer 1, sender 0.
    static constexpr uint64_t limit = pto::comm::urma::kUrmaMaxWqeTransferBytes;
    RunImage image{};
    simpler::test::UrmaQueueFixture queues;
    UrmaRowOwner owners[simpler::test::kRows]{};
    CommWorkspace domain{queues.addr(), queues.workspace_size()};
    UrmaRunBinding &binding = image.binding;
    AsyncCtx ctx{};
    PostScript script{};
    PutTrace trace{};
    uint64_t dst_address = 0x10000;
    uint64_t src_address = 0x20000;

    void use_single_queue() {
        queues.info.jettiesPerCore = binding.jetties_per_core = 1;
        queues.info.gatherRuntimeBase = queues.info.memPtr = reinterpret_cast<uint64_t>(&trace);
        queues.info.gatherQueueStageCapacity = 2;
    }

    void SetUp() override {
        ctx.resident_enabled = 1;
        ctx.resident = {reinterpret_cast<uint8_t *>(&image), sizeof(image), 1, offsetof(RunImage, group), 0};
        image.group.generation = ctx.resident.generation;
        image.group.capacity = MAX_COMPLETIONS_PER_TASK;
        image.group.entries_offset = offsetof(RunImage, entries);
        image.group.entries_bytes = pto2::resident::async_group_entry_bytes(image.group.capacity);
        image.control.image_bytes = sizeof(image);
        image.control.urma = {offsetof(RunImage, binding), 1};
        binding = {domain.addr, domain.size, reinterpret_cast<uint64_t>(owners), 0, row, 2, 2};
        queues.info.gatherRuntimeBase = queues.addr();
        queues.info.gatherRuntimeStride = 128;
        session_build_result.derive_from_workspace = true;
        native_block_idx = 0;
        native_subblock_dim = 1;
        native_subblock_id = 0;
        script.post_from_queue = true;
        active_script = &script;
    }

    void TearDown() override {
        session_build_result = {};
        active_script = nullptr;
    }

    bool make_session(pto::comm::AsyncSession &session, uint32_t peer = 0) {
        return pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
            reinterpret_cast<uint8_t *>(domain.addr), peer, session
        );
    }

    template <typename Post = void>
    bool send(
        uint64_t bytes, const CommWorkspace &workspace, pto::comm::AsyncSession *session = nullptr, bool raw = false,
        uint32_t peer = 1
    ) {
        using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
        using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
        using Tensor = pto::GlobalTensor<uint8_t, Shape, Stride>;
        const Shape shape(1, 1, 1, 1, bytes);
        const Stride stride(bytes, bytes, bytes, bytes, 1);
        const Tensor dst({dst_address}, shape, stride), src({src_address}, shape, stride);
        auto request =
            GetParam() == UrmaOp::TGET ? UrmaTget(dst, src, workspace, peer) : UrmaTput(dst, src, workspace, peer);
        if (raw) request.domain = nullptr;
        if constexpr (!std::is_void_v<Post>) {
            return simpler::urma::PercounterRequestAdapter(ctx).submit<Post>(request, session, nullptr);
        }
        return session ? send_request_entry(ctx, request, *session) : send_request_entry(ctx, request);
    }

    template <typename Post = void>
    void expect_rejected(uint64_t bytes, const CommWorkspace &workspace, int32_t error, uint32_t peer = 1) {
        const auto heads = queues.sq_head;
        const auto queues_before = queues.sq;
        const size_t posts = script.submissions.size();
        const uint32_t count = image.group.count;
        EXPECT_FALSE(send<Post>(bytes, workspace, nullptr, false, peer));
        EXPECT_EQ(int32_t{image.group.error_code}, error);
        EXPECT_EQ(uint32_t{image.group.count}, count);
        EXPECT_EQ(image.group.reservation_limit, 0u);
        EXPECT_EQ(queues.sq_head, heads);
        for (uint32_t i = 0; i < queues.sq.size(); ++i)
            EXPECT_EQ(queues.sq[i].submittedWqeCount, queues_before[i].submittedWqeCount);
        EXPECT_EQ(script.submissions.size(), posts);
    }

    void expect_target(uint32_t slot, uint32_t queue, uint32_t bb, uint32_t cqe) {
        const auto &entry = image.entries[slot];
        EXPECT_EQ(entry.engine, COMPLETION_ENGINE_URMA);
        EXPECT_EQ(entry.completion_type, COMPLETION_TYPE_URMA_EVENT_HANDLE);
        EXPECT_EQ(entry.backend_cookie, domain.addr);
        EXPECT_EQ(entry.addr >> 32, queue);
        EXPECT_EQ(static_cast<uint32_t>(entry.addr), bb);
        EXPECT_EQ(entry.expected_value, cqe);
    }
};

TEST_P(HbgUrmaRequest, SingleQueueAppendsAfterCounterAcrossSequenceWrap) {
    use_single_queue();
    trace.stages[0].initialized = 1;
    trace.stages[0].state = pto::comm::urma::UrmaQueueState::FinalQueued;
    alignas(64) uint32_t counter = 0;
    ASSERT_TRUE(register_completion_condition(
        ctx, {reinterpret_cast<uint64_t>(&counter), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0}
    ));
    queues.sq_head[row] = queues.sq_tail[row] = UINT32_MAX;
    queues.sq[row].submittedWqeCount = queues.cq_tail[row] = UINT32_MAX;
    ASSERT_TRUE(send<TestPutOps>(0, domain, nullptr, true));
    EXPECT_EQ(image.group.count, 1u);
    ASSERT_TRUE(send<TestPutOps>(limit, domain, nullptr, true));
    ASSERT_EQ(image.group.count, 2u);
    EXPECT_EQ(image.entries[0].addr, reinterpret_cast<uint64_t>(&counter));
    EXPECT_EQ(image.entries[0].completion_type, COMPLETION_TYPE_COUNTER);
    expect_target(1, row, 0, 0);
    ASSERT_TRUE(send<TestPutOps>(16, domain));
    expect_target(2, row, 1, 1);
    ASSERT_TRUE(send<TestPutOps>(limit + 1, domain));
    ASSERT_EQ(image.group.count, 5u);
    expect_target(3, row, 2, 2);
    expect_target(4, row, 3, 3);
    EXPECT_EQ(queues.sq_doorbell[row], 3u);
    EXPECT_EQ(image.group.reservation_limit, 0u);
    if (GetParam() == UrmaOp::TPUT) {
        EXPECT_EQ(trace.posts, 2u);
        EXPECT_EQ(trace.last_bytes, 16u);
        EXPECT_EQ(trace.dst, 0x10000u);
        EXPECT_EQ(trace.src, 0x20000u);
    } else {
        EXPECT_EQ(trace.posts, 0u);
    }
    pto::comm::AsyncSession session;
    ASSERT_TRUE(make_session(session, 1));
    ASSERT_TRUE(send<TestPutOps>(16, domain, &session));
    EXPECT_EQ(session.rt.urma.nextWqeSeq, 1u);
    expect_target(5, row, 4, 4);
    EXPECT_EQ(trace.posts, GetParam() == UrmaOp::TPUT ? 2u : 0u);
}

TEST_P(HbgUrmaRequest, SingleQueueUsesOnlyTheNativeSenderRow) {
    use_single_queue();
    native_block_idx = 1;
    native_subblock_dim = 2;
    native_subblock_id = 1;
    ASSERT_TRUE(send<TestPutOps>(16, domain, nullptr, true));
    expect_target(0, row + 3, 1, 1);
    EXPECT_EQ(queues.sq_head[row], 0u);
    native_block_idx = 2;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(trace.posts, GetParam() == UrmaOp::TPUT ? 1u : 0u);
}

class HbgUrmaPut : public HbgUrmaRequest {};

TEST_P(HbgUrmaPut, DirectPutKeepsIsaCompletionCursorsWithinOneLap) {
    use_single_queue();
    auto &sq = queues.sq[row];
    auto &cq = queues.cq[row];
    cq.cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    for (uint32_t i = 0; i <= simpler::test::kDepth; ++i) {
        ASSERT_TRUE(send<TestPutOps>(16, domain));
        // The external poller retires each PUT before the next submission.
        queues.sq_tail[row] = queues.sq_head[row];
        queues.cq_tail[row] = sq.submittedWqeCount;
    }
    ASSERT_EQ(trace.posts, simpler::test::kDepth + 1);
    // The next ISA operation rejects cursors more than one ring behind.
    EXPECT_LE(sq.bbProducer - sq.completedBb, sq.depth);
    EXPECT_LE(sq.submittedWqeCount - cq.completedCqe, cq.depth);
}

TEST_P(HbgUrmaRequest, EmptyNativeWaitHasNoPeerAndDoesNotRetireEarlierWork) {
    AsyncSession session;
    ASSERT_TRUE(make_session(session, 1));
    ASSERT_TRUE(send(16, domain, &session));
    queues.set_cqe(row, 0, true);
    TestEvent event;
    event.handle = 0;
    event.urmaJettyCount = event.urmaActiveSlotMask = 0;
    event.urmaJettyBase = session.qpIdxBase;
    EXPECT_TRUE(simpler::urma::wait_native_event(ctx, session, event));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(image.group.count, 1u);
    EXPECT_EQ(queues.sq_tail[row], 0u);
    EXPECT_EQ(queues.cq_tail[row], 0u);
    event.postFailed = true;
    EXPECT_FALSE(simpler::urma::wait_native_event(ctx, session, event));
}

TEST_P(HbgUrmaPut, NativeWaitUsesTheBoundRowOwner) {
    AsyncSession session;
    ASSERT_TRUE(make_session(session, 1));
    TestEvent event;
    event.handle = (uint64_t{1} << 32) | 1;
    event.urmaJettyBase = session.qpIdxBase;
    event.urmaActiveSlotMask = 1;
    event.urmaTargetBbPerJetty[0] = event.urmaTargetCqePerJetty[0] = 1;
    event.wait_result = true;
    queues.cq[row].cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    queues.set_cqe(row, 0, true);
    queues.sq[row].bbProducer = queues.sq[row].submittedWqeCount = 1;
    session.cfg.urma.cqePolicy = pto::comm::urma::UrmaCqePolicy::Final;
    owners[row].value = UrmaRowOwner::inspecting;
    EXPECT_FALSE(simpler::urma::wait_native_event(ctx, session, event));
    EXPECT_EQ(queues.cq_tail[row], 0u);
    EXPECT_EQ(owners[row].value, UrmaRowOwner::inspecting);
    owners[row].value = 0;
    ASSERT_TRUE(simpler::urma::wait_native_event(ctx, session, event));
    EXPECT_EQ(owners[row].value, 0u);
    EXPECT_EQ(queues.cq_tail[row], 1u);
    EXPECT_EQ(event.wait_calls, 1u);
    EXPECT_EQ(image.group.count, 0u);
}

TEST_P(HbgUrmaPut, DirectPutChecksTheWholeRemoteRangeBeforeReservation) {
    use_single_queue();
    dst_address += limit - 16;
    ASSERT_TRUE(send<TestPutOps>(16, domain));
    EXPECT_EQ(queues.sq_doorbell[row], 1u);
    queues.sq_tail[row] = queues.cq_tail[row] = 1;
    ++dst_address;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(queues.sq_doorbell[row], 1u);
    EXPECT_EQ(queues.sq[row].completedBb, 0u);
    EXPECT_EQ(queues.cq[row].completedCqe, 0u);
    EXPECT_EQ(trace.posts, 1u);
}

TEST_P(HbgUrmaPut, DirectPutRejectsNullAddressesBeforePosting) {
    use_single_queue();
    dst_address = 0;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    image.group.error_code = SIMPLER_ERROR_NONE;
    dst_address = 0x10000;
    src_address = 0;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    image.group.error_code = SIMPLER_ERROR_NONE;
    src_address = 0x20000;
    queues.info.memPtr = 0;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(trace.posts, 0u);
}

TEST_P(HbgUrmaPut, DirectPutRequiresValidStagesAndAnUnreservedGroup) {
    use_single_queue();
    queues.info.gatherQueueStageCapacity = 0;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    image.group.error_code = SIMPLER_ERROR_NONE;
    queues.info.gatherQueueStageCapacity = 2;
    const auto held = pto2::resident::reserve_conditions(ctx.resident, 1);
    ASSERT_NE(held.serial, 0u);
    EXPECT_FALSE(send<TestPutOps>(16, domain));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(image.group.reservation_serial, held.serial);
    EXPECT_EQ(image.group.reservation_limit, 1u);
    EXPECT_EQ(image.group.count, 0u);
    EXPECT_EQ(trace.posts, 0u);
}

INSTANTIATE_TEST_SUITE_P(Put, HbgUrmaPut, testing::Values(UrmaOp::TPUT));

TEST_P(HbgUrmaRequest, SingleQueueRejectsFullOrInconsistentRingsBeforePosting) {
    use_single_queue();
    for (uint32_t used : {queues.sq[row].depth, UINT32_MAX}) {
        queues.sq_head[row] = used;
        expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        image.group.error_code = SIMPLER_ERROR_NONE;
        queues.sq_head[row] = 0;
        queues.sq[row].submittedWqeCount = used;
        expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        image.group.error_code = SIMPLER_ERROR_NONE;
        queues.sq[row].submittedWqeCount = 0;
    }
    EXPECT_EQ(queues.sq_doorbell[row], 0u);
    EXPECT_EQ(trace.posts, 0u);
}

TEST_P(HbgUrmaRequest, SingleQueuePreservesOverflowBeforeRingAndStageErrors) {
    use_single_queue();
    image.group.count = image.group.capacity;
    queues.sq_head[row] = queues.sq[row].depth;
    script.has_pending_stage = true;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW, binding.local_rank);
    image.group.error_code = SIMPLER_ERROR_NONE;
    image.group.count = queues.sq_head[row] = 0;
    using State = pto::comm::urma::UrmaQueueState;
    auto &stage = trace.stages[1];
    stage.initialized = 1;
    for (auto state : {State::FinalQueued, State::OpenNoCqePrefix, State::Clean}) {
        stage.state = state;
        stage.nextBbSequence = state == State::Clean ? 1 : 0;
        expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(stage.state, state);
        EXPECT_EQ(stage.publishedBbSequence, 0u);
        image.group.error_code = SIMPLER_ERROR_NONE;
    }
    script.has_pending_stage = false;
    stage.nextBbSequence = 0;
    image.group.reservation_serial = UINT32_MAX;
    expect_rejected<TestPutOps>(16, domain, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(trace.posts, 0u);
    EXPECT_EQ(queues.sq_doorbell[row], 0u);
}

TEST_P(HbgUrmaRequest, WqeLimitAndUnevenTailRegisterOnlyThePostedRows) {
    pto::comm::AsyncSession session;
    ASSERT_TRUE(make_session(session, 1));
    session.rt.urma.nextWqeSeq = UINT32_MAX;
    queues.sq_head[row] = queues.sq_tail[row] = UINT32_MAX;
    queues.sq[row].submittedWqeCount = queues.cq_tail[row] = 9;
    ASSERT_TRUE(send(limit, domain, &session));
    ASSERT_TRUE(send(limit + 17, domain, &session));
    ASSERT_TRUE(send(16, domain, &session));
    ASSERT_EQ(image.group.count, 4u);
    ASSERT_TRUE(send(16, domain, &session));
    ASSERT_EQ(image.group.count, 5u);
    ASSERT_EQ(image.group.reservation_limit, 0u);
    ASSERT_EQ(script.submissions.size(), 5u);
    EXPECT_EQ(script.submissions[1].shape[4], static_cast<int64_t>(limit));
    EXPECT_EQ(script.submissions[2].shape[4], 17);
    EXPECT_EQ(script.submissions[2].src, script.submissions[1].src + limit);
    EXPECT_EQ(script.submissions[2].dst, script.submissions[1].dst + limit);
    expect_target(0, row + 1, 1, 1);
    expect_target(1, row, 0, 10);
    expect_target(2, row + 1, 2, 2);
    expect_target(3, row, 1, 11);
    expect_target(4, row + 1, 3, 3);
}

TEST_P(HbgUrmaRequest, FullRequestOf64FitsAndThe65thDoesNotPost) {
    std::array<std::array<simpler::test::TestCqe, 32>, 2> ring{};
    for (uint32_t j = 0; j < ring.size(); ++j) {
        queues.sq[row + j].bufAddr = queues.cq[row + j].bufAddr = reinterpret_cast<uint64_t>(ring[j].data());
        queues.sq[row + j].depth = queues.cq[row + j].depth = ring[j].size();
    }
    ASSERT_TRUE(send(64 * limit, domain));
    ASSERT_EQ(image.group.count, 64u);
    for (uint32_t i = 0; i < 64; ++i)
        expect_target(i, row + i % 2, 1 + i / 2, 1 + i / 2);
    for (uint32_t j = 0; j < ring.size(); ++j)
        queues.sq_tail[row + j] = queues.cq_tail[row + j] = 32;
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST_P(HbgUrmaRequest, OversizedRequestAndMixedConditionsRejectBeforeTheFirstPost) {
    alignas(64) uint32_t counter = 0;
    ASSERT_TRUE(register_completion_condition(
        ctx, {reinterpret_cast<uint64_t>(&counter), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0}
    ));
    expect_rejected(64 * limit, domain, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST_P(HbgUrmaRequest, RequestRequiring65WqesCannotPostAPrefix) {
    expect_rejected(65 * limit, domain, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST_P(HbgUrmaRequest, EmptyRequestDoesNotBuildASessionOrRegisterACondition) {
    EXPECT_TRUE(send(0, domain));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(script.session_builds, 0U);
    EXPECT_EQ(image.group.count, 0U);
}

TEST_P(HbgUrmaRequest, QueueTargetsShareTheGroupWithAnEarlierCounterCondition) {
    alignas(64) uint32_t counter = 0;
    ASSERT_TRUE(register_completion_condition(
        ctx, {reinterpret_cast<uint64_t>(&counter), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0}
    ));
    ASSERT_TRUE(send(limit + 1, domain));
    ASSERT_EQ(image.group.count, 3U);
    EXPECT_EQ(image.entries[0].addr, reinterpret_cast<uint64_t>(&counter));
    EXPECT_EQ(image.entries[0].completion_type, COMPLETION_TYPE_COUNTER);
    expect_target(1, row, 1, 1);
    expect_target(2, row + 1, 1, 1);
}

TEST_P(HbgUrmaRequest, GatherRequestRejectsMissingGatherRuntime) {
    using namespace pto::comm;
    const auto gather_base = queues.info.gatherRuntimeBase;
    const auto gather_stride = queues.info.gatherRuntimeStride;
    uint8_t remote_data[32]{}, local_data[32]{};
    for (bool missing_base : {false, true}) {
        queues.info.gatherRuntimeBase = missing_base ? 0 : gather_base;
        queues.info.gatherRuntimeStride = missing_base ? gather_stride : 0;
        const auto heads = queues.sq_head;
        GatherSegment local{local_data, 32};
        EXPECT_FALSE(send_request_entry(ctx, UrmaTput(remote_data, &local, 1, 1), domain));
        EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(image.group.count, 0u);
        EXPECT_EQ(image.group.reservation_limit, 0u);
        EXPECT_EQ(queues.sq_head, heads);
        EXPECT_EQ(script.descriptor_session, nullptr);
        image.group.error_code = SIMPLER_ERROR_NONE;
    }
}

TEST_P(HbgUrmaRequest, ExplicitDomainValidatesRawTensorDescriptor) {
    using Shape = pto::Shape<1, 1, 1, 1, 16>;
    using Stride = pto::Stride<16, 16, 16, 16, 1>;
    using Tensor = pto::GlobalTensor<uint8_t, Shape, Stride>;
    const Shape shape(1, 1, 1, 1, 16);
    const Stride stride(16, 16, 16, 16, 1);
    const Tensor dst({0x10000}, shape, stride), src({0x20000}, shape, stride);
    auto *root = reinterpret_cast<uint8_t *>(domain.addr);
    const auto request = GetParam() == UrmaOp::TGET ? UrmaTget(dst, src, root, 1) : UrmaTput(dst, src, root, 1);
    queues.info.gatherRuntimeStride = 0;
    EXPECT_FALSE(send_request_entry(ctx, request, domain));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(image.group.count, 0u);
    EXPECT_EQ(script.session_builds, 0u);
    EXPECT_TRUE(script.submissions.empty());
}

TEST_P(HbgUrmaRequest, SharedPoolWorkspaceIsRefusedBeforePosting) {
    queues.info.layout = pto::comm::urma::UrmaLayout::SHARED_POOL;
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(HbgUrmaRequest, RawWorkspaceUsesTheNativeLocalJettyGroup) {
    native_block_idx = 1;
    ASSERT_TRUE(send(32, domain, nullptr, true));
    ASSERT_EQ(script.submissions.size(), 1u);
    EXPECT_EQ(script.submissions[0].workspace, reinterpret_cast<const uint8_t *>(domain.addr));
    expect_target(0, row + queues.info.jettiesPerCore, 1, 1);
}

TEST_P(HbgUrmaRequest, SiblingAivsUseTheSameNativeWorkspaceAndDisjointJettyGroups) {
    native_subblock_dim = 2;
    const auto &root = queues.info;
    for (uint32_t sender = 0; sender < 2; ++sender) {
        native_subblock_id = sender;
        pto::comm::AsyncSession session;
        ASSERT_TRUE(make_session(session, 1));
        EXPECT_EQ(session.contextGm, reinterpret_cast<const uint8_t *>(domain.addr));
        EXPECT_EQ(session.qpIdxBase, sender * root.jettiesPerCore);
        ASSERT_TRUE(send(16, domain, &session));
        ASSERT_TRUE(send(16, domain, &session));
        expect_target(2 * sender, row + sender * root.jettiesPerCore, 1, 1);
        expect_target(2 * sender + 1, row + sender * root.jettiesPerCore + 1, 1, 1);
    }
}

TEST_P(HbgUrmaRequest, PartialSubmissionPreservesEveryReturnedTargetBeforeReportingTheError) {
    script.post_from_queue = false;
    TestEvent first{}, second{};
    first.urmaJettyBase = 0;
    first.urmaJettyCount = 2;
    first.urmaTargetBbPerJetty[0] = 7;
    first.urmaTargetCqePerJetty[0] = 5;
    second = first;
    second.urmaTargetBbPerJetty[1] = 8;
    second.urmaTargetCqePerJetty[1] = 6;
    second.postFailed = true;
    script.events = {first, second};
    EXPECT_FALSE(send(3 * limit, domain));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    ASSERT_EQ(image.group.count, 2u);
    EXPECT_EQ(image.group.reservation_limit, 0u);
    EXPECT_EQ(script.submissions.size(), 2u);
    expect_target(0, row, first.urmaTargetBbPerJetty[0], first.urmaTargetCqePerJetty[0]);
    expect_target(1, row + 1, second.urmaTargetBbPerJetty[1], second.urmaTargetCqePerJetty[1]);
}

TEST_P(HbgUrmaRequest, ChangedReservationSerialRejectsSecondTargetAndPreservesFirst) {
    script.post_from_queue = false;
    TestEvent first{};
    first.urmaJettyBase = 0;
    TestEvent second = first;
    second.advance_serial_on_post = &image.group.reservation_serial;
    script.events = {first, second};
    const uint32_t initial_serial = image.group.reservation_serial;

    // A bound PUT and an unbound GET both use the checked completion writer.
    pto::comm::AsyncSession session;
    const bool bound = GetParam() == UrmaOp::TPUT;
    if (bound) {
        ASSERT_TRUE(make_session(session, 1));
    }
    EXPECT_FALSE(send(limit + 1, domain, bound ? &session : nullptr));
    ASSERT_EQ(script.submissions.size(), 2u);
    EXPECT_EQ(image.group.reservation_serial, initial_serial + 2);
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    ASSERT_EQ(image.group.count, 1u);
    expect_target(0, row, first.urmaTargetBbPerJetty[0], first.urmaTargetCqePerJetty[0]);
}

TEST_P(HbgUrmaRequest, PerPeerTensorRequestKeepsFullSessionGroupAndRegistersActiveSlotOnly) {
    pto::comm::AsyncSession session;
    ASSERT_TRUE(make_session(session));
    session.rt.urma.nextWqeSeq = 1;
    queues.sq_head[row] = queues.sq[row].submittedWqeCount = 7;
    queues.sq_head[row + 1] = queues.sq[row + 1].submittedWqeCount = 5;

    ASSERT_TRUE(send(32, domain, &session));
    ASSERT_EQ(script.submissions.size(), 1u);
    const auto &post = script.submissions.front();
    EXPECT_EQ(post.jetty_base, 0u);
    EXPECT_EQ(post.jetty_count, 2u);
    EXPECT_EQ(post.active_slot, 1u);
    EXPECT_EQ(script.last_validated_peer, 1u);
    EXPECT_EQ(queues.sq_head[row], 7u);
    EXPECT_EQ(session.rt.urma.nextWqeSeq, 2u);
    ASSERT_EQ(image.group.count, 1u);
    expect_target(0, row + 1, 6, 6);
}

TEST_P(HbgUrmaRequest, SingleGatherUsesTheActiveJettyEndCqeAndFinishesItsReservation) {
    using namespace pto::comm;
    TestEvent event{};
    event.urmaActiveSlotMask = 1;
    event.urmaJettyBase = 0;
    event.urmaTargetCqePerJetty[0] = 12;
    event.urmaTargetBbPerJetty[0] = 19;
    script.events.push_back(event);
    uint8_t remote_data[32]{}, local_data[32]{};
    GatherSegment local{local_data, 32};
    ASSERT_TRUE(send_request_entry(ctx, UrmaTput(remote_data, &local, 1, 1), domain));
    EXPECT_EQ(script.descriptor_dst, remote_data);
    EXPECT_EQ(script.descriptor_src, &local);
    EXPECT_EQ(script.descriptor_segment_count, 1u);
    EXPECT_EQ(script.last_validated_peer, 1u);
    ASSERT_EQ(image.group.count, 1u);
    EXPECT_EQ(image.group.reservation_limit, 0u);
    expect_target(0, row, 19, 12);
}

TEST_P(HbgUrmaRequest, UnsupportedDoorbellModePreventsPosting) {
    using pto::comm::urma::UrmaDbMode;
    for (auto mode : {UrmaDbMode::HW_DB, UrmaDbMode::INVALID_DB}) {
        queues.cq[row].dbMode = mode;
        expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        image.group.error_code = SIMPLER_ERROR_NONE;
    }
}

TEST_P(HbgUrmaRequest, MisalignedCqeBufferPreventsPosting) {
    queues.cq[row].bufAddr += sizeof(uint32_t);
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(HbgUrmaRequest, SqDepthMustFitTheCqeEntryIndexBeforePosting) {
    queues.sq[row].depth = 131072;
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    image.group.error_code = SIMPLER_ERROR_NONE;
    queues.sq[row].depth = 65536;
    EXPECT_TRUE(send(16, domain));
}

TEST_P(HbgUrmaRequest, HardwareDoorbellOnSecondQueuePreventsPostingOnFirstQueue) {
    queues.cq[row + 1].dbMode = pto::comm::urma::UrmaDbMode::HW_DB;
    expect_rejected(limit + 1, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(queues.sq_head[row], 0u);
    EXPECT_EQ(queues.sq_head[row + 1], 0u);
}

TEST_P(HbgUrmaRequest, GatherRequestRejectsHardwareDoorbellBeforePosting) {
    using namespace pto::comm;
    queues.cq[row].dbMode = urma::UrmaDbMode::HW_DB;
    TestEvent event{};
    event.urmaActiveSlotMask = 1;
    event.urmaJettyBase = 0;
    event.urmaTargetCqePerJetty[0] = 1;
    event.urmaTargetBbPerJetty[0] = 1;
    script.events.push_back(event);
    uint8_t remote_data[32]{}, local_data[32]{};
    GatherSegment local{local_data, 32};
    EXPECT_FALSE(send_request_entry(ctx, UrmaTput(remote_data, &local, 1, 1), domain));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(image.group.count, 0u);
    EXPECT_EQ(image.group.reservation_limit, 0u);
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(queues.sq_head[row], 0u);
}

TEST_P(HbgUrmaRequest, GatherRequestRejectsZeroAndOversizedSegmentBeforePosting) {
    uint8_t remote{}, local{};
    for (const uint32_t length : {0u, static_cast<uint32_t>(limit + 1)}) {
        SCOPED_TRACE(length);
        pto::comm::GatherSegment segment{&local, length};
        EXPECT_FALSE(send_request_entry(ctx, UrmaTput(&remote, &segment, 1, 1), domain));
        EXPECT_EQ(script.descriptor_session, nullptr);
        EXPECT_EQ(image.group.count, 0u);
        EXPECT_EQ(image.group.reservation_limit, 0u);
        EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        image.group.error_code = SIMPLER_ERROR_NONE;
    }
}

TEST_P(HbgUrmaRequest, FullSecondQueuePreventsPostingOnFirstQueue) {
    queues.sq_head[row + 1] = queues.sq[row + 1].depth;
    expect_rejected(limit + 1, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(HbgUrmaRequest, ForeignWorkspaceIsAnInvalidRequest) {
    CommWorkspace other = domain;
    other.addr = reinterpret_cast<uint64_t>(owners);
    expect_rejected(16, other, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(HbgUrmaRequest, RejectsWrongWorkspaceSizeBeforeBuilding) {
    const CommWorkspace wrong_size{domain.addr, domain.size + 64};
    expect_rejected(16, wrong_size, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(script.session_builds, 0u);
}

TEST_P(HbgUrmaRequest, RejectsOutOfRangePeerBeforeBuilding) {
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, binding.rank_count);
    EXPECT_EQ(script.session_builds, 0u);
}

TEST_P(HbgUrmaRequest, OutOfRangeNativeAivCannotPost) {
    native_block_idx = 2;
    pto::comm::AsyncSession session;
    EXPECT_FALSE(make_session(session, 1));
    expect_rejected(16, domain, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(HbgUrmaRequest, SessionFromAnotherAivCannotPost) {
    pto::comm::AsyncSession session;
    ASSERT_TRUE(make_session(session, 1));
    native_block_idx = 1;
    EXPECT_FALSE(send(16, domain, &session));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(image.group.count, 0u);
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(queues.sq_head[row], 0u);
    EXPECT_EQ(queues.sq_head[row + queues.info.jettiesPerCore], 0u);
}

TEST_P(HbgUrmaRequest, PublicSessionMayChooseItsPeerAtPostTime) {
    native_block_idx = 1;
    pto::comm::AsyncSession session;
    ASSERT_TRUE(make_session(session));
    EXPECT_EQ(session.contextGm, reinterpret_cast<uint8_t *>(domain.addr));
    ASSERT_TRUE(send(16, domain, &session));
    ASSERT_EQ(script.submissions.size(), 1u);
    EXPECT_EQ(queues.sq_head[row + 2], 1U);
    expect_target(0, row + 2, 1, 1);
}

INSTANTIATE_TEST_SUITE_P(GetAndPut, HbgUrmaRequest, testing::Values(UrmaOp::TGET, UrmaOp::TPUT));

}  // namespace
