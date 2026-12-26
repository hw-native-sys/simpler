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

#ifndef __CPU_SIM
#define __CPU_SIM 1
#endif
#define SIMPLER_URMA_TEST_STUBS 1

namespace pto::GlobalTensorDim {
inline constexpr int DIM_0 = 0;
inline constexpr int DIM_1 = 1;
inline constexpr int DIM_2 = 2;
inline constexpr int DIM_3 = 3;
inline constexpr int DIM_4 = 4;
}  // namespace pto::GlobalTensorDim

#if !defined(SIMPLER_URMA_TEST_NO_NATIVE)
#define PTO_URMA_SUPPORTED 1

#include <gtest/gtest.h>
#include <pto/comm/dma_engine.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace pto::comm {
enum class AsyncSubmitMode : uint8_t { IMMEDIATE, DEFER, DEFER_AND_SUBMIT };
namespace urma {
enum class UrmaCqePolicy : uint8_t { NoCqe, OneCqe, Final };
}  // namespace urma
struct GatherSegment {
    const uint8_t *addr;
    uint32_t length;
};
struct AsyncSession {
    bool valid{};
    DmaEngine engine{};
    uint8_t *contextGm{};
    uint32_t destRankId{};
    AsyncSubmitMode submitMode{AsyncSubmitMode::IMMEDIATE};
    uint32_t batchSize{UINT32_MAX};
    uint32_t qpIdxBase{};
    struct Rt {
        struct {
            uint32_t nextWqeSeq{};
            uint8_t pendingStateMask{};
            uint32_t sessionEpoch{1};
        } urma;
    };
    mutable Rt rt;
    struct {
        struct {
            uint32_t qpCount{};
            urma::UrmaCqePolicy cqePolicy{};
        } urma;
    } cfg;
};
}  // namespace pto::comm

using pto::comm::AsyncSession;

namespace urma_test {
inline thread_local uint32_t total_wait_calls = 0;

struct TestEvent {
    uint64_t handle{(uint64_t{1} << 32) | 4};
    pto::comm::DmaEngine engine{pto::comm::DmaEngine::URMA};
    uint8_t urmaActiveSlotMask{3};
    std::array<uint32_t, 8> urmaTargetBbPerJetty{4, 9};
    std::array<uint32_t, 8> urmaTargetCqePerJetty{3, 7};
    uint16_t urmaJettyBase{2};
    uint16_t urmaJettyCount{2};
    bool postFailed{};
    bool wait_result{};
    mutable uint32_t wait_calls{};
    volatile uint32_t *advance_serial_on_post{};

    bool Wait(const AsyncSession &) const {
        ++wait_calls;
        ++total_wait_calls;
        return wait_result;
    }
};

}  // namespace urma_test

using urma_test::TestEvent;
using urma_test::total_wait_calls;

// Host-only doubles replace the ISA session and posting boundary. Adapter
// validation, slicing, posting and completion registration remain real.
namespace pto {
inline constexpr int64_t DYNAMIC = -1;

template <int64_t... Dims>
struct Shape {
    std::array<int64_t, 5> values;
    Shape(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e) :
        values{a, b, c, d, e} {}
};

template <int64_t... Dims>
using Stride = Shape<Dims...>;

template <typename T>
struct TestAddress {
    uint64_t bytes;
    bool operator==(std::nullptr_t) const { return bytes == 0; }
    TestAddress operator+(uint64_t elements) const { return {bytes + elements * sizeof(T)}; }
};

template <typename T, typename ShapeT, typename StrideT>
struct GlobalTensor {
    using RawDType = T;
    TestAddress<T> address;
    ShapeT shape;
    StrideT stride;
    GlobalTensor(TestAddress<T> ptr, ShapeT shp, StrideT steps) :
        address(ptr),
        shape(shp),
        stride(steps) {}
    TestAddress<T> data() const { return address; }
    int64_t GetShape(int dim) const { return shape.values[dim]; }
    int64_t GetStride(int dim) const { return stride.values[dim]; }
};

namespace comm {
using AsyncEvent = TestEvent;

template <DmaEngine Engine>
bool BuildAsyncSession(uint8_t *workspace, AsyncSession &session);
template <DmaEngine Engine>
bool BuildAsyncSession(uint8_t *workspace, uint32_t peer, AsyncSession &session);
template <DmaEngine Engine, typename Dst, typename Src>
AsyncEvent TGET_ASYNC(Dst dst, Src src, const AsyncSession &session, uint32_t peer);
template <DmaEngine Engine, typename Dst, typename Src>
AsyncEvent TPUT_ASYNC(Dst dst, Src src, const AsyncSession &session, uint32_t peer);
namespace urma {
inline uint64_t UrmaPeerMrBaseAddr(uint8_t *, uint32_t) { return 0; }
}  // namespace urma
}  // namespace comm
}  // namespace pto

namespace simpler::urma {
inline pto::comm::AsyncEvent post_urma_gather(
    uint8_t *dst, const pto::comm::GatherSegment *segments, uint32_t segment_count, pto::comm::AsyncSession &session,
    uint32_t peer
);
}  // namespace simpler::urma

#include "comm/async/backends/urma/detail/request.h"
namespace urma_test {
struct SessionBuildResult {
    uint32_t jetty_base{2};
    uint32_t jetty_count{2};
    bool valid{true};
    bool derive_from_workspace{};
};
inline thread_local SessionBuildResult session_build_result;
inline thread_local uint32_t native_block_idx = 0;
inline thread_local uint32_t native_subblock_dim = 1;
inline thread_local uint32_t native_subblock_id = 0;

struct Submission {
    bool put;
    uint64_t dst;
    uint64_t src;
    std::array<int64_t, 5> shape;
    std::array<int64_t, 5> stride;
    uint32_t peer;
    uint32_t jetty_base;
    uint32_t jetty_count;
    uint32_t active_slot;
    const uint8_t *workspace;
};
struct PostScript {
    std::vector<TestEvent> events;
    std::vector<Submission> submissions;
    uint32_t session_builds{};
    bool post_from_queue{};
    bool has_pending_stage{};
    uint32_t last_validated_peer{UINT32_MAX};
    const AsyncSession *descriptor_session{};
    const uint8_t *descriptor_workspace{};
    const void *descriptor_dst{};
    const void *descriptor_src{};
    uint32_t descriptor_segment_count{};
    uint32_t descriptor_peer{};
};
inline thread_local PostScript *active_script = nullptr;
}  // namespace urma_test

using urma_test::active_script;
using urma_test::native_block_idx;
using urma_test::native_subblock_dim;
using urma_test::native_subblock_id;
using urma_test::PostScript;
using urma_test::session_build_result;

namespace simpler::urma {
inline uint32_t get_block_idx() {
    if (session_build_result.derive_from_workspace) return native_block_idx;
    return session_build_result.jetty_count ? session_build_result.jetty_base / session_build_result.jetty_count : 0;
}
inline uint32_t get_subblockdim() { return session_build_result.derive_from_workspace ? native_subblock_dim : 1; }
inline uint32_t get_subblockid() { return session_build_result.derive_from_workspace ? native_subblock_id : 0; }
}  // namespace simpler::urma

namespace pto::comm {
namespace urma::detail {
inline uint64_t UrmaReadSystemCycle() { return 0; }
inline bool UrmaPollTimedOut(uint64_t, uint32_t polls) { return polls >= 2; }

inline const UrmaAivRuntimeHeader *GetUrmaOwnerHeader(const AsyncSession &, const UrmaInfo *) {
    static const UrmaAivRuntimeHeader owner{0, 0, 1, {}};
    return &owner;
}

inline bool GetUrmaQueueStages(const AsyncSession &session, UrmaInfo *&info, UrmaQueueStage *&stages) {
    info = reinterpret_cast<UrmaInfo *>(session.contextGm);
    stages = nullptr;
    return info != nullptr;
}

inline bool ValidateUrmaQueueTransition(
    const AsyncSession &, const UrmaInfo *, const UrmaQueueStage *, UrmaCqePolicy cqe, uint32_t peer
) {
    EXPECT_EQ(cqe, UrmaCqePolicy::OneCqe);
    active_script->last_validated_peer = peer;
    return !active_script->has_pending_stage;
}
}  // namespace urma::detail

template <DmaEngine Engine>
bool BuildAsyncSession(uint8_t *workspace, AsyncSession &session) {
    static_assert(Engine == DmaEngine::URMA);
    session = {};
    session.engine = Engine;
    session.contextGm = workspace;
    session.qpIdxBase = session_build_result.jetty_base;
    session.cfg.urma.qpCount = session_build_result.jetty_count;
    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::OneCqe;
    session.valid = session_build_result.valid;
    if (active_script != nullptr) ++active_script->session_builds;
    if (!session_build_result.derive_from_workspace) return session.valid;

    if (workspace == nullptr) {
        session.valid = false;
        return false;
    }
    const auto &info = *reinterpret_cast<const urma::UrmaInfo *>(workspace);
    const uint32_t width = info.jettiesPerCore;
    const uint32_t sender = native_block_idx * native_subblock_dim + native_subblock_id;
    const uint32_t bound = info.layout == urma::UrmaLayout::SHARED_POOL ? info.jettyCount : info.rowsPerPeer;
    session.cfg.urma.qpCount = width;
    session.valid =
        width != 0 && width <= urma::kUrmaMaxJettiesPerCore && width <= bound && sender <= (bound - width) / width;
    session.qpIdxBase = session.valid ? sender * width : 0;
    return session.valid;
}

template <DmaEngine Engine>
bool BuildAsyncSession(uint8_t *workspace, uint32_t peer, AsyncSession &session) {
    if (!BuildAsyncSession<Engine>(workspace, session)) return false;
    session.destRankId = peer;
    return true;
}

}  // namespace pto::comm

namespace simpler::urma {
bool queue_row_for(uint8_t *workspace, uint32_t peer, uint32_t jetty, uint32_t &row);
}  // namespace simpler::urma

namespace pto::comm {

template <typename Dst, typename Src>
AsyncEvent post_for_test(bool put, Dst dst, Src src, const AsyncSession &session, uint32_t peer) {
    auto &script = *active_script;
    const uint32_t active_slot = session.rt.urma.nextWqeSeq % session.cfg.urma.qpCount;
    script.submissions.push_back(
        {put, dst.data().bytes, src.data().bytes, dst.shape.values, dst.stride.values, peer, session.qpIdxBase,
         session.cfg.urma.qpCount, active_slot, session.contextGm}
    );
    EXPECT_EQ(src.shape.values, dst.shape.values);
    EXPECT_EQ(src.stride.values, dst.stride.values);
    if (script.post_from_queue) {
        auto *info = reinterpret_cast<urma::UrmaInfo *>(session.contextGm);
        auto *queues = reinterpret_cast<urma::UrmaWQCtx *>(info->sqPtr);
        TestEvent event{};
        event.urmaJettyBase = session.qpIdxBase;
        event.urmaJettyCount = session.cfg.urma.qpCount;
        const uint64_t bytes = static_cast<uint64_t>(src.shape.values[4]) * sizeof(typename Src::RawDType);
        EXPECT_GT(bytes, 0u);
        EXPECT_LE(bytes, urma::kUrmaMaxWqeTransferBytes);
        event.urmaActiveSlotMask = 1U << active_slot;
        uint32_t row = 0;
        EXPECT_TRUE(simpler::urma::queue_row_for(session.contextGm, peer, session.qpIdxBase + active_slot, row));
        auto &queue = queues[row];
        auto *head = reinterpret_cast<uint32_t *>(queue.headAddr);
        ++*head;
        ++queue.submittedWqeCount;
        *reinterpret_cast<uint32_t *>(queue.dbAddr) = *head;
        event.urmaTargetBbPerJetty[active_slot] = *head;
        event.urmaTargetCqePerJetty[active_slot] = queue.submittedWqeCount;
        ++session.rt.urma.nextWqeSeq;
        event.handle = (static_cast<uint64_t>(peer) << 32) | event.urmaTargetBbPerJetty[active_slot];
        return event;
    }
    const auto index = script.submissions.size() - 1;
    EXPECT_LT(index, script.events.size());
    auto outcome = script.events.at(index);
    outcome.urmaActiveSlotMask = outcome.urmaJettyCount ? 1U << active_slot : 0;
    if (!outcome.postFailed) ++session.rt.urma.nextWqeSeq;
    if (outcome.advance_serial_on_post != nullptr) {
        *outcome.advance_serial_on_post = *outcome.advance_serial_on_post + 1;
    }
    return outcome;
}
template <DmaEngine Engine, typename Dst, typename Src>
AsyncEvent TGET_ASYNC(Dst dst, Src src, const AsyncSession &session, uint32_t peer) {
    static_assert(Engine == DmaEngine::URMA);
    return post_for_test(false, dst, src, session, peer);
}
template <DmaEngine Engine, typename Dst, typename Src>
AsyncEvent TPUT_ASYNC(Dst dst, Src src, const AsyncSession &session, uint32_t peer) {
    static_assert(Engine == DmaEngine::URMA);
    return post_for_test(true, dst, src, session, peer);
}
}  // namespace pto::comm

namespace simpler::urma {
inline TestEvent post_urma_gather(
    uint8_t *dst, const pto::comm::GatherSegment *segments, uint32_t segment_count, AsyncSession &session, uint32_t peer
) {
    auto &script = *active_script;
    script.descriptor_session = &session;
    script.descriptor_workspace = session.contextGm;
    script.descriptor_dst = dst;
    script.descriptor_src = segments;
    script.descriptor_segment_count = segment_count;
    script.descriptor_peer = peer;
    const TestEvent &result = script.events.at(0);
    if (!result.postFailed) ++session.rt.urma.nextWqeSeq;
    return result;
}
}  // namespace simpler::urma
#endif
