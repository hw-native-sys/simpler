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

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <future>
#include <new>
#include <thread>
#include <utility>
#ifdef __linux__
#include <sys/stat.h>
#endif

#include "call_config.h"
#include "remote_wire.h"
#include "ring.h"
#include "orchestrator.h"
#include "scope.h"
#include "tensormap.h"
#include "types.h"
#include "task_args.h"

#ifdef __linux__
// Observe or fail reservations only in this scope on the calling thread.
struct ReservationProbe {
    explicit ReservationProbe(int failures) :
        failures(failures) {
        active = this;
    }
    ~ReservationProbe() {
        active = nullptr;
        if (saved_fd >= 0) ::close(saved_fd);
    }
    inline static thread_local ReservationProbe *active = nullptr;
    int failures;
    int attempts{0};
    int saved_fd{-1};
    std::string path;
};
extern "C" int __real_posix_fallocate(int fd, off_t offset, off_t len);
extern "C" int __wrap_posix_fallocate(int fd, off_t offset, off_t len) {
    auto *probe = ReservationProbe::active;
    if (!probe) return __real_posix_fallocate(fd, offset, len);
    if (++probe->attempts > probe->failures) {
        if (probe->attempts == 1) probe->saved_fd = ::dup(fd);
        return __real_posix_fallocate(fd, offset, len);
    }
    char path[256];
    const auto link = "/proc/self/fd/" + std::to_string(fd);
    const ssize_t size = ::readlink(link.c_str(), path, sizeof(path));
    if (size > 0) probe->path.assign(path, static_cast<size_t>(size));
    return ENOSPC;
}
#endif

// Producers under `key` whose written view overlaps `view`, in registration order.
static std::vector<TaskSlot> map_hits(const TensorMap &tm, RunId run_id, TensorKey key, const TensorFootprint &view) {
    std::vector<TaskSlot> out;
    tm.lookup_overlapping(run_id, key, view, out);
    return out;
}

// The single producer covering the whole backing under `key`, or INVALID_SLOT when there is
// none. Asserts there is at most one: a caller states the key holds one live writer.
static TaskSlot map_producer(const TensorMap &tm, RunId run_id, TensorKey key) {
    std::vector<TaskSlot> out = map_hits(tm, run_id, key, TensorFootprint{});
    EXPECT_LE(out.size(), 1u);
    return out.empty() ? INVALID_SLOT : out[0];
}

// The footprint of byte `row` of a `rows`-byte backing — what `row_view_args` names.
static TensorFootprint row_fp(uint64_t row, uint64_t rows) {
    TensorFootprint f{};
    f.byte_offset = row;
    f.backing_nbytes = rows;
    f.ndims = 1;
    f.shapes[0] = 1;
    f.strides[0] = 1;
    f.dtype = DataType::UINT8;
    return f;
}

// ---------------------------------------------------------------------------
// Fixture: wires the Orchestrator components together (no Scheduler thread)
// ---------------------------------------------------------------------------

struct OrchestratorFixture : public ::testing::Test {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    NextLevelReadyQueues rq_next_level;
    ReadyQueue rq_sub;
    Orchestrator orch;
    CallConfig cfg;
    RunId run_id{INVALID_RUN_ID};

    // Tests in this file only submit NEXT_LEVEL tasks, so `rq` is a
    // convenience alias for the next-level queue. Kept public so existing
    // `rq.try_pop(...)` / `EXPECT_TRUE(rq.try_pop(...))` lines continue to
    // work without rewriting every assertion.
    struct WorkerQueueView {
        NextLevelReadyQueues *queues;
        bool try_pop(TaskSlot &out) { return queues->try_pop_single(0, out); }
        bool try_pop(RunId run_id, TaskSlot &out) { return queues->try_pop_single(0, run_id, out); }
    } rq{&rq_next_level};

    void SetUp() override {
        allocator.init(/*heap_bytes=*/1ULL << 20);
        rq_next_level.reset({0, 1, 3});
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level);
        run_id = orch.begin_run();
    }

    void TearDown() override { allocator.shutdown(); }

    // Per-slot accessor -- slot state lives inside the Ring now.
    TaskSlotState &S(TaskSlot id) { return *allocator.slot_state(id); }

    // Read exactly the shared image advertised to L2. Checking only the bytes
    // in the input pools would miss stale descriptors in this image.
    void read_group_image(TaskSlot slot, TaskArgs (&members)[2]) {
        auto &state = S(slot);
        ASSERT_TRUE(state.group_payload);
        state.pipeline_lease = {0, 0, 1};
        std::vector<char> mailbox(mailbox_size(1));
        LocalMailboxEndpoint endpoint(state.target_worker_ids.front(), mailbox.data(), mailbox.size(), -1, 1);
        endpoint.submit_progress(&allocator, WorkerDispatch{slot, 0, 1, false});
        const auto *frame = mailbox.data() + MAILBOX_FIRST_TASK_FRAME * MAILBOX_FRAME_SIZE;
        const auto *blob = frame + MAILBOX_OFF_TASK_ARGS_BLOB;
        uint64_t bytes, generation;
        std::memcpy(&bytes, frame + MAILBOX_OFF_CALLABLE, sizeof(bytes));
        std::memcpy(&generation, blob + CTRL_SHM_NAME_BYTES + sizeof(uint64_t), sizeof(generation));
        const auto path = "/" + std::string(blob, strnlen(blob, CTRL_SHM_NAME_BYTES));
        std::vector<uint8_t> image(bytes);
        const int fd = shm_open(path.c_str(), O_RDONLY, 0);
        ASSERT_GE(fd, 0) << std::strerror(errno);
        const auto count = pread(fd, image.data(), image.size(), 0);
        close(fd);
        ASSERT_EQ(count, static_cast<ssize_t>(image.size()));
        for (size_t rank : {0u, 1u}) {
            members[rank] = read_group_member(image.data(), image.size(), rank, 2, generation);
            ASSERT_EQ(members[rank].tensor_count(), 2);
        }
    }

    // All members accepted and the terminal self-release. The caller still
    // holds the scope reference, so normal scope_end drives consumption.
    void finish_group(TaskSlot slot) {
        TaskSlot ready;
        ASSERT_TRUE(S(slot).is_group() ? rq_next_level.try_pop_group(run_id, ready) : rq.try_pop(run_id, ready));
        ASSERT_EQ(ready, slot);
        for (int i = 0; i < S(slot).group_size(); ++i)
            orch.mark_task_accepted(slot);
        S(slot).state.store(TaskState::COMPLETED, std::memory_order_release);
        if (S(slot).completion) S(slot).completion->succeed();
        S(slot).fanout_released.fetch_add(1, std::memory_order_relaxed);
    }

    static CallableIdentity C(uint8_t seed) {
        CallableIdentity c;
        c.digest.fill(seed);
        return c;
    }

    // A canonical identity keyed by `buffer_id` (fixed owner nonce/path), so two args with the same
    // buffer_id land on one dependency key — the successor of the former buffer-address key. Whether
    // they carry an edge is then their byte ranges' business.
    static CanonicalIdentity identity_for(uint64_t buffer_id) {
        CanonicalIdentity id{};
        id.buffer_id = buffer_id;
        return id;
    }

    // The local dependency key the orchestrator derives for a ref over `buffer_id`.
    static TensorKey ref_key(uint64_t buffer_id) { return TensorKey::local_host(identity_for(buffer_id)); }

    // Helper: a TaskArgs whose only ref is a local POSIX_SHM backing keyed by `buffer_id`.
    static TaskArgs single_tensor_args(uint64_t buffer_id, TensorArgType tag, bool no_dep = false) {
        TaskArgs a;
        Tensor r{};
        r.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
        r.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);  // the tags below include writes
        r.buffer.nbytes = 1;  // has a local backing (not a placeholder) -> tracked by infer_deps
        r.buffer.identity = identity_for(buffer_id);
        r.ndims = 1;
        r.shapes[0] = 1;
        r.strides[0] = 1;
        r.dtype = DataType::UINT8;
        a.add_tensor(r, tag, no_dep);
        return a;
    }

    static Tensor host_byte(uint8_t &value, uint64_t id = 42) {
        auto view = single_tensor_args(id, TensorArgType::INPUT).tensor(0);
        view.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
        view.buffer.identity.generation = 1;
        view.buffer.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM);
        const auto address = reinterpret_cast<uintptr_t>(&value);
        view.buffer.body_len = sizeof(address);
        std::memcpy(view.buffer.body, &address, sizeof(address));
        return view;
    }

    static ProgramHostInputs host_inputs() {
        return {
            [](int32_t ring) {
                auto id = identity_for(1000 + ring);
                id.generation = 1;
                return id;
            },
            {}
        };
    }

    // Helper: a TaskArgs holding row `row` of a `rows`-row backing keyed by `buffer_id` — one
    // UINT8 element per row, so row r is exactly byte r. The rank-major slice `x[r]` that
    // distributed codegen hands each worker.
    static TaskArgs row_view_args(uint64_t buffer_id, uint64_t row, uint64_t rows, TensorArgType tag) {
        TaskArgs a;
        Tensor r{};
        r.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
        r.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
        r.buffer.nbytes = rows;
        r.buffer.identity = identity_for(buffer_id);
        r.byte_offset = row;
        r.ndims = 1;
        r.shapes[0] = 1;
        r.strides[0] = 1;
        r.dtype = DataType::UINT8;
        a.add_tensor(r, tag);
        return a;
    }

    static TaskArgs
    device_row_args(uint64_t buffer_id, uint64_t row, uint64_t rows, TensorArgType tag, bool no_dep = false) {
        auto host = row_view_args(buffer_id, row, rows, tag);
        auto tensor = host.tensor(0);
        tensor.buffer.address_space = static_cast<uint8_t>(AddressSpace::DEVICE);
        tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::VMM_WINDOW);
        TaskArgs result;
        result.add_tensor(tensor, tag, no_dep);
        return result;
    }

    // Helper: a TaskArgs holding rows [r0, r0+rows) x cols [c0, c0+cols) of a `R`x`C` UINT8 matrix
    // keyed by `buffer_id`. Two of these can be disjoint while their bounding boxes interleave,
    // which is what makes the per-dimension stage of the overlap cascade load-bearing.
    static TaskArgs tile_view_args(
        uint64_t buffer_id, uint32_t r0, uint32_t rows, uint32_t c0, uint32_t cols, uint32_t R, uint32_t C,
        TensorArgType tag
    ) {
        TaskArgs a;
        Tensor r{};
        r.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
        r.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
        r.buffer.nbytes = static_cast<uint64_t>(R) * C;
        r.buffer.identity = identity_for(buffer_id);
        r.byte_offset = static_cast<uint64_t>(r0) * C + c0;
        r.ndims = 2;
        r.shapes[0] = rows;
        r.shapes[1] = cols;
        r.strides[0] = C;
        r.strides[1] = 1;
        r.dtype = DataType::UINT8;
        a.add_tensor(r, tag);
        return a;
    }

    // Helper: a TaskArgs whose only ref is a REMOTE_SIDECAR placeholder (no local backing; the remote
    // descriptor rides in the paired RemoteTaskArgsSidecar).
    static TaskArgs remote_placeholder_args(TensorArgType tag, bool no_dep = false) {
        TaskArgs a;
        Tensor r{};
        r.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
        r.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
        r.ndims = 1;
        r.shapes[0] = 1;
        r.strides[0] = 1;
        r.dtype = DataType::UINT8;
        a.add_tensor(r, tag, no_dep);
        return a;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(ReadyQueueTest, UnscopedAccessPreservesRunInsertionOrder) {
    ReadyQueue queue;
    queue.push(/*run_id=*/7, /*slot=*/70);
    queue.push(/*run_id=*/8, /*slot=*/80);
    queue.push(/*run_id=*/7, /*slot=*/71);

    TaskSlot slot = INVALID_SLOT;
    ASSERT_TRUE(queue.try_front(slot));
    EXPECT_EQ(slot, 70);
    ASSERT_TRUE(queue.try_pop(slot));
    EXPECT_EQ(slot, 70);
    ASSERT_TRUE(queue.try_pop(slot));
    EXPECT_EQ(slot, 71);
    ASSERT_TRUE(queue.try_pop(slot));
    EXPECT_EQ(slot, 80);
    EXPECT_TRUE(queue.empty());
}

TEST(ReadyQueueTest, EmptyPartitionDoesNotReserveAFutureRunPosition) {
    ReadyQueue queue;
    queue.push(7, 70);
    TaskSlot slot = INVALID_SLOT;
    ASSERT_TRUE(queue.try_pop(slot));
    EXPECT_EQ(slot, 70);
    queue.push(8, 80);
    queue.push(7, 71);

    // Unscoped access follows nonempty partition insertion order. Scoped
    // access selects the active run even when its partition was re-created.
    ASSERT_TRUE(queue.try_front(slot));
    EXPECT_EQ(slot, 80);
    ASSERT_TRUE(queue.try_pop(7, slot));
    EXPECT_EQ(slot, 71);
    ASSERT_TRUE(queue.try_pop(slot));
    EXPECT_EQ(slot, 80);
    EXPECT_TRUE(queue.empty());
}

TEST_F(OrchestratorFixture, IndependentTaskIsImmediatelyReady) {
    auto a = single_tensor_args(0xCAFE, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level(C(42), a, cfg, 0);
    EXPECT_NE(res.task_slot, INVALID_SLOT);

    TaskSlot slot;
    EXPECT_TRUE(rq.try_pop(slot));
    EXPECT_EQ(slot, res.task_slot);
    EXPECT_EQ(S(slot).state.load(), TaskState::READY);
}

TEST_F(OrchestratorFixture, NextLevelTargetsMustBeValidAndDistinct) {
    auto args = single_tensor_args(0xCAFE, TensorArgType::OUTPUT);
    EXPECT_THROW((void)orch.submit_next_level(C(42), args, cfg, -1), std::invalid_argument);
    EXPECT_THROW((void)orch.submit_next_level_group(C(42), {args, args}, cfg, {0}), std::invalid_argument);
    EXPECT_THROW((void)orch.submit_next_level_group(C(42), {args, args}, cfg, {0, 0}), std::invalid_argument);
}

TEST_F(OrchestratorFixture, OnlySchedulerTasksCanBorrowCallables) {
    auto scheduler = C(7);
    scheduler.kind = CallableKind::PYTHON_SERIALIZED;
    scheduler.target_namespace = TargetNamespace::LOCAL_PYTHON;
    TaskArgs args;
    args.set_callable_refs({{7}, {25}});
    const auto before = allocator.next_task_id();
    EXPECT_THROW((void)orch.submit_sub(scheduler, args), std::invalid_argument);
    EXPECT_THROW((void)orch.submit_sub_group(scheduler, {{}, args}), std::invalid_argument);
    EXPECT_THROW((void)orch.submit_next_level(C(42), args, cfg, 0), std::invalid_argument);
    EXPECT_THROW((void)orch.submit_next_level_group(C(42), {{}, args}, cfg, {0, 1}), std::invalid_argument);
    EXPECT_EQ(allocator.next_task_id(), before);

    TaskArgs other;
    other.set_callable_refs({{11}});
    const auto group = orch.submit_next_level_group(scheduler, {args, other}, cfg, {1, 0});
    const auto &slot = S(group.task_slot);
    args.clear();
    EXPECT_EQ(slot.args(0).callable_refs(), (std::vector<CallableReference>{{7}, {25}}));
    EXPECT_EQ(slot.args(1).callable_refs(), other.callable_refs());
}

TEST_F(OrchestratorFixture, DependentTaskIsPending) {
    // Task A produces an OUTPUT at key 0xBEEF
    auto args_a = single_tensor_args(0xBEEF, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot a_slot;
    rq.try_pop(a_slot);

    // Task B reads INPUT at the same key -- depends on A
    auto args_b = single_tensor_args(0xBEEF, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(42), args_b, cfg, 0);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(b.task_slot).fanin_count, 1);

    TaskSlot extra;
    EXPECT_FALSE(rq.try_pop(extra));  // B should NOT be in ready queue
}

TEST_F(OrchestratorFixture, HostControlAliasesAreCheckedWithinEachChipCallBeforeDispatch) {
    auto control = row_view_args(22, 0, 2, TensorArgType::INPUT).tensor(0);
    control.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    control.buffer.body_len = 1;
    control.buffer.body[0] = 't';
    control.buffer.identity.generation = 1;
    auto other = control;
    other.byte_offset = 1;
    const auto before = allocator.next_task_id();
    for (bool reverse : {false, true}) {
        GroupTaskArgs plan;
        plan.tensors.push_back({{control}, false, TensorArgType::INPUT, TensorTransfer::NONE, 0, 0, "in"});
        plan.tensors.push_back(
            {{other, control}, true, TensorArgType::OUTPUT, TensorTransfer::NONE, 0, 0, "out", true}
        );
        if (reverse) std::swap(plan.tensors[0], plan.tensors[1]);
        const auto args = plan.resolve(1, {0, 1}, {});
        EXPECT_THROW(orch.submit_next_level(C(1), args, cfg, 0), std::invalid_argument);
        EXPECT_THROW(LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1"), std::invalid_argument);
        plan.tensors[reverse ? 0 : 1].sources[1] = other;
        EXPECT_NO_THROW(LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1"));
        EXPECT_EQ(allocator.next_task_id(), before);
    }
}

TEST_F(OrchestratorFixture, BroadcastGroupSharesHostAndUploadValueUntilDispatch) {
    uint8_t value = 7;
    const auto source = host_byte(value);
    TaskArgs args;
    args.add_tensor(source, TensorArgType::INPUT, TensorTransfer::NONE);
    args.add_tensor(source, TensorArgType::INPUT, TensorTransfer::H2D);
    auto submit = [&] {
        return orch.submit_next_level_group(C(1), {args, args}, cfg, {1, 0}, {}, {}, {}, host_inputs()).task_slot;
    };
    // No scheduler is running. Overwrite the original twice before either rank can read it.
    const auto first = submit();
    value = 9;
    const auto second = submit();
    value = 11;
    auto check = [&](TaskSlot slot, uint8_t expected) {
        const auto &state = S(slot);
        const auto *base = static_cast<const uint8_t *>(allocator.heap_base(state.ring_idx));
        ASSERT_EQ(state.task_args_list.size(), 2u);
        const auto &control = state.task_args_list.front().tensor(0);
        EXPECT_FALSE(control.buffer == source.buffer);
        for (const auto &member : state.task_args_list) {
            for (int i = 0; i < 2; ++i) {
                const auto &view = member.tensor(i);
                EXPECT_EQ(view.buffer, control.buffer);
                ASSERT_EQ(view.byte_offset, control.byte_offset);
                ASSERT_LT(view.byte_offset, allocator.heap_size(state.ring_idx));
                EXPECT_EQ(base[view.byte_offset], expected);
            }
        }
    };
    check(first, 7);
    check(second, 9);
}

TEST_F(OrchestratorFixture, MailboxSnapshotLeavesPendingAndInoutSlotsForTheChild) {
    alignas(1024) uint8_t pool[3072];
    std::memset(pool, 0xff, sizeof(pool));
    auto id = identity_for(55);
    id.generation = 1;
    orch.set_program_input_pool(0, reinterpret_cast<uintptr_t>(pool), sizeof(pool), id);
    uint8_t values[] = {7, 8, 9};
    auto first = host_byte(values[0], 1);
    auto ready = host_byte(values[1], 2);
    auto state = host_byte(values[2], 3);
    TaskArgs writes;
    writes.add_tensor(first, TensorArgType::OUTPUT_EXISTING);
    orch.submit_next_level(C(1), writes, cfg, 0);
    TaskArgs args;
    args.add_tensor(state, TensorArgType::INOUT);
    args.add_tensor(first, TensorArgType::INPUT);
    args.add_tensor(ready, TensorArgType::INPUT);
    const auto task = orch.submit_next_level(C(2), args, cfg, 0, {}, {}, {}, host_inputs());
    values[1] = 11;
    const auto &slot = S(task.task_slot);
    EXPECT_EQ(slot.state.load(), TaskState::PENDING);
    EXPECT_EQ(slot.task_args.tensor(0).buffer, state.buffer);
    EXPECT_EQ(slot.task_args.tensor(1).buffer, first.buffer);
    const auto &snapshot = slot.task_args.tensor(2);
    EXPECT_EQ(snapshot.buffer.identity, id);
    EXPECT_EQ(snapshot.byte_offset, 1024u);
    EXPECT_EQ(pool[1024], 8);
    EXPECT_EQ(pool[1025], 0);
    EXPECT_EQ(pool[2047], 0);
    // The INOUT after the read-only band is still part of this reservation.
    TaskArgs next;
    next.add_tensor(ready);
    const auto other = orch.submit_next_level(C(3), next, cfg, 0, {}, {}, {}, host_inputs());
    EXPECT_FALSE(S(other.task_slot).task_args.tensor(0).buffer.identity == id);
}

TEST_F(OrchestratorFixture, MailboxDistinguishesAllPendingInputsFromCompactSnapshotsPerRank) {
    alignas(1024) uint8_t pools[2][1024]{};
    for (int worker : {0, 1}) {
        auto id = identity_for(70 + worker);
        id.generation = 1;
        orch.set_program_input_pool(worker, reinterpret_cast<uintptr_t>(pools[worker]), sizeof(pools[worker]), id);
    }
    uint8_t values[] = {7, 8};
    TaskArgs ready, pending, writer;
    ready.add_tensor(host_byte(values[0], 1));
    pending.add_tensor(host_byte(values[1], 2));
    writer.add_tensor(host_byte(values[1], 2), TensorArgType::OUTPUT_EXISTING);
    // Occupy worker 0's pool so its next INPUT goes into a compact snapshot.
    orch.submit_next_level(C(1), ready, cfg, 0, {}, {}, {}, host_inputs());
    orch.submit_next_level(C(2), writer, cfg, 1);
    const auto group = orch.submit_next_level_group(C(3), {pending, ready}, cfg, {1, 0}, {}, {}, {}, host_inputs());
    auto &state = S(group.task_slot);
    EXPECT_EQ(state.task_args_list[0].tensor(0).buffer, pending.tensor(0).buffer);
    EXPECT_TRUE(allocator.owns_heap(state.task_args_list[1].tensor(0).buffer));
    state.pipeline_lease = {0, 0, 1};
    for (int rank : {0, 1}) {
        std::vector<char> mailbox(mailbox_size(1));
        LocalMailboxEndpoint endpoint(1 - rank, mailbox.data(), mailbox.size(), -1, 1);
        endpoint.submit_progress(&allocator, WorkerDispatch{group.task_slot, rank, 1, false});
        EXPECT_EQ(mailbox_run_entry(mailbox.data(), 0)->input_pack_offset, rank == 0 ? 0 : -1);
    }
}

TEST_F(OrchestratorFixture, GroupSnapshotsFollowWorkerOrderAndRecycleOnlyAfterConsumption) {
    alignas(1024) uint8_t pools[2][4096]{};
    for (int worker : {0, 1}) {
        auto id = identity_for(70 + worker);
        id.generation = 1;
        orch.set_program_input_pool(worker, reinterpret_cast<uintptr_t>(pools[worker]), sizeof(pools[worker]), id);
    }
    uint8_t shared = 10, rows[] = {7, 8};
    auto row = host_byte(rows[0], 2);
    row.buffer.nbytes = sizeof(rows);
    GroupTaskArgs plan;
    plan.tensors.push_back({{host_byte(shared)}, false, TensorArgType::INPUT, std::nullopt, 0, 0, "shared"});
    plan.tensors.push_back({{row}, false, TensorArgType::INPUT, std::nullopt, 0, 1, "row"});
    const auto prepared = LocalGroupTemplate::prepare(plan, {1, 0}, {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    auto submit = [&] {
        return orch.submit_next_level_group(C(1), *prepared, cfg, {}, {}, host_inputs()).task_slot;
    };
    auto check = [&](TaskSlot slot, size_t offset, uint8_t expected) {
        TaskArgs members[2];
        ASSERT_NO_FATAL_FAILURE(read_group_image(slot, members));
        for (size_t rank : {0u, 1u}) {
            const auto worker = 1 - rank;
            auto id = identity_for(70 + worker);
            id.generation = 1;
            EXPECT_EQ(members[rank].tensor(0).buffer.identity, id);
            EXPECT_EQ(members[rank].tensor(0).byte_offset, offset);
            EXPECT_EQ(members[rank].tensor(1).buffer.identity, id);
            EXPECT_EQ(members[rank].tensor(1).byte_offset, offset + 1024);
            EXPECT_EQ(pools[worker][offset], expected);
            EXPECT_EQ(pools[worker][offset + 1024], rows[rank]);
        }
    };
    orch.scope_begin();
    const auto first = submit();
    ++shared;
    const auto second = submit();
    ++shared;
    const auto before = allocator.heap_top(scope.current_depth());
    const auto overflow = submit();
    ++shared;
    check(first, 0, 10);
    check(second, 2048, 11);
    EXPECT_GT(allocator.heap_top(scope.current_depth()), before);
    TaskArgs members[2];
    ASSERT_NO_FATAL_FAILURE(read_group_image(overflow, members));
    const auto *heap = static_cast<const uint8_t *>(allocator.heap_base(S(overflow).ring_idx));
    for (size_t rank : {0u, 1u}) {
        const auto &control = members[rank].tensor(0);
        const auto &slice = members[rank].tensor(1);
        ASSERT_TRUE(allocator.owns_heap(control.buffer));
        ASSERT_TRUE(allocator.owns_heap(slice.buffer));
        ASSERT_LT(control.byte_offset, control.buffer.nbytes);
        ASSERT_LT(slice.byte_offset, slice.buffer.nbytes);
        EXPECT_EQ(heap[control.byte_offset], 12);
        EXPECT_EQ(heap[slice.byte_offset], rows[rank]);
    }
    EXPECT_EQ(members[0].tensor(0).byte_offset, members[1].tensor(0).byte_offset);
    finish_group(first);
    finish_group(second);
    finish_group(overflow);
    orch.scope_end();

    orch.scope_begin();
    const auto next = submit();
    check(next, 0, 13);
    finish_group(next);
    orch.scope_end();
}

TEST_F(OrchestratorFixture, GroupSnapshotKeepsMixedHeapAndPoolBroadcastsAcrossCallerEdits) {
    alignas(1024) uint8_t pool[2048]{};
    auto id = identity_for(70);
    id.generation = 1;
    orch.set_program_input_pool(0, reinterpret_cast<uintptr_t>(pool), sizeof(pool), id);
    uint8_t first = 7, second = 9;
    GroupTaskArgs plan;
    plan.tensors.push_back({{host_byte(first)}, false, TensorArgType::INPUT, TensorTransfer::H2D, 0, 0, "upload"});
    plan.tensors.push_back({{host_byte(first)}, false, TensorArgType::INPUT, TensorTransfer::NONE, 0, 0, "host"});
    plan.scalars.emplace_back(uint64_t{17});
    auto submit = [&](std::vector<int32_t> workers) {
        const auto prepared = LocalGroupTemplate::prepare(plan, workers, {}, "9a805ff1");
        return orch.submit_next_level_group(C(1), prepared.value(), cfg, {}, {}, host_inputs()).task_slot;
    };
    // Only worker 0 has a pool. Exercise both binding orders, destroying
    // the prepared template and editing the caller's plan before either read.
    const auto heap_first = submit({1, 0});
    first = 0;
    for (auto &column : plan.tensors)
        column.sources[0] = host_byte(second, 43);
    plan.scalars[0] = uint64_t{19};
    const auto pool_first = submit({0, 1});
    second = 0;
    plan = {};

    auto check = [&](TaskSlot slot, size_t pool_rank, size_t offset, uint8_t expected, uint64_t scalar) {
        TaskArgs members[2];
        ASSERT_NO_FATAL_FAILURE(read_group_image(slot, members));
        const auto &upload = members[pool_rank].tensor(0);
        EXPECT_EQ(upload.buffer.identity, id);
        EXPECT_EQ(upload.byte_offset, offset);
        EXPECT_EQ(pool[offset], expected);
        const auto &snapshot = members[1 - pool_rank].tensor(0);
        ASSERT_TRUE(allocator.owns_heap(snapshot.buffer));
        ASSERT_LT(snapshot.byte_offset, snapshot.buffer.nbytes);
        const auto *heap = static_cast<const uint8_t *>(allocator.heap_base(S(slot).ring_idx));
        EXPECT_EQ(heap[snapshot.byte_offset], expected);
        for (const auto &member : members) {
            EXPECT_EQ(member.tensor(1).buffer, snapshot.buffer);
            EXPECT_EQ(member.tensor(1).byte_offset, snapshot.byte_offset);
            EXPECT_EQ(member.scalar(0), scalar);
        }
    };
    check(heap_first, 1, 0, 7, 17);
    check(pool_first, 0, 1024, 9, 19);
}

TEST_F(OrchestratorFixture, GroupSnapshotRebindsOnlyReadyRanksAndPreservesCallerViews) {
    uint8_t rows[] = {0, 7, 8}, left = 9, right = 10;
    auto row = host_byte(rows[0], 1);
    row.buffer.nbytes = sizeof(rows);
    GroupTaskArgs plan;
    plan.tensors.push_back({{row}, false, TensorArgType::INPUT, std::nullopt, 1, 1, "row"});
    plan.tensors.push_back(
        {{host_byte(left, 2), host_byte(right, 3)}, true, TensorArgType::INPUT, std::nullopt, 0, 0, "per_rank"}
    );
    plan.scalars.emplace_back(std::vector<uint64_t>{17, 41});
    const auto prepared = LocalGroupTemplate::prepare(plan, {1, 0}, {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    // Only rank 1 depends on the pending write. Rank 0 snapshots byte 1,
    // while rank 1 must keep a view of byte 2 in the original buffer.
    auto pending = row;
    pending.byte_offset = 2;
    TaskArgs writes;
    writes.add_tensor(pending, TensorArgType::OUTPUT_EXISTING);
    orch.submit_next_level(C(1), writes, cfg, 0);
    const auto slot = orch.submit_next_level_group(C(2), *prepared, cfg, {}, {}, host_inputs()).task_slot;
    ASSERT_EQ(S(slot).state.load(), TaskState::PENDING);
    rows[1] = left = right = 0;

    TaskArgs members[2];
    ASSERT_NO_FATAL_FAILURE(read_group_image(slot, members));
    const auto *heap = static_cast<const uint8_t *>(allocator.heap_base(S(slot).ring_idx));
    auto check = [&](const Tensor &view, uint8_t expected) {
        ASSERT_TRUE(allocator.owns_heap(view.buffer));
        ASSERT_LT(view.byte_offset, view.buffer.nbytes);
        EXPECT_EQ(heap[view.byte_offset], expected);
    };
    check(members[0].tensor(0), 7);
    EXPECT_EQ(members[1].tensor(0).buffer, pending.buffer);
    EXPECT_EQ(members[1].tensor(0).byte_offset, pending.byte_offset);
    check(members[0].tensor(1), 9);
    check(members[1].tensor(1), 10);
    EXPECT_EQ(members[0].scalar(0), 17u);
    EXPECT_EQ(members[1].scalar(0), 41u);

    const auto &columns = prepared->snapshot().tensors;
    ASSERT_EQ(columns.size(), 2u);
    ASSERT_EQ(columns[0].sources.size(), 1u);
    EXPECT_FALSE(columns[0].per_rank);
    EXPECT_EQ(columns[0].offset_bytes, 1);
    EXPECT_EQ(columns[0].rank_stride_bytes, 1);
    EXPECT_EQ(columns[0].sources[0].buffer, row.buffer);
    ASSERT_EQ(columns[1].sources.size(), 2u);
    for (size_t rank : {0u, 1u})
        EXPECT_EQ(columns[1].sources[rank].buffer, plan.tensors[1].sources[rank].buffer);
}

TEST_F(OrchestratorFixture, CancelledUploadReleasesItsProgramInputRange) {
    alignas(1024) uint8_t pool[1024]{};
    auto id = identity_for(55);
    id.generation = 1;
    orch.set_program_input_pool(0, reinterpret_cast<uintptr_t>(pool), sizeof(pool), id);
    uint8_t value = 11;
    TaskArgs args;
    args.add_tensor(host_byte(value));
    auto submit = [&] {
        return orch.submit_next_level(C(1), args, cfg, 0, {}, {}, {}, host_inputs()).task_slot;
    };
    EXPECT_EQ(S(submit()).task_args.tensor(0).buffer.identity, id);
    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("cancel")));
    EXPECT_TRUE(orch.run_failed(run_id));
    orch.release_run(run_id);
    run_id = orch.begin_run();
    ++value;
    EXPECT_EQ(S(submit()).task_args.tensor(0).buffer.identity, id);
    EXPECT_EQ(pool[0], 12);
}

TEST_F(OrchestratorFixture, MixedHostAndUploadAliasOnlyRebindsTheReader) {
    uint8_t values[] = {7, 7, 7, 7};
    for (int variant = 0; variant < 4; ++variant) {
        const int reader = variant % 2;
        const auto source = host_byte(values[variant], 42 + variant);
        TaskArgs args;
        args.add_tensor(
            source, reader == 0 ? TensorArgType::INPUT : TensorArgType::INOUT,
            variant < 2 ? TensorTransfer::NONE : TensorTransfer::H2D
        );
        args.add_tensor(
            source, reader == 1 ? TensorArgType::INPUT : TensorArgType::INOUT,
            variant < 2 ? TensorTransfer::H2D : TensorTransfer::NONE
        );
        for (int i = 0; i < 2; ++i)
            args.set_storage_reference(i, source.buffer.identity, 0, 0, 1);
        const auto task = orch.submit_next_level(C(1), args, cfg, 0, {}, {}, {}, host_inputs());
        const auto &bound = S(task.task_slot).task_args;
        EXPECT_EQ(bound.tensor(1 - reader).buffer, source.buffer);
        EXPECT_FALSE(bound.tensor(reader).buffer == source.buffer);
        EXPECT_NE(bound.storage_reference(1 - reader), nullptr);
        EXPECT_EQ(bound.storage_reference(reader), nullptr);
    }
}

TEST_F(OrchestratorFixture, SnapshotCannotHideAWritableUploadAlias) {
    uint8_t value = 7;
    TaskArgs args;
    args.add_tensor(host_byte(value), TensorArgType::INPUT);
    args.add_tensor(host_byte(value), TensorArgType::INOUT);
    EXPECT_THROW(orch.submit_next_level(C(1), args, cfg, 0, {}, {}, {}, host_inputs()), std::invalid_argument);
    EXPECT_EQ(allocator.active_count(), 0);
}

TEST_F(OrchestratorFixture, HostInputOverHeapCapacityRejectsBeforePublication) {
    std::vector<uint8_t> input((1U << 20) + 1, 7);
    auto view = host_byte(input.front());
    view.shapes[0] = static_cast<uint32_t>(input.size());
    view.buffer.nbytes = input.size();
    TaskArgs args;
    args.add_tensor(view);
    EXPECT_THROW(orch.submit_next_level(C(1), args, cfg, 0, {}, {}, {}, host_inputs()), std::runtime_error);
    EXPECT_EQ(allocator.active_count(), 0);
    TaskSlot slot;
    EXPECT_FALSE(rq.try_pop(slot));
}

TEST_F(OrchestratorFixture, ManualHostWriterDefersSnapshotWithoutPublishingAutomaticEdges) {
    uint8_t value = 7;
    const auto view = host_byte(value);
    TaskArgs writes;
    writes.add_tensor(view, TensorArgType::INOUT, /*no_dep=*/true);
    const auto producer = orch.submit_next_level(C(1), writes, cfg, 0, {}, {}, {}, host_inputs());
    EXPECT_TRUE(map_hits(tm, run_id, TensorKey::local_host(view.buffer.identity), tensor_footprint(view)).empty());
    TaskArgs args;
    args.add_tensor(view, TensorArgType::INPUT);
    args.add_dep(producer);
    const auto task = orch.submit_next_level(C(2), args, cfg, 0, {}, {}, {}, host_inputs());
    EXPECT_EQ(S(task.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(task.task_slot).task_args.tensor(0).buffer, view.buffer);
}

TEST_F(OrchestratorFixture, SnapshotChecksTheCopiedSpanIncludingStrideGapsInEitherOrder) {
    uint8_t storage[] = {5, 7, 10, 11};
    auto column = host_byte(storage[0]);
    column.buffer.nbytes = sizeof(storage);
    column.ndims = 2;
    column.shapes[0] = 2;
    column.shapes[1] = 1;
    column.strides[0] = 2;
    column.strides[1] = 1;
    auto dense = host_byte(storage[0]);
    dense.buffer.nbytes = sizeof(storage);
    dense.shapes[0] = 3;
    auto gap = column;
    gap.shapes[0] = 1;
    gap.byte_offset = 1;
    ASSERT_EQ(tensor_overlap(tensor_footprint(column), tensor_footprint(gap)), TensorOverlap::NONE);

    TaskArgs writes;
    writes.add_tensor(gap, TensorArgType::OUTPUT_EXISTING);
    orch.submit_next_level(C(1), writes, cfg, 0);
    const auto before = allocator.heap_top(0);
    for (bool reverse : {false, true}) {
        GroupTaskArgs plan;
        plan.tensors.push_back({{column}, false, TensorArgType::INPUT, TensorTransfer::NONE, 0, 0, "column"});
        plan.tensors.push_back({{dense}, false, TensorArgType::INPUT, TensorTransfer::H2D, 0, 0, "dense"});
        if (reverse) std::swap(plan.tensors[0], plan.tensors[1]);
        auto args = plan.resolve(0, {0, 1}, {});
        const auto task = orch.submit_next_level(C(2), args, cfg, 0, {}, {}, {}, host_inputs());
        EXPECT_EQ(S(task.task_slot).state.load(), TaskState::PENDING);
        for (int i = 0; i < 2; ++i)
            EXPECT_EQ(S(task.task_slot).task_args.tensor(i).buffer, column.buffer);
        const auto prepared = LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1");
        ASSERT_TRUE(prepared);
        const auto group = orch.submit_next_level_group(C(2), *prepared, cfg, {}, {}, host_inputs());
        EXPECT_EQ(S(group.task_slot).state.load(), TaskState::PENDING);
        EXPECT_EQ(allocator.heap_top(0), before);
    }
}

TEST_F(OrchestratorFixture, SharedTemplateRejectsReadOnlyInoutBeforeDispatch) {
    auto tensor = single_tensor_args(22, TensorArgType::INPUT).tensor(0);
    tensor.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    tensor.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    tensor.buffer.body_len = 1;
    tensor.buffer.body[0] = 't';
    tensor.buffer.identity.generation = 1;
    auto read_only = tensor;
    read_only.buffer.access = static_cast<uint8_t>(AccessMode::READ);
    GroupTaskArgs plan;
    plan.tensors.push_back({{tensor, read_only}, true, TensorArgType::INOUT, std::nullopt, 0, 0, "state"});
    try {
        (void)LocalGroupTemplate::prepare(plan, {1, 0}, {}, "9a805ff1");
        FAIL() << "accepted a read-only INOUT on the second rank";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("rank 1, worker 0"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("access not granted"), std::string::npos);
    }
}

#ifdef __linux__
TEST_F(OrchestratorFixture, FailedTemplateReservationUnlinksBeforeSlotAllocation) {
    GroupTaskArgs plan;
    plan.scalars.emplace_back(uint64_t{7});
    const auto prepared = LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    const auto before = allocator.next_task_id();
    ReservationProbe probe(1);
    EXPECT_THROW(orch.submit_next_level_group(C(3), *prepared, cfg, {}), std::runtime_error);
    EXPECT_EQ(probe.attempts, 1);
    ASSERT_NE(probe.path.find("sp-9a805ff1-g-"), std::string::npos);
    EXPECT_EQ(::access(probe.path.c_str(), F_OK), -1);
    EXPECT_EQ(errno, ENOENT);
    EXPECT_EQ(allocator.next_task_id(), before);
}

struct GroupTemplatePoolTest : ::testing::Test {
    GroupTemplatePool pool;
    GroupTaskArgs plan;
    void SetUp() override { plan.scalars.emplace_back(uint64_t{7}); }
    auto stage() { return pool.stage(plan, 2, {}, "9a805ff1", group_wire_size(plan, 2)); }
};

TEST_F(GroupTemplatePoolTest, ReplacementReleasesPagesDespiteAnOpenChildReference) {
    ReservationProbe probe(0);
    stage().reset();
    ASSERT_GE(probe.saved_fd, 0);
    struct stat before{}, after{};
    EXPECT_EQ(::fstat(probe.saved_fd, &before), 0);
    EXPECT_GT(before.st_blocks, 0);
    plan.scalars.emplace_back(uint64_t{8});
    auto grown = stage();
    EXPECT_EQ(::fstat(probe.saved_fd, &after), 0);
    EXPECT_EQ(after.st_nlink, 0u);
    EXPECT_EQ(after.st_blocks, 0);
    EXPECT_EQ(pool.stats().blocks, 1u);
}

TEST_F(GroupTemplatePoolTest, ReservationPressureTrimsOnlyIdleBlocksAndRetriesOnce) {
    auto active = stage();
    const auto active_bytes = pool.stats().bytes;
    auto a = stage();
    auto b = stage();
    a.reset();
    b.reset();

    plan.scalars.emplace_back(uint64_t{8});
    ReservationProbe probe(1);
    auto grown = stage();
    EXPECT_EQ(probe.attempts, 2);
    EXPECT_EQ(pool.stats().blocks, 2u);
    EXPECT_EQ(pool.stats().bytes, active_bytes + group_wire_size(plan, 2));
    const auto *original = active.get();
    active.reset();
    plan.scalars.pop_back();
    auto next = stage();
    EXPECT_EQ(next.get(), original);
    EXPECT_FALSE(pool.stats().created);
}

TEST_F(GroupTemplatePoolTest, ExhaustedRetryLeavesTheSlotAvailableForLaterSubmissions) {
    stage().reset();
    plan.scalars.emplace_back(uint64_t{8});
    {
        ReservationProbe probe(2);
        EXPECT_THROW(stage(), std::runtime_error);
        EXPECT_EQ(probe.attempts, 2);
        ASSERT_FALSE(probe.path.empty());
        EXPECT_EQ(::access(probe.path.c_str(), F_OK), -1);
        EXPECT_EQ(errno, ENOENT);
    }
    EXPECT_EQ(pool.stats().blocks, 0u);
    EXPECT_EQ(pool.stats().bytes, 0u);
    auto next = stage();
    EXPECT_EQ(pool.stats().blocks, 1u);
    EXPECT_EQ(pool.stats().bytes, group_wire_size(plan, 2));
}

struct ControlReservationTest : GroupTemplatePoolTest {
    struct Target : WorkerEndpoint {
        WorkerEndpointCaps capabilities;
        int published{0};
        const WorkerEndpointCaps &caps() const override { return capabilities; }
        void control_generic(uint64_t, const char *, size_t, double, const uint8_t *) override { ++published; }
        void control_register(const char *, size_t, const uint8_t *) override { ++published; }
    };
    Ring ring;
    WorkerManager manager{&pool};
    Target *target{};
    uint8_t digest[CALLABLE_HASH_DIGEST_SIZE]{};
    uint64_t payload{42};

    void SetUp() override {
        GroupTemplatePoolTest::SetUp();
        ring.init(1ULL << 20);
        auto endpoint = std::make_unique<Target>();
        target = endpoint.get();
        target->capabilities.worker_id = 0;
        manager.add_next_level_endpoint(std::move(endpoint));
        manager.start(&ring, [](WorkerCompletion) {}, [](WorkerDispatch) {});
    }
    void TearDown() override { manager.stop(); }
    auto submit() {
        return manager.broadcast_control_all(
            WorkerType::NEXT_LEVEL, CTRL_REGISTER, &payload, sizeof(payload), digest, 1
        );
    }
};

TEST_F(ControlReservationTest, RegisterAfterDrainReclaimsIdleTemplatesBeforePublication) {
    stage().reset();
    ReservationProbe probe(1);
    auto results = submit();
    ASSERT_EQ(results.size(), 1u);
    EXPECT_TRUE(results[0].ok);
    EXPECT_EQ(probe.attempts, 2);
    EXPECT_EQ(target->published, 1);
    EXPECT_EQ(pool.stats().bytes, 0u);
}

TEST_F(ControlReservationTest, ExhaustionKeepsLeasedTemplatesAndPublishesNothing) {
    auto live = stage();
    const auto bytes = pool.stats().bytes;
    stage().reset();
    {
        ReservationProbe probe(2);
        EXPECT_THROW(submit(), std::runtime_error);
        EXPECT_EQ(probe.attempts, 2);
        ASSERT_FALSE(probe.path.empty());
        EXPECT_EQ(::access(probe.path.c_str(), F_OK), -1);
        EXPECT_EQ(errno, ENOENT);
    }
    EXPECT_EQ(pool.stats().bytes, bytes);
    {
        ReservationProbe probe(1);
        EXPECT_THROW(manager.broadcast_register_all(&payload, sizeof(payload), digest), std::runtime_error);
        EXPECT_EQ(probe.attempts, 1);
    }
    EXPECT_EQ(target->published, 0);
    const auto *original = live.get();
    live.reset();
    auto reused = stage();
    EXPECT_EQ(reused.get(), original);
    EXPECT_FALSE(pool.stats().created);
}

TEST_F(GroupTemplatePoolTest, FailedPayloadReservationLeavesTheMailboxUntouched) {
    stage().reset();
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<char> mailbox(mailbox_size(1));
    WorkerManager manager{&pool};
    manager.add_next_level(mailbox.data(), mailbox.size());
    manager.start(&ring, [](WorkerCompletion) {}, [](WorkerDispatch) {});
    const auto before = mailbox;
    const uint64_t payload = 42;
    ReservationProbe probe(2);
    EXPECT_THROW(
        manager.control_payload(WorkerType::NEXT_LEVEL, 0, CTRL_REGISTER, &payload, sizeof(payload), 0.1),
        std::runtime_error
    );
    EXPECT_EQ(probe.attempts, 2);
    EXPECT_EQ(pool.stats().bytes, 0u);
    EXPECT_EQ(mailbox, before);
    EXPECT_NO_THROW(manager.check_control_payloads_retired());
    manager.stop();
}

TEST_F(OrchestratorFixture, FailedTemplateReservationReleasesHostSnapshotSlot) {
    uint8_t value = 7;
    GroupTaskArgs plan;
    plan.tensors.push_back({{host_byte(value)}, false, TensorArgType::INPUT, std::nullopt, 0, 0, "source"});
    const auto prepared = LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    ReservationProbe probe(1);
    EXPECT_THROW(orch.submit_next_level_group(C(1), *prepared, cfg, {}, {}, host_inputs()), std::runtime_error);
    EXPECT_EQ(probe.attempts, 1);
    ASSERT_NE(probe.path.find("sp-9a805ff1-g-"), std::string::npos);
    EXPECT_EQ(::access(probe.path.c_str(), F_OK), -1);
    EXPECT_EQ(errno, ENOENT);
    EXPECT_EQ(allocator.active_count(), 0);
}
#endif

TEST_F(OrchestratorFixture, PreparedTemplateOwnsItsValidatedColumns) {
    auto tensor = single_tensor_args(42, TensorArgType::INPUT).tensor(0);
    tensor.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    tensor.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    tensor.buffer.body_len = 1;
    tensor.buffer.body[0] = 't';
    tensor.buffer.identity.generation = 1;
    GroupTaskArgs plan;
    plan.tensors.push_back({{tensor, tensor}, true, TensorArgType::INOUT, std::nullopt, 0, 0, "state"});
    plan.scalars.emplace_back(uint64_t{7});
    auto &source = plan.tensors[0].sources[1];
    auto &scalar = plan.scalars[0];
    std::vector<int32_t> targets{0, 1};
    auto &target = targets[1];
    const auto prepared = LocalGroupTemplate::prepare(std::move(plan), std::move(targets), {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    source.buffer.access = static_cast<uint8_t>(AccessMode::READ);
    scalar = uint64_t{8};
    target = 3;
    EXPECT_EQ(prepared->targets()[1], 1);
    EXPECT_EQ(prepared->snapshot().tensors[0].sources[1].buffer.access, static_cast<uint8_t>(AccessMode::READWRITE));
    EXPECT_EQ(std::get<uint64_t>(prepared->snapshot().scalars[0]), 7u);
    EXPECT_NO_THROW(orch.submit_next_level_group(C(3), *prepared, cfg, {}));
}

TEST(BufferIndex, GrowsAndComparesWholeIdentitiesWithoutPadding) {
    BufferIndex<uint64_t> ids;
    CanonicalIdentity id{};
    id.generation = 1;
    for (uint64_t i = 1; i <= 2048; ++i) {
        id.buffer_id = i;
        ASSERT_TRUE(ids.insert(id, i).second);
    }
    id._pad[0] = 42;
    for (uint64_t i = 1; i <= 2048; ++i) {
        id.buffer_id = i;
        const auto *entry = ids.find(id);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(*entry, i);
        EXPECT_FALSE(ids.insert(id, 13).second);
    }
    ++id.generation;
    EXPECT_EQ(ids.find(id), nullptr);
    EXPECT_TRUE(ids.insert(id).second);
    ++id.owner_instance_id[0];
    EXPECT_EQ(ids.find(id), nullptr);
    ids.clear();
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(ids.insert(id).second);
}

TEST_F(OrchestratorFixture, GroupAccessSeparatesExactViewsFromAdmissionAndLifetime) {
    auto row = row_view_args(21, 3, 12, TensorArgType::INPUT).tensor(0);
    row.buffer.address_space = static_cast<uint8_t>(AddressSpace::DEVICE);
    row.buffer.identity.generation = 1;
    GroupAccess group;
    group.add(row, TensorArgType::INPUT, 3);
    row.byte_offset = 8;
    group.add(row, TensorArgType::INOUT, 4);
    row.byte_offset = 0;
    group.add(row, TensorArgType::INOUT, 4, /*no_dep=*/true);
    ASSERT_EQ(group.resources.size(), 1u);
    const auto *envelope = group.resources.find(row.buffer.identity);
    ASSERT_NE(envelope, nullptr);
    EXPECT_EQ(envelope->bytes.begin, 0u);
    EXPECT_EQ(envelope->bytes.end, 9u);
    EXPECT_TRUE(envelope->write);
    EXPECT_EQ(envelope->rank, -1);
    ASSERT_EQ(group.dependencies.reads.size(), 2u);
    ASSERT_EQ(group.dependencies.writes.size(), 1u);
    EXPECT_EQ(group.dependencies.reads[0].view.byte_offset, 3u);
    EXPECT_EQ(group.dependencies.writes[0].view.byte_offset, 8u);
    EXPECT_FALSE(group.dependencies.reads[0].key == group.dependencies.reads[1].key);

    GroupAccess first;
    first.reads_collected = false;
    first.add(row, TensorArgType::INOUT, 4);
    EXPECT_TRUE(first.dependencies.reads.empty());
    EXPECT_EQ(first.dependencies.writes.size(), 1u);

    GroupAccess host;
    row.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    row.byte_offset = 5;
    host.add(row, TensorArgType::INPUT, 4);
    envelope = host.resources.find(row.buffer.identity);
    ASSERT_NE(envelope, nullptr);
    EXPECT_EQ(envelope->bytes.begin, 0u);
    EXPECT_EQ(envelope->bytes.end, 12u);
    EXPECT_FALSE(envelope->write);
}

TEST_F(OrchestratorFixture, SharedTemplateTracksNonzeroRankAndReleasesOnCancellation) {
    auto view = [&](size_t offset, TensorArgType tag) {
        auto args = row_view_args(21, offset, 3, tag);
        auto &buffer = args.tensor(0).buffer;
        buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
        buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
        buffer.body_len = 1;
        buffer.body[0] = 't';
        buffer.identity.generation = 1;
        return args;
    };
    const auto producer = orch.submit_next_level(C(1), view(1, TensorArgType::OUTPUT), cfg, 0);
    const auto gate = orch.submit_next_level(C(2), TaskArgs{}, cfg, 1);
    GroupTaskArgs plan;
    auto row = view(0, TensorArgType::INOUT).tensor(0);
    plan.dependencies.add_dep_wait(gate);
    plan.tensors.push_back({{row}, false, TensorArgType::INOUT, std::nullopt, 0, 1, "rows"});
    const auto prepared = LocalGroupTemplate::prepare(plan, {1, 0}, {}, "9a805ff1");
    ASSERT_TRUE(prepared);
    const auto group = orch.submit_next_level_group(C(3), *prepared, cfg, {});
    const auto &slot = S(group.task_slot);
    ASSERT_EQ(slot.group_size(), 2);
    EXPECT_TRUE(slot.task_args_list.empty());
    std::weak_ptr<PosixShmHolder> storage = slot.group_payload;
    ASSERT_FALSE(storage.expired());
    EXPECT_EQ(slot.fanin_count, 2);
    EXPECT_EQ(slot.fanin_producers, (std::vector<TaskSlot>{producer.task_slot}));
    auto next = orch.submit_next_level(C(4), view(1, TensorArgType::INPUT), cfg, 0);
    EXPECT_EQ(S(next.task_slot).fanin_producers, (std::vector<TaskSlot>{group.task_slot}));
    auto disjoint = orch.submit_next_level(C(5), view(2, TensorArgType::INPUT), cfg, 0);
    EXPECT_EQ(S(disjoint.task_slot).fanin_count, 0);

    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("cancel")));
    EXPECT_TRUE(storage.expired());
}

TEST_F(OrchestratorFixture, GroupDuplicateInputsKeepOneProducer) {
    auto producer_args = single_tensor_args(0xBEEF, TensorArgType::OUTPUT);
    auto producer = orch.submit_next_level(C(42), producer_args, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, producer.task_slot);

    TaskArgs input0 = single_tensor_args(0xBEEF, TensorArgType::INPUT);
    TaskArgs input1 = single_tensor_args(0xBEEF, TensorArgType::INPUT);
    auto consumer = orch.submit_next_level_group(C(43), {input0, input1}, cfg, {0, 1});

    EXPECT_EQ(S(consumer.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(consumer.task_slot).fanin_count, 1);
    ASSERT_EQ(S(consumer.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(consumer.task_slot).fanin_producers[0], producer.task_slot);
}

TEST_F(OrchestratorFixture, GroupReadsPreviousProducerBeforePublishingItsOwnOutputs) {
    auto producer = orch.submit_next_level(C(42), single_tensor_args(0xBEEF, TensorArgType::OUTPUT), cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, producer.task_slot);
    auto output = single_tensor_args(0xBEEF, TensorArgType::OUTPUT_EXISTING);
    auto input = single_tensor_args(0xBEEF, TensorArgType::INPUT);
    auto group = orch.submit_next_level_group(C(43), {output, input}, cfg, {0, 1});
    EXPECT_EQ(S(group.task_slot).state.load(), TaskState::PENDING);
    ASSERT_EQ(S(group.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(group.task_slot).fanin_producers[0], producer.task_slot);
}

TEST_F(OrchestratorFixture, GroupRetainsEveryPreviousWriterAcrossMemberViews) {
    auto row = [&](uint64_t index, TensorArgType tag) {
        return row_view_args(0xBEEF, index, 3, tag);
    };
    auto first = orch.submit_next_level(C(42), row(0, TensorArgType::OUTPUT_EXISTING), cfg, 0);
    auto second = orch.submit_next_level(C(42), row(1, TensorArgType::OUTPUT_EXISTING), cfg, 0);
    auto other = orch.submit_next_level(C(42), row(2, TensorArgType::OUTPUT_EXISTING), cfg, 0);

    auto left = row(0, TensorArgType::OUTPUT_EXISTING);
    left.add_dep_wait(first);
    auto right = row(0, TensorArgType::INPUT);
    right.add_tensor(row(1, TensorArgType::INOUT).tensor(0), TensorArgType::INOUT);
    auto group = orch.submit_next_level_group(C(43), {left, right}, cfg, {0, 1});

    // The read by the second member retains the first writer even though
    // the first member overwrites that row and requests only a wait.
    EXPECT_EQ(S(group.task_slot).fanin_count, 2);
    EXPECT_EQ(S(group.task_slot).fanin_producers, (std::vector<TaskSlot>{first.task_slot, second.task_slot}));
    const auto key = ref_key(0xBEEF);
    EXPECT_EQ(map_hits(tm, run_id, key, row_fp(0, 3)), (std::vector<TaskSlot>{group.task_slot}));
    EXPECT_EQ(map_hits(tm, run_id, key, row_fp(1, 3)), (std::vector<TaskSlot>{group.task_slot}));
    EXPECT_EQ(map_hits(tm, run_id, key, row_fp(2, 3)), (std::vector<TaskSlot>{other.task_slot}));
}

TEST_F(OrchestratorFixture, StorageReferencesJoinAliasedDeviceViewsAcrossExecutionWorkers) {
    auto output = device_row_args(0x101, 3, 8, TensorArgType::OUTPUT_EXISTING);
    output.set_storage_reference(0, identity_for(0xCAFE), 0, 16, 64);
    auto producer = orch.submit_next_level(C(42), output, cfg, 0);
    auto input = device_row_args(0x202, 1, 4, TensorArgType::INPUT);
    input.set_storage_reference(0, identity_for(0xCAFE), 0, 18, 64);
    auto consumer = orch.submit_next_level(C(43), input, cfg, 3);
    EXPECT_EQ(S(consumer.task_slot).state.load(), TaskState::PENDING);
    ASSERT_EQ(S(consumer.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(consumer.task_slot).fanin_producers[0], producer.task_slot);
    input.tensor(0).byte_offset = 2;
    auto disjoint = orch.submit_next_level(C(43), input, cfg, 1);
    EXPECT_EQ(S(disjoint.task_slot).state.load(), TaskState::READY);
}

TEST_F(OrchestratorFixture, SubTasksTrackImportedHostWindowsInOwnerCoordinates) {
    auto window = [](uint64_t mapping_id, uint64_t origin, TensorArgType tag) {
        auto args = row_view_args(mapping_id, 1, 4, tag);
        auto &tensor = args.tensor(0);
        tensor.shapes[0] = 2;
        tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM_WINDOW);
        const uint64_t body[] = {0x1000 * mapping_id, origin};
        tensor.buffer.body_len = sizeof(body);
        std::memcpy(tensor.buffer.body, body, sizeof(body));
        args.set_storage_reference(0, identity_for(0xCAFE), 0, 0, 10);
        return args;
    };

    // All mappings use local bytes [1, 3). The writer covers owner bytes [3, 5).
    auto writer = orch.submit_sub(C(42), window(1, 2, TensorArgType::OUTPUT_EXISTING));
    auto overlap = orch.submit_sub(C(43), window(2, 1, TensorArgType::INPUT));
    auto owner = orch.submit_sub(C(43), row_view_args(0xCAFE, 4, 10, TensorArgType::INPUT));
    for (auto slot : {overlap.task_slot, owner.task_slot}) {
        EXPECT_EQ(S(slot).state.load(), TaskState::PENDING);
        ASSERT_EQ(S(slot).fanin_producers.size(), 1u);
        EXPECT_EQ(S(slot).fanin_producers[0], writer.task_slot);
    }
    auto disjoint = orch.submit_sub(C(43), window(3, 4, TensorArgType::INPUT));
    EXPECT_EQ(S(disjoint.task_slot).state.load(), TaskState::READY);
    EXPECT_TRUE(S(disjoint.task_slot).fanin_producers.empty());
}

TEST_F(OrchestratorFixture, DistinctSourceStorageAndUnannotatedDeviceViewsRemainIndependent) {
    auto output = device_row_args(0x101, 0, 8, TensorArgType::OUTPUT_EXISTING);
    output.set_storage_reference(0, identity_for(0xCAFE), 0, 0, 64);
    orch.submit_next_level(C(42), output, cfg, 0);
    auto input = device_row_args(0x101, 0, 8, TensorArgType::INPUT);
    input.set_storage_reference(0, identity_for(0xCAFF), 1, 0, 64);
    auto different = orch.submit_next_level(C(43), input, cfg, 1);
    EXPECT_EQ(S(different.task_slot).state.load(), TaskState::READY);
    auto legacy_output = device_row_args(0x303, 0, 8, TensorArgType::OUTPUT_EXISTING);
    orch.submit_next_level(C(42), legacy_output, cfg, 0);
    auto legacy_input = device_row_args(0x303, 0, 8, TensorArgType::INPUT);
    auto legacy = orch.submit_next_level(C(43), legacy_input, cfg, 3);
    EXPECT_EQ(S(legacy.task_slot).state.load(), TaskState::READY);
}

TEST_F(OrchestratorFixture, StorageReferenceRejectsAnOutOfRangeBacking) {
    auto args = device_row_args(0x101, 0, 8, TensorArgType::INPUT);
    EXPECT_THROW(args.set_storage_reference(0, identity_for(0xCAFE), 0, 60, 64), std::invalid_argument);
    EXPECT_THROW(args.set_storage_reference(0, identity_for(0xCAFE), -1, 0, 64), std::invalid_argument);
    EXPECT_THROW(args.set_storage_reference(1, identity_for(0xCAFE), 0, 0, 64), std::out_of_range);
}

TEST_F(OrchestratorFixture, WriteOverlapWithinOneTaskIsADebugDiagnostic) {
    auto args = single_tensor_args(0xBEEF, TensorArgType::OUTPUT_EXISTING);
    args.add_tensor(args.tensor(0), TensorArgType::OUTPUT_EXISTING);
#ifdef NDEBUG
    auto writer = orch.submit_next_level(C(42), args, cfg, 0);
    auto reader = orch.submit_next_level(C(43), single_tensor_args(0xBEEF, TensorArgType::INPUT), cfg, 0);
    ASSERT_EQ(S(reader.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(reader.task_slot).fanin_producers[0], writer.task_slot);
#else
    EXPECT_THROW(orch.submit_next_level(C(42), args, cfg, 0), std::invalid_argument);
    EXPECT_EQ(tm.size(), 0);
#endif
}

TEST_F(OrchestratorFixture, WritableAliasDiagnosticsFollowTheBuildMode) {
    auto first = device_row_args(0x101, 3, 8, TensorArgType::OUTPUT_EXISTING);
    auto second = device_row_args(0x202, 1, 4, TensorArgType::INPUT);
    TaskArgs args;
    args.add_tensor(first.tensor(0), TensorArgType::OUTPUT_EXISTING);
    args.add_tensor(second.tensor(0), TensorArgType::INPUT);
    args.set_storage_reference(0, identity_for(0xCAFE), 0, 16, 64);
    args.set_storage_reference(1, identity_for(0xCAFE), 0, 18, 64);
#ifdef NDEBUG
    EXPECT_NO_THROW(orch.submit_next_level(C(42), args, cfg, 0));
#else
    EXPECT_THROW(orch.submit_next_level(C(42), args, cfg, 0), std::invalid_argument);
    EXPECT_EQ(tm.size(), 0);
#endif
    args.set_storage_reference(1, identity_for(0xCAFE), 0, 24, 64);
    EXPECT_NO_THROW(orch.submit_next_level(C(42), args, cfg, 0));
}

TEST_F(OrchestratorFixture, SubmitAfterFailedProducerPoisonsConsumer) {
    orch.scope_begin();

    auto args_a = single_tensor_args(0xD00D, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, a.task_slot);

    TaskSlotState &producer = S(a.task_slot);
    producer.failure_message = "producer failed";
    producer.state.store(TaskState::FAILED, std::memory_order_release);
    producer.fanout_released.store(1, std::memory_order_release);

    auto args_b = single_tensor_args(0xD00D, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(43), args_b, cfg, 0);

    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::FAILED);
    EXPECT_EQ(S(b.task_slot).failure_message, "producer failed");
    EXPECT_EQ(S(b.task_slot).fanin_count, 0);
    ASSERT_EQ(S(b.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(b.task_slot).fanin_producers[0], a.task_slot);

    TaskSlot extra;
    EXPECT_FALSE(rq.try_pop(extra));

    orch.scope_end();
    EXPECT_EQ(S(a.task_slot).state.load(), TaskState::CONSUMED);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::CONSUMED);
}

// A poisoned slot never reaches an endpoint, so nothing ever calls
// mark_task_accepted for it. Counting it as a pending accept would leave the
// count permanently above zero and push the acceptance fence out to run
// completion — the run still finishes, because acceptance_ready() also accepts
// a terminal phase, so the symptom is a lost overlap rather than a hang. The
// live sibling here is what makes that observable: its own accept is the only
// one owing, so the fence must open when it lands, while the run is still live.
TEST_F(OrchestratorFixture, PoisonedConsumerIsNotCountedAsAPendingAccept) {
    orch.scope_begin();

    auto args_a = single_tensor_args(0xD00D, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, a.task_slot);

    // Submitted before the poison: once a run records an error, submit_next_level
    // rethrows it rather than admitting anything more, so the live sibling has to
    // exist first. It owes the only accept the run can still receive.
    auto live = orch.submit_next_level(C(44), single_tensor_args(0xFEED, TensorArgType::OUTPUT), cfg, 0);
    TaskSlot live_ready;
    ASSERT_TRUE(rq.try_pop(live_ready));
    ASSERT_EQ(live_ready, live.task_slot);

    TaskSlotState &producer = S(a.task_slot);
    producer.failure_message = "producer failed";
    producer.state.store(TaskState::FAILED, std::memory_order_release);
    producer.fanout_released.store(1, std::memory_order_release);

    auto args_b = single_tensor_args(0xD00D, TensorArgType::INPUT);
    auto poisoned = orch.submit_next_level(C(43), args_b, cfg, 0);
    ASSERT_EQ(S(poisoned.task_slot).state.load(), TaskState::FAILED);

    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.run_accepted(run_id)) << "the live task has not been accepted yet";

    orch.mark_task_accepted(a.task_slot);
    orch.mark_task_accepted(live.task_slot);
    EXPECT_TRUE(orch.run_accepted(run_id)) << "the poisoned slot is still owing an accept it can never receive";

    orch.scope_end();
}

TEST_F(OrchestratorFixture, DistinctLocalBuffersKeepTheirWriters) {
    // For this owner, buffers 8018 and 8467 have the same CanonicalIdentityHash.
    auto args = [](uint64_t id, TensorArgType tag, uint32_t generation = 1) {
        auto a = single_tensor_args(id, tag);
        auto &identity = a.tensor(0).buffer.identity;
        std::memcpy(identity.owner_instance_id, "test0001", sizeof(identity.owner_instance_id));
        identity.generation = generation;
        return a;
    };
    constexpr auto write = TensorArgType::OUTPUT_EXISTING;
    auto writer = orch.submit_next_level(C(1), args(8018, write), cfg, 0);
    orch.submit_next_level(C(2), args(8467, write), cfg, 1);
    orch.submit_next_level(C(2), args(8018, write, 2), cfg, 1);
    auto other_owner = args(8018, write);
    ++other_owner.tensor(0).buffer.identity.owner_instance_id[7];
    orch.submit_next_level(C(2), other_owner, cfg, 1);
    auto input = args(8018, TensorArgType::INPUT);
    input.tensor(0).buffer.identity._pad[0] = 42;
    auto reader = orch.submit_next_level(C(3), input, cfg, 3);
    EXPECT_EQ(S(reader.task_slot).fanin_producers, (std::vector<TaskSlot>{writer.task_slot}));
}

TEST_F(OrchestratorFixture, TensorMapTracksProducer) {
    auto args_a = single_tensor_args(0x1234, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot drain_slot;
    rq.try_pop(drain_slot);

    EXPECT_EQ(map_producer(tm, run_id, ref_key(0x1234)), a.task_slot);
}

TEST_F(OrchestratorFixture, OnConsumedCleansUpTensorMap) {
    auto args_a = single_tensor_args(0x42, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot slot;
    rq.try_pop(slot);

    EXPECT_EQ(map_producer(tm, run_id, ref_key(0x42)), slot);

    S(slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);
    orch.on_consumed(slot);

    EXPECT_EQ(map_producer(tm, run_id, ref_key(0x42)), INVALID_SLOT);
    EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);
}

TEST_F(OrchestratorFixture, ConsumingASupersededProducerKeepsTheNewerMapping) {
    // Two OUTPUT writers of one key carry no edge between them (insert-only,
    // see OutputAndOutputExistingAreInsertOnly), so the first can reach
    // CONSUMED while the second is still running. Its cleanup must leave the
    // second's mapping intact -- otherwise a later INPUT reader looks up an
    // empty slot, infers no dependency, and can be dispatched before the
    // second writer has written the buffer.
    auto args_a = single_tensor_args(0x5150, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot drain;
    ASSERT_TRUE(rq.try_pop(drain));

    auto args_b = single_tensor_args(0x5150, TensorArgType::OUTPUT);
    auto b = orch.submit_next_level(C(43), args_b, cfg, 0);
    ASSERT_TRUE(rq.try_pop(drain));
    ASSERT_EQ(map_producer(tm, run_id, ref_key(0x5150)), b.task_slot);

    S(a.task_slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);
    ASSERT_TRUE(orch.on_consumed(a.task_slot));

    EXPECT_EQ(map_producer(tm, run_id, ref_key(0x5150)), b.task_slot);

    auto args_c = single_tensor_args(0x5150, TensorArgType::INPUT);
    auto c = orch.submit_next_level(C(44), args_c, cfg, 0);
    EXPECT_EQ(S(c.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(c.task_slot).fanin_count, 1);
    ASSERT_EQ(S(c.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(c.task_slot).fanin_producers[0], b.task_slot);
}

TEST_F(OrchestratorFixture, DisjointViewsOfOneHostBackingDoNotSerialize) {
    // Distributed codegen gives each rank an INOUT view of one rank-major host tensor. The two
    // views share a key -- a host key carries no worker id to separate them -- so without the
    // byte-range check rank 1's lookup resolves rank 0's slot and the two dispatches serialize.
    // Each rank's kernel is meanwhile spinning on the other's cross-rank notify, so the edge
    // deadlocks the run rather than merely slowing it (pypto#2448).
    auto rank0 = row_view_args(0xBEEF, /*row=*/0, /*rows=*/2, TensorArgType::INOUT);
    auto a = orch.submit_next_level(C(42), rank0, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, a.task_slot);

    auto rank1 = row_view_args(0xBEEF, /*row=*/1, /*rows=*/2, TensorArgType::INOUT);
    auto b = orch.submit_next_level(C(42), rank1, cfg, 0);

    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::READY);
    EXPECT_EQ(S(b.task_slot).fanin_count, 0);
    EXPECT_TRUE(S(b.task_slot).fanin_producers.empty());

    // Both writers stay live under the one key, each owning its own row.
    EXPECT_EQ(map_hits(tm, run_id, ref_key(0xBEEF), row_fp(0, 2)), (std::vector<TaskSlot>{a.task_slot}));
    EXPECT_EQ(map_hits(tm, run_id, ref_key(0xBEEF), row_fp(1, 2)), (std::vector<TaskSlot>{b.task_slot}));
}

TEST_F(OrchestratorFixture, DisjointColumnBlocksOfOneHostBackingDoNotSerialize) {
    // The same INOUT dispatch as above, sliced on a non-leading axis. `x[:, 0:4]` and
    // `x[:, 8:12]` of a 16x16 matrix put every row of one between two rows of the other, so
    // their bounding ranges interleave -- [0, 244) and [8, 252) -- and the O(1) stage alone
    // would wire the same false edge. Only the per-dimension stage separates them, and it has
    // to do so on the footprint infer_deps builds from the Tensor, not a hand-made one.
    auto west = tile_view_args(0xBEEF, 0, 16, 0, 4, 16, 16, TensorArgType::INOUT);
    auto a = orch.submit_next_level(C(42), west, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));
    ASSERT_EQ(ready, a.task_slot);

    auto east = tile_view_args(0xBEEF, 0, 16, 8, 4, 16, 16, TensorArgType::INOUT);
    auto b = orch.submit_next_level(C(42), east, cfg, 0);

    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::READY);
    EXPECT_EQ(S(b.task_slot).fanin_count, 0);
    EXPECT_TRUE(S(b.task_slot).fanin_producers.empty());
}

TEST_F(OrchestratorFixture, DisjointTilesOfOneHostBackingDoNotSerialize) {
    // A 2x2 grid of 8x8 tiles, every one INOUT: four dispatches, no edge between any pair.
    struct {
        uint32_t r0, c0;
    } quads[] = {{0, 0}, {0, 8}, {8, 0}, {8, 8}};
    for (const auto &q : quads) {
        auto args = tile_view_args(0xBEEF, q.r0, 8, q.c0, 8, 16, 16, TensorArgType::INOUT);
        auto res = orch.submit_next_level(C(42), args, cfg, 0);
        EXPECT_EQ(S(res.task_slot).state.load(), TaskState::READY);
        EXPECT_EQ(S(res.task_slot).fanin_count, 0) << "tile (" << q.r0 << ", " << q.c0 << ") took an edge";
        TaskSlot ready;
        ASSERT_TRUE(rq.try_pop(ready));
        ASSERT_EQ(ready, res.task_slot);
    }
    // All four remain live under the one key, each owning its quadrant.
    EXPECT_EQ(tm.size(), 4);
}

TEST_F(OrchestratorFixture, IntersectingTilesOfOneHostBackingStillSerialize) {
    // The converse of the two above: tiles that do share elements keep their edge, so the
    // refinement is not simply switching dependency inference off for 2-D views.
    auto first = tile_view_args(0xBEEF, 0, 8, 0, 8, 16, 16, TensorArgType::INOUT);
    auto a = orch.submit_next_level(C(42), first, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));

    auto straddling = tile_view_args(0xBEEF, 4, 8, 4, 8, 16, 16, TensorArgType::INOUT);
    auto b = orch.submit_next_level(C(43), straddling, cfg, 0);

    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);
    ASSERT_EQ(S(b.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(b.task_slot).fanin_producers[0], a.task_slot);
}

TEST_F(OrchestratorFixture, OverlappingViewsOfOneHostBackingStillSerialize) {
    // The converse of the disjoint case: same key, ranges that share a byte, so the edge is real
    // and must survive the refinement.
    auto writer = row_view_args(0xBEEF, /*row=*/1, /*rows=*/4, TensorArgType::INOUT);
    auto a = orch.submit_next_level(C(42), writer, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));

    auto reader = row_view_args(0xBEEF, /*row=*/1, /*rows=*/4, TensorArgType::INPUT);
    auto b = orch.submit_next_level(C(43), reader, cfg, 0);

    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::PENDING);
    ASSERT_EQ(S(b.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(b.task_slot).fanin_producers[0], a.task_slot);
}

TEST_F(OrchestratorFixture, AReaderOfTheWholeBackingDependsOnEveryDisjointWriter) {
    // A whole-backing view overlaps both rows, so it takes both edges -- the case that makes
    // dropping a superseded-but-not-covered producer unsound.
    auto rank0 = row_view_args(0xBEEF, /*row=*/0, /*rows=*/2, TensorArgType::OUTPUT_EXISTING);
    auto a = orch.submit_next_level(C(42), rank0, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));

    auto rank1 = row_view_args(0xBEEF, /*row=*/1, /*rows=*/2, TensorArgType::OUTPUT_EXISTING);
    auto b = orch.submit_next_level(C(42), rank1, cfg, 0);
    ASSERT_TRUE(rq.try_pop(ready));

    TaskArgs full;
    Tensor r{};
    r.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    r.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    r.buffer.nbytes = 2;
    r.buffer.identity = identity_for(0xBEEF);
    r.ndims = 1;
    r.shapes[0] = 2;
    r.strides[0] = 1;
    r.dtype = DataType::UINT8;
    full.add_tensor(r, TensorArgType::INPUT);

    auto c = orch.submit_next_level(C(43), full, cfg, 0);
    EXPECT_EQ(S(c.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(c.task_slot).fanin_count, 2);
    ASSERT_EQ(S(c.task_slot).fanin_producers.size(), 2u);
    EXPECT_EQ(S(c.task_slot).fanin_producers[0], a.task_slot);
    EXPECT_EQ(S(c.task_slot).fanin_producers[1], b.task_slot);
}

TEST_F(OrchestratorFixture, ConsumingOneDisjointWriterLeavesTheOther) {
    auto rank0 = row_view_args(0xBEEF, /*row=*/0, /*rows=*/2, TensorArgType::INOUT);
    auto a = orch.submit_next_level(C(42), rank0, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(ready));

    auto rank1 = row_view_args(0xBEEF, /*row=*/1, /*rows=*/2, TensorArgType::INOUT);
    auto b = orch.submit_next_level(C(42), rank1, cfg, 0);
    ASSERT_TRUE(rq.try_pop(ready));

    S(a.task_slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);
    ASSERT_TRUE(orch.on_consumed(a.task_slot));

    // Cleanup is keyed by (key, owner), so it must not take the row it does not own with it.
    EXPECT_TRUE(map_hits(tm, run_id, ref_key(0xBEEF), row_fp(0, 2)).empty());
    EXPECT_EQ(map_hits(tm, run_id, ref_key(0xBEEF), row_fp(1, 2)), (std::vector<TaskSlot>{b.task_slot}));
}

TEST_F(OrchestratorFixture, ScopeRegistersAndReleasesRef) {
    orch.scope_begin();
    auto args_a = single_tensor_args(0x77, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot slot;
    rq.try_pop(slot);

    EXPECT_EQ(S(slot).fanout_total, 1);

    // Simulate the completion path that would run if this test drove the
    // full scheduler: state -> COMPLETED + the self try_consume that
    // on_task_complete would normally fire (bumps fanout_released by 1).
    // Without this simulated self-release, the `>= total + 1` threshold in
    // release_ref / try_consume cannot be met from scope_end alone.
    S(slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);
    S(slot).fanout_released.fetch_add(1, std::memory_order_relaxed);
    orch.scope_end();

    EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);
}

// Two logical workers, one Group in flight. Only submission 33 changes.
enum class FeedbackCase { ALL, SKIP_SINGLE, SKIP_GROUP };

struct ResidentGroupFeedback : OrchestratorFixture,
                               ::testing::WithParamInterface<FeedbackCase> {};

TEST_P(ResidentGroupFeedback, ReleasesEachTemplateWhenItsScopeEnds) {
    orch.scope_begin();
    std::vector<TaskSlot> slots;
    PosixShmHolder *first_block = nullptr;
    for (int step = 1; step <= 512; ++step) {
        orch.scope_begin();
        std::weak_ptr<PosixShmHolder> lease;
        const auto mode = step == 33 ? GetParam() : FeedbackCase::ALL;
        TaskSlot slot;
        if (mode == FeedbackCase::SKIP_SINGLE) {
            slot = orch.submit_next_level(C(1), TaskArgs{}, cfg, 0).task_slot;
        } else {
            GroupTaskArgs plan;
            plan.scalars.emplace_back(static_cast<uint64_t>(step));
            auto prepared = LocalGroupTemplate::prepare(plan, {0, 1}, {}, "9a805ff1");
            ASSERT_TRUE(prepared);
            auto feedback = mode == FeedbackCase::ALL ? std::make_shared<TaskCompletion>() : nullptr;
            slot = orch.submit_next_level_group(C(3), *prepared, cfg, {}, feedback).task_slot;
            auto &payload = S(slot).group_payload;
            ASSERT_TRUE(payload);
            lease = payload;
            if (!first_block) first_block = payload.get();
            ASSERT_EQ(payload.get(), first_block);
        }
        slots.push_back(slot);
        finish_group(slot);
        orch.scope_end();
        ASSERT_TRUE(lease.expired()) << step;
        // Mixed submissions cannot pin completed records across batches.
        if (slots.size() > 32) EXPECT_EQ(allocator.slot_state(slots[slots.size() - 33]), nullptr) << step;
        ASSERT_EQ(allocator.active_count(), 0) << step;
    }
    orch.scope_end();
    orch.close_run_submission(run_id);
    ASSERT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);
    for (auto slot : slots)
        EXPECT_EQ(allocator.slot_state(slot), nullptr);
}

INSTANTIATE_TEST_SUITE_P(
    Feedback, ResidentGroupFeedback,
    ::testing::Values(FeedbackCase::ALL, FeedbackCase::SKIP_SINGLE, FeedbackCase::SKIP_GROUP)
);

TEST_F(OrchestratorFixture, FeedbackLoopReclaimsGroupsAndKeepsOldHandlesSatisfied) {
    orch.scope_begin();
    TaskHandle first, last;
    std::weak_ptr<TaskCompletion> old_result;
    for (int step = 0; step < 128; ++step) {
        orch.scope_begin();
        auto done = std::make_shared<TaskCompletion>();
        auto args = single_tensor_args(0x777, TensorArgType::INOUT);
        if (step > 0) {
            args.add_dep(first);
            args.add_dep_wait(last);
        }
        last = orch.submit_next_level_group(C(40), {args, TaskArgs{}}, cfg, {0, 1}, {}, {}, done);
        if (step == 0) {
            first = last;
            old_result = done;
        }
        finish_group(last.task_slot);
        orch.scope_end();
        EXPECT_EQ(allocator.active_count(), 0);
        EXPECT_TRUE(tm.empty());
    }

    EXPECT_TRUE(old_result.expired());
    EXPECT_EQ(allocator.slot_state(first.task_slot), nullptr);
    EXPECT_GT(last.task_slot, first.task_slot);
    orch.mark_task_ended(first.task_slot, 1);
    TaskArgs unknown;
    unknown.add_dep({run_id, last.task_slot + 1});
    EXPECT_THROW(orch.submit_next_level(C(1), unknown, cfg, 0), std::invalid_argument);
    orch.scope_end();
    orch.close_run_submission(run_id);
    ASSERT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);

    run_id = orch.begin_run();
    TaskArgs stale;
    stale.add_dep(first);
    EXPECT_THROW(orch.submit_next_level(C(1), stale, cfg, 0), std::invalid_argument);
}

TEST_F(OrchestratorFixture, FeedbackLoopRetiresSingleMemberGroupsAndTheirSuccessors) {
    orch.scope_begin();
    TaskHandle first, single, successor;
    for (int step = 0; step < 128; ++step) {
        orch.scope_begin();
        std::vector<int32_t> workers{0};
        if ((step > 0 && step < 32) || step == 33) workers.push_back(1);
        std::vector<TaskArgs> args(workers.size());
        if (step > 32) args.front().add_dep_wait(single);
        auto group = orch.submit_next_level_group(
            C(40), std::move(args), cfg, workers, {}, {}, std::make_shared<TaskCompletion>()
        );
        if (step == 0) first = group;
        if (step == 32) single = group;
        if (step == 33) successor = group;
        finish_group(group.task_slot);
        orch.scope_end();
    }
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_EQ(allocator.slot_state(first.task_slot), nullptr);
    EXPECT_EQ(allocator.slot_state(single.task_slot), nullptr);
    EXPECT_EQ(allocator.slot_state(successor.task_slot), nullptr);
    orch.scope_end();
    orch.close_run_submission(run_id);
    ASSERT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FeedbackLoopReclaimsGroupsAfterSetupAndKeepsTheOuterAllocation) {
    orch.scope_begin();
    ASSERT_NE(orch.alloc({16}, DataType::UINT8, identity_for(0xA00)), 0u);
    const auto allocation = map_producer(tm, run_id, ref_key(0xA00));
    ASSERT_NE(allocation, INVALID_SLOT);
    auto setup = orch.submit_next_level(C(1), TaskArgs{}, cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    ASSERT_EQ(ready, setup.task_slot);
    orch.mark_task_accepted(ready);
    S(ready).state.store(TaskState::COMPLETED, std::memory_order_release);
    S(ready).fanout_released.fetch_add(1);

    auto initialized = std::make_shared<TaskCompletion>();
    const auto setup_group =
        orch.submit_next_level_group(C(2), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, initialized);
    finish_group(setup_group.task_slot);
    ASSERT_TRUE(initialized->wait(1.0));

    TaskHandle first;
    for (int step = 0; step < 64; ++step) {
        orch.scope_begin();
        auto args = single_tensor_args(0xA00, TensorArgType::INPUT);
        args.add_dep_wait(setup);
        if (step) args.add_dep_wait(first);
        auto group = orch.submit_next_level_group(
            C(40), {args, TaskArgs{}}, cfg, {0, 1}, {}, {}, std::make_shared<TaskCompletion>()
        );
        if (step == 0) first = group;
        ASSERT_EQ(S(group.task_slot).fanin_producers, std::vector<TaskSlot>{allocation});
        finish_group(group.task_slot);
        S(allocation).fanout_released.fetch_add(1);
        orch.scope_end();
    }

    EXPECT_EQ(allocator.slot_state(first.task_slot), nullptr);
    EXPECT_TRUE(S(allocation).fanout_consumers.empty());
    EXPECT_EQ(allocator.slot_state(first.task_slot + 32), nullptr);
    EXPECT_EQ(map_producer(tm, run_id, ref_key(0xA00)), allocation);
    EXPECT_EQ(S(setup.task_slot).state.load(), TaskState::COMPLETED);
    EXPECT_EQ(S(setup_group.task_slot).state.load(), TaskState::COMPLETED);
    orch.scope_end();
    orch.close_run_submission(run_id);
    EXPECT_TRUE(tm.empty());
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FeedbackLoopKeepsProducerUntilDependentGroupCancellation) {
    auto reader_done = std::make_shared<TaskCompletion>();
    TaskHandle producer, reader;
    for (int step = 0; step < 64; ++step) {
        orch.scope_begin();
        auto args = step == 24 ? single_tensor_args(0x888, TensorArgType::OUTPUT) : TaskArgs{};
        auto group = orch.submit_next_level_group(
            C(40), {args, TaskArgs{}}, cfg, {0, 1}, {}, {}, std::make_shared<TaskCompletion>()
        );
        finish_group(group.task_slot);
        if (step == 24) {
            producer = group;
            auto input = single_tensor_args(0x888, TensorArgType::INPUT);
            reader = orch.submit_next_level_group(C(41), {input, TaskArgs{}}, cfg, {0, 1}, {}, {}, reader_done);
            TaskSlot ready;
            ASSERT_TRUE(rq_next_level.try_pop_group(run_id, ready));
            ASSERT_EQ(ready, reader.task_slot);
            // Leave the reader READY while unrelated Groups finish.
        }
        orch.scope_end();
    }

    EXPECT_EQ(allocator.slot_state(0), nullptr);
    ASSERT_NE(allocator.slot_state(producer.task_slot), nullptr);
    EXPECT_EQ(S(producer.task_slot).state.load(), TaskState::COMPLETED);
    EXPECT_EQ(S(reader.task_slot).fanin_producers, (std::vector<TaskSlot>{producer.task_slot}));
    // A scheduler callback that observed the old threshold before the reader
    // attached must recheck it before reclaiming the producer.
    EXPECT_FALSE(orch.on_consumed(producer.task_slot));
    EXPECT_FALSE(tm.empty());
    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("feedback stopped")));
    EXPECT_THROW(reader_done->wait(0.0), std::runtime_error);
    EXPECT_EQ(S(producer.task_slot).state.load(), TaskState::CONSUMED);
    EXPECT_TRUE(tm.empty());
    EXPECT_EQ(allocator.active_count(), 0);
    ASSERT_TRUE(orch.run_failed(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FeedbackLoopRetiredPrefixCannotAuthorizeAnotherRun) {
    orch.set_comm_execution_fence(71, true);
    TaskHandle last;
    std::shared_ptr<TaskCompletion> first_done;
    for (int step = 0; step <= 32; ++step) {
        orch.scope_begin();
        auto output = single_tensor_args(0x900 + step, TensorArgType::OUTPUT);
        output.tensor(0).buffer.identity.generation = 1;
        auto done = std::make_shared<TaskCompletion>();
        if (step == 0) first_done = done;
        last = orch.submit_next_level_group(C(40), {output, TaskArgs{}}, cfg, {0, 1}, {}, {}, done);
        if (step < 32) finish_group(last.task_slot);
        orch.scope_end();
    }
    ASSERT_EQ(allocator.slot_state(0), nullptr);
    EXPECT_TRUE(first_done->wait(0.0));
    // The final Group has accepted both members and still owns the device.
    orch.mark_task_accepted(last.task_slot);
    orch.mark_task_accepted(last.task_slot);
    orch.seal_run_resources(run_id, {71}, true);
    orch.close_run_submission(run_id);

    // Only the retired prefix mentions this backing. Looking exclusively at
    // the remaining Group would incorrectly grant the successor an early start.
    auto next = orch.begin_run();
    auto input = single_tensor_args(0x900, TensorArgType::INPUT);
    input.tensor(0).buffer.identity.generation = 1;
    auto reader = orch.submit_next_level(C(41), input, cfg, 0);
    orch.seal_run_resources(next, {72}, true);
    orch.close_run_submission(next);
    EXPECT_FALSE(orch.run_activation_authorized(next));
    S(last.task_slot).state.store(TaskState::COMPLETED);
    S(last.task_slot).completion->succeed();
    S(last.task_slot).fanout_released.fetch_add(1);
    ASSERT_TRUE(orch.on_consumed(last.task_slot));
    EXPECT_TRUE(orch.run_activation_authorized(next));
    S(reader.task_slot).state.store(TaskState::COMPLETED);
    ASSERT_TRUE(orch.on_consumed(reader.task_slot));
    orch.release_run(run_id);
    orch.release_run(next);
}

TEST_F(OrchestratorFixture, ManualOrderingSkipsLookupAndPublicationButKeepsTheDirectionAndExplicitEdges) {
    // OUTPUT-tagged input registers a producer
    auto args_a = single_tensor_args(0xAAAA, TensorArgType::OUTPUT);
    auto a = orch.submit_next_level(C(42), args_a, cfg, 0);
    TaskSlot drain_slot;
    rq.try_pop(drain_slot);

    auto args_b = single_tensor_args(0xAAAA, TensorArgType::INOUT, /*no_dep=*/true);
    auto b = orch.submit_next_level(C(42), args_b, cfg, 0);
    EXPECT_EQ(S(b.task_slot).state.load(), TaskState::READY);
    EXPECT_EQ(S(b.task_slot).fanin_count, 0);
    EXPECT_EQ(S(b.task_slot).task_args.direction(0), ArgDirection::INOUT);
    EXPECT_EQ(map_producer(tm, run_id, ref_key(0xAAAA)), a.task_slot);

    auto args_c = single_tensor_args(0xAAAA, TensorArgType::INPUT, /*no_dep=*/true);
    args_c.add_dep(b);
    const auto c = orch.submit_next_level(C(42), args_c, cfg, 0);
    EXPECT_EQ(S(c.task_slot).state.load(), TaskState::PENDING);
    ASSERT_EQ(S(c.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(c.task_slot).fanin_producers.front(), b.task_slot);
}

TEST_F(OrchestratorFixture, GroupTaskStoresArgsListPerMember) {
    TaskArgs a0 = single_tensor_args(0xA0, TensorArgType::OUTPUT);
    TaskArgs a1 = single_tensor_args(0xA1, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level_group(C(42), {a0, a1}, cfg, {0, 1});

    EXPECT_NE(res.task_slot, INVALID_SLOT);
    EXPECT_TRUE(S(res.task_slot).is_group());
    EXPECT_EQ(S(res.task_slot).group_size(), 2);
    EXPECT_EQ(S(res.task_slot).task_args_list.size(), 2u);

    // args_view(i) yields each member's distinct tensor list.
    EXPECT_EQ(S(res.task_slot).args(0).tensor(0).buffer.identity.buffer_id, 0xA0u);
    EXPECT_EQ(S(res.task_slot).args(1).tensor(0).buffer.identity.buffer_id, 0xA1u);

    // Both keys registered as producers for the group slot.
    EXPECT_EQ(map_producer(tm, run_id, ref_key(0xA0)), res.task_slot);
    EXPECT_EQ(map_producer(tm, run_id, ref_key(0xA1)), res.task_slot);
}

TEST_F(OrchestratorFixture, SingleTaskStoresTaskArgsDirectly) {
    TaskArgs a0 = single_tensor_args(0xC0, TensorArgType::OUTPUT);
    auto res = orch.submit_next_level(C(42), a0, cfg, 0);
    ASSERT_NE(res.task_slot, INVALID_SLOT);
    EXPECT_FALSE(S(res.task_slot).is_group());
    EXPECT_EQ(S(res.task_slot).group_size(), 1);
    EXPECT_EQ(S(res.task_slot).task_args.tensor_count(), 1);
    EXPECT_EQ(S(res.task_slot).args(0).tensor(0).buffer.identity.buffer_id, 0xC0u);
}

TEST_F(OrchestratorFixture, RemoteOutputSidecarRegistersRemoteKey) {
    TaskArgs args = remote_placeholder_args(TensorArgType::OUTPUT);

    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    sidecar.tensors[0].present = true;
    sidecar.tensors[0].desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    sidecar.tensors[0].desc.owner_worker_id = 3;
    sidecar.tensors[0].desc.buffer_id = 9;
    sidecar.tensors[0].desc.generation = 2;
    sidecar.tensors[0].desc.offset = 64;
    sidecar.tensors[0].desc.nbytes = 1024;

    auto res = orch.submit_next_level(C(42), args, cfg, 3, {3}, sidecar);
    ASSERT_NE(res.task_slot, INVALID_SLOT);
    // No local backing: the arg is a REMOTE_SIDECAR placeholder, routed by the sidecar's remote key.
    EXPECT_EQ(
        S(res.task_slot).task_args.tensor(0).buffer.backend_kind, static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR)
    );

    TensorKey key = TensorKey::remote_buffer(TensorAddressKind::REMOTE_BUFFER, 3, 9, 2, 0);
    EXPECT_EQ(map_producer(tm, run_id, key), res.task_slot);
}

TEST_F(OrchestratorFixture, NoDepRejectsConflictingStorageOrigins) {
    auto local = device_row_args(0x101, 0, 1, TensorArgType::OUTPUT_EXISTING);
    local.set_storage_reference(0, identity_for(0xCAFE), 3, 0, 64);
    orch.submit_next_level(C(40), local, cfg, 3);
    local = device_row_args(0x101, 0, 1, TensorArgType::INPUT, /*no_dep=*/true);
    local.set_storage_reference(0, identity_for(0xCAFE), 3, 0, 64);
    auto local_task = orch.submit_next_level(C(42), local, cfg, 3);
    EXPECT_TRUE(S(local_task.task_slot).fanin_producers.empty());

    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    auto &entry = sidecar.tensors.front();
    entry.present = true;
    entry.desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    entry.desc.owner_worker_id = 3;
    entry.desc.buffer_id = 9;
    entry.desc.generation = 2;
    entry.desc.nbytes = 1;
    auto remote = remote_placeholder_args(TensorArgType::OUTPUT);
    orch.submit_next_level(C(41), remote, cfg, 3, {3}, sidecar);
    remote = remote_placeholder_args(TensorArgType::INPUT, /*no_dep=*/true);
    auto remote_task = orch.submit_next_level(C(43), remote, cfg, 3, {3}, sidecar);
    EXPECT_TRUE(S(remote_task.task_slot).fanin_producers.empty());
    EXPECT_EQ(tm.size(), 2);

    const auto active = allocator.active_count();
    for (bool no_dep : {true, false}) {
        remote = remote_placeholder_args(TensorArgType::INPUT, no_dep);
        remote.set_storage_reference(0, identity_for(0xCAFE), 3, 0, 64);
        EXPECT_THROW(orch.submit_next_level(C(44), remote, cfg, 3, {3}, sidecar), std::invalid_argument);
        EXPECT_EQ(allocator.active_count(), active);
    }
}

TEST_F(OrchestratorFixture, RemoteSidecarCannotRedefineDirectionOrSupplyAWritebackTarget) {
    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    auto &entry = sidecar.tensors[0];
    entry.present = true;
    entry.desc.address_space = RemoteAddressSpace::HOST_INLINE;
    entry.desc.owner_worker_id = 0;
    entry.desc.nbytes = 1;
    entry.desc.inline_payload_len = 1;
    sidecar.inline_payload = {42};
    auto args = remote_placeholder_args(TensorArgType::INPUT, /*no_dep=*/true);
    const auto active = allocator.active_count();
    entry.desc.flags =
        remote_l3::tensor_arg_flags(TensorArgType::INOUT, args.transfer(0)) | remote_l3::HOST_INLINE_WRITEBACK;
    EXPECT_THROW(orch.submit_next_level(C(42), args, cfg, 3, {3}, sidecar), std::invalid_argument);
    entry.desc.flags = 0;
    args.set_tag(0, TensorArgType::OUTPUT_EXISTING);
    EXPECT_THROW(orch.submit_next_level(C(42), args, cfg, 3, {3}, sidecar), std::invalid_argument);
    EXPECT_EQ(allocator.active_count(), active);
}

TEST_F(OrchestratorFixture, RemoteBarePayloadFailsBeforeSlotCommit) {
    TaskArgs args = single_tensor_args(0x1234, TensorArgType::INPUT);

    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);

    EXPECT_THROW({ (void)orch.submit_next_level(C(42), args, cfg, 3, {3}, sidecar); }, std::invalid_argument);
}

TEST_F(OrchestratorFixture, RemoteSidecarRejectsNonOwnerEligibleEndpointWithoutImport) {
    TaskArgs args = remote_placeholder_args(TensorArgType::INPUT);

    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    sidecar.tensors[0].present = true;
    sidecar.tensors[0].desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    sidecar.tensors[0].desc.owner_worker_id = 3;
    sidecar.tensors[0].desc.buffer_id = 9;
    sidecar.tensors[0].desc.generation = 2;
    sidecar.tensors[0].desc.nbytes = 1;

    EXPECT_THROW({ (void)orch.submit_next_level(C(42), args, cfg, 3, {3, 4}, sidecar); }, std::invalid_argument);
}

TEST_F(OrchestratorFixture, RemoteInputSidecarUsesRemoteTensorMapKey) {
    TaskArgs output_args = remote_placeholder_args(TensorArgType::OUTPUT);

    RemoteTaskArgsSidecar output_sidecar;
    output_sidecar.tensors.resize(1);
    output_sidecar.tensors[0].present = true;
    output_sidecar.tensors[0].desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    output_sidecar.tensors[0].desc.owner_worker_id = 3;
    output_sidecar.tensors[0].desc.buffer_id = 9;
    output_sidecar.tensors[0].desc.generation = 2;
    output_sidecar.tensors[0].desc.offset = 0;
    output_sidecar.tensors[0].desc.nbytes = 1;
    auto producer = orch.submit_next_level(C(42), output_args, cfg, 3, {3}, output_sidecar);
    TaskSlot ready;
    ASSERT_TRUE(rq_next_level.try_pop_single(3, ready));
    ASSERT_EQ(ready, producer.task_slot);

    TaskArgs input_args = remote_placeholder_args(TensorArgType::INPUT);
    auto consumer = orch.submit_next_level(C(43), input_args, cfg, 3, {3}, output_sidecar);

    EXPECT_EQ(S(consumer.task_slot).state.load(), TaskState::PENDING);
    EXPECT_EQ(S(consumer.task_slot).fanin_count, 1);
    ASSERT_EQ(S(consumer.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(consumer.task_slot).fanin_producers[0], producer.task_slot);
}

TEST_F(OrchestratorFixture, RemoteViewsTrackOverlapInOwnerCoordinates) {
    for (RemoteAddressSpace space : {RemoteAddressSpace::REMOTE_DEVICE, RemoteAddressSpace::REMOTE_WINDOW}) {
        auto submit = [&](uint64_t offset, TensorArgType tag) {
            Tensor tensor = remote_placeholder_args(tag).tensor(0);
            tensor.buffer.nbytes = 256;
            tensor.byte_offset = offset;
            tensor.shapes[0] = 16;
            TaskArgs args;
            args.add_tensor(tensor, tag);
            RemoteTaskArgsSidecar sidecar;
            sidecar.tensors.resize(1);
            auto &remote = sidecar.tensors[0];
            remote.present = true;
            remote.desc.address_space = space;
            remote.desc.owner_worker_id = 3;
            remote.desc.buffer_id = 9;
            remote.desc.generation = static_cast<uint64_t>(space) + 1;
            remote.desc.offset = offset + (space == RemoteAddressSpace::REMOTE_WINDOW ? 1024 : 0);
            remote.desc.nbytes = 16;
            return orch.submit_next_level(C(42), args, cfg, 3, {3}, sidecar);
        };
        auto producer = submit(64, TensorArgType::OUTPUT_EXISTING);
        TaskSlot ready;
        ASSERT_TRUE(rq_next_level.try_pop_single(3, ready));
        ASSERT_EQ(ready, producer.task_slot);
        auto overlapping = submit(72, TensorArgType::INPUT);
        EXPECT_EQ(S(overlapping.task_slot).state.load(), TaskState::PENDING);
        ASSERT_EQ(S(overlapping.task_slot).fanin_producers.size(), 1u);
        EXPECT_EQ(S(overlapping.task_slot).fanin_producers[0], producer.task_slot);
        auto disjoint = submit(96, TensorArgType::INPUT);
        EXPECT_EQ(S(disjoint.task_slot).state.load(), TaskState::READY);
        EXPECT_TRUE(S(disjoint.task_slot).fanin_producers.empty());
        ASSERT_TRUE(rq_next_level.try_pop_single(3, ready));
        ASSERT_EQ(ready, disjoint.task_slot);
    }
}

TEST_F(OrchestratorFixture, InoutWiresCreatorAsFanin) {
    // INOUT is the only tag that pulls in the prior writer as a fanin
    // producer -- matching L2's orchestrator.cpp Step B where only
    // INPUT / INOUT do tensor_map.lookup. Users who want a WaW dep on
    // the alloc-slot (so its HeapRing slab stays live while they write)
    // must tag the buffer INOUT.
    auto creator_args = single_tensor_args(0xFEED, TensorArgType::OUTPUT);
    auto creator = orch.submit_next_level(C(42), creator_args, cfg, 0);
    TaskSlot drain;
    rq.try_pop(drain);
    // Mark the creator COMPLETED so the new submit mimics the alloc-slot
    // path (COMPLETED producer with non-zero fanout).
    S(creator.task_slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);

    auto writer_args = single_tensor_args(0xFEED, TensorArgType::INOUT);
    auto writer = orch.submit_next_level(C(42), writer_args, cfg, 0);
    TaskSlot writer_slot;
    rq.try_pop(writer_slot);

    // TensorMap now points at the new writer.
    EXPECT_EQ(map_producer(tm, run_id, ref_key(0xFEED)), writer.task_slot);
    // Writer has the creator recorded as a fanin producer (via INOUT
    // lookup) but no *live* fanin since the creator is already COMPLETED.
    EXPECT_EQ(S(writer.task_slot).fanin_count, 0);
    ASSERT_EQ(S(writer.task_slot).fanin_producers.size(), 1u);
    EXPECT_EQ(S(writer.task_slot).fanin_producers[0], creator.task_slot);
    // The writer retains the creator's storage without needing a completion notification.
    EXPECT_EQ(S(creator.task_slot).fanout_total, 1);
    EXPECT_TRUE(S(creator.task_slot).fanout_consumers.empty());
}

TEST_F(OrchestratorFixture, OutputAndOutputExistingAreInsertOnly) {
    // Contrast with INOUT: plain OUTPUT and OUTPUT_EXISTING are pure
    // overwrites -- insert into TensorMap, no lookup, so no fanin wire
    // on the prior writer. Matches L2 semantics for both tags. Users
    // who need creator lifetime must tag the buffer INOUT.
    struct Case {
        uint64_t key;
        TensorArgType tag;
    };
    for (Case c : {Case{0xABCD, TensorArgType::OUTPUT}, Case{0xBEEF, TensorArgType::OUTPUT_EXISTING}}) {
        auto prior_args = single_tensor_args(c.key, TensorArgType::OUTPUT);
        auto prior = orch.submit_next_level(C(42), prior_args, cfg, 0);
        TaskSlot drain;
        rq.try_pop(drain);
        S(prior.task_slot).state.store(TaskState::COMPLETED, std::memory_order_relaxed);

        auto writer_args = single_tensor_args(c.key, c.tag);
        auto writer = orch.submit_next_level(C(42), writer_args, cfg, 0);

        EXPECT_EQ(map_producer(tm, run_id, ref_key(c.key)), writer.task_slot);
        EXPECT_EQ(S(writer.task_slot).fanin_count, 0);
        EXPECT_TRUE(S(writer.task_slot).fanin_producers.empty()) << "tag=" << static_cast<int>(c.tag);
        EXPECT_EQ(S(prior.task_slot).fanout_total, 0) << "tag=" << static_cast<int>(c.tag);
    }
}

TEST_F(OrchestratorFixture, AnOpenRunWithoutTasksAlsoPreventsCompaction) {
    orch.close_run_submission(run_id);
    orch.wait_run(run_id);
    const RunId next = orch.begin_run();
    bool compacted = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::BEFORE_COMPACTION) compacted = true;
    });
    orch.release_run(run_id);
    EXPECT_FALSE(compacted);
    orch.close_run_submission(next);
    orch.wait_run(next);
    orch.release_run(next);
    EXPECT_TRUE(compacted);
    orch.set_test_hook(nullptr);
}

TEST_F(OrchestratorFixture, EmptyRunCompletesWhenSubmissionCloses) {
    EXPECT_FALSE(orch.run_done(run_id));
    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_FALSE(orch.run_failed(run_id));
    EXPECT_NO_THROW(orch.wait_run(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, RunAcceptanceWaitsForEveryDispatchedGroupMember) {
    std::vector<TaskArgs> args{
        single_tensor_args(0x8010, TensorArgType::OUTPUT),
        single_tensor_args(0x8020, TensorArgType::OUTPUT),
    };
    auto result = orch.submit_next_level_group(C(80), args, cfg, {0, 1});

    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.run_accepted(run_id));

    orch.mark_task_accepted(result.task_slot);
    EXPECT_FALSE(orch.run_accepted(run_id));

    orch.mark_task_accepted(result.task_slot);
    EXPECT_TRUE(orch.run_accepted(run_id));
    EXPECT_NO_THROW(orch.wait_run_accepted(run_id));
}

TEST_F(OrchestratorFixture, TerminalFailureUnblocksRunAcceptance) {
    auto result = orch.submit_next_level(C(80), single_tensor_args(0x8030, TensorArgType::OUTPUT), cfg, 0);
    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("graph build failed")));
    EXPECT_EQ(S(result.task_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_TRUE(orch.run_accepted(run_id));
    EXPECT_NO_THROW(orch.wait_run_accepted(run_id));
}

TEST_F(OrchestratorFixture, TimedWaitCanRetryAfterTimeout) {
    EXPECT_FALSE(orch.wait_run_for(run_id, 0.0));
    EXPECT_FALSE(orch.run_done(run_id));

    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.wait_run_for(run_id, 0.0));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, SubmitterPollsAndObserverBlocksUntilRunCompletion) {
    using Point = OrchestratorTestPoint;
    const auto slot = orch.submit_next_level(C(80), TaskArgs{}, cfg, 0).task_slot;
    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.wait_run_for(run_id, 0.0));

    const auto submitter = std::this_thread::get_id();
    std::promise<Point> observing, waiting;
    orch.set_test_hook([&](Point point) {
        if (point != Point::RUN_WAIT_POLL && point != Point::RUN_WAIT_BLOCK) return;
        (std::this_thread::get_id() == submitter ? waiting : observing).set_value(point);
    });
    auto observer = std::async(std::launch::async, [&] {
        orch.wait_run(run_id);
    });
    auto publisher = std::async(std::launch::async, [&] {
        EXPECT_EQ(observing.get_future().get(), Point::RUN_WAIT_BLOCK);
        EXPECT_EQ(waiting.get_future().get(), Point::RUN_WAIT_POLL);
        EXPECT_TRUE(orch.run_observation_requested(run_id));
        S(slot).state.store(TaskState::COMPLETED);
        EXPECT_TRUE(orch.on_consumed(slot));
    });
    EXPECT_NO_THROW(orch.wait_run(run_id));
    EXPECT_NO_THROW(observer.get());
    publisher.get();
    orch.set_test_hook({});
    orch.release_run(run_id);
}

TEST(OrchestratorRunWait, HigherLevelSubmitterBlocks) {
    using Point = OrchestratorTestPoint;
    TensorMap tm;
    Ring allocator;
    Scope scope;
    ReadyQueue sub;
    NextLevelReadyQueues next;
    Orchestrator orch(4);
    allocator.init(1ULL << 20);
    next.reset({0});
    orch.init(&tm, &allocator, &scope, &sub, &next);
    const auto run_id = orch.begin_run();
    std::promise<Point> waiting;
    orch.set_test_hook([&](Point point) {
        if (point == Point::RUN_WAIT_POLL || point == Point::RUN_WAIT_BLOCK) waiting.set_value(point);
    });
    auto publisher = std::async(std::launch::async, [&] {
        EXPECT_EQ(waiting.get_future().get(), Point::RUN_WAIT_BLOCK);
        orch.close_run_submission(run_id);
    });
    EXPECT_NO_THROW(orch.wait_run(run_id));
    publisher.get();
    orch.set_test_hook({});
    orch.release_run(run_id);
    allocator.shutdown();
}

TEST_F(OrchestratorFixture, SubmitterWaitSurfacesAbandonedCancellationWithoutTerminalFence) {
    using Point = OrchestratorTestPoint;
    const auto slot = orch.submit_next_level(C(80), TaskArgs{}, cfg, 0).task_slot;
    S(slot).state.store(TaskState::RUNNING);
    orch.close_run_submission(run_id);
    std::promise<Point> waiting;
    orch.set_test_hook([&](Point point) {
        if (point == Point::RUN_WAIT_POLL || point == Point::RUN_WAIT_BLOCK) waiting.set_value(point);
    });
    auto publisher = std::async(std::launch::async, [&] {
        EXPECT_EQ(waiting.get_future().get(), Point::RUN_WAIT_POLL);
        orch.abandon_from_progress(run_id, std::make_exception_ptr(std::runtime_error("lost endpoint")));
    });
    EXPECT_THROW(orch.wait_run(run_id), ParentCancelCleanupFailed);
    publisher.get();
    orch.set_test_hook({});
    EXPECT_FALSE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run_for(run_id, 0.0), ParentCancelCleanupFailed);
}

TEST_F(OrchestratorFixture, OneTaskRunCompletesAfterConsumption) {
    auto result = orch.submit_next_level(C(80), single_tensor_args(0x8000, TensorArgType::OUTPUT), cfg, 0);
    EXPECT_EQ(S(result.task_slot).run_id, run_id);

    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.run_done(run_id));

    S(result.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(result.task_slot));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_NO_THROW(orch.wait_run(run_id));
    orch.release_run(run_id);
}

// mark_task_accepted runs on a WorkerThread, where an escaping exception ends
// the process. Neither an unknown slot nor an over-count may throw out of it; a
// count mismatch becomes the run's error, the way decrement_run_tasks does it.
TEST_F(OrchestratorFixture, AcceptanceFenceNeverThrowsOutOfAWorkerThread) {
    auto result = orch.submit_next_level(C(90), single_tensor_args(0x9000, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);

    EXPECT_NO_THROW(orch.mark_task_accepted(TaskSlot{-1}));
    EXPECT_NO_THROW(orch.mark_task_accepted(result.task_slot));
    EXPECT_TRUE(orch.run_accepted(run_id));
    EXPECT_FALSE(orch.run_failed(run_id));

    // One accept past the submitted count: reported, not thrown.
    EXPECT_NO_THROW(orch.mark_task_accepted(result.task_slot));
    EXPECT_TRUE(orch.run_failed(run_id));

    S(result.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(result.task_slot));
    orch.release_run(run_id);
}

// A waiter that races the run's release must return, not throw: a released run
// is past acceptance by definition.
TEST_F(OrchestratorFixture, AcceptanceWaitOnAReleasedRunReturns) {
    auto result = orch.submit_next_level(C(92), single_tensor_args(0x9200, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);
    orch.mark_task_accepted(result.task_slot);
    S(result.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(result.task_slot));
    RunId released = run_id;
    orch.release_run(released);

    EXPECT_NO_THROW(orch.wait_run_accepted(released));
    run_id = orch.begin_run();
}

TEST_F(OrchestratorFixture, SequentialRunsHaveDistinctIdsAndErrorsDoNotLeak) {
    auto failed_task = orch.submit_next_level(C(81), single_tensor_args(0x8100, TensorArgType::OUTPUT), cfg, 0);
    orch.report_task_error(failed_task.task_slot, "run one failed");
    S(failed_task.task_slot).failure_message = "run one failed";
    S(failed_task.task_slot).state.store(TaskState::FAILED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(failed_task.task_slot));
    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);

    RunId second = orch.begin_run();
    EXPECT_NE(second, run_id);
    orch.close_run_submission(second);
    EXPECT_FALSE(orch.run_failed(second));
    EXPECT_NO_THROW(orch.wait_run(second));
    orch.release_run(second);
}

TEST_F(OrchestratorFixture, FeedbackCannotBlockItsOwnOrAnEarlierSuccessFence) {
    orch.close_run_submission(run_id);
    orch.release_run(run_id);
    for (bool own : {true, false}) {
        auto done = std::make_shared<TaskCompletion>();
        RunId held = INVALID_RUN_ID;
        auto callback = std::async(std::launch::async, [&]() {
            held = orch.begin_run(true, true);
            if (!own) orch.close_run_submission(held);
            run_id = own ? held : orch.begin_run();
            orch.scope_begin();
            auto group = orch.submit_next_level_group(C(1), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, done);
            EXPECT_FALSE(done->wait(0.0));
            EXPECT_THROW((void)done->wait(std::nullopt), std::logic_error);
            EXPECT_FALSE(done->done());
            orch.scope_end();
            orch.close_run_submission(run_id);
            return group;
        });
        if (callback.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
            done->fail("feedback wait deadlocked");
            ADD_FAILURE() << "callback waited for its own success gate";
        }
        const auto group = callback.get();
        orch.resolve_held_run(held, true);
        EXPECT_EQ(orch.dispatchable_run_id(), run_id);
        finish_group(group.task_slot);
        ASSERT_TRUE(orch.on_consumed(group.task_slot));
        EXPECT_TRUE(done->wait(std::nullopt));
        EXPECT_TRUE(orch.run_done(run_id));
        orch.release_run(run_id);
        if (!own) orch.release_run(held);
    }
}

TEST_F(OrchestratorFixture, ParentCancelWakesGroupFeedbackBeforeCallbackCloses) {
    auto ready = std::make_shared<TaskCompletion>();
    auto pending = std::make_shared<TaskCompletion>();
    auto first = orch.submit_next_level_group(C(1), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, ready);
    TaskArgs wait;
    wait.add_dep_wait(first);
    auto second = orch.submit_next_level_group(C(2), {wait, TaskArgs{}}, cfg, {0, 1}, {}, {}, pending);
    ASSERT_EQ(S(first.task_slot).state.load(), TaskState::READY);
    ASSERT_EQ(S(second.task_slot).state.load(), TaskState::PENDING);
    orch.request_parent_cancel(run_id);
    EXPECT_THROW((void)ready->wait(0.0), std::runtime_error);
    EXPECT_THROW((void)pending->wait(0.0), std::runtime_error);
    EXPECT_FALSE(orch.run_done(run_id));
    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, ParentCancelBeforeCloseRejectsNewWorkAndRetiresQueuedSlots) {
    orch.submit_next_level(C(82), single_tensor_args(0x8200, TensorArgType::OUTPUT), cfg, 0);
    orch.request_parent_cancel(run_id);
    EXPECT_FALSE(orch.run_done(run_id));
    EXPECT_THROW(
        orch.submit_next_level(C(83), single_tensor_args(0x8300, TensorArgType::OUTPUT), cfg, 0), std::runtime_error
    );
    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
    RunId next = orch.begin_run();
    orch.request_parent_cancel(run_id);
    orch.close_run_submission(next);
    EXPECT_NO_THROW(orch.wait_run(next));
    orch.release_run(next);
}

TEST_F(OrchestratorFixture, ParentCancelAfterCloseStillWaitsForDispatchedWork) {
    auto result = orch.submit_next_level(C(82), single_tensor_args(0x8200, TensorArgType::OUTPUT), cfg, 0);
    S(result.task_slot).state.store(TaskState::RUNNING);
    orch.close_run_submission(run_id);
    orch.request_parent_cancel(run_id);
    EXPECT_FALSE(orch.run_done(run_id));
    S(result.task_slot).state.store(TaskState::COMPLETED);
    EXPECT_TRUE(orch.on_consumed(result.task_slot));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FailedSubmissionCompletesWithoutEnteringDeviceWork) {
    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("graph build failed")));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, ReleasingRunDoesNotResetSlotsOwnedByAnotherRegisteredRun) {
    auto first_task = orch.submit_next_level(C(82), single_tensor_args(0x8200, TensorArgType::OUTPUT), cfg, 0);
    S(first_task.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(first_task.task_slot));
    orch.close_run_submission(run_id);
    orch.wait_run(run_id);

    RunId second = orch.begin_run();
    EXPECT_EQ(allocator.next_task_id(), 1);
    orch.release_run(run_id);
    EXPECT_EQ(allocator.next_task_id(), 1);

    orch.close_run_submission(second);
    orch.wait_run(second);
    orch.release_run(second);
    EXPECT_EQ(allocator.next_task_id(), 0);
}

// report_task_error runs on a worker thread, where an escaping exception would
// terminate the process, so a slot whose run is already gone is a no-op.
TEST_F(OrchestratorFixture, ReportingErrorForAReleasedRunIsIgnored) {
    orch.close_run_submission(run_id);
    orch.wait_run(run_id);
    RunId released = run_id;
    orch.release_run(released);

    run_id = orch.begin_run();
    auto live = orch.submit_next_level(C(83), single_tensor_args(0x8300, TensorArgType::OUTPUT), cfg, 0);
    S(live.task_slot).run_id = released;

    EXPECT_NO_THROW(orch.report_task_error(live.task_slot, "late endpoint failure"));
    EXPECT_FALSE(orch.run_failed(run_id));
}

// on_consumed runs on the scheduler thread and reaches the same accounting.
TEST_F(OrchestratorFixture, ConsumingASlotOwnedByAReleasedRunIsIgnored) {
    auto task = orch.submit_next_level(C(84), single_tensor_args(0x8400, TensorArgType::OUTPUT), cfg, 0);
    S(task.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(task.task_slot));
    orch.close_run_submission(run_id);
    orch.wait_run(run_id);
    RunId released = run_id;
    orch.release_run(released);

    run_id = orch.begin_run();
    auto live = orch.submit_next_level(C(85), single_tensor_args(0x8500, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);

    S(live.task_slot).run_id = released;
    S(live.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_NO_THROW((void)orch.on_consumed(live.task_slot));

    // The decrement landed on no run at all, so the live run still owes a task.
    EXPECT_FALSE(orch.run_done(run_id));
}

// Failing a run is the recovery path: refusing a run whose submission already
// closed would leave the caller's fence wait blocked forever.
TEST_F(OrchestratorFixture, FailingAnAlreadyClosedRunStillResolvesTheFence) {
    auto task = orch.submit_next_level(C(86), single_tensor_args(0x8600, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.run_done(run_id));

    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("late submission failure")))
    );

    S(task.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(task.task_slot));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_TRUE(orch.run_failed(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FailedSubmissionCarriesItsMessageToTheFence) {
    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("orchestration: ValueError: bad arg")));
    EXPECT_TRUE(orch.run_failed(run_id));
    try {
        orch.wait_run(run_id);
        FAIL() << "wait_run must rethrow the submission error";
    } catch (const std::runtime_error &e) {
        EXPECT_STREQ(e.what(), "orchestration: ValueError: bad arg");
    }
    orch.release_run(run_id);
}

// Cancelling a run must not release a producer reference that a RUNNING
// consumer still holds. Releasing it early lets the producer reach CONSUMED —
// and its HeapRing output be reclaimed — while the device is still reading it,
// and the consumer's real completion then releases the same reference twice.
TEST_F(OrchestratorFixture, CancelKeepsProducerRefsHeldByARunningConsumer) {
    orch.scope_begin();
    auto producer = orch.submit_next_level(C(70), single_tensor_args(0x7000, TensorArgType::OUTPUT), cfg, 0);
    auto consumer = orch.submit_next_level(C(71), single_tensor_args(0x7000, TensorArgType::INPUT), cfg, 0);
    ASSERT_EQ(S(consumer.task_slot).fanin_producers.size(), 1u);
    ASSERT_EQ(S(consumer.task_slot).fanin_producers[0], producer.task_slot);

    // The consumer is on the device when the graph callback throws.
    S(consumer.task_slot).state.store(TaskState::RUNNING, std::memory_order_release);
    // Mirror Worker.submit closing its scope before it cancels the run.
    // Count only releases made by cancellation.
    orch.scope_end();
    const int32_t released_before = S(producer.task_slot).fanout_released.load(std::memory_order_acquire);

    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("orchestration: boom")));

    EXPECT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::RUNNING)
        << "a RUNNING slot is owned by the device and must not be cancelled";
    // Exactly one release: the producer's own terminal self-release, because
    // the cancel path failed it. The reference the RUNNING consumer holds is
    // NOT among them — releasing that one too would make this 2, and would let
    // the producer be reclaimed under a consumer still reading it.
    EXPECT_EQ(S(producer.task_slot).fanout_released.load(std::memory_order_acquire), released_before + 1)
        << "cancellation released a producer reference still held by a RUNNING consumer";

    // The run stays live on purpose: only the consumer's real completion can
    // release the last reference, and that path belongs to the scheduler.
    S(consumer.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    (void)orch.on_consumed(consumer.task_slot);
}

// The converse: a consumer the cancel path *did* fail must release the producer
// it will never read, or an unstarted consumer pins its producer forever.
TEST_F(OrchestratorFixture, CancelReleasesProducerRefsHeldByAnUnstartedConsumer) {
    orch.scope_begin();
    auto producer = orch.submit_next_level(C(72), single_tensor_args(0x7200, TensorArgType::OUTPUT), cfg, 0);
    auto consumer = orch.submit_next_level(C(73), single_tensor_args(0x7200, TensorArgType::INPUT), cfg, 0);
    ASSERT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);
    // Mirror Worker.submit closing its scope before it cancels the run.
    // Count only releases made by cancellation.
    orch.scope_end();
    const int32_t released_before = S(producer.task_slot).fanout_released.load(std::memory_order_acquire);

    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("orchestration: boom")));

    EXPECT_EQ(S(producer.task_slot).fanout_released.load(std::memory_order_acquire), released_before + 2)
        << "the producer must receive both its own release and the cancelled consumer's";
    EXPECT_EQ(S(producer.task_slot).state.load(), TaskState::CONSUMED);
}

// retire erases a run's ready-queue partitions. A late enqueue — a dependency
// releasing its consumer, or the scheduler requeueing a task whose SUB worker
// was busy — must not rebuild one: nothing drains a partition whose run will
// never hold the FIFO head again.
// A failure claim won while a slot was BUILDING leaves the propagation to the
// submitting thread. If that thread throws before it gets there, the slot is
// FAILED with its references still held — and skipping it for being FAILED is
// what would leave the run's fence unreachable forever.
TEST_F(OrchestratorFixture, ACancelledRunTakesOverAPropagationItsSubmitAbandoned) {
    auto task = orch.submit_next_level(C(76), single_tensor_args(0x7600, TensorArgType::OUTPUT), cfg, 0);
    TaskSlot slot = task.task_slot;
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));

    // The state an abandoned submit leaves behind.
    S(slot).state.store(TaskState::BUILDING, std::memory_order_release);
    ASSERT_TRUE(claim_task_failure(S(slot), "producer failed").has_value());
    ASSERT_TRUE(S(slot).failure_propagation_pending.load(std::memory_order_acquire));

    orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("callback threw")));

    EXPECT_EQ(S(slot).state.load(std::memory_order_acquire), TaskState::CONSUMED)
        << "an abandoned propagation stranded the slot";
    EXPECT_FALSE(S(slot).failure_propagation_pending.load(std::memory_order_acquire));
    EXPECT_TRUE(orch.run_done(run_id)) << "the run fence never became reachable";
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, CancellationRetriesBeforeAnyPreparedFailureReleasesCommit) {
    auto producer = orch.submit_next_level(C(77), single_tensor_args(0x7700, TensorArgType::OUTPUT), cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    auto consumer = orch.submit_next_level(C(78), single_tensor_args(0x7700, TensorArgType::INPUT), cfg, 0);
    ASSERT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::PENDING);

    int32_t snapshots = 0;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::FAILURE_FANIN_SNAPSHOT && ++snapshots == 2) throw std::bad_alloc();
    });

    EXPECT_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("graph construction failed"))),
        std::bad_alloc
    );

    EXPECT_TRUE(S(producer.task_slot).failure_propagation_pending.load(std::memory_order_acquire));
    EXPECT_TRUE(S(consumer.task_slot).failure_propagation_pending.load(std::memory_order_acquire));
    EXPECT_EQ(S(producer.task_slot).fanout_released.load(std::memory_order_acquire), 0);
    EXPECT_EQ(S(consumer.task_slot).fanout_released.load(std::memory_order_acquire), 0)
        << "one prepared slot released before every cancellation snapshot succeeded";

    orch.set_test_hook({});
    EXPECT_NO_THROW(orch.fail_run_submission(run_id));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_EQ(S(producer.task_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_EQ(S(consumer.task_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, ParentCancelRetriesInterruptedReleaseAfterGraphClose) {
    auto producer = orch.submit_next_level(C(77), single_tensor_args(0x7700, TensorArgType::OUTPUT), cfg, 0);
    auto consumer = orch.submit_next_level(C(78), single_tensor_args(0x7700, TensorArgType::INPUT), cfg, 0);
    ASSERT_EQ(S(producer.task_slot).state.load(), TaskState::READY);
    ASSERT_EQ(S(consumer.task_slot).state.load(), TaskState::PENDING);
    orch.close_run_submission(run_id);
    int snapshots = 0;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::FAILURE_FANIN_SNAPSHOT && ++snapshots == 2) throw std::bad_alloc();
    });
    EXPECT_THROW(orch.request_parent_cancel(run_id), std::bad_alloc);
    EXPECT_FALSE(orch.run_done(run_id));
    for (auto slot : {producer.task_slot, consumer.task_slot}) {
        EXPECT_TRUE(S(slot).failure_propagation_pending.load());
        EXPECT_EQ(S(slot).fanout_released.load(), 0);
    }
    orch.set_test_hook({});
    orch.request_parent_cancel(run_id);
    ASSERT_TRUE(orch.run_done(run_id));
    try {
        orch.wait_run(run_id);
        FAIL() << "parent cancellation reported success";
    } catch (const std::runtime_error &exc) {
        EXPECT_STREQ(exc.what(), "parent dispatch failed (peer error 108)");
    }
    orch.request_parent_cancel(run_id);
    for (auto slot : {producer.task_slot, consumer.task_slot}) {
        EXPECT_EQ(S(slot).state.load(), TaskState::CONSUMED);
        EXPECT_FALSE(S(slot).failure_propagation_pending.load());
        EXPECT_EQ(S(slot).fanout_released.load(), S(slot).fanout_total + 1);
    }
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, LostRouteFailsTaskAndRunWaitersWithoutPublishingPhysicalEnd) {
    auto completion = std::make_shared<TaskCompletion>();
    auto task =
        orch.submit_next_level(C(77), single_tensor_args(0x7700, TensorArgType::OUTPUT), cfg, 0, {}, {}, completion);
    S(task.task_slot).state.store(TaskState::RUNNING);
    orch.mark_task_accepted(task.task_slot);
    orch.close_run_submission(run_id);
    const auto queued = orch.begin_run();
    const auto pending = orch.submit_next_level(C(78), TaskArgs{}, cfg, 0);
    orch.close_run_submission(queued);
    ASSERT_TRUE(orch.can_dispatch_run(run_id));
    ASSERT_FALSE(orch.can_dispatch_run(queued));
    EXPECT_EQ(orch.wait_any_run({run_id, queued}, 0.0), INVALID_RUN_ID);
    orch.note_l2_draining(run_id);
    orch.abandon_from_progress(run_id, std::make_exception_ptr(std::runtime_error("lost staging receipt")));
    EXPECT_TRUE(orch.run_l2_draining(run_id));
    EXPECT_FALSE(orch.run_l2_draining(queued));
    EXPECT_THROW((void)completion->wait(0.0), std::runtime_error);
    for (const auto id : {run_id, queued}) {
        EXPECT_EQ(orch.wait_any_run({id}, 0.0), id);
        try {
            orch.wait_run(id);
            FAIL() << "lost route reported success";
        } catch (const ParentCancelCleanupFailed &exc) {
            EXPECT_NE(std::string(exc.what()).find("lost staging receipt"), std::string::npos);
        }
        EXPECT_FALSE(orch.run_done(id));
        EXPECT_THROW(orch.release_run(id), std::logic_error);
    }
    EXPECT_THROW(orch.begin_run(), ParentCancelCleanupFailed);
    EXPECT_EQ(S(task.task_slot).state.load(), TaskState::RUNNING);
    EXPECT_NE(S(pending.task_slot).state.load(), TaskState::CONSUMED);
}

TEST_F(OrchestratorFixture, LostRouteWakesBlockedWaitAnyWithoutAnotherNotification) {
    const auto slot = orch.submit_next_level(C(77), TaskArgs{}, cfg, 0).task_slot;
    S(slot).state.store(TaskState::RUNNING);
    orch.close_run_submission(run_id);
    std::promise<void> waiting;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::RUN_WAIT_BLOCK) waiting.set_value();
    });
    auto observer = std::async(std::launch::async, [&] {
        return orch.wait_any_run({run_id}, -1.0);
    });
    const auto limit = std::chrono::seconds(5);
    EXPECT_EQ(waiting.get_future().wait_for(limit), std::future_status::ready);
    orch.abandon_from_progress(run_id, std::make_exception_ptr(std::runtime_error("lost route")));
    if (observer.wait_for(limit) != std::future_status::ready) {
        orch.cancel_wait_any();
        ADD_FAILURE() << "wait_any did not wake on route loss";
    }
    EXPECT_EQ(observer.get(), run_id);
    orch.set_test_hook({});
    EXPECT_FALSE(orch.run_done(run_id));
}

TEST_F(OrchestratorFixture, UnsettledParentCancelWakesWaitersWithoutReleasingTheRun) {
    auto producer = orch.submit_next_level(C(77), single_tensor_args(0x7700, TensorArgType::OUTPUT), cfg, 0);
    auto consumer = orch.submit_next_level(C(78), single_tensor_args(0x7700, TensorArgType::INPUT), cfg, 0);
    orch.close_run_submission(run_id);
    const RunId queued = orch.begin_run();
    auto feedback = std::make_shared<TaskCompletion>();
    auto group = orch.submit_next_level_group(C(79), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, feedback);
    ASSERT_FALSE(feedback->done());
    orch.close_run_submission(queued);
    orch.set_test_hook([](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::FAILURE_FANIN_SNAPSHOT) throw std::bad_alloc();
    });
    EXPECT_THROW(orch.request_parent_cancel(run_id), std::bad_alloc);
    EXPECT_THROW(orch.request_parent_cancel(run_id), std::bad_alloc);
    auto waiter = std::async(std::launch::async, [&] {
        return orch.wait_run_for(run_id, 2.0);
    });
    orch.abandon_parent_cancel(run_id);
    EXPECT_EQ(waiter.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    try {
        (void)waiter.get();
        FAIL() << "unsettled run returned from wait without an error";
    } catch (const ParentCancelCleanupFailed &exc) {
        EXPECT_NE(std::string(exc.what()).find("peer error 108"), std::string::npos);
        EXPECT_NE(std::string(exc.what()).find("cleanup failed"), std::string::npos);
    }
    EXPECT_THROW(orch.wait_run(queued), ParentCancelCleanupFailed);
    EXPECT_THROW((void)feedback->wait(0.0), std::runtime_error);
    EXPECT_FALSE(orch.run_done(queued));
    EXPECT_NE(S(group.task_slot).state.load(), TaskState::CONSUMED);
    EXPECT_THROW(orch.wait_run_accepted(run_id), ParentCancelCleanupFailed);
    EXPECT_TRUE(orch.run_cancel_cleanup_failed(run_id));
    EXPECT_TRUE(orch.run_cancel_cleanup_failed(queued));
    EXPECT_FALSE(orch.run_done(run_id));
    EXPECT_THROW(orch.release_run(run_id), std::logic_error);
    EXPECT_THROW(orch.begin_run(), ParentCancelCleanupFailed);
    for (auto slot : {producer.task_slot, consumer.task_slot}) {
        EXPECT_NE(S(slot).state.load(), TaskState::CONSUMED);
        EXPECT_EQ(S(slot).fanout_released.load(), 0);
    }
}

TEST_F(OrchestratorFixture, AbandonBeforeCancelRecordsErrorFailsUndeliveredGroupFeedback) {
    auto delivered = std::make_shared<TaskCompletion>();
    orch.scope_begin();
    auto first = orch.submit_next_level_group(C(76), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, delivered);
    finish_group(first.task_slot);
    orch.scope_end();
    ASSERT_TRUE(delivered->wait(0.0));
    auto feedback = std::make_shared<TaskCompletion>();
    auto group = orch.submit_next_level_group(C(77), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1}, {}, {}, feedback);
    orch.mark_task_ended(group.task_slot, 0);
    orch.mark_task_ended(group.task_slot, 1);
    ASSERT_FALSE(feedback->done());
    orch.abandon_parent_cancel(run_id);
    EXPECT_TRUE(delivered->wait(0.0));
    EXPECT_THROW((void)feedback->wait(0.0), std::runtime_error);
    EXPECT_FALSE(orch.run_done(run_id));
    EXPECT_THROW(orch.release_run(run_id), std::logic_error);
}

TEST_F(OrchestratorFixture, FailedReverseEdgePublicationRollsBackTheProducerReference) {
    auto producer = orch.submit_next_level(C(79), single_tensor_args(0x7900, TensorArgType::OUTPUT), cfg, 0);
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));

    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::PRODUCER_FORWARD_EDGE_PUBLISHED && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });
    EXPECT_THROW(
        (void)orch.submit_next_level(C(80), single_tensor_args(0x7900, TensorArgType::INPUT), cfg, 0), std::bad_alloc
    );
    ASSERT_TRUE(injected);

    EXPECT_TRUE(S(producer.task_slot).fanout_consumers.empty());
    EXPECT_EQ(S(producer.task_slot).fanout_total, 0);

    orch.set_test_hook({});
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("edge publication failed")))
    );
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_EQ(S(producer.task_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    orch.release_run(run_id);
}

// Every route back into a ready queue goes through enqueue_ready — including
// the scheduler's requeue of a task whose target worker was busy, which is the
// one that can fire after its run is already terminal.
TEST_F(OrchestratorFixture, ATerminalRunsQueuePartitionIsNotRebuilt) {
    auto task = orch.submit_next_level(C(74), single_tensor_args(0x7400, TensorArgType::OUTPUT), cfg, 0);
    auto sub = orch.submit_sub(C(75), single_tensor_args(0x7500, TensorArgType::OUTPUT));
    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    ASSERT_EQ(ready, task.task_slot);
    ASSERT_TRUE(rq_sub.try_pop(run_id, ready));
    ASSERT_EQ(ready, sub.task_slot);

    for (TaskSlot slot : {task.task_slot, sub.task_slot}) {
        S(slot).state.store(TaskState::COMPLETED, std::memory_order_release);
        ASSERT_TRUE(orch.on_consumed(slot));
    }
    orch.close_run_submission(run_id);
    ASSERT_TRUE(orch.run_done(run_id));

    // The slots are long gone, but a stale enqueue can still arrive here.
    orch.enqueue_ready(task.task_slot);
    orch.enqueue_ready(sub.task_slot);

    TaskSlot leaked;
    EXPECT_FALSE(rq.try_pop(run_id, leaked)) << "a terminal run's partition was rebuilt by a late enqueue";
    EXPECT_FALSE(rq_next_level.try_front_group(run_id, leaked));
    EXPECT_FALSE(rq_sub.try_pop(run_id, leaked)) << "a busy-worker requeue bypassed the terminal-run guard";
    EXPECT_TRUE(rq_sub.empty());
    orch.release_run(run_id);
}

// A run whose lease has been released is not dispatchable, even while its id is
// still the FIFO head the scheduler last observed.
TEST_F(OrchestratorFixture, ReleasedLeaseMakesTheRunUndispatchable) {
    EXPECT_EQ(orch.dispatchable_run_id(), run_id);
    EXPECT_TRUE(orch.can_dispatch_run(run_id));

    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_done(run_id));

    EXPECT_EQ(orch.dispatchable_run_id(), INVALID_RUN_ID)
        << "a terminal run must not be offered to the scheduler as dispatchable";
    EXPECT_FALSE(orch.can_dispatch_run(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FifoHeadCanExecuteWhileGraphConstructionIsOpen) {
    EXPECT_THROW(orch.begin_run(), std::logic_error);
    EXPECT_TRUE(orch.can_dispatch_run(run_id));
    auto task = orch.submit_next_level(C(89), single_tensor_args(0x8900, TensorArgType::OUTPUT), cfg, 0);

    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    EXPECT_EQ(ready, task.task_slot);
    S(task.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(task.task_slot));
    EXPECT_FALSE(orch.run_done(run_id));
    EXPECT_THROW(orch.begin_run(), std::logic_error);

    orch.close_run_submission(run_id);
    EXPECT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, BuildingSuccessorActivatesAfterPriorRunIsTerminal) {
    auto first = orch.submit_next_level(C(90), single_tensor_args(0x9000, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);

    TaskSlot ready;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    RunId second = orch.begin_run();
    auto interactive = orch.submit_next_level(C(91), single_tensor_args(0x9100, TensorArgType::OUTPUT), cfg, 0);
    EXPECT_FALSE(orch.can_dispatch_run(second));

    S(first.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(first.task_slot));
    EXPECT_TRUE(orch.can_dispatch_run(second));
    ASSERT_TRUE(rq.try_pop(second, ready));
    EXPECT_EQ(ready, interactive.task_slot);

    S(interactive.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(interactive.task_slot));
    EXPECT_FALSE(orch.run_done(second));
    orch.close_run_submission(second);
    EXPECT_TRUE(orch.run_done(second));

    orch.release_run(run_id);
    orch.release_run(second);
}

TEST_F(OrchestratorFixture, PreparedRunWaitsForActiveRunAndThirdAdmissionBlocks) {
    auto first = orch.submit_next_level(C(90), single_tensor_args(0x9000, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);

    TaskSlot active_slot;
    ASSERT_TRUE(rq.try_pop(run_id, active_slot));
    ASSERT_EQ(active_slot, first.task_slot);

    RunId second = orch.begin_run();
    auto prepared = orch.submit_next_level(C(91), single_tensor_args(0x9100, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(second);

    EXPECT_FALSE(orch.can_dispatch_run(second));

    auto third = std::async(std::launch::async, [this] {
        return orch.begin_run();
    });
    EXPECT_EQ(third.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout)
        << "third admission must block before graph construction";

    S(first.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(first.task_slot));

    ASSERT_EQ(third.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    RunId third_id = third.get();
    ASSERT_TRUE(rq.try_pop(second, active_slot));
    EXPECT_EQ(active_slot, prepared.task_slot);

    S(prepared.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(prepared.task_slot));
    orch.close_run_submission(third_id);

    EXPECT_NO_THROW(orch.wait_run(run_id));
    EXPECT_NO_THROW(orch.wait_run(second));
    EXPECT_NO_THROW(orch.wait_run(third_id));
    orch.release_run(run_id);
    orch.release_run(second);
    orch.release_run(third_id);
}

// At depth one the pipeline slot a retiring run gives back is the only one
// there is, so the waiter in begin_run has exactly one wakeup to catch. It is
// caught because the release happens under the mutex whose predicate reads it:
// releasing outside it can land between a waiter finding "full" and its
// registering on the condition variable, and the notify then reaches nobody.
//
// The loop is what exercises the window — a single pass would rarely place the
// release there — so a stranded slot shows up as this test not finishing.
TEST(DepthOneAdmission, ARetiringRunAlwaysWakesTheOneWaiterItUnblocks) {
    for (int round = 0; round < 200; ++round) {
        TensorMap tm;
        Ring allocator;
        Scope scope;
        NextLevelReadyQueues rq_next_level;
        ReadyQueue rq_sub;
        Orchestrator orch;
        allocator.init(/*heap_bytes=*/1ULL << 20);
        rq_next_level.reset({0});
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level);
        orch.configure_pipeline_depth(1);

        RunId first = orch.begin_run();
        CallConfig cfg;
        TaskArgs args;
        Tensor t{};
        t.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
        t.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
        t.buffer.nbytes = 1;
        t.buffer.identity.buffer_id = 0xD000 + static_cast<uint64_t>(round);
        t.ndims = 1;
        t.shapes[0] = 1;
        t.strides[0] = 1;
        t.dtype = DataType::UINT8;
        args.add_tensor(t, TensorArgType::OUTPUT);
        CallableIdentity callable;
        callable.digest.fill(77);
        auto task = orch.submit_next_level(callable, args, cfg, 0);
        orch.close_run_submission(first);
        TaskSlot ready = INVALID_SLOT;
        ASSERT_TRUE(rq_next_level.try_pop_single(0, first, ready));

        // The successor races the retirement for the only slot in the pool.
        auto successor = std::async(std::launch::async, [&orch] {
            return orch.begin_run();
        });
        allocator.slot_state(task.task_slot)->state.store(TaskState::COMPLETED, std::memory_order_release);
        ASSERT_TRUE(orch.on_consumed(task.task_slot));

        ASSERT_EQ(successor.wait_for(std::chrono::seconds(5)), std::future_status::ready)
            << "round " << round << ": the freed pipeline slot never woke its waiter";
        RunId second = successor.get();
        orch.close_run_submission(second);
        orch.release_run(first);
        orch.release_run(second);
        allocator.shutdown();
    }
}

TEST(DepthOneAdmission, FailedBeginRollsBackEveryPublishedOwnerAndKeepsRunIdsMonotonic) {
    for (OrchestratorTestPoint failure_point :
         {OrchestratorTestPoint::BEGIN_RUN_MAP_PUBLISHED, OrchestratorTestPoint::BEGIN_RUN_FIFO_PUBLISHED}) {
        TensorMap tm;
        Ring allocator;
        Scope scope;
        NextLevelReadyQueues rq_next_level;
        ReadyQueue rq_sub;
        Orchestrator orch;
        allocator.init(/*heap_bytes=*/1ULL << 20);
        rq_next_level.reset({0});
        orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level);
        orch.configure_pipeline_depth(1);

        bool injected = false;
        orch.set_test_hook([&](OrchestratorTestPoint point) {
            if (point == failure_point && !std::exchange(injected, true)) {
                throw std::runtime_error("injected begin_run publication failure");
            }
        });
        EXPECT_THROW(orch.begin_run(), std::runtime_error);
        ASSERT_TRUE(injected);

        orch.set_test_hook({});
        RunId recovered = orch.begin_run();
        EXPECT_EQ(recovered, 2U);
        EXPECT_EQ(orch.active_run_id(), recovered);
        orch.close_run_submission(recovered);
        EXPECT_TRUE(orch.run_done(recovered));
        orch.release_run(recovered);
        allocator.shutdown();
    }
}

// A submit that throws after scope registration but before the matching charge
// leaves only an extra release, never a reference nothing can release. Python
// closes the scope before cancelling, which is the order used here.
TEST(SubmitFailure, ASlotWhoseSubmitThrewIsFullyReclaimedByCancellation) {
    TensorMap tm;
    Ring allocator;
    Scope scope;
    NextLevelReadyQueues rq_next_level;
    ReadyQueue rq_sub;
    Orchestrator orch;
    allocator.init(/*heap_bytes=*/1ULL << 20);
    rq_next_level.reset({0});
    orch.init(&tm, &allocator, &scope, &rq_sub, &rq_next_level);

    RunId run = orch.begin_run();
    orch.scope_begin();
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::SCOPE_REGISTERED && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    CallConfig cfg;
    TaskArgs args;
    Tensor t{};
    t.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    t.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    t.buffer.nbytes = 1;
    t.buffer.identity.buffer_id = 0xE100;
    t.ndims = 1;
    t.shapes[0] = 1;
    t.strides[0] = 1;
    t.dtype = DataType::UINT8;
    args.add_tensor(t, TensorArgType::OUTPUT);
    CallableIdentity callable;
    callable.digest.fill(88);
    auto completion = std::make_shared<TaskCompletion>();
    EXPECT_THROW((void)orch.submit_next_level(callable, args, cfg, 0, {}, {}, completion), std::bad_alloc);
    ASSERT_TRUE(injected);
    EXPECT_TRUE(completion->done());
    EXPECT_THROW((void)completion->wait(0.0), std::bad_alloc);

    orch.set_test_hook({});
    orch.scope_end();
    EXPECT_THROW(orch.close_run_submission(run), std::bad_alloc);

    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::CONSUMED)
        << "a slot charged a scope reference it never registered stalls the run fence";
    EXPECT_TRUE(orch.run_done(run));
    EXPECT_THROW(orch.wait_run(run), std::bad_alloc);
    orch.release_run(run);
    allocator.shutdown();
}

TEST_F(OrchestratorFixture, AllocRegistrationFailureReleasesTheUnownedRingSlot) {
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::ALLOC_RUN_SLOT_REGISTERING && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    CanonicalIdentity id{};
    id.buffer_id = 1;
    EXPECT_THROW((void)orch.alloc(std::vector<uint32_t>{16}, DataType::UINT8, id), std::bad_alloc);
    ASSERT_TRUE(injected);
    EXPECT_EQ(allocator.slot_state(0), nullptr);
    EXPECT_EQ(allocator.active_count(), 0) << "a slot the run never owned was left live in the Ring";

    orch.set_test_hook({});
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("alloc registration failed")))
    );
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, AllocFailureAfterScopeRegistrationRemainsCancellationClaimable) {
    orch.scope_begin();
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::SCOPE_REGISTERED && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    CanonicalIdentity id{};
    id.buffer_id = 1;
    EXPECT_THROW((void)orch.alloc(std::vector<uint32_t>{16}, DataType::UINT8, id), std::bad_alloc);
    ASSERT_TRUE(injected);
    ASSERT_NE(allocator.slot_state(0), nullptr);
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::BUILDING);
    EXPECT_EQ(allocator.slot_state(0)->fanout_total, 0)
        << "alloc charged a scope reference before scope registration completed";

    orch.set_test_hook({});
    orch.scope_end();
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("alloc scope failed")))
    );
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, AllocOutputPublicationFailureLeavesAReclaimableJournal) {
    orch.scope_begin();
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::ALLOC_OUTPUT_KEY_PREPARED && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    CanonicalIdentity id{};
    id.buffer_id = 1;
    EXPECT_THROW((void)orch.alloc(std::vector<uint32_t>{16}, DataType::UINT8, id), std::bad_alloc);
    ASSERT_TRUE(injected);
    ASSERT_NE(allocator.slot_state(0), nullptr);
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::BUILDING);
    EXPECT_EQ(allocator.slot_state(0)->output_keys.size(), 1u);
    EXPECT_EQ(tm.size(), 0) << "alloc published an output mapping before its cleanup journal";

    orch.set_test_hook({});
    orch.scope_end();
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("alloc output failed")))
    );
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_EQ(tm.size(), 0);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, CaughtAllocCompletionPostFailureStillFailsAndDrainsTheRun) {
    orch.scope_begin();
    orch.set_test_hook([](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::BEFORE_ALLOC_COMPLETION_POST) throw std::bad_alloc();
    });
    EXPECT_THROW((void)orch.alloc({16}, DataType::UINT8, identity_for(1)), std::bad_alloc);
    orch.set_test_hook({});
    ASSERT_EQ(tm.size(), 1);

    // The callback caught the allocation error and returned normally.
    orch.scope_end();
    EXPECT_THROW(orch.close_run_submission(run_id), std::bad_alloc);
    EXPECT_THROW((void)orch.wait_run_for(run_id, 0.0), std::bad_alloc);
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_EQ(tm.size(), 0);
    ASSERT_TRUE(orch.run_done(run_id));
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, SubmitRegistrationFailureReleasesTheUnownedHeapRingSlot) {
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::SUBMIT_RUN_SLOT_REGISTERING && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    TaskArgs args;
    Tensor output{};
    output.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    output.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    output.buffer.nbytes = 1;
    output.buffer.identity.buffer_id = 0;
    output.ndims = 1;
    output.shapes[0] = 16;
    output.strides[0] = 1;
    output.dtype = DataType::UINT8;
    args.add_tensor(output, TensorArgType::OUTPUT);
    auto completion = std::make_shared<TaskCompletion>();
    EXPECT_THROW((void)orch.submit_next_level(C(90), args, cfg, 0, {}, {}, completion), std::bad_alloc);
    ASSERT_TRUE(injected);
    EXPECT_TRUE(completion->done());
    EXPECT_THROW((void)completion->wait(0.0), std::bad_alloc);
    EXPECT_EQ(allocator.slot_state(0), nullptr);
    EXPECT_EQ(allocator.active_count(), 0) << "a task slot absent from its run kept the HeapRing slab live";
    EXPECT_EQ(tm.size(), 0);

    orch.set_test_hook({});
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("submit registration failed")))
    );
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, SubmitOutputJournalFailurePreservesThePreviousOwnerAndReclaims) {
    constexpr uint64_t first_buffer_id = 0xE300;
    constexpr uint64_t previous_buffer_id = 0xE301;
    TensorKey first_key = ref_key(first_buffer_id);
    TensorKey previous_key = ref_key(previous_buffer_id);

    auto previous =
        orch.submit_next_level(C(91), single_tensor_args(previous_buffer_id, TensorArgType::OUTPUT_EXISTING), cfg, 0);
    TaskSlot ready = INVALID_SLOT;
    ASSERT_TRUE(rq.try_pop(run_id, ready));
    ASSERT_EQ(ready, previous.task_slot);
    TaskState expected = TaskState::READY;
    ASSERT_TRUE(S(previous.task_slot)
                    .state.compare_exchange_strong(
                        expected, TaskState::RUNNING, std::memory_order_acq_rel, std::memory_order_acquire
                    ));

    int32_t prepared_keys = 0;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::SUBMIT_OUTPUT_KEY_PREPARED && ++prepared_keys == 2) {
            throw std::bad_alloc();
        }
    });

    TaskArgs replacement;
    Tensor first{};
    first.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    first.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    first.buffer.nbytes = 1;
    first.buffer.identity = identity_for(first_buffer_id);
    first.ndims = 1;
    first.shapes[0] = 1;
    first.strides[0] = 1;
    first.dtype = DataType::UINT8;
    replacement.add_tensor(first, TensorArgType::OUTPUT_EXISTING);
    Tensor second = first;
    second.buffer.identity = identity_for(previous_buffer_id);
    replacement.add_tensor(second, TensorArgType::OUTPUT_EXISTING);

    EXPECT_THROW((void)orch.submit_next_level(C(92), replacement, cfg, 0), std::bad_alloc);
    ASSERT_EQ(prepared_keys, 2);
    TaskSlot failed_slot = allocator.next_task_id() - 1;
    ASSERT_NE(failed_slot, previous.task_slot);
    EXPECT_EQ(S(failed_slot).state.load(std::memory_order_acquire), TaskState::BUILDING);
    ASSERT_EQ(S(failed_slot).output_keys.size(), 2u);
    EXPECT_EQ(map_producer(tm, run_id, first_key), failed_slot)
        << "the first fully-published output is needed to exercise cancellation cleanup";
    EXPECT_EQ(map_producer(tm, run_id, previous_key), previous.task_slot)
        << "a failed second insert displaced the prior owner before publication";

    orch.set_test_hook({});
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("output publication failed")))
    );
    EXPECT_EQ(S(failed_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_EQ(map_producer(tm, run_id, first_key), INVALID_SLOT);
    EXPECT_EQ(map_producer(tm, run_id, previous_key), previous.task_slot)
        << "failed-slot cleanup erased a TensorMap entry still owned by the running producer";
    EXPECT_FALSE(orch.run_done(run_id));

    S(previous.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(previous.task_slot));
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_EQ(map_producer(tm, run_id, previous_key), INVALID_SLOT);
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

// Group bookkeeping is prepared by the real submit path while its slot is
// still BUILDING. Fault exactly between the two vector allocations: publishing
// RUNNING first would make this slot neither dispatchable nor cancellable, but
// BUILDING leaves it owned by the submission-failure cancellation path.
TEST_F(OrchestratorFixture, AGroupBookkeepingAllocationFailureLeavesAReclaimableSlot) {
    bool injected = false;
    orch.set_test_hook([&](OrchestratorTestPoint point) {
        if (point == OrchestratorTestPoint::GROUP_MEMBER_STATES_PREPARED && !injected) {
            injected = true;
            throw std::bad_alloc();
        }
    });

    TaskArgs first = single_tensor_args(0xE200, TensorArgType::OUTPUT);
    TaskArgs second = single_tensor_args(0xE201, TensorArgType::OUTPUT);
    EXPECT_THROW((void)orch.submit_sub_group(C(89), {first, second}), std::bad_alloc);
    ASSERT_TRUE(injected);
    ASSERT_NE(allocator.slot_state(0), nullptr);
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::BUILDING)
        << "group preparation published a non-cancellable state before both allocations succeeded";

    orch.set_test_hook({});
    EXPECT_NO_THROW(
        orch.fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("group preparation failed")))
    );
    EXPECT_EQ(allocator.slot_state(0)->state.load(std::memory_order_acquire), TaskState::CONSUMED);
    EXPECT_TRUE(orch.run_done(run_id));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, FailedPreparedConstructionReturnsAdmissionWithoutDispatch) {
    auto active = orch.submit_next_level(C(92), single_tensor_args(0x9200, TensorArgType::OUTPUT), cfg, 0);
    orch.close_run_submission(run_id);
    TaskSlot active_slot;
    ASSERT_TRUE(rq.try_pop(run_id, active_slot));

    RunId failed = orch.begin_run();
    auto cancelled = orch.submit_next_level(C(93), single_tensor_args(0x9300, TensorArgType::OUTPUT), cfg, 0);
    orch.fail_run_submission(failed, std::make_exception_ptr(std::runtime_error("graph build failed")));

    EXPECT_TRUE(orch.run_done(failed));
    EXPECT_EQ(S(cancelled.task_slot).state.load(std::memory_order_acquire), TaskState::CONSUMED);
    TaskSlot unexpected;
    EXPECT_FALSE(rq.try_pop(failed, unexpected));

    auto replacement = std::async(std::launch::async, [this] {
        return orch.begin_run();
    });
    ASSERT_EQ(replacement.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    RunId replacement_id = replacement.get();

    S(active.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(active.task_slot));
    orch.close_run_submission(replacement_id);

    EXPECT_THROW(orch.wait_run(failed), std::runtime_error);
    EXPECT_NO_THROW(orch.wait_run(replacement_id));
    orch.release_run(run_id);
    orch.release_run(failed);
    orch.release_run(replacement_id);
}

// Arrange the phase publication after the lease lock has been released, while
// close still holds completion_mu and has already observed BUILDING.
static void check_close_activation_race(OrchestratorFixture &f, bool with_task) {
    auto first = f.orch.submit_next_level(f.C(80), f.single_tensor_args(0x8000, TensorArgType::OUTPUT), f.cfg, 0);
    f.orch.close_run_submission(f.run_id);
    auto second = f.orch.begin_run();
    TaskSlot second_slot = INVALID_SLOT;
    if (with_task) {
        second_slot =
            f.orch.submit_next_level(f.C(81), f.single_tensor_args(0x8100, TensorArgType::OUTPUT), f.cfg, 0).task_slot;
    }
    std::promise<void> entered, leased, observed, activated;
    auto entered_future = entered.get_future();
    auto leased_future = leased.get_future();
    auto observed_future = observed.get_future();
    auto activated_future = activated.get_future();
    std::atomic<bool> timed_out{false};
    auto wait = [&](std::future<void> &future) {
        if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) timed_out.store(true);
    };
    f.orch.set_test_hook([&](OrchestratorTestPoint point) {
        switch (point) {
        case OrchestratorTestPoint::RUN_CLOSE_BUILDER_RELEASED:
            entered.set_value();
            wait(leased_future);
            break;
        case OrchestratorTestPoint::RUN_ACTIVATION_LEASE_ACQUIRED:
            leased.set_value();
            wait(observed_future);
            break;
        case OrchestratorTestPoint::RUN_CLOSE_PHASE_OBSERVED:
            observed.set_value();
            wait(activated_future);
            break;
        case OrchestratorTestPoint::RUN_ACTIVATION_PUBLISHED:
            activated.set_value();
            break;
        default:
            break;
        }
    });
    auto close = std::async(std::launch::async, [&] {
        f.orch.close_run_submission(second);
    });
    wait(entered_future);
    f.S(first.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(f.orch.on_consumed(first.task_slot));
    close.get();
    f.orch.set_test_hook({});
    EXPECT_FALSE(timed_out.load());
    EXPECT_TRUE(f.orch.run_done(f.run_id));
    if (with_task) {
        EXPECT_FALSE(f.orch.run_done(second));
        f.S(second_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
        EXPECT_TRUE(f.orch.on_consumed(second_slot));
    }
    EXPECT_TRUE(f.orch.wait_run_for(second, 0.01));
}

TEST_F(OrchestratorFixture, ClosingEmptySuccessorCannotOverwriteActivation) {
    check_close_activation_race(*this, false);
}

TEST_F(OrchestratorFixture, ClosingSuccessorPreservesActivationAndTaskFence) {
    check_close_activation_race(*this, true);
}

TEST_F(OrchestratorFixture, PhysicalEndDoesNotRetireAnOpenSubmissionOrDeliverItsResult) {
    auto first = orch.submit_next_level(C(180), TaskArgs{}, cfg, 0);
    orch.mark_task_ended(first.task_slot, 0);
    EXPECT_TRUE(orch.can_dispatch_run(run_id));
    EXPECT_FALSE(orch.run_done(run_id));
    orch.close_run_submission(run_id);
    EXPECT_FALSE(orch.can_dispatch_run(run_id));
    EXPECT_FALSE(orch.run_done(run_id));
    RunId successor = orch.begin_run();
    orch.close_run_submission(successor);
    S(first.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(first.task_slot));
    EXPECT_NO_THROW(orch.wait_run(run_id));
    orch.release_run(run_id);
    orch.release_run(successor);
}

TEST_F(OrchestratorFixture, PhysicalGroupCreditRequiresEachDistinctMember) {
    auto group = orch.submit_next_level_group(C(184), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1});
    orch.close_run_submission(run_id);
    RunId successor = orch.begin_run();
    auto next = orch.submit_next_level(C(185), TaskArgs{}, cfg, 0);
    orch.close_run_submission(successor);
    orch.mark_task_ended(group.task_slot, 0);
    orch.mark_task_ended(group.task_slot, 0);
    orch.mark_task_ended(group.task_slot, 2);  // Not a member of this group.
    EXPECT_FALSE(orch.can_dispatch_run(successor));
    orch.mark_task_ended(group.task_slot, 1);
    EXPECT_TRUE(orch.can_dispatch_run(successor));
    EXPECT_FALSE(orch.run_done(run_id));
    S(group.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(group.task_slot));
    S(next.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(orch.on_consumed(next.task_slot));
    orch.release_run(run_id);
    orch.release_run(successor);
}

TEST_F(OrchestratorFixture, ConsumingSkippedGroupMembersReturnsOnlyTheirOutstandingPhysicalCredit) {
    auto failed = orch.submit_next_level_group(C(188), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1});
    auto live = orch.submit_next_level_group(C(189), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1});
    orch.close_run_submission(run_id);
    orch.mark_task_ended(live.task_slot, 1);
    orch.mark_task_ended(failed.task_slot, 0);
    // Member 1 never launched. Consumption accounts for its missing END.
    orch.report_task_error(failed.task_slot, "member failed");
    S(failed.task_slot).state.store(TaskState::FAILED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(failed.task_slot));
    orch.mark_task_ended(failed.task_slot, 0);
    orch.mark_task_ended(failed.task_slot, 1);
    orch.mark_task_ended(live.task_slot, 1);
    EXPECT_EQ(orch.active_run_id(), run_id);

    orch.mark_task_ended(live.task_slot, 0);
    EXPECT_EQ(orch.active_run_id(), INVALID_RUN_ID);
    EXPECT_FALSE(orch.run_done(run_id));
    S(live.task_slot).state.store(TaskState::COMPLETED, std::memory_order_release);
    ASSERT_TRUE(orch.on_consumed(live.task_slot));
    EXPECT_THROW(orch.wait_run(run_id), std::runtime_error);
    orch.release_run(run_id);
}

TEST_F(OrchestratorFixture, AnAlreadyEndedSuccessorRetiresWhenItsSlowPredecessorEnds) {
    auto first = orch.submit_next_level_group(C(186), {TaskArgs{}, TaskArgs{}}, cfg, {0, 1});
    orch.close_run_submission(run_id);
    RunId second = orch.begin_run();
    auto next = orch.submit_next_level(C(187), TaskArgs{}, cfg, 0);
    orch.close_run_submission(second);
    // Worker0 finishes A then B, while A's worker1 member is still live.
    orch.mark_task_ended(first.task_slot, 0);
    orch.mark_task_ended(next.task_slot, 0);
    EXPECT_FALSE(orch.can_dispatch_run(second));
    orch.mark_task_ended(first.task_slot, 1);
    EXPECT_FALSE(orch.can_dispatch_run(second)) << "already-ended B must not keep an execution lease after promotion";
    EXPECT_FALSE(orch.run_done(second)) << "physical retirement must not fabricate semantic delivery";
    for (TaskSlot slot : {first.task_slot, next.task_slot}) {
        S(slot).state.store(TaskState::COMPLETED, std::memory_order_release);
        EXPECT_TRUE(orch.on_consumed(slot));
    }
    orch.release_run(run_id);
    orch.release_run(second);
}

TEST(DirectedSubReadyQueues, EnumeratesOnlyPendingTargetsAcrossRuns) {
    DirectedSubReadyQueues queues;
    EXPECT_TRUE(queues.pending_worker_ids().empty());
    queues.push_single(1, 5, 10);
    queues.push_single(1, 6, 11);
    queues.push_single(2, 5, 12);
    EXPECT_EQ(queues.pending_worker_ids(), (std::vector<int32_t>{1, 2}));
    TaskSlot slot;
    ASSERT_TRUE(queues.try_front_single(1, 5, slot));
    EXPECT_EQ(slot, 10);
    EXPECT_FALSE(queues.pop_single_if_front(1, 5, 11));
    EXPECT_TRUE(queues.pop_single_if_front(1, 5, slot));
    queues.erase_run(5);
    EXPECT_EQ(queues.pending_worker_ids(), (std::vector<int32_t>{1}));
    ASSERT_TRUE(queues.try_front_single(1, std::nullopt, slot));
    EXPECT_EQ(slot, 11);
    EXPECT_TRUE(queues.pop_single_if_front(1, std::nullopt, slot));
    EXPECT_TRUE(queues.pending_worker_ids().empty());
}
