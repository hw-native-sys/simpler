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

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <csignal>
#include <condition_variable>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#include <sys/wait.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "common/strace.h"
#include "host_log.h"

using simpler::log::LogLevel;

extern "C" void
simpler_host_log_set_queue_hooks_for_test(void (*after_claim)(size_t, const void *), void (*before_gap_wait)());
extern "C" void simpler_host_log_set_span_encode_hook_for_test(void (*before_encode)());

namespace {

std::mutex g_gap_mutex;
std::condition_variable g_gap_cv;
bool g_first_claimed = false;
bool g_release_first = false;
bool g_hold_writer = false;
std::thread::id g_writer;
std::atomic<size_t> g_encodes{0};

void pause_first_queue_claim(size_t position, const void *) {
    if (position != 0) return;
    std::unique_lock<std::mutex> lock(g_gap_mutex);
    g_first_claimed = true;
    g_gap_cv.notify_all();
    g_gap_cv.wait(lock, [] {
        return g_release_first;
    });
}

void observe_writer_gap_wait() {
    std::unique_lock lock(g_gap_mutex);
    if (g_writer != std::thread::id{}) return;
    g_writer = std::this_thread::get_id();
    g_gap_cv.notify_all();
    g_gap_cv.wait(lock, [] {
        return !g_hold_writer;
    });
}

void observe_span_encode() {
    EXPECT_EQ(std::this_thread::get_id(), g_writer);
    ++g_encodes;
}

// A missing first slot keeps all subsequent records queued until submit returns.
template <typename Submit>
std::string while_writer_waits_for_gap(Submit submit, bool hold_writer = false) {
    HostLogger &logger = HostLogger::get_instance();
    EXPECT_TRUE(logger.prepare_to_fork());
    logger.set_level(LogLevel::TIMING);
    g_first_claimed = false;
    g_release_first = false;
    g_hold_writer = hold_writer;
    g_writer = {};
    g_encodes = 0;
    simpler_host_log_set_queue_hooks_for_test(pause_first_queue_claim, observe_writer_gap_wait);
    testing::internal::CaptureStderr();
    std::thread first([&logger] {
        logger.log(LogLevel::ERROR, "producer", "first-reserved");
    });
    {
        std::unique_lock<std::mutex> lock(g_gap_mutex);
        g_gap_cv.wait(lock, [] {
            return g_first_claimed;
        });
    }
    logger.log(LogLevel::ERROR, "producer", "second-published");
    {
        std::unique_lock<std::mutex> lock(g_gap_mutex);
        g_gap_cv.wait(lock, [] {
            return g_writer != std::thread::id{};
        });
    }
    simpler_host_log_set_span_encode_hook_for_test(observe_span_encode);
    submit();
    EXPECT_EQ(g_encodes.load(), 0u);
    {
        std::scoped_lock lock(g_gap_mutex);
        g_release_first = true;
    }
    g_gap_cv.notify_all();
    first.join();
    if (hold_writer) {
        std::scoped_lock lock(g_gap_mutex);
        g_hold_writer = false;
        g_gap_cv.notify_all();
    }
    EXPECT_TRUE(logger.flush());
    EXPECT_TRUE(logger.prepare_to_fork());
    simpler_host_log_set_queue_hooks_for_test(nullptr, nullptr);
    simpler_host_log_set_span_encode_hook_for_test(nullptr);
    return testing::internal::GetCapturedStderr();
}

}  // namespace

TEST(HostLogNonblockingTest, DeferredWriterPreservesInitializationRecordsAndDropCount) {
    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR, /*defer_writer=*/true);

    const uint64_t before = logger.dropped_records();
    testing::internal::CaptureStderr();
    logger.log(LogLevel::ERROR, "initialization", "before-writer");
    const std::string captured = testing::internal::GetCapturedStderr();
    EXPECT_NE(captured.find("][ERROR] initialization: before-writer\n"), std::string::npos);
    EXPECT_EQ(logger.dropped_records(), before);

    const int saved_stderr = dup(STDERR_FILENO);
    ASSERT_GE(saved_stderr, 0);
    ASSERT_EQ(close(STDERR_FILENO), 0);
    logger.log(LogLevel::ERROR, "initialization", "failed-before-writer");
    ASSERT_GE(dup2(saved_stderr, STDERR_FILENO), 0);
    close(saved_stderr);
    ASSERT_EQ(logger.dropped_records(), before + 1);

    // The first writer start records this process PID. It is not a fork-child
    // transition and must not erase failures observed during initialization.
    ASSERT_TRUE(logger.start_writer());
    EXPECT_EQ(logger.dropped_records(), before + 1);
    EXPECT_TRUE(logger.prepare_to_fork());
}

// A total without a breakdown cannot tell "the queue is too small" from "the
// destination is broken", and those want opposite fixes. Pin that each drop lands
// in exactly one bucket and that the buckets sum to the total.
TEST(HostLogNonblockingTest, OutputFailureIsAttributedToTheOutputBucket) {
    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR, /*defer_writer=*/true);

    const uint64_t before_total = logger.dropped_records();
    const uint64_t before_output = logger.dropped_records(SIMPLER_HOST_LOG_DROP_OUTPUT_FAILED);
    const uint64_t before_queue = logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL);
    const uint64_t before_claim = logger.dropped_records(SIMPLER_HOST_LOG_DROP_CLAIM_EXHAUSTED);

    // Closing stderr is the portable way to make the final write(2) fail; there
    // is no bound directory here, so stderr is the destination.
    const int saved_stderr = dup(STDERR_FILENO);
    ASSERT_GE(saved_stderr, 0);
    ASSERT_EQ(close(STDERR_FILENO), 0);
    logger.log(LogLevel::ERROR, "attribution", "unwritable");
    ASSERT_GE(dup2(saved_stderr, STDERR_FILENO), 0);
    close(saved_stderr);

    EXPECT_EQ(logger.dropped_records(), before_total + 1);
    EXPECT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_OUTPUT_FAILED), before_output + 1);
    EXPECT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL), before_queue);
    EXPECT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_CLAIM_EXHAUSTED), before_claim);

    uint64_t summed = 0;
    for (int reason = 0; reason < SIMPLER_HOST_LOG_DROP_REASON_COUNT; ++reason) {
        summed += logger.dropped_records(static_cast<SimplerHostLogDropReason>(reason));
    }
    EXPECT_EQ(summed, logger.dropped_records()) << "the breakdown must account for every drop";

    ASSERT_TRUE(logger.start_writer());
    EXPECT_TRUE(logger.prepare_to_fork());
}

// The counters die with the process, so a reader holding only the log has to be
// told in the log. prepare_to_fork() is the boundary every path that stops
// logging passes through, and it reports a growth rather than a running total.
TEST(HostLogNonblockingTest, QuiesceWritesTheLossBreakdownIntoTheLog) {
    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR, /*defer_writer=*/true);

    const int saved_stderr = dup(STDERR_FILENO);
    ASSERT_GE(saved_stderr, 0);
    ASSERT_EQ(close(STDERR_FILENO), 0);
    logger.log(LogLevel::ERROR, "loss_summary", "lost-one");
    ASSERT_GE(dup2(saved_stderr, STDERR_FILENO), 0);
    close(saved_stderr);

    ASSERT_TRUE(logger.start_writer());
    testing::internal::CaptureStderr();
    ASSERT_TRUE(logger.prepare_to_fork());
    const std::string first = testing::internal::GetCapturedStderr();
    EXPECT_NE(first.find("[HOSTLOG_DROPS] v=1 "), std::string::npos) << first;
    EXPECT_NE(first.find("output_failed="), std::string::npos) << first;

    // Nothing new was dropped, so a second quiesce must stay silent rather than
    // restating the same losses at every boundary.
    ASSERT_TRUE(logger.start_writer());
    testing::internal::CaptureStderr();
    ASSERT_TRUE(logger.prepare_to_fork());
    const std::string second = testing::internal::GetCapturedStderr();
    EXPECT_EQ(second.find("[HOSTLOG_DROPS]"), std::string::npos) << second;
}

// Quiescing a live writer re-enters the same no-sink window a process starts in,
// so the synchronous fallback has to be usable on the way out of it. A process
// that initializes a second hierarchical Worker after a first one would
// otherwise lose every record of that second initialization: the stop flag the
// quiesce raises rejects both the queue and the fallback.
TEST(HostLogNonblockingTest, QuiescingALiveWriterKeepsTheSynchronousFallback) {
    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR, /*defer_writer=*/true);
    ASSERT_TRUE(logger.start_writer());
    logger.log(LogLevel::ERROR, "first_worker", "owned-writer-record");
    ASSERT_TRUE(logger.flush());

    const uint64_t before = logger.dropped_records();
    ASSERT_TRUE(logger.prepare_to_fork());

    testing::internal::CaptureStderr();
    logger.log(LogLevel::ERROR, "second_worker", "after-quiesce-record");
    const std::string captured = testing::internal::GetCapturedStderr();

    EXPECT_NE(captured.find("][ERROR] second_worker: after-quiesce-record\n"), std::string::npos);
    EXPECT_EQ(logger.dropped_records(), before);

    ASSERT_TRUE(logger.start_writer());
    EXPECT_TRUE(logger.prepare_to_fork());
}

TEST(HostLogNonblockingTest, WriterSleepsWhenAdjacentProducersPublishOutOfOrder) {
    const auto captured = while_writer_waits_for_gap([] {});
    EXPECT_LT(captured.find("first-reserved"), captured.find("second-published"));
    EXPECT_NE(captured.find("second-published"), std::string::npos);
}

TEST(HostLogNonblockingTest, WriterDrainsBatchPublishedBehindMissingHead) {
    auto &logger = HostLogger::get_instance();
    const auto drops = logger.dropped_records();
    const auto captured = while_writer_waits_for_gap(
        [&] {
            for (int i = 0; i < 8; ++i)
                logger.log(LogLevel::ERROR, "producer", "batch-entry-%d", i);
            EXPECT_EQ(logger.pending_records(), 9u);
        },
        /*hold_writer=*/true
    );
    EXPECT_EQ(logger.pending_records(), 0u);
    EXPECT_EQ(logger.dropped_records(), drops);
    auto last = captured.find("second-published");
    ASSERT_NE(last, std::string::npos);
    for (int i = 0; i < 8; ++i) {
        const auto token = "batch-entry-" + std::to_string(i);
        const auto pos = captured.find(token);
        ASSERT_NE(pos, std::string::npos);
        EXPECT_GT(pos, last);
        EXPECT_EQ(captured.rfind(token), pos);
        last = pos;
    }
}

TEST(HostLogNonblockingTest, WriterEncodesSpansAfterProducerExitAndConsumerUnload) {
    auto &owner = HostLogger::get_instance();
    void *handle = dlopen(TEST_STRACE_CONSUMER_PATH, RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(handle, nullptr) << dlerror();
    auto bind = reinterpret_cast<int (*)(SimplerHostLogState *)>(dlsym(handle, "test_strace_bind"));
    auto touch = reinterpret_cast<bool (*)()>(dlsym(handle, "test_strace_touch"));
    ASSERT_NE(bind, nullptr);
    ASSERT_NE(touch, nullptr);
    ASSERT_EQ(bind(owner.state()), 0);

    std::string prefix;
    const auto captured = while_writer_waits_for_gap([&] {
        std::thread producer([&] {
            std::ostringstream expected;
            expected << "[T0x" << std::hex << reinterpret_cast<uintptr_t>(pthread_self()) << std::dec
                     << "][TIMING] emit_host_span: [STRACE] v=1 pid=" << getpid() << " tid=";
#if defined(__linux__) && defined(SYS_gettid)
            expected << syscall(SYS_gettid);
#else
            expected << getpid();
#endif
            prefix = expected.str();
            STRACE_CONTEXT(7, 0x1234, 2);
            char name[] = "chip.run validate";
            char attrs[] = "result=a\nb";
            STRACE_HOST_SPAN_AT_A(name, 100, 25, 2, attrs);
            name[0] = 'x';
            attrs[0] = 'x';
            EXPECT_TRUE(touch());
            STRACE("restored");
        });
        producer.join();
        EXPECT_EQ(dlclose(handle), 0);
        EXPECT_EQ(owner.pending_records(), 4u);  // The second text record and all three spans.
    });

    EXPECT_EQ(g_encodes.load(), 3u);
    const auto first =
        captured.find(prefix + " inv=7 hid=1234 depth=2 name=chip.run%20validate ts=100 dur=25 result=a%0Ab");
    const auto second = captured.find(prefix + " inv=71 hid=53 depth=2 name=unloaded_consumer ");
    const auto third = captured.find(prefix + " inv=7 hid=1234 depth=2 name=restored ");
    EXPECT_LT(first, second) << captured;
    EXPECT_LT(second, third) << captured;
    EXPECT_NE(third, std::string::npos) << captured;
}

TEST(HostLogNonblockingTest, QueueFullDropsSpanWithoutEncodingOrSynchronousFallback) {
    auto &logger = HostLogger::get_instance();
    const auto captured = while_writer_waits_for_gap([&] {
        const auto initial = logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL);
        for (size_t i = 0; i < 10000 && logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL) == initial; ++i)
            logger.log(LogLevel::ERROR, "producer", "fill");
        ASSERT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL), initial + 1);
        const auto before = logger.dropped_records();
        const auto pending = logger.pending_records();
        const SimplerHostSpan rejected{1, 0, 0, 0, 100, 25, "rejected", nullptr};
        unified_log_host_span(&rejected);
        EXPECT_EQ(logger.dropped_records(), before + 1);
        EXPECT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_QUEUE_FULL), initial + 2);
        EXPECT_EQ(logger.pending_records(), pending);
    });
    EXPECT_EQ(g_encodes.load(), 0u);
    EXPECT_EQ(captured.find("[STRACE]"), std::string::npos);
}

TEST(HostLogNonblockingTest, WriterCountsEncodingFailureAndContinues) {
    auto &logger = HostLogger::get_instance();
    ASSERT_TRUE(logger.prepare_to_fork());
    logger.set_level(LogLevel::TIMING);
    const auto drops = logger.dropped_records();
    const auto failures = logger.dropped_records(SIMPLER_HOST_LOG_DROP_OUTPUT_FAILED);
    testing::internal::CaptureStderr();
    simpler_host_log_set_span_encode_hook_for_test([] {
        simpler_host_log_set_span_encode_hook_for_test(nullptr);
        throw std::bad_alloc();
    });
    SimplerHostSpan span{1, 0, 0, 0, 100, 25, "first_span", nullptr};
    unified_log_host_span(&span);
    span.name = "second_span";
    unified_log_host_span(&span);
    EXPECT_TRUE(logger.flush());
    simpler_host_log_set_span_encode_hook_for_test(nullptr);
    const auto text = testing::internal::GetCapturedStderr();
    EXPECT_EQ(logger.pending_records(), 0u);
    EXPECT_EQ(logger.dropped_records(), drops + 1);
    EXPECT_EQ(logger.dropped_records(SIMPLER_HOST_LOG_DROP_OUTPUT_FAILED), failures + 1);
    EXPECT_EQ(text.find("first_span"), std::string::npos);
    EXPECT_NE(text.find("name=second_span "), std::string::npos);
}

TEST(HostLogNonblockingTest, FullStderrPipeDoesNotStallProducer) {
    int stderr_pipe[2];
    ASSERT_EQ(pipe(stderr_pipe), 0);
#ifdef F_SETPIPE_SZ
    ASSERT_GE(fcntl(stderr_pipe[0], F_SETPIPE_SZ, 4096), 0);
#endif

    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        close(stderr_pipe[0]);
        if (dup2(stderr_pipe[1], STDERR_FILENO) < 0) _exit(10);
        close(stderr_pipe[1]);

        alarm(2);
        HostLogger::get_instance().set_level(LogLevel::ERROR);
        const std::string payload(400, 'x');
        for (int i = 0; i < 10000; ++i) {
            HostLogger::get_instance().log(LogLevel::ERROR, "producer", "record=%d %s", i, payload.c_str());
        }
        if (HostLogger::get_instance().dropped_records() == 0) _exit(11);
        // A blocked writer cannot be joined, so a later hierarchical startup
        // must fail boundedly instead of proceeding to fork with it alive.
        _exit(HostLogger::get_instance().prepare_to_fork(10) ? 12 : 0);
    }

    close(stderr_pipe[1]);
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    close(stderr_pipe[0]);

    ASSERT_TRUE(WIFEXITED(status)) << "producer stalled on stderr (wait status " << status << ")";
    EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(HostLogNonblockingTest, HardWriteFailureIncrementsDropCounter) {
    int stderr_pipe[2];
    ASSERT_EQ(pipe(stderr_pipe), 0);
    close(stderr_pipe[0]);

    const int saved_stderr = dup(STDERR_FILENO);
    ASSERT_GE(saved_stderr, 0);
    auto previous_sigpipe = std::signal(SIGPIPE, SIG_IGN);
    ASSERT_NE(previous_sigpipe, SIG_ERR);
    ASSERT_GE(dup2(stderr_pipe[1], STDERR_FILENO), 0);
    close(stderr_pipe[1]);

    HostLogger::get_instance().set_level(LogLevel::ERROR);
    const uint64_t before = HostLogger::get_instance().dropped_records();
    HostLogger::get_instance().log(LogLevel::ERROR, "producer", "write-must-fail");
    EXPECT_TRUE(HostLogger::get_instance().flush());

    ASSERT_GE(dup2(saved_stderr, STDERR_FILENO), 0);
    close(saved_stderr);
    std::signal(SIGPIPE, previous_sigpipe);
    EXPECT_EQ(HostLogger::get_instance().dropped_records(), before + 1);
}

#if defined(__linux__)
TEST(HostLogNonblockingTest, HelperForkPreservesLoggingAndExcludesQueueWhenSupported) {
    HostLogger &logger = HostLogger::get_instance();
    ASSERT_TRUE(logger.prepare_to_fork());
    logger.set_level(LogLevel::TIMING);
    ASSERT_TRUE(logger.start_writer());

    static const void *claimed = nullptr;
    claimed = nullptr;
    simpler_host_log_set_queue_hooks_for_test(
        [](size_t, const void *slot) {
            claimed = slot;
        },
        nullptr
    );
    logger.log(LogLevel::ERROR, "producer", "before-helper");
    simpler_host_log_set_queue_hooks_for_test(nullptr, nullptr);
    ASSERT_NE(claimed, nullptr);
    ASSERT_TRUE(logger.flush());

    const auto page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    // Probe a separate mapping to leave the logger's own page policy intact.
    void *probe = mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(probe, MAP_FAILED);
    const bool can_exclude = madvise(probe, page_size, MADV_DONTFORK) == 0;
    ASSERT_EQ(munmap(probe, page_size), 0);

    const auto address = reinterpret_cast<uintptr_t>(claimed);
    void *page = reinterpret_cast<void *>(address - address % page_size);
    unsigned char resident = 0;
    ASSERT_EQ(mincore(page, page_size, &resident), 0);
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        const auto before = logger.dropped_records(SIMPLER_HOST_LOG_DROP_NOT_ADMITTED);
        const SimplerHostSpan span{1, 0, 0, 0, 10, 2, "inherited", nullptr};
        unified_log_host_span(&span);
        if (logger.dropped_records(SIMPLER_HOST_LOG_DROP_NOT_ADMITTED) != before + 1) _exit(2);
        if (!can_exclude) _exit(0);
        const long rc = syscall(SYS_mincore, page, page_size, &resident);
        _exit(rc == -1 && errno == ENOMEM ? 0 : 1);
    }
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    const auto dropped = logger.dropped_records();
    logger.log(LogLevel::ERROR, "producer", "after-helper");
    EXPECT_TRUE(logger.prepare_to_fork());
    EXPECT_EQ(logger.dropped_records(), dropped);
}
#endif

TEST(HostLogNonblockingTest, ExistingWriterIsJoinedBeforeALaterFork) {
    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR);
    logger.log(LogLevel::ERROR, "producer", "before-second-worker");
    ASSERT_TRUE(logger.prepare_to_fork());

    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        logger.set_level(LogLevel::NUL);
        _exit(logger.flush() ? 0 : 12);
    }

    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    // The parent can install a fresh writer after the fork boundary.
    EXPECT_TRUE(logger.start_writer());
    EXPECT_TRUE(logger.prepare_to_fork());
}

TEST(HostLogNonblockingTest, ConcurrentProducersCanBeQuiescedSafely) {
    const int saved_stderr = dup(STDERR_FILENO);
    ASSERT_GE(saved_stderr, 0);
    const int null_fd = open("/dev/null", O_WRONLY);
    ASSERT_GE(null_fd, 0);
    ASSERT_GE(dup2(null_fd, STDERR_FILENO), 0);
    close(null_fd);

    HostLogger &logger = HostLogger::get_instance();
    logger.set_level(LogLevel::ERROR);
    std::atomic<bool> running{true};
    std::vector<std::thread> producers;
    for (int index = 0; index < 4; ++index) {
        producers.emplace_back([&logger, &running, index] {
            uint64_t sequence = 0;
            while (running.load(std::memory_order_acquire)) {
                logger.log(LogLevel::ERROR, "producer", "thread=%d sequence=%lu", index, sequence++);
            }
        });
    }

    for (int iteration = 0; iteration < 20; ++iteration) {
        ASSERT_TRUE(logger.prepare_to_fork(1000));
        ASSERT_TRUE(logger.start_writer());
    }
    running.store(false, std::memory_order_release);
    for (std::thread &producer : producers)
        producer.join();
    EXPECT_TRUE(logger.prepare_to_fork(1000));

    ASSERT_GE(dup2(saved_stderr, STDERR_FILENO), 0);
    close(saved_stderr);
}
