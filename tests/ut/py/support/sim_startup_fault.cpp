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
#include <cstdlib>
#include <cstring>
#include <new>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <unistd.h>

namespace {
// Substituted by the test before compilation; no production configuration.
constexpr const char *trigger = "@THREAD@";
constexpr bool fail_creation = false;
constexpr int skip_bindings = 0;
std::atomic<int> matching_bindings{0};
std::atomic<bool> triggered{false};
std::atomic<bool> reject_next_create{false};
pthread_t target_creator{};
thread_local pthread_t creator{};
struct Start {
    void *(*entry)(void *);
    void *arg;
    pthread_t parent;
};
void *start(void *arg) {
    auto *payload = static_cast<Start *>(arg);
    const Start saved = *payload;
    delete payload;
    creator = saved.parent;
    return saved.entry(saved.arg);
}
using Set = decltype(&pthread_setspecific);
using Create = decltype(&pthread_create);

int fault_setspecific(Set real, pthread_key_t key, const void *value) {
    char name[16]{};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    if (std::strcmp(name, trigger) == 0 && matching_bindings.fetch_add(1) >= skip_bindings &&
        !triggered.exchange(true)) {
        // A peer can abort a group before this process reaches the selected thread.
        // Let the test disarm all children before retrying the same submission.
        const char *armed = std::getenv("SIM_STARTUP_FAULT_MARKER");
        if (armed && access(armed, F_OK) != 0) return real(key, value);
        if (!fail_creation) {
            const char message[] = "SIM_STARTUP_BIND_ENOMEM\n";
            (void)write(2, message, sizeof(message) - 1);
            return ENOMEM;
        }
        // Only the launch parent may consume the failure; unrelated background
        // threads can create workers while the parent waits for this binding.
        target_creator = creator;
        reject_next_create.store(true);
    }
    return real(key, value);
}

int fault_create(Create real, pthread_t *thread, const pthread_attr_t *attr, void *(*entry)(void *), void *arg) {
    if (reject_next_create.load() && pthread_equal(pthread_self(), target_creator) &&
        reject_next_create.exchange(false)) {
        // A nonempty marker allows one child to create its next worker before the other fails.
        // A peer can cancel the launch after this process armed creation but
        // before it attempted the next worker thread. The test removes the marker
        // once that failed submission has drained: a pending arm must then
        // pass through, not turn the disarm's ENOENT into another fault.
        bool armed = true;
        if (const char *marker = std::getenv("SIM_STARTUP_FAULT_MARKER")) {
            const int fd = open(marker, O_RDWR);
            if (fd < 0) {
                if (errno != ENOENT) return errno;
                armed = false;
            } else {
                if (flock(fd, LOCK_EX) == 0 && lseek(fd, 0, SEEK_END) > 0) {
                    const int rc = real(thread, attr, entry, arg);
                    if (rc == 0) (void)ftruncate(fd, 0);
                    close(fd);
                    return rc;
                }
                close(fd);
            }
        }
        if (armed) {
            const char message[] = "SIM_STARTUP_CREATE_EAGAIN\n";
            (void)write(2, message, sizeof(message) - 1);
            return EAGAIN;
        }
    }
    auto *payload = new (std::nothrow) Start{entry, arg, pthread_self()};
    if (payload == nullptr) return ENOMEM;
    const int rc = real(thread, attr, start, payload);
    if (rc != 0) delete payload;
    return rc;
}

#ifdef __APPLE__
int interposed_set(pthread_key_t key, const void *value) { return fault_setspecific(pthread_setspecific, key, value); }
int interposed_create(pthread_t *thread, const pthread_attr_t *attr, void *(*entry)(void *), void *arg) {
    return fault_create(pthread_create, thread, attr, entry, arg);
}
// dyld binds calls from the interposing image to the original libSystem functions.
__attribute__((used, section("__DATA,__interpose,interposing"))) const struct {
    const void *replacement;
    const void *original;
} interpositions[] = {
    {reinterpret_cast<const void *>(interposed_set), reinterpret_cast<const void *>(pthread_setspecific)},
    {reinterpret_cast<const void *>(interposed_create), reinterpret_cast<const void *>(pthread_create)}
};
#endif
}  // namespace

#ifndef __APPLE__
extern "C" int pthread_setspecific(pthread_key_t key, const void *value) noexcept {
    static auto real = reinterpret_cast<Set>(dlsym(RTLD_NEXT, "pthread_setspecific"));
    return fault_setspecific(real, key, value);
}
extern "C" int
pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*entry)(void *), void *arg) noexcept {
    static auto real = reinterpret_cast<Create>(dlsym(RTLD_NEXT, "pthread_create"));
    return fault_create(real, thread, attr, entry, arg);
}
#endif
