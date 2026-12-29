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
#define _GNU_SOURCE
#include <dlfcn.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

static atomic_int entered_fd = -1;
static int release_fd;

void gate_calendar_completion_read(int entered, int release) {
    release_fd = release;
    atomic_store(&entered_fd, entered);
}

// The sample contains one 64-byte header followed by 128-byte timing rows.
int rtMemcpyAsync(void *dst, size_t capacity, const void *src, size_t bytes, int kind, void *stream) {
    int fd = -1;
    char token = 0;
    if (kind == 2 && bytes > 64 && (bytes - 64) % 128 == 0 && capacity == bytes) {
        fd = atomic_exchange(&entered_fd, -1);
        if (fd >= 0) {
            struct pollfd gate = {release_fd, POLLIN, 0};
            if (write(fd, "E", 1) != 1 || poll(&gate, 1, 60000) != 1 || read(release_fd, &token, 1) != 1) return -1;
        }
    }
    typedef int (*copy_fn)(void *, size_t, const void *, size_t, int, void *);
    void *provider = dlopen("libruntime.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!provider) abort();
    copy_fn copy = (copy_fn)dlsym(provider, "rtMemcpyAsync");
    if (!copy) abort();
    int rc = token == 'F' ? -7778 : copy(dst, capacity, src, bytes, kind, stream);
    if (fd >= 0 && write(fd, &rc, sizeof(rc)) != sizeof(rc)) abort();
    dlclose(provider);
    return rc;
}
