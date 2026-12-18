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
#include <sys/mman.h>
#include <unistd.h>
#include <dlfcn.h>
#include <cerrno>
#include <cstdio>
#include <cstring>

extern "C" void *mmap(void *address, size_t bytes, int protection, int flags, int fd, off_t offset) noexcept {
    using Map = void *(*)(void *, size_t, int, int, int, off_t);
    static auto real_map = reinterpret_cast<Map>(dlsym(RTLD_NEXT, "mmap"));
    if (fd >= 0 && (flags & MAP_SHARED) && protection == PROT_READ && offset == 12288) {
        char link[64], path[4096];
        const int n = snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        const auto size = n > 0 ? readlink(link, path, sizeof(path) - 1) : -1;
        if (size >= 3 && !memcmp(path + size - 3, "/gm", 3)) {
            const char message[] = "injected second GM grant mmap failure\n";
            (void)write(STDERR_FILENO, message, sizeof(message) - 1);
            errno = ENOMEM;
            return MAP_FAILED;
        }
    }
    return real_map(address, bytes, protection, flags, fd, offset);
}
