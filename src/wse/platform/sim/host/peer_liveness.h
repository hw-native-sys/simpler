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

#include <cerrno>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <poll.h>
#include <sys/syscall.h>
#endif

namespace wse {
inline bool process_exited(pid_t pid) noexcept {
    if (pid == getpid()) return false;
#if defined(__linux__) && defined(SYS_pidfd_open)
    // An unreaped child still answers kill(pid, 0), but its pidfd is readable at exit.
    const int fd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
    if (fd >= 0) {
        pollfd peer{fd, POLLIN, 0};
        const bool exited = poll(&peer, 1, 0) > 0 && (peer.revents & (POLLIN | POLLHUP));
        close(fd);
        return exited;
    }
#endif
    siginfo_t info{};
    if (waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == pid) return true;
    return kill(pid, 0) == -1 && errno == ESRCH;
}
}  // namespace wse
