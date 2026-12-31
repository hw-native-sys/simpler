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

#include "sram_storage.h"
#include "hardware_defaults.h"
#include <cassert>
#include <csignal>
#include <filesystem>
#include <fcntl.h>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
template <class F>
void refused(F fn) {
    bool failure = false;
    try {
        fn();
    } catch (const std::exception &) {
        failure = true;
    }
    assert(failure);
}
template <class F>
void faulted(F fn) {
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        rlimit limit{0, 0};
        setrlimit(RLIMIT_CORE, &limit);
        fn();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV);
}
template <class F>
void source_hidden(F fn, uint32_t source) {
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        rlimit limit{0, 0};
        setrlimit(RLIMIT_CORE, &limit);
        _exit(fn() == source ? 1 : 0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert((WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV) || (WIFEXITED(status) && WEXITSTATUS(status) == 0));
}
int main(int argc, char **argv) {
    rlimit limit{0, 0};
    assert(setrlimit(RLIMIT_CORE, &limit) == 0);
    assert(argc == 2);
    const std::vector<int32_t> ids{3, 0, 4};
    wse::SramStorage source({argv[1], ids, 0}), target({argv[1], ids, 4});
    source.bind_group_memory(0);
    source.initialize(0);
    target.bind_group_memory(4);
    target.initialize(4);
    assert(source.global_memory_windows().size() == 1 && target.global_memory_windows().size() == 1);
    if (!wse::DEFAULT_GLOBAL_MEMORY_BYTES) {
        assert(!source.window(wse::GLOBAL_MEMORY).bytes && !target.window(wse::GLOBAL_MEMORY).bytes);
        refused([&] {
            target.import_gm(1, 0, 0, 4096);
        });
        return 0;
    }
    const auto home = source.window(wse::GLOBAL_MEMORY);
    assert(home.base != target.window(wse::GLOBAL_MEMORY).base);
    auto *data = reinterpret_cast<uint32_t *>(home.base + 4096);
    *data = 42;
    refused([&] {
        target.check_application(home.base + 4096, 4);
    });
    refused([&] {
        target.import_gm(1, 0, 1, 4096);
    });
    refused([&] {
        target.import_gm(1, 0, 4096, 64);
    });
    refused([&] {
        target.import_gm(1, 8, 4096, 4096);
    });
    refused([&] {
        target.import_gm(1, 0, 16384, 4096);
    });
    const auto capacity_before = target.committed_bytes();
    const auto view = target.import_gm(1, 0, 4096, 4096);
    assert(view.bytes == 4096);
    assert(target.committed_bytes() == capacity_before);
    assert(*reinterpret_cast<uint32_t *>(view.base) == 42);
    assert(*data == 42);
    target.check_application(view.base, 4);
    refused([&] {
        target.check_application(view.base, 4, true);
    });
    faulted([&] {
        *reinterpret_cast<volatile uint32_t *>(view.base) = 99;
    });
    assert(*data == 42);
    *data = 71;
    assert(*reinterpret_cast<volatile uint32_t *>(view.base) == 71);
    assert(target.import_gm(1, 0, 4096, 4096).base == view.base);
    refused([&] {
        target.import_gm(1, 0, 8192, 4096);
    });
    const auto windows = target.global_memory_windows();
    const auto alias = windows.back();
    assert(
        alias.mapping_id == 1 && alias.domain_id == 0 && alias.source_byte_origin == 4096 && alias.read_only == 1 &&
        alias.file_offset == 4096
    );
    target.unmap_gm(1);
    target.unmap_gm(1);
    refused([&] {
        target.check_application(view.base, 4);
    });
    source_hidden(
        [&] {
            return *reinterpret_cast<volatile uint32_t *>(view.base);
        },
        71
    );
    assert(*data == 71);
    source.check_application(home.base + 4096, 4, true);
    const auto inherited = target.import_gm(19, 0, 4096, 4096);
    // Reattach after fork: no inherited foreign mappings remain visible without a grant.
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        wse::SramStorage isolated({argv[1], ids, 4});
        isolated.bind_group_memory(4);
        isolated.initialize(4);
        assert(isolated.global_memory_windows().size() == 1);
        source_hidden(
            [&] {
                return *reinterpret_cast<volatile uint32_t *>(inherited.base);
            },
            71
        );
        source_hidden(
            [&] {
                return *reinterpret_cast<volatile uint32_t *>(home.base + 4096);
            },
            71
        );
        const auto grant = isolated.import_gm(9, 0, 4096, 4096);
        assert(*reinterpret_cast<volatile uint32_t *>(grant.base) == 71);
        source_hidden(
            [&] {
                return *reinterpret_cast<volatile uint32_t *>(home.base + 4096);
            },
            71
        );
        isolated.unmap_gm(9);
        source_hidden(
            [&] {
                return *reinterpret_cast<volatile uint32_t *>(grant.base);
            },
            71
        );
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(*data == 71);
    target.check_application(inherited.base, 4);
    target.unmap_gm(19);
    const auto backing = std::filesystem::path(argv[1]) / "gm";
    const auto saved = std::filesystem::path(argv[1]) / "gm.saved";
    const auto bytes = std::filesystem::file_size(backing);
    std::filesystem::rename(backing, saved);
    const int replacement = open(backing.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(replacement >= 0);
    assert(ftruncate(replacement, bytes) == 0);
    assert(close(replacement) == 0);
    refused([&] {
        target.import_gm(29, 0, 4096, 4096);
    });
    assert(*data == 71);
    std::filesystem::remove(backing);
    std::filesystem::rename(saved, backing);
    const auto restored = target.import_gm(29, 0, 4096, 4096);
    assert(*reinterpret_cast<volatile uint32_t *>(restored.base) == 71);
    target.unmap_gm(29);
}
