# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""C++17 runtime and C++23 simulator kernels share counter words across DSOs."""

import os
import shlex
import subprocess

from simpler_setup.kernel_compiler import KernelCompiler

_LIBRARY = r"""
#include <cstdint>
extern "C" void signal_word(uint64_t *words) {
    words[1]=77;
    __atomic_store_n(words, uint64_t{1}, __ATOMIC_RELEASE);
}
extern "C" bool poll_word(uint64_t *words) {
    return __atomic_load_n(words, __ATOMIC_ACQUIRE) >= 1;
}
"""

_MAIN = r"""
#include <cstdint>
#include <dlfcn.h>
#include <cassert>
#include <thread>

template<class T> T symbol(void *lib, const char *name) {
    auto value=dlsym(lib,name); assert(value); return reinterpret_cast<T>(value);
}
int main(int argc,char **argv) {
    assert(argc==3);
    void *libs[]={dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),dlopen(argv[2],RTLD_NOW|RTLD_LOCAL)};
    assert(libs[0] && libs[1]);
    for(int producer=0;producer<2;++producer) {
        alignas(8) uint64_t words[2]{};
        auto signal=symbol<void(*)(uint64_t*)>(libs[producer],"signal_word");
        auto poll=symbol<bool(*)(uint64_t*)>(libs[1-producer],"poll_word");
        std::thread reader([&]{while(!poll(words)) {} assert(words[1]==77);});
        signal(words); reader.join();
    }
    assert(dlclose(libs[0])==0 && dlclose(libs[1])==0);
}
"""


def test_host_cpp17_and_kernel_cpp23_share_counter_words(tmp_path):
    wse = KernelCompiler("wsesim")
    host = shlex.split(os.environ.get("CXX", "g++"))
    kernel = [wse.gxx15.cxx_path]
    common = ["-O2", "-pthread", "-I" + str(wse.platform_dir / "include")]
    source = tmp_path / "kernel.cpp"
    source.write_text(_LIBRARY)
    libraries = []
    for index, (compiler, standard) in enumerate(((host, "c++17"), (kernel, "c++23"))):
        library = tmp_path / f"kernel-{index}.so"
        subprocess.run(
            [*compiler, "-std=" + standard, *common, "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
            timeout=90,
        )
        libraries.append(str(library))
    source = tmp_path / "main.cpp"
    source.write_text(_MAIN)
    binary = tmp_path / "main"
    subprocess.run([*host, "-std=c++17", *common, str(source), "-ldl", "-o", str(binary)], check=True, timeout=90)
    subprocess.run([str(binary), *libraries], check=True, timeout=30)


def test_wse_default_load_checks_support_apple_linker(monkeypatch):
    compiler = KernelCompiler("wsesim")
    monkeypatch.setattr(compiler, "_sanitizers", "")
    monkeypatch.setattr("sys.platform", "darwin")
    flags = compiler._sim_incore_compile_flags("")
    assert not any("--wrap=" in flag for flag in flags)
    assert "--param=asan-kernel-mem-intrinsic-prefix=1" in flags


def test_wse_tsan_checks_cover_ranges_and_atomic_loads(monkeypatch):
    compiler = KernelCompiler("wsesim")
    monkeypatch.setattr(compiler, "_sanitizers", "thread")
    monkeypatch.setattr("sys.platform", "linux")
    flags = compiler._sim_incore_compile_flags("")
    assert "-Wl,--wrap=__tsan_read_range" in flags
    for bits in (8, 16, 32, 64, 128):
        assert f"-Wl,--wrap=__tsan_atomic{bits}_load" in flags
