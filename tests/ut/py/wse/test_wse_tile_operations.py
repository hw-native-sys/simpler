# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Numerical results and bounds checks for WSE per-PE Tile operations."""

import subprocess

import pytest

from simpler_setup.kernel_compiler import KernelCompiler

_SOURCE = r"""
#include <wse/tile_ops.h>
#include <cassert>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

void rejects(const std::function<void()> &call) {
    bool caught=false;
    try { call(); } catch (const std::exception &) { caught=true; }
    assert(caught);
}
void numerical() {
    float a[] = {1,2,3,77,4,5,6,88};
    float b[] = {1,2,3,4,5,6};
    float out[12]; for(auto &v:out) v=-111;
    wse::Tile<2,3,wse::Layout::COLUMN_MAJOR> left;
    wse::Tile<3,2> right;
    wse::Tile<2,2,wse::Layout::COLUMN_MAJOR> product;
    wse::TLOAD(left,{a,8,2,3,4,1});
    wse::TLOAD(right,{b,6,3,2,2,1});
    wse::TMATMUL(product,left,right);
    wse::TMATMUL_ACC(product,product,left,right);
    wse::TSTORE({out,12,2,2,6,2},product);
    assert(out[0]==44 && out[2]==56 && out[6]==98 && out[8]==128);
    for(int i:{1,3,4,5,7,9,10,11}) assert(out[i]==-111);
    wse::Tile<2,2> x;
    x.at(0,0)=-3; x.at(0,1)=4; x.at(1,0)=-0.0f; x.at(1,1)=std::numeric_limits<float>::quiet_NaN();
    wse::TRELU(x,x);
    assert(x.at(0,0)==0 && x.at(0,1)==4 && std::signbit(x.at(1,0)) && std::isnan(x.at(1,1)));
    wse::Tile<2,2> m; m.at(0,0)=1;m.at(0,1)=2;m.at(1,0)=3;m.at(1,1)=4;
    wse::TMATMUL(m,m,m);
    assert(m.at(0,0)==7 && m.at(0,1)==10 && m.at(1,0)==15 && m.at(1,1)==22);
}
void fractional() {
    wse::Tile<3,4,wse::Layout::COLUMN_MAJOR> a;
    wse::Tile<4,5> b;
    wse::Tile<3,5> result;
    for(size_t r=0;r<3;++r)for(size_t k=0;k<4;++k)a.at(r,k)=(float(r*4+k)-5.0f)/7.0f;
    for(size_t k=0;k<4;++k)for(size_t c=0;c<5;++c)b.at(k,c)=(float(k*5+c)-11.0f)/9.0f;
    wse::TMATMUL(result,a,b);
    wse::TMATMUL_ACC(result,result,a,b);
    for(size_t r=0;r<3;++r)for(size_t c=0;c<5;++c) {
        double expected=0;
        for(size_t k=0;k<4;++k)expected+=2.0*double(a.at(r,k))*double(b.at(k,c));
        assert(std::abs(double(result.at(r,c))-expected)<2e-5);
    }
}
void ranges() {
    float data[6]{}; wse::Tile<2,3> tile;
    rejects([&]{wse::TLOAD(tile,{data,5,2,3,3,1});});
    rejects([&]{wse::TSTORE({data,6,2,3,std::numeric_limits<size_t>::max(),1},tile);});
    rejects([&]{wse::TLOAD(tile,{nullptr,6,2,3,3,1});});
    rejects([&]{wse::TLOAD(tile,{data,6,1,3,3,1});});
    rejects([&]{wse::TLOAD(tile,{data,6,2,3,0,1});});
    for(float v:data) assert(v==0);
}
int main(int argc,char **argv) {
    assert(argc==2);
    const std::string test=argv[1];
    if(test=="numerical")numerical();
    else if(test=="fractional")fractional();
    else if(test=="ranges")ranges();
    else return 1;
}
"""


@pytest.fixture(scope="module")
def operation_binary(tmp_path_factory):
    directory = tmp_path_factory.mktemp("wse_operations")
    source = directory / "operations.cpp"
    source.write_text(_SOURCE)
    binary = directory / "operations"
    compiler = KernelCompiler("wsesim")
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++23",
            "-O2",
            "-I" + str(compiler.platform_dir / "include"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    return binary


@pytest.mark.parametrize("case", ["numerical", "fractional", "ranges"])
def test_operation_contracts(operation_binary, case):
    subprocess.run([str(operation_binary), case], check=True, timeout=15)


def test_unsupported_tile_shape_has_explicit_diagnostic(tmp_path):
    source = tmp_path / "unsupported.cpp"
    source.write_text("#include <wse/tile_ops.h>\nwse::Tile<33,32> unsupported;\n")
    compiler = KernelCompiler("wsesim")
    result = subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++23",
            "-fsyntax-only",
            "-I" + str(compiler.platform_dir / "include"),
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "temporary WSE tiles require dimensions in [1,32]" in result.stderr
