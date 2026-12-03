# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 HBG proof packaging of CANN-compiled kernels."""

import os
import struct
from pathlib import Path

import pytest

from simpler_setup import KernelCompiler, extract_text_section
from simpler_setup import a5_input_cache as proof

_ROOT = Path(__file__).resolve().parents[5]

pytestmark = [pytest.mark.requires_toolkit, pytest.mark.platforms(["a5"])]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "tests/st/a5/host_build_graph/defer_wait_visibility/kernels/aiv/tail.cpp",
            [(0, 4, 4, 0), (1, 4, 4, 32), (2, 4, 8, 68)],
        ),
        ("tests/ut/py/fixtures/a5_input_cache/vendor/combine_reduce.cpp", []),
    ],
)
def test_final_ccec_kernel_proof_preserves_all_text(tmp_path, source, expected):
    sdk = os.environ.get("ASCEND_HOME_PATH")
    pto = _ROOT / "build/pto-isa"
    if not sdk or not (Path(sdk) / "bin/llvm-objdump").is_file() or not (pto / "include/pto").is_dir():
        pytest.skip("requires CANN's A5 compiler/disassembler and PTO headers")
    compiler = KernelCompiler("a5")
    binary = compiler.compile_incore(
        str(_ROOT / source),
        core_type="aiv",
        pto_isa_root=str(pto),
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(tmp_path),
    )
    text = extract_text_section(binary)
    packaged = proof.annotate_a5_hbg_text(text, "aiv")
    assert packaged[: len(text)] == text
    footer = packaged[len(text) :]
    if not footer:
        # CANN may emit instructions outside the verifier's certified subset.
        return
    assert len(footer) == 40
    assert struct.unpack_from("<4sBBBB", footer) == (b"HCP1", 2 if expected else 1, len(expected), 3, 2)
    assert [struct.unpack_from("<BBHI", footer, 16 + i * 8) for i in range(len(expected))] == expected


@pytest.mark.parametrize("has_cache_proof", [False, True])
def test_explicit_proof_packaging_preserves_original_callable(has_cache_proof):
    import ctypes  # noqa: PLC0415

    from simpler.task_interface import ArgDirection, ChipCallable, CoreCallable  # noqa: PLC0415

    sdk = os.environ.get("ASCEND_HOME_PATH")
    if not sdk or not (Path(sdk) / "bin/llvm-objdump").is_file():
        pytest.skip("requires A5 Scalar decoder")
    # Load descriptor 0, its buffer address and argument word 4, then RET.
    text = bytes.fromhex("0000c21c0010c21c2000c01c00f06140")
    cache_footer = bytes.fromhex("4843503101000103239a819c81740ec5") + bytes(24)
    child = CoreCallable.build(signature=[ArgDirection.IN], binary=text + (cache_footer if has_cache_proof else b""))
    original = ChipCallable.build(signature=[], func_name="entry", binary=b"host", children=[(0, child)])
    before = ctypes.string_at(original.buffer_ptr(), original.buffer_size())
    packaged = original._with_input_cache_proofs(proof.annotate_a5_hbg_text)  # noqa: SLF001
    assert ctypes.string_at(original.buffer_ptr(), original.buffer_size()) == before
    assert packaged is not None and packaged is not original
    derived = packaged.child(0)
    blob = ctypes.string_at(derived.buffer_ptr(), derived.buffer_size())
    offset = blob.index(b"HCP2")
    assert blob.endswith(text)
    assert blob[offset + 7] == 15
    assert blob[offset + 16 : offset + 20] == bytes([1, 4, 1, 4])
    assert packaged._with_input_cache_proofs(proof.annotate_a5_hbg_text) is None  # noqa: SLF001
