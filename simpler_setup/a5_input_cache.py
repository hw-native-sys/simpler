# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the A5 HBG Scalar DCache footprint of final, relocated incore instructions."""

from __future__ import annotations

import logging
import os
import re
import struct
import subprocess
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import NamedTuple, Union

_logger = logging.getLogger(__name__)
_ELF_FLAGS = {"aiv": 0x990000, "aic": 0x9A0000}
_CORE_MASK = {"aiv": 2, "aic": 1}
_LINE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8}|[0-9a-f]{16})\s+(\S+)(.*)$", re.MULTILINE)
_MASK = (1 << 64) - 1
# A5 host_build_graph/kernel_args.h, intrinsic.h and TensorData. Descriptor loads
# require min_tensor_count at bind, even when there are no Scalar data accesses.
_MAX_TENSORS = 32
_CONTEXT_SIZES = {48: 8, 49: 48}


class _Unproven(ValueError):
    pass


class _Instruction(NamedTuple):
    name: str
    args: tuple[str, ...]
    width: int


def _disassembly_image(code: bytes, flags: int, vector: bool) -> bytes:
    """BiSheng selects the scalar or micro-vector decoder via ELF mapping symbols."""
    strings = b"\0.text\0.strtab\0.symtab\0" + (b"$k.0\0" if vector else b"$x.0\0")
    symbol = bytes(24) + struct.pack("<IBBHQQ", strings.index(b"$"), 0, 0, 1, 0, 0)
    data = code + strings + symbol
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 1, 0x1029, 1, 0, 0, 64 + len(data), flags, 64, 0, 0, 64, 4, 2
    )
    section = struct.Struct("<IIQQQQIIQQ")
    return b"".join(
        (
            header,
            data,
            bytes(section.size),
            section.pack(1, 1, 6, 0, 64, len(code), 0, 0, 4, 0),
            section.pack(7, 3, 0, 0, 64 + len(code), len(strings), 0, 0, 1, 0),
            section.pack(15, 2, 0, 0, 64 + len(code) + len(strings), len(symbol), 2, 2, 8, 24),
        )
    )


def _time_left(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("A5 input cache analysis budget expired")
    return remaining


def _decode(tool: Path, code: bytes, flags: int, *, deadline: float, vector: bool = False) -> dict[int, _Instruction]:
    result = subprocess.run(
        [str(tool), "-d", "-z", "-"],
        input=_disassembly_image(code, flags, vector),
        capture_output=True,
        timeout=_time_left(deadline),
        check=True,
    )
    instructions = {}
    for match in _LINE.finditer(result.stdout.decode("ascii")):
        _time_left(deadline)
        address, word, op, operands = match.groups()
        pc, width = int(address, 16), len(word) // 2
        if pc + width > len(code) or int.from_bytes(code[pc : pc + width], "little") != int(word, 16):
            raise _Unproven("disassembly differs from executable bytes")
        operands = operands.partition(" <")[0].strip()
        instructions[pc] = _Instruction(op, tuple(operands.split(", ")) if operands else (), width)
    return instructions


def _reg(name: str) -> int:
    if not re.fullmatch(r"X(?:[12]?[0-9]|3[01])", name):
        raise _Unproven(f"expected Scalar GPR, got {name}")
    return int(name[1:])


def _imm(name: str) -> int:
    if not name.startswith("#"):
        raise _Unproven("expected immediate")
    return int(name[1:], 10)


@dataclass(frozen=True)
class _Address:
    kind: str
    slot: int = -1
    offset: int = 0
    scale: int = 0


# An integer is a known immediate, None an unconstrained value. Only a
# tagged PC survives relocation. An immediate that happens to look like a
# code address or a Scalar value equal to a buffer address proves nothing.
_Value = Union[_Address, int, None]
_ARGS = _Address("args")
_STACK = _Address("stack")
_RETURN = _Address("return")
_DYNAMIC_DATA = _Address("dynamic_data")
_LINE_ADDRESS = _Address("line")
_INDIRECT = _Address("loaded_value")
_CTRL = _Address("ctrl")


def _business(value: _Value) -> bool:
    return isinstance(value, _Address) and value.kind in ("data", "dynamic_data")


def _add(left: _Value, right: _Value) -> _Value:
    if _INDIRECT in (left, right):
        return _INDIRECT
    if isinstance(right, int):
        if isinstance(left, int):
            return (left + right) & _MASK
        if isinstance(left, _Address) and left.kind in ("args", "stack", "slot", "context", "data", "start", "pc"):
            offset = left.offset + right
            if -(1 << 31) <= offset <= (1 << 32) - 1:
                return replace(left, offset=offset)
        if left == _LINE_ADDRESS and right % 64 == 0:
            return _LINE_ADDRESS
        if left == _DYNAMIC_DATA:
            return left
        return None
    if isinstance(left, int):
        return _add(right, left)
    if isinstance(left, _Address) and isinstance(right, _Address):
        if left.kind == "start" and right.kind == "data":
            left, right = right, left
        if left.kind == "data" and right.kind == "start" and left.slot == right.slot and left.scale == 0:
            return replace(left, scale=right.scale, offset=left.offset + right.offset)
    # A variable tensor displacement is sufficient for an MTE operand. It
    # cannot justify a cached Scalar load or store.
    if _business(left) and (right is None or isinstance(right, _Address) and right.kind == "slot"):
        return _DYNAMIC_DATA
    if _business(right) and (left is None or isinstance(left, _Address) and left.kind == "slot"):
        return _DYNAMIC_DATA
    return None


def _scaled(value: _Value, factor: int) -> _Value:
    if isinstance(value, int):
        return (value * factor) & _MASK
    if isinstance(value, _Address) and value.kind == "start":
        return replace(value, scale=value.scale * factor, offset=value.offset * factor)
    return _INDIRECT if value == _INDIRECT else None


def _join_value(left: _Value, right: _Value) -> _Value:
    if left == right:
        return left
    if _INDIRECT in (left, right):
        return _INDIRECT
    return _DYNAMIC_DATA if _business(left) and _business(right) else None


@dataclass
class _State:
    regs: list[_Value]
    # Compiler-private 64-bit spills, indexed relative to the entry SP.
    stack: dict[int, _Value]
    wrote_gm: bool = False

    def copy(self):
        return _State(self.regs.copy(), self.stack.copy(), self.wrote_gm)

    def merged(self, other: _State):
        regs = [_join_value(a, b) for a, b in zip(self.regs, other.regs)]
        stack: dict[int, _Value] = {
            k: v for k, a in self.stack.items() if (v := _join_value(a, other.stack.get(k))) is not None
        }
        return _State(regs, stack, self.wrote_gm or other.wrote_gm)


class _Range(NamedTuple):
    slot: int
    scale: int
    offset: int
    size: int


# These micro-vector instructions operate on vector/predicate registers or
# UB. No instruction may leave the verified VF extent, fetch GM through the
# Scalar cache, or modify the calling Scalar register file.
_VECTOR_LOCAL = frozenset(
    """
    SMOV SMOVI VAG_V310 PLT VDUPS VSTI VST VLD VLDI VCVTFF VADD VMUL
    VMULS VADDS VMAX VMIN VSUB VDIV VABS VEXP VSQRT VRSQRT VMAXS
    SNOP SMAX SADD VOR VCI SMEM_BAR PSET
""".split()
)
_SCALAR_CALC = frozenset(
    """
    AND OR XOR NOT NEG MUL MULI DIV REM MIN MAX SHRI SHL SEL INSERT SIGNEXT ZEROEXT
    SBITSET0 SBITSET1 CMPN CONV
""".split()
)
_SIGNAL = frozenset(
    """
    NOP BAR DSB SET_FLAGI WAIT_FLAGI SET_FLAG WAIT_FLAG SET_FLAGI_V WAIT_FLAGI_V SET_FLAG_V WAIT_FLAG_V
    SET_INTRA_BLOCK WAIT_INTRA_BLOCK SET_INTRA_BLOCKI WAIT_INTRA_BLOCKI SET_INTRA_BLOCKI_V WAIT_INTRA_BLOCKI_V
    WAIT_INTRA_BLOCK_V
""".split()
)
_CORE_LOCAL = frozenset(
    """
    LOAD_L1_TO_L0A_2DV2 LOAD_L1_TO_L0B_2DV2 LOAD_L1_TO_L0A_MX_2DV2 LOAD_L1_TO_L0B_MX_2DV2
    MMAD MMAD_MX FIX_L0C_TO_UB MOV_UB_TO_L1 MOV_UB_TO_UB
""".split()
)
_MTE_READ = {
    "MOV_OUT_TO_L1_ALIGN_V2",
    "MOV_OUT_TO_L1_MULTI_ND2NZ",
    "MOV_OUT_TO_L1_MULTI_DN2NZ",
    "MOV_OUT_TO_UB_ALIGN_V2",
}
_MTE_WRITE = {"MOV_UB_TO_OUT_ALIGN_V2", "FIX_L0C_TO_OUT"}
# No writes to PC, stack configuration or memory translation are admissible.
_SPR = frozenset(
    """
    LOOP_SIZE_UBTOOUT LOOP1_STRIDE_UBTOOUT LOOP2_STRIDE_UBTOOUT
    LOOP_SIZE_OUTTOUB LOOP1_STRIDE_OUTTOUB LOOP2_STRIDE_OUTTOUB
    LOOP1_STRIDE_OUTTOL1 LOOP2_STRIDE_OUTTOL1 LOOP_SIZE_OUTTOL1
    ND_PARA MATRIX_FORMAT FMATRIX DEQSCALE FPC MTE2_NZ_PARA PADDING
""".split()
)


class _Verifier:
    def __init__(self, code: bytes, flags: int, tool: Path, deadline: float):
        self.code = code
        self.flags = flags
        self.tool = tool
        self.deadline = deadline
        self.instructions = _decode(tool, code, flags, deadline=deadline)
        self.vector_extents: set[tuple[int, int]] = set()
        self.min_tensors = 0
        self.ranges: set[_Range] = set()

    def vector_function(self, target: _Value, words: int) -> None:
        if not isinstance(target, _Address) or target.kind != "pc" or self.flags != _ELF_FLAGS["aiv"]:
            raise _Unproven("indirect VF target")
        start, size = target.offset, words * 4
        if start < 0 or start % 4 or words < 1 or start + size > len(self.code):
            raise _Unproven("VF extends outside executable")
        if (start, size) in self.vector_extents:
            return
        body = _decode(self.tool, self.code[start : start + size], self.flags, vector=True, deadline=self.deadline)
        for pos in range(0, size, 4):
            _time_left(self.deadline)
            inst = body.get(pos)
            if inst is None or inst.width != 4:
                raise _Unproven("incomplete SIMD disassembly")
            op = inst.name.partition(".")[0]
            if pos == size - 4:
                if inst.name != "SEND":
                    raise _Unproven("VF lacks terminal SEND")
            elif op == "VLOOPV2_V310":
                # Loop body length is encoded in words after the instruction.
                if (
                    len(inst.args) != 4
                    or inst.args[2:] != ("#1", "#1")
                    or not 0 < _imm(inst.args[1]) < (size - pos) // 4 - 1
                ):
                    raise _Unproven("VF loop exits the verified body")
            elif op not in _VECTOR_LOCAL:
                raise _Unproven(f"unsupported SIMD instruction {inst.name}")
        self.vector_extents.add((start, size))

    @staticmethod
    def pointer(state: _State, operand: str) -> _Value:
        if not operand.startswith("[") or not operand.endswith("]"):
            raise _Unproven("expected register-indirect address")
        return state.regs[_reg(operand[1:-1])]

    @staticmethod
    def spill(state: _State, pos: int, width: int, store: bool, value: _Value) -> _Value:
        if store:
            for k in list(state.stack):
                if k < pos + width and pos < k + 8:
                    del state.stack[k]
            if width == 8 and pos % 8 == 0 and value is not None:
                state.stack[pos] = value
        elif width == 8:
            return state.stack.get(pos)
        return None

    def memory(self, addr: _Value, width: int, state: _State, *, store=False, value=None, bypass=False) -> _Value:
        if not isinstance(addr, _Address):
            raise _Unproven("unknown memory address")
        pos = addr.offset
        if addr.kind == "stack" and -32768 <= pos and pos + width <= 0:
            return self.spill(state, pos, width, store, value)
        if state.wrote_gm and addr.kind in ("args", "slot", "context"):
            # A GM store through an alias could have changed a descriptor or
            # an args[] slot. Its previous pointer provenance is no longer valid.
            raise _Unproven("metadata loaded after a possible aliasing GM write")
        if addr.kind == "args" and not store and 0 <= pos and pos + width <= 400:
            slot = pos // 8
            if width == 8 and pos % 8 == 0:
                if slot < _MAX_TENSORS:
                    return _Address("slot", slot)
                if slot in _CONTEXT_SIZES:
                    return _Address("context", slot)
            return None
        if addr.kind == "slot" and not store and 0 <= pos and pos + width <= 96:
            self.min_tensors = max(self.min_tensors, addr.slot + 1)
            if width == 8 and pos == 0:
                return _Address("data", addr.slot)
            if width == 8 and pos == 24:
                return _Address("start", addr.slot, scale=1)
            return None
        if addr.kind == "context" and not store and 0 <= pos and pos + width <= _CONTEXT_SIZES[addr.slot]:
            return None
        if not _business(addr) or (store and not isinstance(value, int) and value != _INDIRECT):
            raise _Unproven("escaped or writable metadata")
        if not bypass:
            if addr.kind != "data" or addr.scale not in (0, 1, 2, 4, 8) or not 0 <= pos <= (1 << 32) - width:
                raise _Unproven("unbounded cached tensor access")
            self.ranges.add(_Range(addr.slot, addr.scale, pos, width))
        state.wrote_gm |= store
        return _INDIRECT

    def step(self, pc: int, ins: _Instruction, state: _State) -> tuple[int, ...]:
        op, _, subtype = ins.name.partition(".")
        a, regs = ins.args, state.regs
        following = pc + ins.width
        if ins.name == "RET" and not a and regs[31] == _RETURN:
            return ()
        if ins.name in ("JUMPI", "JUMPCI") and len(a) == 1:
            target = _imm(a[0])
            return (target,) if op == "JUMPI" else (target, following)
        if ins.name == "VF" and len(a) == 2:
            self.vector_function(regs[_reg(a[0])], _imm(a[1]))
        elif op in ("LD_IO", "ST_IO", "LD", "ST", "LDP", "STP", "LD_DEV", "ST_DEV"):
            self.scalar_memory(op, subtype, a, state)
        elif op == "DCCI":
            operand = regs[_reg(a[0])]
            if a[1:] != ("#0", "#2") or not isinstance(operand, _Address) or operand.kind not in ("data", "line"):
                raise _Unproven("unresolved or unsupported DCCI")
        elif op in _MTE_READ | _MTE_WRITE:
            # The GM operand is the source for MTE2 and the destination for MTE3/FIX.
            if not _business(self.pointer(state, a[1 if op in _MTE_READ else 0])):
                raise _Unproven("unresolved MTE GM operand")
            state.wrote_gm |= op in _MTE_WRITE
        elif op == "PUSH_PB":
            if len(a) != 4 or any(isinstance(regs[_reg(reg)], _Address) for reg in a):
                raise _Unproven("pointer escaped in VF parameters")
        elif op == "MOVEMASK":
            if len(a) != 2 or a[0] not in ("MASK[0]", "MASK[1]"):
                raise _Unproven("unsupported mask register update")
            if isinstance(regs[_reg(a[1])], _Address):
                raise _Unproven("pointer exported to a mask register")
        elif op not in _SIGNAL | _CORE_LOCAL | {"CMP"}:
            self.compute(pc, ins, regs)
        return (following,)

    @staticmethod
    def move(pc: int, a: tuple[str, ...], regs: list[_Value]) -> None:
        if a[0] == "CTRL":
            if regs[_reg(a[1])] != _CTRL:
                raise _Unproven("uncontrolled CTRL update")
        elif a[0] in _SPR:
            if isinstance(regs[_reg(a[1])], _Address):
                raise _Unproven("pointer exported to a special register")
        else:
            src = a[1]
            if src == "PC":
                value = _Address("pc", offset=pc)
            elif src == "CTRL":
                value = _CTRL
            elif src in _SPR or src in ("SUBBLOCKID", "CONDITION_FLAG"):
                value = None
            else:
                value = regs[_reg(src)]
            regs[_reg(a[0])] = value

    def compute(self, pc: int, ins: _Instruction, regs: list[_Value]) -> None:
        op, _, _ = ins.name.partition(".")
        a = ins.args
        if ins.name == "MOVI":
            regs[_reg(a[0])] = _imm(a[1])
        elif ins.name == "MOVK":
            dest, imm, shift = _reg(a[0]), _imm(a[1]), 16 * _imm(a[2])
            old = regs[dest]
            regs[dest] = (old & ~(65535 << shift)) | (imm << shift) if isinstance(old, int) else None
        elif ins.name == "MOV":
            self.move(pc, a, regs)
        elif ins.name in ("ADD.s64", "SUB.s64", "ADDI", "SUBI"):
            rhs = _imm(a[2]) if op.endswith("I") else regs[_reg(a[2])]
            if op.startswith("SUB"):
                rhs = -rhs if isinstance(rhs, int) else None
            regs[_reg(a[0])] = _add(regs[_reg(a[1])], rhs)
        elif ins.name == "SHLI.b64":
            dest, shift = _reg(a[0]), _imm(a[1])
            regs[dest] = _scaled(regs[dest], 1 << shift) if 0 <= shift < 64 else None
        elif ins.name == "NEG.s64":
            old = regs[_reg(a[1])]
            regs[_reg(a[0])] = (-old) & _MASK if isinstance(old, int) else _INDIRECT if old == _INDIRECT else None
        elif ins.name == "AND.b64":
            left, right = regs[_reg(a[1])], regs[_reg(a[2])]
            if (left == _MASK - 63 and isinstance(right, _Address) and right.kind == "data") or (
                right == _MASK - 63 and isinstance(left, _Address) and left.kind == "data"
            ):
                regs[_reg(a[0])] = _LINE_ADDRESS
            elif isinstance(left, int) and isinstance(right, int):
                regs[_reg(a[0])] = left & right
            else:
                regs[_reg(a[0])] = _INDIRECT if _INDIRECT in (left, right) else None
        elif op in ("SBITSET0", "SBITSET1") and regs[_reg(a[0])] == _CTRL:
            if regs[_reg(a[1])] not in (6, 7, 8, 46, 47, 56, 59, 60):
                raise _Unproven("unsupported CTRL mode")
        elif op in _SCALAR_CALC:
            # These instructions have exactly one GPR destination. A value
            # loaded from user GM cannot become a proven pointer via arithmetic.
            inputs = (regs[_reg(x)] for x in a if x.startswith("X"))
            regs[_reg(a[0])] = _INDIRECT if any(x == _INDIRECT for x in inputs) else None
        else:
            raise _Unproven(f"unsupported Scalar instruction {ins.name}")

    def scalar_memory(self, op: str, subtype: str, a: tuple[str, ...], state: _State) -> None:
        width = {"b8": 1, "b16": 2, "b32": 4, "b64": 8}.get(subtype)
        pair, store = op in ("LDP", "STP"), op.startswith("ST")
        count = 2 if pair else 1
        ordinary = op in ("LD", "ST", "LD_IO", "ST_IO")
        if width is None or len(a) != count + 2 + ordinary or ((ordinary or op.endswith("_DEV")) and a[-1] != "#0"):
            raise _Unproven("unsupported Scalar access mode")
        # LD/ST use a GPR index in elements, the IO and pair forms a signed
        # byte displacement. Only the non-updating (#0) form is accepted.
        index = a[count + 1]
        offset = _scaled(state.regs[_reg(index)], width) if op in ("LD", "ST") else _imm(index)
        base = _add(self.pointer(state, a[count]), offset)
        for i in range(count):
            reg = _reg(a[i])
            result = self.memory(
                _add(base, i * width), width, state, store=store, value=state.regs[reg], bypass=op.endswith("_DEV")
            )
            if not store:
                state.regs[reg] = result

    def verify(self) -> tuple[int, list[_Range]]:
        regs: list[_Value] = [None] * 32
        regs[0], regs[30], regs[31] = _ARGS, _STACK, _RETURN
        work = deque([0])
        states = {0: _State(regs, {})}
        while work:
            _time_left(self.deadline)
            pc = work.popleft()
            state = states[pc].copy()
            inst = self.instructions.get(pc)
            if inst is None:
                raise _Unproven("control leaves decoded Scalar code")
            for dest in self.step(pc, inst, state):
                previous = states.get(dest)
                merged = state if previous is None else state.merged(previous)
                if merged != previous:
                    states[dest] = merged
                    work.append(dest)
        return self.min_tensors, _bounded_ranges(self.ranges)


def _bounded_ranges(touches) -> list[_Range]:
    ranges: list[_Range] = []
    for current in sorted(touches):
        if ranges:
            last = ranges[-1]
            if current[:2] == last[:2] and current.offset <= last.offset + last.size:
                end = max(last.offset + last.size, current.offset + current.size)
                ranges[-1] = _Range(last.slot, last.scale, last.offset, end - last.offset)
                continue
        ranges.append(current)
    if len(ranges) > 3 or any(r.size > 65535 for r in ranges):
        raise _Unproven("Scalar footprint exceeds the bounded range budget")
    return ranges


_MovedAddress = Union[tuple[int, int], None]


def _loaded_metadata(
    tensor_count: int, base: _MovedAddress, width: int, displacement: int
) -> tuple[_MovedAddress, int]:
    required_scalars = 0
    value = None
    if base is not None:
        kind, off = base
        off += displacement
        if kind == 0:
            if off < 0 or off + width > 384:
                raise _Unproven("load outside copied argument table")
            if off < 8 * tensor_count:
                if width != 8 or off % 8:
                    raise _Unproven("observing bytes of patched descriptor address")
                value = (1 + off // 8, 0)
            else:
                required_scalars = (off + width + 7) // 8 - tensor_count
        # Only entire pointer-free data fields are modeled. Data base
        # and view start contain the same value in both descriptors.
        elif off not in (0, 24) or width != 8:
            raise _Unproven("unmodeled descriptor field")
    return value, required_scalars


def _relocation_step(ins: _Instruction, regs: list[_MovedAddress], tensor_count: int) -> int:
    op, args = ins.name, ins.args
    required_scalars = 0

    def read(arg: str) -> _MovedAddress:
        if arg.startswith("[") and arg.endswith("]"):
            arg = arg[1:-1]
        return regs[_reg(arg)]

    def write(dst: str, value: _MovedAddress = None) -> None:
        index = _reg(dst)
        if index >= 30:
            raise _Unproven("rewritten frame or return register")
        regs[index] = value

    def invariant(*operands: str) -> None:
        for arg in operands:
            if arg.startswith(("X", "[")) and read(arg) is not None:
                raise _Unproven("identity, partial value or escape of relocated pointer")

    # A MOV may carry the full pointer within GPRs, never into an SPR or
    # the condition flags. Fixed displacement retains its object identity.
    if op == "MOV" and len(args) == 2:
        if not args[0].startswith("X"):
            raise _Unproven("special register write")
        if args[1] in ("SUBBLOCKID", "SYS_VA_BASE"):
            write(args[0])
        else:
            write(args[0], read(args[1]))
    elif op == "MOVI" and len(args) == 2 and args[1].startswith("#"):
        write(args[0])
    elif op in ("ADDI", "SUBI") and len(args) == 3:
        base = read(args[1])
        off = _imm(args[2]) * (1 if op == "ADDI" else -1)
        write(args[0], (base[0], base[1] + off) if base is not None else None)
    elif op.startswith("LD_IO.") and len(args) == 4 and args[3] == "#0":
        width = {"LD_IO.b8": 1, "LD_IO.b16": 2, "LD_IO.b32": 4, "LD_IO.b64": 8}.get(op)
        if width is None:
            raise _Unproven("unknown scalar load width")
        base = read(args[1])
        value, required_scalars = _loaded_metadata(tensor_count, base, width, _imm(args[2]))
        write(args[0], value)
    elif op in ("LD.b32", "LD_DEV.b32", "LD_DEV.b64"):
        invariant(*args[1:])
        write(args[0])
    elif op in ("ST_DEV.b32", "ST_DEV.b64"):
        invariant(*args)
    elif op in ("CMP.EQ.s64", "CMP.NE.s64", "DSB", "NOP"):
        invariant(*args)
    elif op in ("MOVK", "SHLI.b64", "SHRI.u64"):
        invariant(*args)
        write(args[0])
    elif op in (
        "ADD.s64",
        "SUB.s64",
        "MUL.s64",
        "REM.s64",
        "AND.b64",
        "XOR.b64",
        "NEG.s64",
        "SIGNEXT.s32",
        "ZEROEXT.u32",
    ):
        invariant(*args[1:])
        write(args[0])
    else:
        raise _Unproven("unsupported metadata use: " + op)
    return required_scalars


def _relocated_args_proof(insns: dict[int, _Instruction], tensor_count: int, deadline: float) -> int:
    """Prove the moved pointers are used only to read the frozen copies.

    Evaluate both successors independently. Unknown hardware, side effects, indirect
    control and loops fall back. The separate input-cache verifier validates all other
    memory bases for the actual execution family.
    Return the minimum scalar-word span at precisely this descriptor prefix length.
    """
    if not 0 <= tensor_count <= _MAX_TENSORS:
        raise _Unproven("unsupported descriptor prefix")
    work: list[tuple[int, tuple[_MovedAddress, ...]]] = [(0, ((0, 0),) + (None,) * 31)]
    seen = set()
    required_scalars = 0
    returned = False
    while work:
        _time_left(deadline)
        pc, state = work.pop()
        if (pc, state) in seen:
            continue
        seen.add((pc, state))
        if len(seen) > 8192 or pc not in insns:
            raise _Unproven("relocation control or state limit")
        ins = insns[pc]
        op, args = ins.name, ins.args
        if ins.width != 4:
            raise _Unproven("unmodeled instruction width")
        regs = list(state)
        if op == "RET" and not args:
            if regs[0] is not None:
                raise _Unproven("returning a relocated address")
            returned = True
            continue
        if op in ("JUMPI", "JUMPCI") and len(args) == 1:
            dest = _imm(args[0])
            if dest <= pc or dest not in insns:
                raise _Unproven("indirect, invalid or cyclic relocation control")
            work.append((dest, state))
            if op == "JUMPCI":
                work.append((pc + 4, state))
            continue

        required_scalars = max(required_scalars, _relocation_step(ins, regs, tensor_count))
        work.append((pc + 4, tuple(regs)))
    if not returned or required_scalars > 16:
        raise _Unproven("unsupported Scalar signature")
    return required_scalars


def annotate_a5_hbg_text(text: bytes, core_type: str | None = None, *, deadline: float | None = None) -> bytes:
    """Append role-specific cache and optional argument relocation evidence for these bytes.

    A stripped export may have no core kind. Decode it independently under
    both instruction sets. If their combined footprint cannot fit, keep the
    first certified family. The binder checks the certificate against the
    actual AIC/AIV lane before accepting it.
    """
    sdk = os.environ.get("ASCEND_HOME_PATH")
    if not text or len(text) % 4 or not sdk:
        return text
    if core_type is not None and core_type not in _ELF_FLAGS:
        return text

    if deadline is None:
        deadline = monotonic() + 15.0
    decoder = Path(sdk) / "bin" / "llvm-objdump"
    mask, min_tensors = 0, 0
    reloc_families: dict[str, tuple[dict[int, _Instruction], int]] = {}
    ranges: list[_Range] = []
    for family in _ELF_FLAGS if core_type is None else (core_type,):
        try:
            _time_left(deadline)
            verifier = _Verifier(text, _ELF_FLAGS[family], decoder, deadline)
            required, touches = verifier.verify()
            ranges = _bounded_ranges([*ranges, *touches])
        except (TimeoutError, subprocess.TimeoutExpired):
            return text
        except (ValueError, IndexError, OSError, subprocess.SubprocessError) as exc:
            _logger.debug("A5 %s HBG input cache proof unavailable: %s", family, exc)
            continue
        min_tensors = max(required, min_tensors)
        mask |= _CORE_MASK[family]
        if not touches:
            reloc_families[family] = (verifier.instructions, required)
    if not mask:
        return text
    return _pack_input_proof(text, mask, min_tensors, ranges, reloc_families, deadline)


def _pack_input_proof(
    text: bytes,
    mask: int,
    min_tensors: int,
    ranges: list[_Range],
    reloc_families: dict[str, tuple[dict[int, _Instruction], int]],
    deadline: float,
) -> bytes:
    prefix = struct.pack("<4sBBBB", b"HCP1", 2 if ranges else 1, len(ranges), min_tensors, mask)
    records = b"".join(struct.pack("<BBHI", r.slot, r.scale, r.size, r.offset) for r in ranges).ljust(24, b"\0")
    digest = 0xCBF29CE484222325
    for offset in range(0, len(text), 65536):
        if monotonic() >= deadline:
            return text
        for byte in text[offset : offset + 65536]:
            digest = ((digest ^ byte) * 0x100000001B3) & _MASK

    def packed(header: bytes, payload: bytes) -> bytes:
        value = digest
        for byte in header + payload:
            value = ((value ^ byte) * 0x100000001B3) & _MASK
        return text + header + struct.pack("<Q", value) + payload

    legacy = packed(prefix, records)
    if ranges:
        return legacy
    reloc_mask = 0
    signature = bytearray(24)
    for family, (decoded, num_tensors) in reloc_families.items():
        try:
            required = _relocated_args_proof(decoded, num_tensors, deadline)
        except (TimeoutError, subprocess.TimeoutExpired):
            return legacy
        except (ValueError, IndexError):
            continue
        offset = 2 * (_CORE_MASK[family] - 1)
        signature[offset : offset + 2] = (num_tensors, required)
        reloc_mask |= _CORE_MASK[family]
    if not reloc_mask:
        return legacy
    header = struct.pack("<4sBBBB", b"HCP2", 1, 0, min_tensors, mask | (reloc_mask << 2))
    return packed(header, bytes(signature))
