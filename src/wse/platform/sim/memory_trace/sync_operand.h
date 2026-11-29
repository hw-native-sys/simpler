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

#include "dr_api.h"
#include <cstdint>

// Keep the address and source operands from before the instruction. Destinations are
// sampled only after retirement; reading the addressed word again can observe another PE.
enum class WordOp {
    NONE,
    LOAD,
    STORE,
    LOAD_EXCLUSIVE,
    STORE_EXCLUSIVE,
    CAS,
    ADD,
    CLEAR,
    XOR,
    SET,
    SMAX,
    SMIN,
    UMAX,
    UMIN,
    SWAP
};
struct WordAccess {
    WordOp op{};
    uintptr_t address{};
    uint64_t begin{}, operand{}, expected{};
    app_pc pc{};
    uint width{};
    reg_id_t result{DR_REG_NULL};
    bool sync{}, acquire{}, release{};
};
inline uint64_t word_mask(uint width) { return width == 8 ? UINT64_MAX : (uint64_t{1} << (8 * width)) - 1; }
inline reg_id_t word_register(uint encoded) {
    return encoded == 31 ? DR_REG_XZR : static_cast<reg_id_t>(DR_REG_X0 + encoded);
}
inline uint64_t word_value(reg_id_t reg, dr_mcontext_t &regs, uint width) {
    if (reg == DR_REG_XZR || reg == DR_REG_WZR) return 0;
    return reg_get_value(reg, &regs) & word_mask(width);
}
inline bool returns_value(reg_id_t reg) { return reg != DR_REG_NULL && reg != DR_REG_XZR && reg != DR_REG_WZR; }
inline WordOp atomic_operation(instr_t *inst, uint32_t bits) {
    // Arm A64 scalar LSE atomic-memory operations: opc[2:0], or the SWP encoding.
    if ((bits & 0x3f200c00U) == 0x38200000U) {
        constexpr WordOp ops[] = {WordOp::ADD,  WordOp::CLEAR, WordOp::XOR,  WordOp::SET, WordOp::SMAX,
                                  WordOp::SMIN, WordOp::UMAX,  WordOp::UMIN, WordOp::SWAP};
        const auto opc = (bits >> 12) & 15;
        if (opc < sizeof(ops) / sizeof(ops[0])) return ops[opc];
    }
    if ((bits & 0x3fa07c00U) == 0x08a07c00U) return WordOp::CAS;
    if (!(bits & (1u << 21))) {
        if (instr_is_exclusive_load(inst)) return WordOp::LOAD_EXCLUSIVE;
        if (instr_is_exclusive_store(inst)) return WordOp::STORE_EXCLUSIVE;
    }
    return WordOp::NONE;
}
inline WordAccess atomic_word(WordOp op, uint32_t bits, dr_mcontext_t &regs) {
    WordAccess a{};
    a.op = op;
    a.width = 1U << (bits >> 30);
    const auto base = (bits >> 5) & 31;
    a.address = reg_get_value(base == 31 ? DR_REG_XSP : word_register(base), &regs);
    const auto rs = word_register((bits >> 16) & 31), rt = word_register(bits & 31);
    if (op == WordOp::CAS) {
        a.result = rs;
        a.expected = word_value(rs, regs, a.width);
        a.operand = word_value(rt, regs, a.width);
        a.acquire = bits & (1u << 22);
        a.release = bits & (1u << 15);
    } else if (op == WordOp::LOAD_EXCLUSIVE || op == WordOp::STORE_EXCLUSIVE) {
        a.result = op == WordOp::LOAD_EXCLUSIVE ? rt : rs;
        a.operand = word_value(rt, regs, a.width);
        a.acquire = op == WordOp::LOAD_EXCLUSIVE && (bits & (1u << 15));
        a.release = op == WordOp::STORE_EXCLUSIVE && (bits & (1u << 15));
    } else {
        a.result = rt;
        a.operand = word_value(rs, regs, a.width);
        a.acquire = returns_value(rt) && (bits & (1u << 23));
        a.release = bits & (1u << 22);
    }
    return a;
}
inline uint64_t rmw_result(const WordAccess &a, uint64_t old) {
    const auto operand = a.operand, sign = uint64_t{1} << (a.width * 8 - 1);
    switch (a.op) {
    case WordOp::ADD:
        return (old + operand) & word_mask(a.width);
    case WordOp::CLEAR:
        return old & ~operand;
    case WordOp::XOR:
        return old ^ operand;
    case WordOp::SET:
        return old | operand;
    case WordOp::SMAX:
        return (old ^ sign) > (operand ^ sign) ? old : operand;
    case WordOp::SMIN:
        return (old ^ sign) < (operand ^ sign) ? old : operand;
    case WordOp::UMAX:
        return old > operand ? old : operand;
    case WordOp::UMIN:
        return old < operand ? old : operand;
    default:
        return operand;
    }
}
