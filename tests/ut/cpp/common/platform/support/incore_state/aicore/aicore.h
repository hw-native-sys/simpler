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

#include <cstdint>

#define __aicore__

void set_atomic_none();
uint64_t get_ctrl();
void set_ctrl(uint64_t value);
void set_st_atomic_cfg(uint64_t value);
void set_mask_norm();
void set_vector_mask(uint64_t high, uint64_t low);
void set_loop_size_ubtoout(uint64_t value);
void set_loop_size_outtoub(uint64_t value);
void set_loop_size_outtol1(uint64_t value);
void set_l1_3d_size(uint64_t value);
void set_padding(uint64_t value);
