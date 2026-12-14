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
#include <stdint.h>
namespace index120 {
struct Top {
    int32_t *id;
    float *score;
    unsigned cap, length = 0;
    static bool worse(float a, int32_t ia, float b, int32_t ib) { return a < b || (a == b && ia > ib); }
    void swap(unsigned a, unsigned b) {
        auto i = id[a];
        id[a] = id[b];
        id[b] = i;
        auto v = score[a];
        score[a] = score[b];
        score[b] = v;
    }
    // The source emits position order when fewer than cap values exist.
    // At the threshold it emits strictly higher keys before equal keys. QLI
    // does not promise a descending score sort at its device interface.
    bool less_at(unsigned i, unsigned j, bool emission, float threshold) const {
        if (!emission) return worse(score[i], id[i], score[j], id[j]);
        const bool tie_i = length == cap && score[i] == threshold;
        const bool tie_j = length == cap && score[j] == threshold;
        return tie_i != tie_j ? tie_i : id[i] > id[j];
    }
    void down(unsigned size, unsigned i = 0, bool emission = false, float threshold = 0) {
        while (2 * i + 1 < size) {
            unsigned j = 2 * i + 1;
            if (j + 1 < size && less_at(j + 1, j, emission, threshold)) ++j;
            if (!less_at(j, i, emission, threshold)) break;
            swap(i, j);
            i = j;
        }
    }
    void add(int32_t pos, float v) {
        if (length == cap) {
            if (!worse(score[0], id[0], v, pos)) return;
            score[0] = v;
            id[0] = pos;
            down(cap);
            return;
        }
        unsigned i = length++;
        score[i] = v;
        id[i] = pos;
        while (i) {
            unsigned parent = (i - 1) / 2;
            if (!worse(score[i], id[i], score[parent], id[parent])) break;
            swap(i, parent);
            i = parent;
        }
    }
    void finish() {
        const float threshold = length ? score[0] : 0;
        for (unsigned i = length / 2; i > 0; --i)
            down(length, i - 1, true, threshold);
        for (unsigned n = length; n > 1; --n) {
            swap(0, n - 1);
            down(n - 1, 0, true, threshold);
        }
        for (unsigned n = length; n < cap; ++n)
            id[n] = -1;
    }
};
}  // namespace index120
