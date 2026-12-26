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

#include <gtest/gtest.h>

#include <set>

// Exercise the producer set before any downstream transitive WAIT reduction.
template <typename Tensor, typename Submit>
void check_parallel_group_dependencies(const Tensor &base, Submit submit) {
    const auto group = base.with_parallel_group(7);
    const auto next = base.with_parallel_group(8);
    EXPECT_EQ(base.parallel_group, 0u);
    EXPECT_EQ(group.parallel_group, 7u);
    EXPECT_EQ(group.buffer.addr, base.buffer.addr);

    auto check = [&](int id, const Tensor &tensor, TensorArgType type, std::set<int> expected) {
        SCOPED_TRACE(id);
        TensorRef ref;
        ref = &tensor;
        DepInputs inputs{1, &ref, &type, 0, nullptr};
        std::set<int> actual;
        submit(id, inputs, [&](TaskId producer, auto...) {
            actual.insert(producer.local_id());
            return true;
        });
        EXPECT_EQ(actual, expected);
    };

    check(0, base, TensorArgType::INOUT, {});
    check(1, group, TensorArgType::INOUT, {0});
    check(2, group, TensorArgType::INOUT, {0});
    check(3, base, TensorArgType::INPUT, {0, 1, 2});
    check(4, group, TensorArgType::INPUT, {0, 1, 2});
    check(5, next, TensorArgType::INOUT, {0, 1, 2});
    check(6, next, TensorArgType::INOUT, {0, 1, 2});
    check(7, base, TensorArgType::INOUT, {0, 1, 2, 5, 6});
    check(8, base, TensorArgType::INOUT, {7});
    check(9, base, TensorArgType::INPUT, {8});
    check(10, group, TensorArgType::OUTPUT_EXISTING, {});
    check(11, group, TensorArgType::INOUT, {8, 10});
}

template <typename Map, typename Tensor>
void check_parallel_group_recycling(Map &tmap, const Tensor &base, const Tensor &collision, const Tensor &other) {
    using Id = decltype(base.owner_task_id);
    const auto bucket = tmap.hash(base.buffer.addr);
    ASSERT_EQ(tmap.hash(collision.buffer.addr), bucket);
    ASSERT_NE(tmap.hash(other.buffer.addr), bucket);

    auto check = [&](uint32_t excluded_group, std::multiset<int> expected) {
        std::multiset<int> actual;
        tmap.lookup(base, excluded_group, [&](auto &entry, auto) {
            actual.insert(entry.producer_task_id.local_id());
            return true;
        });
        EXPECT_EQ(actual, expected);
    };

    tmap.insert(base, Id::make(0, 0));
    tmap.insert(base, Id::make(0, 1), 7);
    tmap.insert(base, Id::make(0, 2), 8);
    tmap.insert(collision, Id::make(1, 3), 7);
    const auto *tail = tmap.buckets[bucket];
    tmap.insert(base, Id::make(0, 4), 7);
    tmap.insert(base, Id::make(0, 5), 7);
    check(7, {0, 2});
    check(8, {0, 1, 4, 5});
    check(0, {0, 1, 2, 4, 5});

    // The colliding writer is the tail of the group shared by writers 4 and 5.
    tmap.cleanup_retired(1, 0, 4);
    tmap.insert(other, Id::make(0, 6));
    ASSERT_EQ(tmap.buckets[tmap.hash(other.buffer.addr)], tail);
    check(7, {0, 2});
    ASSERT_NE(tmap.buckets[bucket], nullptr);
    tmap.remove_entry(*tmap.buckets[bucket]);
    check(7, {0, 2});

    tmap.insert(base, Id::make(0, 7), 7);
    tmap.cleanup_retired(0, 0, 1);
    check(7, {2});
    tmap.insert(base, Id::make(0, 8));
    tmap.insert(base, Id::make(0, 9), 7);
    check(7, {2, 8});
    check(0, {1, 2, 4, 7, 8, 9});
}
