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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#include "host_build_graph/runtime_status.h"

#include "graph_cache.h"
#include "graph_config.h"
#include "graph_execution.h"
#include "graph_image_view.h"
#include "runtime_status/error_names.h"
#include "host_build_graph/runtime_types.h"
#include "task_interface/assert_compat.h"
#include "host_build_graph/task_id.h"

#include "hbg_graph_image_test_support.h"

// A boundary of no tensors opens a Graph like any other. A body that reaches its buffers
// through its Config rather than through arguments passes none. Both ends of the Graph path
// carry the same absence of a lower bound: this admission, and the layout in
// graph_layout_image that decides whether the recording may be published --
// HbgGraphRecordingBoundsTest.ABoundaryOfNoTensorsRecordsAndPublishes drives that one.
TEST(GraphCache, AcceptsABoundaryWithNoTensor) {
    GraphTaskArgs scalars_only;
    scalars_only.add_scalar(uint32_t{17});

    EXPECT_TRUE(rt_graph_args_cacheable(scalars_only));

    // And one carrying nothing at all: there is no third thing a boundary holds, so an
    // empty one is the same submission with both counts at zero.
    GraphTaskArgs empty;

    EXPECT_TRUE(rt_graph_args_cacheable(empty));
}

// The structural refusal left. A boundary past the fixed cap is refused through the error
// the Arg recorded: GraphTaskArgs is an Arg of GRAPH_MAX_TENSOR_ARGS slots, so add_input
// past the cap sets the error and leaves the count at the cap rather than exceeding it --
// the count test in rt_graph_args_cacheable is the backstop behind that, not the live path.
TEST(GraphCache, RejectsABoundaryBeyondTheTensorCap) {
    std::array<uint8_t, 64> buffer{};
    const simpler::hbg::Tensor tensor = make_test_boundary(reinterpret_cast<uint64_t>(buffer.data()));

    GraphTaskArgs args;
    for (int32_t i = 0; i <= GRAPH_MAX_TENSOR_ARGS; ++i) {
        args.add_input(tensor);
    }

    ASSERT_TRUE(args.has_error());
    EXPECT_FALSE(rt_graph_args_cacheable(args));
}

TEST(GraphCache, AcceptsBoundaryScalars) {
    std::array<uint8_t, 64> boundary{};
    const simpler::hbg::Tensor tensor = make_test_boundary(reinterpret_cast<uint64_t>(boundary.data()));

    GraphTaskArgs args;
    args.add_input(tensor);
    args.add_scalar(uint32_t{17});

    EXPECT_TRUE(rt_graph_args_cacheable(args));
}

// A Config whose single field reaches its hash, so two values of it are two keys.
struct VariantConfig : simpler::hbg::ConfigBase {
    explicit VariantConfig(int v) :
        variant(v) {}

    int variant;

    uint64_t hash() const { return simpler::hbg::config_hash(variant); }
    bool operator==(const VariantConfig &other) const { return variant == other.variant; }
};

TEST(GraphCache, ConfigValuesSelectDifferentGraphs) {
    constexpr uint64_t GRAPH_ID = 0x1234;

    EXPECT_NE(
        rt_graph_make_key(GRAPH_ID, VariantConfig{0}.hash()), rt_graph_make_key(GRAPH_ID, VariantConfig{1}.hash())
    );
    EXPECT_EQ(
        rt_graph_make_key(GRAPH_ID, VariantConfig{0}.hash()), rt_graph_make_key(GRAPH_ID, VariantConfig{0}.hash())
    );
}

// Submitting no Config and submitting a DefaultConfig are the same submission, so they must
// land on one key rather than on two that happen to agree today.
TEST(GraphCache, NoConfigAndADefaultConfigShareOneKey) {
    constexpr uint64_t GRAPH_ID = 0x1234;

    EXPECT_EQ(
        rt_graph_make_key(GRAPH_ID, simpler::hbg::DefaultConfig{}.hash()),
        rt_graph_make_key(GRAPH_ID, simpler::hbg::DefaultConfig{}.hash())
    );
    // A Config that carries values is a different Graph even at the same id.
    EXPECT_NE(
        rt_graph_make_key(GRAPH_ID, simpler::hbg::DefaultConfig{}.hash()),
        rt_graph_make_key(GRAPH_ID, VariantConfig{0}.hash())
    );
}

// The comparison a key collision is settled by. It runs where the Config's own type is
// known, so it is an ordinary operator== rather than a virtual call.
TEST(GraphCache, ConfigComparesByValue) {
    EXPECT_TRUE(VariantConfig{0} == VariantConfig{0});
    EXPECT_FALSE(VariantConfig{0} == VariantConfig{1});
    EXPECT_TRUE(simpler::hbg::DefaultConfig{} == simpler::hbg::DefaultConfig{});
}

// What the retained Config is recovered through: a base pointer, so one table holds every
// Config type, and a cast that fails on any other type -- which is how a collision between
// two different Config types is caught rather than compared field by field.
TEST(GraphCache, RetainedConfigRecoversItsOwnTypeAndRefusesAnother) {
    const std::unique_ptr<simpler::hbg::ConfigBase> retained = std::make_unique<VariantConfig>(7);

    const auto *same_type = dynamic_cast<const VariantConfig *>(retained.get());
    ASSERT_NE(same_type, nullptr);
    EXPECT_TRUE(*same_type == VariantConfig{7});
    EXPECT_FALSE(*same_type == VariantConfig{8});

    EXPECT_EQ(dynamic_cast<const simpler::hbg::DefaultConfig *>(retained.get()), nullptr);
}

// The three requirements the submit path enforces, checked here so a Config that fails one
// is a compile error at a named line rather than wherever it is first submitted.
static_assert(std::is_base_of_v<simpler::hbg::ConfigBase, VariantConfig>);
static_assert(simpler::hbg::has_config_hash_v<VariantConfig>);
static_assert(simpler::hbg::has_config_equality_v<VariantConfig>);
static_assert(simpler::hbg::has_config_hash_v<simpler::hbg::DefaultConfig>);
static_assert(simpler::hbg::has_config_equality_v<simpler::hbg::DefaultConfig>);

// ConfigBase itself provides neither, which is what makes the traits above a real check
// rather than something every derived type satisfies for free.
static_assert(!simpler::hbg::has_config_hash_v<simpler::hbg::ConfigBase>);
static_assert(!simpler::hbg::has_config_equality_v<simpler::hbg::ConfigBase>);

// A second Config type, so a collision between two *different* types can be exercised.
// Its field is a different type from VariantConfig's on purpose: the two must still be
// told apart by what they are, not by what they hold.
struct ThresholdConfig : simpler::hbg::ConfigBase {
    explicit ThresholdConfig(bool e) :
        enabled(e) {}

    bool enabled;

    uint64_t hash() const { return simpler::hbg::config_hash(enabled); }
    bool operator==(const ThresholdConfig &other) const { return enabled == other.enabled; }
};

// The registry is a process-wide table, so each case starts and leaves it empty rather
// than inheriting whatever an earlier one retained.
class GraphConfigRegistryTest : public ::testing::Test {
protected:
    void SetUp() override { simpler::hbg::config_registry().clear(); }
    void TearDown() override { simpler::hbg::config_registry().clear(); }
};

// Deliberately weak hashes exercise collisions without relying on chance.
struct CollidingConfig : simpler::hbg::ConfigBase {
    explicit CollidingConfig(int v) :
        value(v) {}
    int value;
    uint64_t hash() const { return 0; }
    bool operator==(const CollidingConfig &other) const { return value == other.value; }
};

struct DerivedCollidingConfig : CollidingConfig {
    explicit DerivedCollidingConfig(int v) :
        CollidingConfig(v) {}
    uint64_t hash() const { return 0; }
    bool operator==(const DerivedCollidingConfig &other) const { return value == other.value; }
};

TEST_F(GraphConfigRegistryTest, EqualConfigurationsReuseTheKey) {
    const auto key = simpler::hbg::retain_config(0x9001, CollidingConfig{3});
    EXPECT_EQ(key, simpler::hbg::retain_config(0x9001, CollidingConfig{3}));
    EXPECT_EQ(simpler::hbg::config_registry().size(), 1u);
}

TEST_F(GraphConfigRegistryTest, CollidingValuesKeepIndependentKeysAcrossRehash) {
    const auto a = simpler::hbg::retain_config(0x9002, CollidingConfig{3});
    const auto b = simpler::hbg::retain_config(0x9002, CollidingConfig{4});
    const auto c = simpler::hbg::retain_config(0x9002, CollidingConfig{5});
    ASSERT_NE(a, b);
    ASSERT_NE(a, c);
    ASSERT_NE(b, c);
    auto &registry = simpler::hbg::config_registry();
    registry.rehash(registry.bucket_count() * 2);
    EXPECT_EQ(a, simpler::hbg::retain_config(0x9002, CollidingConfig{3}));
    EXPECT_EQ(b, simpler::hbg::retain_config(0x9002, CollidingConfig{4}));
    EXPECT_EQ(c, simpler::hbg::retain_config(0x9002, CollidingConfig{5}));
    EXPECT_EQ(registry.size(), 3u);
}

TEST_F(GraphConfigRegistryTest, CollidingTypesKeepIndependentKeys) {
    const auto a = simpler::hbg::retain_config(0x9003, CollidingConfig{3});
    const auto b = simpler::hbg::retain_config(0x9003, simpler::hbg::DefaultConfig{});
    EXPECT_NE(a, b);
    EXPECT_EQ(a, simpler::hbg::retain_config(0x9003, CollidingConfig{3}));
    EXPECT_EQ(b, simpler::hbg::retain_config(0x9003, simpler::hbg::DefaultConfig{}));
}

// A successful dynamic_cast alone does not establish exact type identity: a retained
// derived Config also casts to its base, whose equality may ignore the derived fields.
TEST_F(GraphConfigRegistryTest, DerivedAndBaseConfigsRemainDistinctInEitherOrder) {
    const auto derived = simpler::hbg::retain_config(0x9004, DerivedCollidingConfig{3});
    const auto base = simpler::hbg::retain_config(0x9004, CollidingConfig{3});
    EXPECT_NE(derived, base);
    simpler::hbg::clear_config_registry();
    const auto base_first = simpler::hbg::retain_config(0x9004, CollidingConfig{3});
    const auto derived_second = simpler::hbg::retain_config(0x9004, DerivedCollidingConfig{3});
    EXPECT_NE(base_first, derived_second);
}

TEST_F(GraphConfigRegistryTest, DifferentGraphsDoNotShareKeys) {
    const auto a = simpler::hbg::retain_config(0x9005, CollidingConfig{3});
    const auto b = simpler::hbg::retain_config(0x9006, CollidingConfig{3});
    EXPECT_NE(a, b);
    EXPECT_EQ(a, simpler::hbg::retain_config(0x9005, CollidingConfig{3}));
    EXPECT_EQ(b, simpler::hbg::retain_config(0x9006, CollidingConfig{3}));
}

struct RawHashConfig : simpler::hbg::ConfigBase {
    explicit RawHashConfig(uint64_t v) :
        value(v) {}
    uint64_t value;
    uint64_t hash() const { return value; }
    bool operator==(const RawHashConfig &other) const { return value == other.value; }
};

TEST_F(GraphConfigRegistryTest, CollidingGraphAndConfigDigestsRemainDistinct) {
    const uint64_t graph_a = 0x9100;
    const uint64_t graph_b = 0x9101;
    const auto state_a = graph_hash_bytes(1469598103934665603ULL, &graph_a, sizeof(graph_a));
    const auto state_b = graph_hash_bytes(1469598103934665603ULL, &graph_b, sizeof(graph_b));
    const RawHashConfig a{0};
    const RawHashConfig b{state_a ^ state_b};
    ASSERT_EQ(rt_graph_make_key(graph_a, a.hash()), rt_graph_make_key(graph_b, b.hash()));
    const auto key_a = simpler::hbg::retain_config(graph_a, a);
    const auto key_b = simpler::hbg::retain_config(graph_b, b);
    EXPECT_NE(key_a, key_b);
    EXPECT_EQ(key_a, simpler::hbg::retain_config(graph_a, a));
    EXPECT_EQ(key_b, simpler::hbg::retain_config(graph_b, b));
}

TEST_F(GraphConfigRegistryTest, RetainedConfigOwnsItsValues) {
    CollidingConfig config{3};
    const auto a = simpler::hbg::retain_config(0x9007, config);
    config.value = 4;
    EXPECT_NE(a, simpler::hbg::retain_config(0x9007, config));
    EXPECT_EQ(a, simpler::hbg::retain_config(0x9007, CollidingConfig{3}));
}

TEST_F(GraphConfigRegistryTest, ConcurrentCollisionsReuseOneKeyPerIdentity) {
    std::array<uint64_t, 8> keys{};
    std::vector<std::thread> threads;
    for (size_t i = 0; i < keys.size(); ++i) {
        threads.emplace_back([&, i]() {
            keys[i] = simpler::hbg::retain_config(0x9009, CollidingConfig{static_cast<int>(i % 2)});
        });
    }
    for (auto &thread : threads)
        thread.join();
    EXPECT_NE(keys[0], keys[1]);
    for (size_t i = 0; i < keys.size(); ++i)
        EXPECT_EQ(keys[i], keys[i % 2]);
    EXPECT_EQ(simpler::hbg::config_registry().size(), 2u);
}

TEST_F(GraphConfigRegistryTest, ClearingStartsANewBindNamespace) {
    const auto first = simpler::hbg::retain_config(0x9008, CollidingConfig{3});
    EXPECT_NE(first, simpler::hbg::retain_config(0x9008, CollidingConfig{4}));
    simpler::hbg::clear_config_registry();
    EXPECT_TRUE(simpler::hbg::config_registry().empty());
    EXPECT_EQ(first, simpler::hbg::retain_config(0x9008, CollidingConfig{4}));
    EXPECT_EQ(simpler::hbg::config_registry().size(), 1u);
}

// Arg's storage stays unreachable only while the base is private. Under a public base an
// implicit derived-to-base conversion reaches the same subobject, whose members are
// public there however Arg hides their names -- so tags_, tensors_ and scalars_ would be
// readable raw, each without the array that qualifies it.
static_assert(
    !std::is_convertible_v<
        const CoreTaskArgs *,
        const TaskArgsTpl<TensorRef, uint64_t, MAX_TENSOR_ARGS, MAX_SCALAR_ARGS, TensorArgType> *>,
    "Arg must not be convertible to its storage base"
);

// The same rule one level up, and here it guards a correctness invariant rather than an
// encapsulation one. Every mutator on Arg is non-virtual, so under a public base
// `Arg &a = core_args; a.reset();` would run Arg's body alone and leave scalar_inherited_
// holding origins for slots that no longer exist. A slot still naming an origin while
// holding a value of its own is recorded as following a boundary parameter, so the
// Graph would take that slot's value from the wrong place.
static_assert(
    !std::is_convertible_v<const CoreTaskArgs *, const Arg<MAX_TENSOR_ARGS, MAX_SCALAR_ARGS> *>,
    "InheritableArg must not be convertible to Arg: a base reference would bypass the origin array"
);
static_assert(
    !std::is_convertible_v<const GraphTaskArgs *, const Arg<GRAPH_MAX_TENSOR_ARGS, GRAPH_MAX_SCALAR_ARGS> *>,
    "a Graph boundary must not be convertible to Arg either"
);

// ChipTaskArgs is the deliberate exception: its every slot holds a value of its own, so it
// has no origin array for a base reference to bypass, and it derives from Arg publicly.
static_assert(
    std::is_convertible_v<const ChipTaskArgs *, const Arg<CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS> *>,
    "ChipTaskArgs is an ordinary Arg"
);

// The slot array is handed out as void*, so index it the way recording does.
const void *slot_addr(const void *base, int32_t i) { return static_cast<const uint64_t *>(base) + i; }

// The raw bits in slot i. A test that inspects a *dynamic* parameter cannot use
// scalar<T>(i): that spelling reads a parameter as a value, which is exactly what a dynamic
// parameter refuses — the number would be frozen. pack_scalars hands out the slots
// themselves, which is what an inspection wants.
template <typename ArgT>
uint64_t slot_value(const ArgT &args, int32_t i) {
    std::vector<uint64_t> packed(static_cast<size_t>(args.scalar_count()));
    args.pack_scalars(packed.data());
    return packed[static_cast<size_t>(i)];
}

// A boundary parameter must name no origin of its own. That is what makes the boundary's
// slot array the basis recording resolves against: scalar(i) then folds to
// &scalars_[i], and subtracting the base yields i. Were a boundary parameter to name an
// origin -- a caller local, or a scratch buffer used while deep-copying -- scalar(i)
// would hand out that address instead, it would fall outside the slot array, and
// graph_classify_scalars would record the parameter as the body's own value. Every
// parameter would silently stop being refreshed on replay.
TEST(GraphScalarProvenance, ABoundaryParameterIsItsOwnOrigin) {
    GraphTaskArgs boundary_args;
    uint64_t scratch = 18;
    boundary_args.add_scalar(scratch);
    CoreTaskArgs task_args;

    task_args.add_scalar(boundary_args.scalar(0));

    EXPECT_EQ(task_args.scalar_origin(0), boundary_args.scalar_slot_base())
        << "a task slot must name the boundary's own slot, not whatever the value came from";
    EXPECT_NE(task_args.scalar_origin(0), &scratch);
}

// What a slot follows is decided by what was passed, not by how it was spelled. An lvalue
// and a literal both give the slot a value of its own; only a handle makes it follow a
// parameter.
TEST(GraphScalarProvenance, ValueCategoryDoesNotDeclareAnything) {
    CoreTaskArgs args;
    uint32_t token_pos = 17;

    args.add_scalar(token_pos);
    args.add_scalar(uint32_t{18});

    EXPECT_FALSE(args.scalar_dynamic(0)) << "an lvalue is still just a value";
    EXPECT_EQ(args.scalar_origin(0), nullptr);
    EXPECT_NE(args.scalar_origin(0), &token_pos);
    EXPECT_FALSE(args.scalar_dynamic(1));
    EXPECT_EQ(args.scalar_origin(1), nullptr);
}

TEST(GraphScalarProvenance, ForwardedScalarRetainsBoundarySource) {
    GraphTaskArgs boundary_args;
    boundary_args.add_scalar(uint32_t{17}, uint32_t{18});
    CoreTaskArgs task_args;

    task_args.add_scalar(boundary_args.scalar(1));

    EXPECT_TRUE(task_args.scalar_dynamic(0));
    EXPECT_EQ(task_args.scalar_origin(0), slot_addr(boundary_args.scalar_slot_base(), 1));
    EXPECT_EQ(slot_value(task_args, 0), uint64_t{18});
}

TEST(GraphScalarProvenance, ForwardedScalarNamesOriginThroughAnIntermediary) {
    GraphTaskArgs boundary_args;
    boundary_args.add_scalar(uint32_t{17}, uint32_t{18});
    CoreTaskArgs forwarded_args;
    forwarded_args.add_scalar(boundary_args.scalar(1));
    CoreTaskArgs task_args;

    task_args.add_scalar(forwarded_args.scalar(0));

    // A -> B -> C still records A: the handle names the origin, not the Arg it came through.
    EXPECT_TRUE(task_args.scalar_dynamic(0));
    EXPECT_EQ(task_args.scalar_origin(0), slot_addr(boundary_args.scalar_slot_base(), 1));
}

TEST(GraphScalarProvenance, ValueScalarHoldsItsOwnValue) {
    CoreTaskArgs task_args;
    task_args.add_scalar(uint32_t{17}, 2.5F);

    EXPECT_FALSE(task_args.scalar_dynamic(0));
    EXPECT_FALSE(task_args.scalar_dynamic(1));
    EXPECT_EQ(slot_value(task_args, 0), uint64_t{17});
    EXPECT_EQ(from_u64<float>(slot_value(task_args, 1)), 2.5F);
}

TEST(GraphScalarProvenance, ZeroInitialisedSlotsReadAsStaticZero) {
    CoreTaskArgs task_args;
    uint64_t packed[4] = {1, 2, 3, 4};

    task_args.add_scalar(uint64_t{0});
    task_args.pack_scalars(packed);

    EXPECT_FALSE(task_args.scalar_dynamic(0));
    EXPECT_EQ(packed[0], uint64_t{0});
}

TEST(GraphScalarProvenance, PackCopiesEveryValue) {
    GraphTaskArgs boundary_args;
    boundary_args.add_scalar(uint64_t{100}, uint64_t{200});
    CoreTaskArgs task_args;
    // A slot is always a value, whether or not it names an origin, so a mixed run copies
    // out whole.
    task_args.add_scalar(uint64_t{7});
    task_args.add_scalar(boundary_args.scalar(1));
    task_args.add_scalar(uint64_t{9});
    uint64_t packed[3] = {0, 0, 0};

    task_args.pack_scalars(packed);

    EXPECT_EQ(packed[0], uint64_t{7});
    EXPECT_EQ(packed[1], uint64_t{200});
    EXPECT_EQ(packed[2], uint64_t{9});
}

// A value is copied at add_scalar time, so the variable it came from need not outlive the
// Arg. Nothing records that variable's address either: only a handle gives a slot an origin,
// and a handle's origin is a boundary slot rather than a caller local.
TEST(GraphScalarProvenance, AValueOutlivesItsOrigin) {
    CoreTaskArgs task_args;
    {
        uint64_t transient = 42;
        task_args.add_scalar(transient);
    }

    EXPECT_FALSE(task_args.scalar_dynamic(0));
    EXPECT_EQ(task_args.scalar_origin(0), nullptr);
    EXPECT_EQ(slot_value(task_args, 0), uint64_t{42});
}

TEST(GraphScalarProvenance, TaskSlotsInheritFromEachOther) {
    GraphTaskArgs boundary_args;
    boundary_args.add_scalar(uint32_t{17}, uint32_t{18});
    CoreTaskArgs a;
    a.add_scalar(boundary_args.scalar(1));
    CoreTaskArgs b;

    // Any slot is an inheritance source, not just a boundary parameter.
    b.add_scalar(a.scalar(0));

    // scalar(i) folds: a[0] already names an origin, so b records that origin rather than
    // a[0] itself. A chain is therefore one hop and recording resolves it without a walk.
    EXPECT_TRUE(b.scalar_dynamic(0));
    EXPECT_EQ(b.scalar_origin(0), slot_addr(boundary_args.scalar_slot_base(), 1));
    EXPECT_EQ(slot_value(b, 0), uint64_t{18});
}

TEST(GraphScalarProvenance, InheritingAValueSlotNamesThatSlot) {
    CoreTaskArgs a;
    a.add_scalar(uint64_t{7});
    CoreTaskArgs b;

    b.add_scalar(a.scalar(0));

    // a[0] names no origin, so it is itself the origin.
    EXPECT_TRUE(b.scalar_dynamic(0));
    EXPECT_EQ(b.scalar_origin(0), a.scalar_slot_base());
    EXPECT_EQ(slot_value(b, 0), uint64_t{7});
}

// What the boundary is after gen_scalar_params_from_args: every parameter names itself,
// whatever the caller's own slot held. That is what keeps this list the basis recording
// resolves against -- a task slot following parameter i reports this array's i-th slot, and
// subtracting the base yields i.
//
// Unconditional because a boundary parameter is refreshed per invocation, with no second
// kind to tell apart: a Graph's fixed values live in its Config. What a parameter is
// actually refreshed with on replay is GraphExecutionReplay.ResubmissionRebuildsFromDefinition
// below -- a second invocation's task reads that invocation's own value, not the recorded one.
TEST(GraphScalarProvenance, EveryBoundaryParameterNamesItself) {
    uint64_t caller_held = 4;
    GraphTaskArgs caller_args;
    caller_args.add_scalar(caller_held);
    caller_args.add_scalar(uint64_t{9});

    GraphTaskArgs params;
    params.gen_scalar_params_from_args(caller_args);

    EXPECT_TRUE(params.scalar_dynamic(0));
    EXPECT_TRUE(params.scalar_dynamic(1));
    EXPECT_EQ(params.scalar(0).origin(), params.scalar_slot_base());
    EXPECT_EQ(params.scalar(1).origin(), slot_addr(params.scalar_slot_base(), 1));
    // Neither names where the caller's value came from, which would fall outside this array.
    EXPECT_NE(params.scalar(0).origin(), &caller_held);
    // The values carry across unchanged.
    EXPECT_EQ(slot_value(params, 0), uint64_t{4});
    EXPECT_EQ(slot_value(params, 1), uint64_t{9});
}

TEST(GraphExecutionArguments, MaterializationWritesTheOnlyScalarStorage) {
    std::array<uint8_t, 64> first{}, second{};
    const auto recorded_image = make_test_graph_image(
        0x1234, reinterpret_cast<uint64_t>(first.data()), 1, TestRoot::ORDINARY, TestEdDefect::NONE,
        TestBoundary::WITH_TENSOR, GraphArgumentStorage::KERNEL_ARGUMENTS
    );
    const TestGraphImageObject object(recorded_image);
    for (uint64_t value : {17U, 93U}) {
        OuterHeap heap(recorded_image, 0xa5, GraphArgumentStorage::KERNEL_ARGUMENTS);
        auto *execution = heap.initialize_execution(object, reinterpret_cast<uint64_t>(second.data()), value);
        ASSERT_NE(execution, nullptr);
        auto &outer = *execution->outer_slot;
        ASSERT_EQ(
            graph_execution_materialize_slice(outer, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
        );
        for (int32_t i = 0; i < 2; ++i) {
            auto &payload = execution->task_at(i).payload;
            auto *args = execution->kernel_arguments(i);
            ASSERT_NE(args, nullptr);
            EXPECT_EQ(reinterpret_cast<uintptr_t>(args) % 64, 0U);
            EXPECT_EQ(args[0], reinterpret_cast<uint64_t>(payload.tensor_data<simpler::hbg::KernelTensorData>()));
            EXPECT_EQ(payload.scalar_data(), args + payload.tensor_count);
            EXPECT_EQ(args[payload.tensor_count], i == 0 ? value : 18U);
            payload.scalar_data()[0] = 271;
            EXPECT_EQ(args[payload.tensor_count], 271U);
        }
    }
}

TEST(GraphExecutionArguments, AliasedPackedOutputsKeepPrivateExecutionArguments) {
    const auto recorded_image = make_test_graph_image(
        0x1234, 0, 1, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::WITH_TENSOR,
        GraphArgumentStorage::KERNEL_ARGUMENTS
    );
    const TestGraphImageObject object(recorded_image);
    AlignedStorage outputs(object.graph()->required_heap, 0x5a);
    OuterHeap first(recorded_image, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    OuterHeap second(recorded_image, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    first.bind_packed_outputs(outputs);
    second.bind_packed_outputs(outputs);
    auto *a = first.initialize_execution(object, 0x2000, 17);
    auto *b = second.initialize_execution(object, 0x3000, 93);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_EQ(
        graph_execution_materialize_slice(*a->outer_slot, *a, first.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    ASSERT_EQ(
        graph_execution_materialize_slice(*b->outer_slot, *b, second.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(a->task_at(0).task.packed_buffer_base, outputs.data());
    EXPECT_EQ(b->task_at(0).task.packed_buffer_base, outputs.data());
    const uint64_t output_view = reinterpret_cast<uint64_t>(outputs.bytes() + 16);
    EXPECT_EQ(a->task_at(1).payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr, output_view);
    EXPECT_EQ(b->task_at(1).payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr, output_view);
    EXPECT_NE(a->kernel_arguments(0), b->kernel_arguments(0));
    EXPECT_EQ(a->kernel_arguments(0)[1], 17U);
    EXPECT_EQ(b->kernel_arguments(0)[1], 93U);
    EXPECT_TRUE(std::all_of(outputs.bytes(), outputs.bytes() + outputs.size(), [](uint8_t value) {
        return value == 0x5a;
    }));
}

TEST(GraphExecutionArguments, CompactGraphRebindsPredicatesAndRejectsOutOfRangeReferences) {
    for (const auto storage : {GraphArgumentStorage::SCALARS, GraphArgumentStorage::KERNEL_ARGUMENTS}) {
        for (int mutation = 0; mutation < 6; ++mutation) {
            SCOPED_TRACE(mutation);
            auto image = make_test_graph_image(
                0x1234, 0x1000, 1, TestRoot::PREDICATED, TestEdDefect::NONE, TestBoundary::WITH_TENSOR, storage
            );
            const auto *graph = reinterpret_cast<const Graph *>(image.data());
            ASSERT_EQ(graph->off_scalars - graph->off_tensors, 2 * 64U);
            auto *tensors = reinterpret_cast<simpler::hbg::KernelTensorData *>(image.data() + graph->off_tensors);
            auto *predicate = reinterpret_cast<GraphPredicate *>(image.data() + graph->off_predicates);
            switch (mutation) {
            case 1:
                tensors[0].buffer.addr = GRAPH_PARAMETER_TAG | 1;
                break;
            case 2:
                tensors[1].buffer.addr = graph->required_heap - 1;
                break;
            case 3:
                predicate->elem_offset = 1;
                break;
            case 4:
                predicate->producer_plus_one = 1;
                break;
            case 5:
                tensors[0].start_offset = UINT64_MAX;
                break;
            }
            const TestGraphImageObject object(image);
            OuterHeap heap(image, 0, storage);
            auto *execution = heap.initialize_execution(object, 0x3000, 17);
            ASSERT_NE(execution, nullptr);
            const auto result = graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2);
            if (mutation == 0) {
                ASSERT_EQ(result, GraphMaterializeResult::MATERIALIZED);
                EXPECT_EQ(execution->task_at(0).payload.predicate.addr, 0x3000U);
                const auto *first = execution->task_at(0).payload.tensor_data<simpler::hbg::KernelTensorData>();
                const auto *second = execution->task_at(1).payload.tensor_data<simpler::hbg::KernelTensorData>();
                EXPECT_EQ(reinterpret_cast<uintptr_t>(second) - reinterpret_cast<uintptr_t>(first), 64U);
                if (storage == GraphArgumentStorage::KERNEL_ARGUMENTS)
                    EXPECT_EQ(execution->kernel_arguments(1)[0] - execution->kernel_arguments(0)[0], 64U);
            } else {
                EXPECT_EQ(result, GraphMaterializeResult::INVALID);
            }
        }
    }
}

TEST(GraphExecutionStorage, ComputesAlignedExactSize) {
    constexpr int32_t TASK_COUNT = 7;
    constexpr uint32_t TENSOR_ARGS = 11;
    constexpr uint32_t SCALAR_ARGS = 5;
    constexpr int32_t EDGE_COUNT = 9;
    GraphExecutionStorageLayout layout{};

    ASSERT_TRUE(graph_execution_storage_layout(TASK_COUNT, TENSOR_ARGS, SCALAR_ARGS, EDGE_COUNT, &layout));
    EXPECT_EQ(layout.tasks_offset % alignof(ChipTaskStorage), 0U);
    EXPECT_GE(layout.tasks_offset, sizeof(GraphExecution));
    EXPECT_EQ(layout.tensors_offset, layout.tasks_offset + TASK_COUNT * sizeof(ChipTaskStorage));
    EXPECT_EQ(layout.tensors_offset % alignof(simpler::hbg::Tensor), 0U);
    EXPECT_EQ(layout.arguments_offset, layout.tensors_offset + TENSOR_ARGS * sizeof(simpler::hbg::KernelTensorData));
    // The execution's own fanin CSR follows the scalar pool, whose element
    // alignment already covers both arrays, then the byte-aligned state array
    // closes the image.
    EXPECT_EQ(layout.fanin_offsets_offset, layout.arguments_offset + SCALAR_ARGS * sizeof(uint64_t));
    EXPECT_EQ(layout.fanin_offsets_offset % alignof(int32_t), 0U);
    EXPECT_EQ(layout.fanin_indices_offset, layout.fanin_offsets_offset + (TASK_COUNT + 1) * sizeof(int32_t));
    EXPECT_EQ(layout.fanin_indices_offset % alignof(uint16_t), 0U);
    EXPECT_EQ(layout.states_offset, layout.fanin_indices_offset + EDGE_COUNT * sizeof(uint16_t));
    EXPECT_EQ(layout.total_bytes, layout.states_offset + TASK_COUNT * sizeof(std::atomic<ChipTaskState>));
}

// A Graph boundary is GraphTaskArgs-wide while the pools budget MAX_TENSOR_ARGS /
// MAX_SCALAR_ARGS per window slot, so the widest legal boundary draws several slots'
// worth. graph_submit_outer's preflight exists because of that gap; pin the gap itself
// so a cap change cannot quietly close or widen it unnoticed.
TEST(GraphBoundaryPool, WidestBoundaryExceedsOneSlotBudget) {
    EXPECT_GT(static_cast<size_t>(GRAPH_MAX_TENSOR_ARGS), static_cast<size_t>(MAX_TENSOR_ARGS));
    EXPECT_GT(
        static_cast<size_t>(
            CHIP_ALIGN_UP(static_cast<int32_t>(GRAPH_MAX_SCALAR_ARGS), ARG_POOL_ALIGN / (int32_t)sizeof(uint64_t))
        ),
        static_cast<size_t>(MAX_SCALAR_ARGS)
    );
}

// The pools are sized by the Graph's arg tables, so a Graph whose
// tasks declare fewer arguments reserves less.
TEST(GraphExecutionStorage, NarrowerArgTablesReserveLess) {
    constexpr int32_t TASK_COUNT = 4;
    size_t wide = 0;
    size_t narrow = 0;
    ASSERT_TRUE(graph_execution_storage_bytes(TASK_COUNT, 32, 16, 3, &wide));
    ASSERT_TRUE(graph_execution_storage_bytes(TASK_COUNT, 4, 2, 3, &narrow));
    EXPECT_LT(narrow, wide);
}

TEST(GraphExecutionStorage, RejectsInvalidSubTaskCount) {
    size_t storage_bytes = 0;

    EXPECT_FALSE(graph_execution_storage_bytes(0, 1, 1, 0, &storage_bytes));
    EXPECT_FALSE(graph_execution_storage_bytes(-1, 1, 1, 0, &storage_bytes));
    EXPECT_FALSE(graph_execution_storage_bytes(SUB_TASK_MAX_NUM + 1, 1, 1, 0, &storage_bytes));
    EXPECT_FALSE(graph_execution_storage_bytes(1, 1, 1, -1, &storage_bytes));
    // A Graph with no arguments and no edges at all still needs its
    // sub-task array.
    EXPECT_TRUE(graph_execution_storage_bytes(1, 0, 0, 0, &storage_bytes));
    EXPECT_GE(storage_bytes, sizeof(GraphExecution) + sizeof(ChipTaskStorage));
}

// A resubmission gets the same heap tail back, so the bytes it starts from are
// the previous execution's. Every field must come from the Graph or this
// invocation's payload, never from what the heap last held.
TEST(GraphExecutionReplay, ResubmissionRebuildsFromGraph) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;
    std::array<uint8_t, 64> first_boundary{};
    std::array<uint8_t, 64> second_boundary{};

    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(first_boundary.data()));
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image, 0xAA);
    GraphExecution *execution =
        heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(first_boundary.data()), 17);
    ASSERT_NE(execution, nullptr);

    // A whole storage entry: the slot reaches its descriptor by ChipTaskStorage's
    // layout, so a bare slot state would resolve outside itself.
    ChipTaskStorage outer{};
    TaskDescriptor &outer_task = outer.task;
    outer_task.task_id = TaskId::make_global(7);
    outer_task.packed_buffer_base = heap.base();
    outer_task.packed_buffer_end = heap.end();
    ChipTaskSlotState &outer_slot = outer.slot;
    outer_slot.task_kind = TaskKind::GRAPH;
    outer_slot.graph_context = execution;
    // Only a shell the host qualified can stage its body's roots, so this is
    // what makes the root verdict below reachable at all.
    outer_slot.ed_flags = ED_FLAG_CANDIDATE;

    // The execution and sub-task storage both occupy the outer heap tail after
    // required_heap.
    EXPECT_EQ(static_cast<void *>(execution), heap.execution());
    EXPECT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    // A shell released early stages its body's roots, and materialization is what
    // decides which roots it may stage. Task 0 is this body's root and is an
    // ordinary dispatchable task, so it qualifies; task 1 has a producer, so its
    // verdict is the recorded one instead, which this Graph leaves clear.
    EXPECT_NE(execution->task_at(0).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    EXPECT_EQ(execution->task_at(1).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    ChipTaskStorage &storage = execution->task_at(0);
    ASSERT_EQ(storage.payload.scalar_count, 1);
    ASSERT_EQ(storage.payload.tensor_count, 1);
    EXPECT_EQ(storage.payload.scalar_data()[0], 17U);
    EXPECT_EQ(execution->task_at(1).payload.scalar_data()[0], 18U);
    EXPECT_EQ(storage.payload.dump_metadata.dump_arg_mask, uint64_t{1} << 0);
    EXPECT_EQ(storage.payload.dump_metadata.scalar_dtypes[0], static_cast<uint8_t>(DataType::FLOAT32));
    EXPECT_EQ(execution->task_at(1).payload.dump_metadata.dump_arg_mask, uint64_t{1} << 1);
    EXPECT_EQ(execution->task_at(1).payload.dump_metadata.scalar_dtypes[0], static_cast<uint8_t>(DataType::INT32));

    graph_execution_mark_completed(*execution);
    execution->retired_tasks.store(2, std::memory_order_release);
    outer_task.task_id = TaskId::make_global(8);

    // Poison every field the rebuild is responsible for restoring. A replay that
    // preserved any of them would leave the poison observable.
    storage.task.kernel_id[0] = 314;
    storage.slot.active_mask = LaneMask(/*aic=*/true, /*aiv0=*/true, /*aiv1=*/false);
    storage.payload.scalar_data()[0] = 2718;
    execution->task_at(1).payload.scalar_data()[0] = 31415;
    storage.payload.tensor_data<simpler::hbg::KernelTensorData>()[0].start_offset = 1618;
    storage.slot.completed_subtasks.store(1, std::memory_order_relaxed);
    storage.payload.published_block_count.store(1, std::memory_order_relaxed);

    execution = heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(second_boundary.data()), 99);
    ASSERT_NE(execution, nullptr);
    outer_slot.graph_context = execution;
    // Same heap block: the rebuild lands on the bytes the previous execution left behind.
    EXPECT_EQ(static_cast<void *>(execution), heap.execution());

    EXPECT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(storage.task.kernel_id[0], 42);
    EXPECT_EQ(storage.slot.active_mask, LaneMask::aic());
    EXPECT_EQ(storage.payload.scalar_data()[0], 99U);
    EXPECT_EQ(execution->task_at(1).payload.scalar_data()[0], 18U);
    EXPECT_EQ(storage.payload.tensor_data<simpler::hbg::KernelTensorData>()[0].start_offset, 0);
    EXPECT_EQ(storage.task.task_id, TaskId::make_sub_task(/*parent_id=*/8, /*local_id=*/0));
    EXPECT_EQ(storage.task.packed_buffer_base, heap.base());
    EXPECT_EQ(
        storage.payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr,
        reinterpret_cast<uint64_t>(second_boundary.data())
    );
    EXPECT_EQ(
        execution->task_at(1).payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr,
        reinterpret_cast<uint64_t>(heap.base() + 16)
    );
    EXPECT_EQ(storage.slot.completed_subtasks.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(storage.payload.published_block_count.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(storage.payload.dump_metadata.dump_arg_mask, uint64_t{1} << 0);
}

// A body that passes no tensors at all replays on this same path. That is the shape a
// Config-driven Graph has -- its buffers are reached through raw handles its Config
// carries, so nothing crosses the boundary as a tensor.
//
// This case enters at replay, from a hand-built Graph: what it shows is that
// materialization resolves every body tensor against the graph heap when no parameter can be
// named, and that the boundary's scalars still refresh per invocation. It shows nothing about
// whether such a boundary can be *recorded* -- the layout and publish stage is a separate end,
// and the two disagreeing is its own defect. That end is
// HbgGraphRecordingBoundsTest.ABoundaryOfNoTensorsRecordsAndPublishes, which drives the real
// recorder through graph_begin, graph_prepare, a sub-task and graph_end.
TEST(GraphExecutionReplay, ReplaysABodyWithNoBoundaryTensor) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4321;

    const std::vector<std::byte> recorded_image = make_test_graph_image(
        GRAPH_KEY_VALUE, /*boundary_address=*/0, /*boundary_scalar_count=*/1, TestRoot::ORDINARY, TestEdDefect::NONE,
        TestBoundary::NONE
    );
    const TestGraphImageObject graph_object(recorded_image);
    ASSERT_EQ(graph_object.graph()->boundary_tensor_count, 0);

    OuterHeap heap(recorded_image, 0xAA);
    GraphExecution *execution = heap.initialize_execution(graph_object, /*boundary_address=*/0, 17);
    ASSERT_NE(execution, nullptr);
    EXPECT_EQ(execution->boundary_tensor_count, 0);

    ChipTaskStorage outer{};
    TaskDescriptor &outer_task = outer.task;
    outer_task.task_id = TaskId::make_global(7);
    outer_task.packed_buffer_base = heap.base();
    outer_task.packed_buffer_end = heap.end();
    ChipTaskSlotState &outer_slot = outer.slot;
    outer_slot.task_kind = TaskKind::GRAPH;
    outer_slot.graph_context = execution;

    ASSERT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    // Both body tensors resolve against the heap, because neither can name a parameter.
    ChipTaskStorage &root = execution->task_at(0);
    ASSERT_EQ(root.payload.tensor_count, 1);
    EXPECT_EQ(
        root.payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr,
        reinterpret_cast<uint64_t>(heap.base() + 64)
    );
    EXPECT_EQ(
        execution->task_at(1).payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr,
        reinterpret_cast<uint64_t>(heap.base() + 16)
    );
    // The boundary still carries scalars, and the one that follows a parameter takes this
    // invocation's value.
    ASSERT_EQ(root.payload.scalar_count, 1);
    EXPECT_EQ(root.payload.scalar_data()[0], 17U);
    EXPECT_EQ(execution->task_at(1).payload.scalar_data()[0], 18U);

    // A second invocation refreshes that parameter, as it does for a body with a boundary
    // tensor: nothing about the refresh depends on a tensor having crossed.
    graph_execution_mark_completed(*execution);
    execution->retired_tasks.store(2, std::memory_order_release);
    outer_task.task_id = TaskId::make_global(8);

    execution = heap.initialize_execution(graph_object, /*boundary_address=*/0, 99);
    ASSERT_NE(execution, nullptr);
    outer_slot.graph_context = execution;
    ASSERT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(execution->task_at(0).payload.scalar_data()[0], 99U);
    EXPECT_EQ(
        execution->task_at(0).payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr,
        reinterpret_cast<uint64_t>(heap.base() + 64)
    );
}

// Each term that withholds ED_FLAG_CANDIDATE from a body root, one per case.
// ResubmissionRebuildsFromDefinition covers the conjunction's true side; these
// are the three ways it comes out false, and each is load-bearing: a shell the
// host did not qualify never stages anything, a predicated task must reach the
// predicate test an early release returns before, and a DUMMY task has no
// dispatchable shape to index a per-shape early-dispatch queue with.
TEST(GraphExecutionReplay, RootStagingVerdictWithholdsCandidate) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;

    struct Case {
        const char *name;
        TestRoot root_variant;
        uint8_t shell_ed_flags;
    };
    const Case cases[] = {
        {"shell the host did not qualify", TestRoot::ORDINARY, 0},
        {"predicated root", TestRoot::PREDICATED, ED_FLAG_CANDIDATE},
        {"dummy root", TestRoot::DUMMY, ED_FLAG_CANDIDATE},
        {"predicated prestage root", TestRoot::PREDICATED, ED_FLAG_GRAPH_PRESTAGE},
        {"dummy prestage root", TestRoot::DUMMY, ED_FLAG_GRAPH_PRESTAGE},
    };

    for (const Case &test_case : cases) {
        SCOPED_TRACE(test_case.name);
        std::array<uint8_t, 64> boundary{};
        const std::vector<std::byte> recorded_image = make_test_graph_image(
            GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()), 1, test_case.root_variant
        );
        const TestGraphImageObject graph_object(recorded_image);
        OuterHeap heap(recorded_image, 0xAA);
        GraphExecution *execution =
            heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17);
        ASSERT_NE(execution, nullptr);

        ChipTaskStorage outer{};
        outer.task.task_id = TaskId::make_global(7);
        outer.task.packed_buffer_base = heap.base();
        outer.task.packed_buffer_end = heap.end();
        outer.slot.task_kind = TaskKind::GRAPH;
        outer.slot.graph_context = execution;
        outer.slot.ed_flags = test_case.shell_ed_flags;

        ASSERT_EQ(
            graph_execution_materialize_slice(outer.slot, *execution, heap.image(), 2),
            GraphMaterializeResult::MATERIALIZED
        );
        EXPECT_EQ(execution->task_at(0).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    }
}

TEST(GraphExecutionReplay, ExplicitPrestageHintQualifiesRootWithoutChangingReadiness) {
    const auto recorded_image = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded_image);
    OuterHeap heap(recorded_image);
    GraphExecution *execution = heap.initialize_execution(object, 0x2000, 17);
    ASSERT_NE(execution, nullptr);
    auto &shell = *execution->outer_slot;
    shell.ed_flags = ED_FLAG_GRAPH_PRESTAGE;
    ASSERT_EQ(
        graph_execution_materialize_slice(shell, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_NE(execution->task_at(0).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    EXPECT_FALSE(graph_execution_external_ready(*execution));
    EXPECT_FALSE(execution->is_completed(0));
}

TEST(GraphExecutionReplay, RejectsCandidateFlagWithoutItsConjunction) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;

    struct Case {
        const char *name;
        TestEdDefect defect;
    };
    const Case cases[] = {
        {"candidate with no producer", TestEdDefect::CANDIDATE_ON_ROOT},
        {"candidate carrying a predicate", TestEdDefect::CANDIDATE_WITH_PREDICATE},
        {"candidate with no dispatchable shape", TestEdDefect::CANDIDATE_ON_DUMMY},
    };

    for (const Case &test_case : cases) {
        SCOPED_TRACE(test_case.name);
        std::array<uint8_t, 64> boundary{};
        const std::vector<std::byte> recorded_image = make_test_graph_image(
            GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()), 1, TestRoot::ORDINARY, test_case.defect
        );
        const TestGraphImageObject graph_object(recorded_image);
        OuterHeap heap(recorded_image, 0xAA);
        auto *execution = heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17);
        ASSERT_NE(execution, nullptr);
        EXPECT_EQ(
            graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2),
            GraphMaterializeResult::INVALID
        );
    }
}

TEST(GraphExecutionReplay, AcceptsTheSameImageWithoutTheDefect) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image, 0xAA);
    EXPECT_NE(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr);
}

// The boundary scalar pool is bounded by the Graph boundary contract
// (GRAPH_MAX_SCALAR_ARGS), not by a single task payload's MAX_SCALAR_ARGS —
// a sub-task stages at most MAX_SCALAR_ARGS entries from it, but the pool itself
// may be wider.
TEST(GraphExecutionReplay, MaterializesBoundaryScalarPoolWiderThanTaskPayload) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;
    constexpr uint32_t POOL = MAX_SCALAR_ARGS + 3;
    static_assert(POOL <= GRAPH_MAX_SCALAR_ARGS);
    std::array<uint8_t, 64> boundary{};

    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()), POOL);
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image);
    GraphExecution *execution =
        heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 21);
    ASSERT_NE(execution, nullptr);

    ChipTaskStorage outer{};
    TaskDescriptor &outer_task = outer.task;
    outer_task.task_id = TaskId::make_global(7);
    outer_task.packed_buffer_base = heap.base();
    outer_task.packed_buffer_end = heap.end();
    ChipTaskSlotState &outer_slot = outer.slot;
    outer_slot.task_kind = TaskKind::GRAPH;
    outer_slot.graph_context = execution;

    EXPECT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(execution->task_storage[0].payload.scalar_data()[0], 21U);
}

TEST(GraphExecutionReplay, RejectsBoundaryScalarPoolBeyondContract) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x1234;
    constexpr uint32_t POOL = GRAPH_MAX_SCALAR_ARGS + 1;
    std::array<uint8_t, 64> boundary{};

    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()), POOL);
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image);
    EXPECT_EQ(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 21), nullptr);
}

TEST(GraphImageObject, RejectsGraphBeyondRetainedBytes) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4567;
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    ASSERT_GT(recorded_image.size(), sizeof(Graph));
    const TestGraphImageObject graph_object(recorded_image, sizeof(Graph));
    OuterHeap heap(recorded_image);
    EXPECT_EQ(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr);
}

// The objects of a bind share one block, so a header and the image behind it are two
// separately written things. The header's Graph key is what says they belong
// together, and an object that fails that agreement must be refused rather than
// replayed — that mismatch is the whole failure mode of packing objects by offset.
TEST(GraphImageObject, RejectsHeaderFramingAnotherGraph) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4567;
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image);
    ASSERT_NE(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr)
        << "the object localizes while its header and image agree";

    graph_object.reframe_graph_key(GRAPH_KEY_VALUE + 1);
    EXPECT_EQ(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr);
}

// task_count is read off the wire and signed, so a corrupt Graph can present a
// non-positive one. Two layers refuse it -- graph_execution_localize's own gate and
// graph_execution_storage_layout behind it -- and this pins the contract rather than
// either implementation: whichever layer moves, a Graph with no tasks must not
// localize. It matters because every CSR section is fetched with `task_count + 1`, so a
// -1 that reached copy_graph_fanin would ask for zero elements, get a live pointer,
// and read fanin_offsets one slot before the array.
TEST(GraphImageObject, RejectsNonPositiveSubTaskCount) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4567;
    std::array<uint8_t, 64> boundary{};
    for (const int32_t task_count : {-1, 0}) {
        std::vector<std::byte> recorded_image =
            make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
        reinterpret_cast<Graph *>(recorded_image.data())->task_count = task_count;
        const TestGraphImageObject graph_object(recorded_image);
        OuterHeap heap(recorded_image);
        EXPECT_EQ(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr)
            << "task_count=" << task_count;
    }
}

TEST(GraphImageObject, RejectsNegativeSubTaskArgOffset) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4567;
    std::array<uint8_t, 64> boundary{};
    std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    {
        const TestGraphImageObject graph_object(recorded_image);
        OuterHeap heap(recorded_image);
        ASSERT_NE(heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17), nullptr)
            << "the unmodified Graph localizes";
    }

    auto *header = reinterpret_cast<Graph *>(recorded_image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(recorded_image.data() + header->off_sub_tasks);
    tasks[1].tensor_offset = -1;
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image);
    auto *execution = heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17);
    ASSERT_NE(execution, nullptr);
    EXPECT_EQ(
        graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2),
        GraphMaterializeResult::INVALID
    );
}

TEST(GraphImageObject, RejectsHighLaneBitsInWireImage) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x4567;
    std::array<uint8_t, 64> boundary{};
    std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    auto *header = reinterpret_cast<Graph *>(recorded_image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(recorded_image.data() + header->off_sub_tasks);
    const uint8_t invalid_lanes = 0x80;
    // A serialized image can carry bytes that no LaneMask constructor produces.
    std::memcpy(&tasks[0].active_mask, &invalid_lanes, sizeof(invalid_lanes));
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image);
    auto *execution = heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17);
    ASSERT_NE(execution, nullptr);
    EXPECT_EQ(
        graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2),
        GraphMaterializeResult::INVALID
    );
}

TEST(GraphExecutionPhase, ExternalReadySurvivesConcurrentPhaseChanges) {
    constexpr int ITERATIONS = 1000;
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        GraphExecution execution{};
        std::thread materialize([&] {
            graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
            graph_execution_mark_completed(execution);
        });
        std::thread ready([&] {
            EXPECT_TRUE(graph_execution_signal_external_ready(execution));
        });
        materialize.join();
        ready.join();
        EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::COMPLETED);
        EXPECT_TRUE(graph_execution_external_ready(execution));
    }
}

TEST(GraphExecutionPhase, ReadinessIsIndependentOfPhase) {
    GraphExecution execution{};

    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::SUBMITTED);
    EXPECT_TRUE(graph_execution_signal_external_ready(execution));
    EXPECT_FALSE(graph_execution_signal_external_ready(execution));
    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::SUBMITTED);
    graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    EXPECT_TRUE(graph_execution_external_ready(execution));
    graph_execution_mark_completed(execution);
    EXPECT_TRUE(graph_execution_external_ready(execution));
    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::COMPLETED);
}

TEST(GraphExecutionErrors, ReadyQueueOverflowHasTriageText) {
    EXPECT_STREQ(error_name(SIMPLER_ERROR_READY_QUEUE_OVERFLOW), "READY_QUEUE_OVERFLOW");
    EXPECT_STRNE(error_desc(SIMPLER_ERROR_READY_QUEUE_OVERFLOW), "");
    EXPECT_STRNE(error_hint(SIMPLER_ERROR_READY_QUEUE_OVERFLOW), "");
}

// A shell's readiness is acted on inline, so it reaches no queue and cannot be
// dropped by one. The queue wired below is the one a shell would land in if the
// GRAPH branch stopped acting inline — a shell places no block, so its empty
// active_mask shapes as DUMMY — and it holds two entries while three shells
// arrive: a routing that queued them would overflow it and latch a named error.

// Device-side execution storage is not guaranteed to be zero-initialized.
// Localization plus materialize must produce a valid execution from arbitrary
// initial bytes.
TEST(GraphExecutionMaterialize, DirtyStorageYieldsValidExecution) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x9753;
    std::array<uint8_t, 64> boundary{};

    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    const TestGraphImageObject graph_object(recorded_image);
    OuterHeap heap(recorded_image, 0xAA);
    GraphExecution *execution =
        heap.initialize_execution(graph_object, reinterpret_cast<uint64_t>(boundary.data()), 17);
    ASSERT_NE(execution, nullptr);

    ChipTaskStorage outer{};
    TaskDescriptor &outer_task = outer.task;
    outer_task.task_id = TaskId::make_global(5);
    outer_task.packed_buffer_base = heap.base();
    outer_task.packed_buffer_end = heap.end();
    ChipTaskSlotState &outer_slot = outer.slot;
    outer_slot.task_kind = TaskKind::GRAPH;
    outer_slot.graph_context = execution;

    EXPECT_EQ(static_cast<void *>(execution), heap.execution());
    EXPECT_EQ(
        graph_execution_materialize_slice(outer_slot, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );

    // Every observable scheduling field must be a materialize-written value,
    // not the 0xAA fill: state machine, counters and atomics all start from
    // values only the device side wrote.
    for (int32_t i = 0; i < execution->task_count; ++i) {
        const ChipTaskStorage &storage = execution->task_at(i);
        ASSERT_EQ(execution->task_states[i].load(std::memory_order_relaxed), CHIP_TASK_PENDING);
        ASSERT_EQ(storage.slot.task_kind, TaskKind::KERNEL);
        ASSERT_EQ(storage.slot.completed_subtasks.load(std::memory_order_relaxed), 0);
        ASSERT_EQ(storage.payload.published_block_count.load(std::memory_order_relaxed), 0);
        ASSERT_EQ(storage.payload.tensor_count, 1);
        ASSERT_EQ(storage.payload.scalar_count, 1);
        // A tensor address of 0xAAAAAAAAAAAAAAAA would mean the fill leaked
        // through into a field the scheduler later dereferences.
        ASSERT_NE(storage.payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr, 0xAAAAAAAAAAAAAAAAULL);
        // make_test_graph_image assigns sub-task i the heap offset 64*i, so the
        // packed window starts at outer_base + 64*i, not at outer_base.
        ASSERT_EQ(storage.task.packed_buffer_base, static_cast<void *>(heap.base() + static_cast<size_t>(i) * 64));
    }
    EXPECT_EQ(execution->materialized_tasks, execution->task_count);
    EXPECT_EQ(execution->consumed_tensor_args, 2U);

    // Localize and materialize read the boundary and write sub-task arguments; neither may
    // touch the tensor region past the packed boundary values.
    const std::byte *tail = heap.boundary_tail(1);
    for (size_t i = 0; i < heap.boundary_tail_bytes(1); ++i) {
        ASSERT_EQ(tail[i], std::byte{0}) << "byte " << i << " past the packed boundary";
    }
}

// ============================================================================
// The Graph section as a launch payload: decoded by value, bounded twice,
// and never named by an address one thread could hold after it returns.
// ============================================================================

namespace {

// One Graph object placed at a deliberate offset inside a larger section,
// so a case can misalign the base, truncate the extent, or point a task at the
// wrong place without rebuilding the image.
class SectionBuffer {
public:
    SectionBuffer(const std::vector<std::byte> &recorded_image, size_t lead_bytes, size_t misalign = 0) {
        const size_t object_bytes = sizeof(GraphImageHeader) + recorded_image.size();
        bytes_.assign(misalign + lead_bytes + object_bytes, std::byte{0});
        image_offset_ = lead_bytes + sizeof(GraphImageHeader);
        std::byte *object = bytes_.data() + misalign + lead_bytes;
        GraphImageHeader header{};
        const auto *graph = reinterpret_cast<const Graph *>(recorded_image.data());
        header.magic = GRAPH_IMAGE_OBJECT_MAGIC;
        header.graph_image_bytes = static_cast<uint32_t>(recorded_image.size());
        header.graph_key = graph->graph_key;
        std::memcpy(object, &header, sizeof(header));
        std::memcpy(object + sizeof(GraphImageHeader), recorded_image.data(), recorded_image.size());
        section_ = bytes_.data() + misalign;
        section_bytes_ = lead_bytes + object_bytes;
    }

    GraphImageView view() const {
        GraphImageView v{};
        v.section = section_;
        v.bytes = static_cast<uint32_t>(section_bytes_);
        return v;
    }
    // The same section, cut short so the object no longer fits inside it.
    GraphImageView truncated_view() const {
        GraphImageView v = view();
        v.bytes = static_cast<uint32_t>(image_offset_ + 8);
        return v;
    }
    uint32_t image_offset() const { return static_cast<uint32_t>(image_offset_); }
    std::byte *mutable_section() { return section_; }

private:
    std::vector<std::byte> bytes_;
    std::byte *section_{nullptr};
    size_t section_bytes_{0};
    size_t image_offset_{0};
};

}  // namespace

// A package base RTS hands over carries no alignment promise, so the reader
// copies every value into an aligned local. The same section decodes the same
// way at an odd address as at an even one.
TEST(GraphImageSection, DecodesAtAnUnalignedBase) {
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(0x5151, reinterpret_cast<uint64_t>(boundary.data()));

    SectionBuffer aligned(recorded_image, /*lead_bytes=*/0);
    SectionBuffer misaligned(recorded_image, /*lead_bytes=*/0, /*misalign=*/1);
    ASSERT_NE(reinterpret_cast<uintptr_t>(misaligned.view().section) % alignof(GraphImageHeader), 0U)
        << "this case is only meaningful against a base no type's alignment covers";

    GraphImageValue from_aligned{};
    GraphImageValue from_misaligned{};
    ASSERT_TRUE(graph_image_decode_framed(aligned.view(), aligned.image_offset(), &from_aligned));
    ASSERT_TRUE(graph_image_decode_framed(misaligned.view(), misaligned.image_offset(), &from_misaligned));
    EXPECT_EQ(from_misaligned.graph.graph_key, from_aligned.graph.graph_key);
    EXPECT_EQ(from_misaligned.graph.total_bytes, from_aligned.graph.total_bytes);
    EXPECT_EQ(from_misaligned.graph.task_count, from_aligned.graph.task_count);
    EXPECT_EQ(from_misaligned.graph.edge_count, from_aligned.graph.edge_count);

    // And an element read out of that misaligned image agrees too.
    GraphSubTask task{};
    ASSERT_TRUE(
        graph_image_load_element<GraphSubTask>(
            misaligned.view(), from_misaligned, from_misaligned.graph.off_sub_tasks, from_misaligned.graph.task_count,
            0, &task
        )
    );
    EXPECT_EQ(task.tensor_count, 1);
}

// Every read is bounded against the framed object *and* the section, because a
// corrupt offset can land inside another object that is itself well framed.
TEST(GraphImageSection, RefusesReadsOutsideTheObjectOrTheSection) {
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(0x5252, reinterpret_cast<uint64_t>(boundary.data()));
    SectionBuffer section(recorded_image, /*lead_bytes=*/sizeof(GraphImageHeader) * 2);
    GraphImageValue object{};
    ASSERT_TRUE(graph_image_decode_framed(section.view(), section.image_offset(), &object));

    // An offset of zero is "absent", and one past the image is corrupt.
    uint32_t absolute = 0;
    EXPECT_FALSE(object.absolute(section.view(), 0, 4, &absolute));
    EXPECT_FALSE(object.absolute(section.view(), object.graph.total_bytes, 4, &absolute));
    EXPECT_FALSE(object.absolute(section.view(), object.graph.total_bytes - 2, 4, &absolute));
    EXPECT_TRUE(object.absolute(section.view(), object.graph.off_sub_tasks, 4, &absolute));

    // An element index outside the array, and a count the image cannot hold.
    GraphSubTask task{};
    EXPECT_FALSE(
        graph_image_load_element<GraphSubTask>(
            section.view(), object, object.graph.off_sub_tasks, object.graph.task_count, object.graph.task_count, &task
        )
    );
    EXPECT_FALSE(
        graph_image_load_element<GraphSubTask>(section.view(), object, object.graph.off_sub_tasks, INT32_MAX, 0, &task)
    );

    // A section that no longer contains the object it frames is refused before
    // any offset inside it is used.
    GraphImageValue truncated{};
    EXPECT_FALSE(graph_image_decode_framed(section.truncated_view(), section.image_offset(), &truncated));

    // Framing the object around another Graph, and claiming a size the image
    // does not have, are both rejected by value.
    auto *header = reinterpret_cast<GraphImageHeader *>(
        section.mutable_section() + section.image_offset() - sizeof(GraphImageHeader)
    );
    const uint64_t good_key = header->graph_key;
    header->graph_key = good_key ^ 0xFFULL;
    GraphImageValue reframed{};
    EXPECT_FALSE(graph_image_decode_framed(section.view(), section.image_offset(), &reframed));
    header->graph_key = good_key;
    header->magic = 0;
    EXPECT_FALSE(graph_image_decode_framed(section.view(), section.image_offset(), &reframed));
}

// The localizing thread's package may be gone before a peer traverses the
// graph, so nothing the execution keeps may point into it. The fanin rows and
// indices are its own, and a later slice decodes through the *peer's* view.
TEST(GraphImageSection, ExecutionSurvivesTheLocalizersPackage) {
    constexpr uint64_t GRAPH_KEY_VALUE = 0x5353;
    std::array<uint8_t, 64> boundary{};
    const std::vector<std::byte> recorded_image =
        make_test_graph_image(GRAPH_KEY_VALUE, reinterpret_cast<uint64_t>(boundary.data()));
    const auto *source_graph = reinterpret_cast<const Graph *>(recorded_image.data());

    OuterHeap heap(recorded_image, 0xAA);
    TestGraphImageObject localizer_package(recorded_image);
    GraphExecution *execution =
        heap.initialize_execution(localizer_package, reinterpret_cast<uint64_t>(boundary.data()), 11);
    ASSERT_NE(execution, nullptr);
    ASSERT_EQ(execution->edge_count, source_graph->edge_count);

    // Where the rows and indices actually live. Inside the outer task's heap
    // block, and outside the package they were read from: the two ranges are
    // disjoint, so no later read of these arrays can reach the localizer's
    // arguments whatever happens to them.
    const auto *rows = reinterpret_cast<const std::byte *>(execution->fanin_offsets);
    const size_t rows_bytes = (static_cast<size_t>(execution->task_count) + 1) * sizeof(int32_t);
    const auto *package = localizer_package.mutable_section();
    const std::byte *package_end = package + localizer_package.section_bytes();
    ASSERT_NE(rows, nullptr);
    EXPECT_GE(rows, reinterpret_cast<const std::byte *>(heap.base()));
    EXPECT_LE(rows + rows_bytes, reinterpret_cast<const std::byte *>(heap.end()));
    EXPECT_TRUE(rows + rows_bytes <= package || rows >= package_end) << "the rows overlap the localizer's package";
    if (execution->edge_count != 0) {
        const auto *indices = reinterpret_cast<const std::byte *>(execution->fanin_indices);
        const size_t indices_bytes = static_cast<size_t>(execution->edge_count) * sizeof(uint16_t);
        ASSERT_NE(indices, nullptr);
        EXPECT_GE(indices, reinterpret_cast<const std::byte *>(heap.base()));
        EXPECT_LE(indices + indices_bytes, reinterpret_cast<const std::byte *>(heap.end()));
        EXPECT_TRUE(indices + indices_bytes <= package || indices >= package_end)
            << "the indices overlap the localizer's package";
    }

    std::vector<int32_t> rows_seen(execution->fanin_offsets, execution->fanin_offsets + execution->task_count + 1);
    std::vector<uint16_t> indices_seen(
        execution->fanin_indices, execution->fanin_indices + std::max(execution->edge_count, 0)
    );

    // Poison the source while it is still a live, addressable object: a
    // borrowed pointer reads this, and defined behaviour says so — unlike a
    // freed allocation, where reading it at all is what is undefined.
    std::memset(localizer_package.mutable_section(), 0x7E, localizer_package.section_bytes());

    for (int32_t i = 0; i <= execution->task_count; ++i) {
        EXPECT_EQ(execution->fanin_offsets[i], rows_seen[static_cast<size_t>(i)])
            << "row " << i << " is read from the localizer's package rather than the execution's storage";
    }
    for (int32_t i = 0; i < execution->edge_count; ++i) {
        EXPECT_EQ(execution->fanin_indices[i], indices_seen[static_cast<size_t>(i)])
            << "index " << i << " is read from the localizer's package rather than the execution's storage";
    }

    // A peer thread now materializes the body through its own copy of the same
    // section, which is the only address it may read the image from — and the
    // localizer's copy is poison by now, so a view taken from it could not.
    const TestGraphImageObject peer_package(recorded_image);
    ChipTaskStorage outer{};
    outer.task.task_id = TaskId::make_global(11);
    outer.task.packed_buffer_base = heap.base();
    outer.task.packed_buffer_end = heap.end();
    outer.slot.task_kind = TaskKind::GRAPH;
    outer.slot.graph_context = execution;
    EXPECT_EQ(
        graph_execution_materialize_slice(outer.slot, *execution, peer_package.view(), execution->task_count),
        GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(execution->materialized_tasks, execution->task_count);
}

TEST(GraphExecutionPipeline, ShellDefersTopologyAndPreservesEarlyReadiness) {
    const auto recorded_image = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded_image);
    OuterHeap heap(recorded_image, 0xAA);
    auto *execution = heap.initialize_execution(object, 0x2000, 17, true);
    ASSERT_NE(execution, nullptr);
    EXPECT_EQ(execution->published_tasks.load(), 0);
    EXPECT_EQ(execution->constructed_tasks, 0);
    EXPECT_EQ(
        graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 1),
        GraphMaterializeResult::INVALID
    );
    graph_execution_signal_external_ready(*execution);
    ASSERT_TRUE(graph_execution_prepare_topology(*execution, heap.image()));
    EXPECT_TRUE(graph_execution_external_ready(*execution));
    EXPECT_EQ(execution->published_tasks.load(), 0);
    EXPECT_EQ(execution->fanin_offsets[2], 1);
    EXPECT_EQ(
        graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2),
        GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_TRUE(graph_execution_external_ready(*execution));
}

TEST(GraphExecutionPipeline, RefusesAnOutOfRangeProducerWhenCopyingFanin) {
    auto image = make_test_graph_image(0x1234, 0x1000);
    const auto *graph = reinterpret_cast<const Graph *>(image.data());
    auto *producers = reinterpret_cast<uint16_t *>(image.data() + graph->off_fanin_indices);
    producers[0] = graph->task_count;
    const TestGraphImageObject object(image);
    OuterHeap heap(image);
    EXPECT_EQ(heap.initialize_execution(object, 0x2000, 17), nullptr);
}

TEST(GraphExecutionPipeline, ReplayClearsTopologyAndExternalReadinessPerInvocation) {
    for (auto storage : {GraphArgumentStorage::SCALARS, GraphArgumentStorage::KERNEL_ARGUMENTS}) {
        const auto recorded_image = make_test_graph_image(
            0x1234, 0x1000, 1, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::WITH_TENSOR, storage
        );
        const TestGraphImageObject object(recorded_image);
        OuterHeap heap(recorded_image, 0xAA, storage);
        auto *execution = heap.initialize_execution(object, 0x2000, 17, true);
        ASSERT_NE(execution, nullptr);
        ASSERT_TRUE(graph_execution_prepare_topology(*execution, heap.image()));
        graph_execution_signal_external_ready(*execution);
        graph_execution_mark_completed(*execution);
        execution->retired_tasks.store(execution->task_count);
        auto *next = heap.initialize_execution(object, 0x3000, 23, true);
        ASSERT_EQ(next, execution);
        EXPECT_FALSE(graph_execution_external_ready(*next));
        EXPECT_FALSE(next->topology_prepared);
        EXPECT_EQ(next->published_tasks.load(), 0);
        ASSERT_TRUE(graph_execution_prepare_topology(*next, heap.image()));
        ASSERT_EQ(
            graph_execution_materialize_slice(*next->outer_slot, *next, heap.image(), 2),
            GraphMaterializeResult::MATERIALIZED
        );
        EXPECT_EQ(next->task_at(0).payload.scalar_data()[0], 23U);
        const auto &payload = next->task_at(0).payload;
        EXPECT_EQ(payload.tensor_data<simpler::hbg::KernelTensorData>()[0].buffer.addr, 0x3000U);
    }
}

TEST(GraphExecutionPipeline, IndependentSlotsPrepareWithoutSharingReadinessOrTopology) {
    const auto recorded_image = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded_image);
    OuterHeap first(recorded_image, 0xAA), second(recorded_image, 0xBB);
    auto *a = first.initialize_execution(object, 0x2000, 17, true);
    auto *b = second.initialize_execution(object, 0x3000, 23, true);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(a, b);
    graph_execution_signal_external_ready(*a);
    ASSERT_TRUE(graph_execution_prepare_topology(*b, second.image()));
    EXPECT_FALSE(a->topology_prepared);
    EXPECT_FALSE(graph_execution_external_ready(*b));
    ASSERT_TRUE(graph_execution_prepare_topology(*a, first.image()));
    EXPECT_TRUE(graph_execution_external_ready(*a));
    EXPECT_NE(a->fanin_offsets, b->fanin_offsets);
    EXPECT_EQ(a->published_tasks.load(), 0);
    EXPECT_EQ(b->published_tasks.load(), 0);
}

TEST(GraphExecutionPipeline, PrestageHintResetDoesNotLeakIntoNextInvocation) {
    GraphTaskArgs args;
    EXPECT_FALSE(args.prestage_roots());
    args.set_prestage_roots();
    args.add_scalar(17);
    EXPECT_TRUE(args.prestage_roots());
    args.reset();
    EXPECT_FALSE(args.prestage_roots());
    EXPECT_EQ(args.scalar_count(), 0);
}

TEST(GraphExecutionPipeline, UnhintedExecutionDoesNotTrackUnusedTerminalFrontiers) {
    auto image = make_test_graph_image(0x1234, 0x1000);
    auto *recorded_image = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(image.data() + recorded_image->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_CANDIDATE | ED_FLAG_TRACKED | ED_FLAG_GRAPH_FRONTIER;
    const TestGraphImageObject object(image);
    OuterHeap heap(image);
    auto *execution = heap.initialize_execution(object, 0x2000, 17);
    ASSERT_NE(execution, nullptr);
    auto &shell = *execution->outer_slot;
    ASSERT_EQ(
        graph_execution_materialize_slice(shell, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(execution->task_at(1).slot.ed_flags & (ED_FLAG_GRAPH_FRONTIER | ED_FLAG_TRACKED), 0);
    EXPECT_NE(execution->task_at(1).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    EXPECT_EQ(execution->task_at(0).slot.ed_flags & ED_FLAG_TRACKED, 0);
}

TEST(GraphExecutionPipeline, RequestedProducerTracksEveryKernelPlacement) {
    auto image = make_test_graph_image(0x1234, 0x1000);
    auto *recorded_image = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(image.data() + recorded_image->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_CANDIDATE | ED_FLAG_TRACKED | ED_FLAG_GRAPH_FRONTIER;
    const TestGraphImageObject object(image);
    OuterHeap heap(image);
    auto *execution = heap.initialize_execution(object, 0x2000, 17);
    ASSERT_NE(execution, nullptr);
    auto &shell = *execution->outer_slot;
    shell.ed_flags |= ED_FLAG_GRAPH_PRESTAGE_PRODUCER;
    ASSERT_EQ(
        graph_execution_materialize_slice(shell, *execution, heap.image(), 2), GraphMaterializeResult::MATERIALIZED
    );
    EXPECT_EQ(
        execution->task_at(1).slot.ed_flags & (ED_FLAG_GRAPH_FRONTIER | ED_FLAG_TRACKED),
        ED_FLAG_GRAPH_FRONTIER | ED_FLAG_TRACKED
    );
    EXPECT_EQ(execution->task_at(0).slot.ed_flags, ED_FLAG_TRACKED);
}
