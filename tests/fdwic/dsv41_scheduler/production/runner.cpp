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

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "chip_worker.h"
#include "chip_run_lane.h"
#include "callable.h"
#include "host_log.h"

namespace fs = std::filesystem;

namespace {
std::vector<uint8_t> read_binary(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("Cannot read " + path.string());
    const auto length = stream.tellg();
    if (length < 0) throw std::runtime_error("Cannot size " + path.string());
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    stream.seekg(0);
    if (!bytes.empty() && !stream.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
        throw std::runtime_error("Incomplete read " + path.string());
    return bytes;
}

template <class T>
T read(std::istream &stream) {
    T value;
    if (!(stream >> value)) throw std::runtime_error("Incomplete native input manifest");
    return value;
}

CoreAsyncCapability read_capability(std::istream &stream) {
    // Each kernel occupies one manifest row. An omitted declaration must not
    // consume the next kernel's ID as a version field.
    std::string row;
    std::getline(stream, row);
    std::istringstream fields(row);
    CoreAsyncCapability value{};
    fields >> std::ws;
    if (fields.eof()) return normalize_core_async_capability(value);
    value.version = read<uint32_t>(fields);
    const auto mode = read<uint32_t>(fields);
    const auto capacity = read<uint32_t>(fields);
    const auto types = read<uint32_t>(fields);
    fields >> std::ws;
    if (!fields.eof() || mode > UINT8_MAX || capacity > UINT8_MAX || types > UINT8_MAX)
        throw std::runtime_error("Invalid kernel async capability fields");
    value.mode = static_cast<CoreAsyncMode>(mode);
    value.max_conditions = static_cast<uint8_t>(capacity);
    value.condition_types = static_cast<uint8_t>(types);
    return normalize_core_async_capability(value);
}

// Host launch alignment only. Device dependencies and defer_wait remain owned
// by the original kernels and production scheduler.
// A timer sleep here becomes device-side peer wait for the earlier rank.
void host_barrier(const fs::path &output, const std::string &phase, int rank, int ranks) {
    if (ranks == 1) return;
    const auto prefix = output.parent_path() / phase;
    std::ofstream(prefix.string() + "." + std::to_string(rank)).put('1');
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    for (int peer = 0; peer < ranks; ++peer) {
        while (!fs::exists(prefix.string() + "." + std::to_string(peer))) {
            if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Peer did not reach " + phase);
        }
    }
}

struct Buffer {
    uint64_t address;
    size_t bytes;
    bool owned;
    bool repeat;
    std::vector<uint8_t> initial;
    std::vector<uint8_t> host;
};

using DeviceMemset = int (*)(void *, size_t, int32_t, size_t);

DeviceMemset find_device_memset(const fs::path &runtime) {
    // ChipWorker owns the runtime and its dependencies for the lifetime of these transfers.
    void *module = dlopen(runtime.c_str(), RTLD_NOLOAD | RTLD_NOW);
    if (!module) throw std::runtime_error("Cannot inspect loaded runtime: " + runtime.string());
    auto fill = reinterpret_cast<DeviceMemset>(dlsym(module, "aclrtMemset"));
    dlclose(module);
    return fill;
}

void initialize(
    ChipWorker &worker, DeviceMemset fill, uint64_t address, size_t bytes, const std::vector<uint8_t> &value,
    bool repeat
) {
    if (value.empty() || (repeat ? bytes % value.size() != 0 : bytes != value.size())) {
        throw std::runtime_error("Initializer size does not match original tensor");
    }
    constexpr size_t max_chunk = size_t{64} << 20;
    if (!repeat) {
        for (size_t offset = 0; offset < bytes; offset += max_chunk)
            worker.copy_to(
                address + offset, reinterpret_cast<uint64_t>(value.data() + offset), std::min(max_chunk, bytes - offset)
            );
        return;
    }
    if (bytes == 0) return;
    if (fill && std::all_of(value.begin(), value.end(), [&](uint8_t b) {
            return b == value.front();
        })) {
        const int rc = fill(reinterpret_cast<void *>(address), bytes, value.front(), bytes);
        if (rc != 0) throw std::runtime_error("aclrtMemset failed with code " + std::to_string(rc));
        return;
    }
    // A chunk ends on a pattern boundary so it can be reused for every transfer.
    const size_t patterns = std::max(size_t{1}, std::min(bytes, max_chunk) / value.size());
    std::vector<uint8_t> chunk(patterns * value.size());
    std::copy(value.begin(), value.end(), chunk.begin());
    for (size_t filled = value.size(); filled < chunk.size();) {
        const size_t count = std::min(filled, chunk.size() - filled);
        std::copy_n(chunk.data(), count, chunk.data() + filled);
        filled += count;
    }
    for (size_t offset = 0; offset < bytes; offset += chunk.size()) {
        worker.copy_to(
            address + offset, reinterpret_cast<uint64_t>(chunk.data()), std::min(chunk.size(), bytes - offset)
        );
    }
}

int run(int argc, char **argv) {
    if (argc == 3 && std::string(argv[1]) == "--describe-callable") {
        const auto binary = read_binary(argv[2]);
        if (binary.size() < sizeof(ChipCallable)) throw std::runtime_error("Truncated callable");
        const auto *source = reinterpret_cast<const ChipCallable *>(binary.data());
        std::cout << "{\"signature\":[";
        for (int i = 0; i < source->sig_count(); ++i) {
            if (i) std::cout << ',';
            std::cout << static_cast<int>(source->sig(i));
        }
        std::cout << "],\"kernels\":[";
        for (int i = 0; i < source->child_count(); ++i) {
            if (i) std::cout << ',';
            const auto &child = source->child(i);
            std::cout << "{\"id\":" << source->child_func_ids_[i] << ",\"signature\":[";
            for (int j = 0; j < child.sig_count(); ++j) {
                if (j) std::cout << ',';
                std::cout << static_cast<int>(child.sig(j));
            }
            std::cout << "]}";
        }
        std::cout << "]}\n";
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--declare-async-capabilities") {
        auto packed = read_binary(argv[2]);
        if (packed.size() < offsetof(ChipCallable, storage_))
            throw std::runtime_error("Truncated callable for completion declaration");
        std::ifstream declarations(argv[3]);
        std::unordered_map<int32_t, CoreAsyncCapability> capabilities;
        const auto count = read<size_t>(declarations);
        for (size_t i = 0; i < count; ++i) {
            const auto id = read<int32_t>(declarations);
            if (!capabilities.emplace(id, read_capability(declarations)).second)
                throw std::runtime_error("Duplicate kernel completion declaration");
        }
        const auto *callable = reinterpret_cast<const ChipCallable *>(packed.data());
        const size_t storage_size = packed.size() - offsetof(ChipCallable, storage_);
        if (callable->child_count() < 0 || callable->child_count() > ChipCallable::MAX_CHILDREN ||
            callable->wire_version_ != CHIP_CALLABLE_WIRE_VERSION || callable->binary_size() > storage_size)
            throw std::runtime_error("Invalid callable layout for completion declaration");
        if (count != static_cast<size_t>(callable->child_count()))
            throw std::runtime_error("Completion declarations must cover every registered kernel");
        std::cout << '[';
        for (int i = 0; i < callable->child_count(); ++i) {
            const auto id = callable->child_func_ids_[i];
            const auto declaration = capabilities.find(id);
            if (declaration == capabilities.end()) throw std::runtime_error("Missing kernel completion declaration");
            const auto relative = callable->child_offset(i);
            if (relative % CALLABLE_ALIGN != 0 || relative < callable->binary_size() || relative > storage_size ||
                CoreCallable::binary_data_offset() > storage_size - relative)
                throw std::runtime_error("Truncated kernel for completion declaration");
            const auto *old = &callable->child(i);
            if (old->binary_size() > storage_size - relative - CoreCallable::binary_data_offset())
                throw std::runtime_error("Truncated kernel binary for completion declaration");
            const size_t offset = reinterpret_cast<const uint8_t *>(old) - packed.data();
            auto *child = reinterpret_cast<CoreCallable *>(packed.data() + offset);
            child->async_capability_ = declaration->second;
            if (i != 0) std::cout << ',';
            std::cout << "{\"func_id\":" << id
                      << ",\"metadata_offset\":" << offset + offsetof(CoreCallable, async_capability_)
                      << ",\"binary_offset\":" << offset + CoreCallable::binary_data_offset()
                      << ",\"binary_size\":" << child->binary_size() << '}';
        }
        std::cout << "]\n";
        validate_chip_callable_buffer(packed.data(), packed.size());
        std::ofstream target(argv[4], std::ios::binary);
        target.write(reinterpret_cast<const char *>(packed.data()), packed.size());
        if (!target) throw std::runtime_error("Cannot write declared kernel bundle");
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--assemble-orchestration") {
        std::ifstream manifest(argv[2]);
        auto signature = [&] {
            std::vector<ArgDirection> values;
            const auto count = read<size_t>(manifest);
            for (size_t i = 0; i < count; ++i)
                values.push_back(static_cast<ArgDirection>(read<int>(manifest)));
            return values;
        };
        const auto entry_signature = signature();
        const auto count = read<size_t>(manifest);
        std::vector<int32_t> ids;
        std::vector<std::vector<uint8_t>> children;
        for (size_t i = 0; i < count; ++i) {
            ids.push_back(read<int32_t>(manifest));
            const auto directions = signature();
            std::string path;
            if (!(manifest >> std::quoted(path))) throw std::runtime_error("Missing cached kernel path");
            const auto binary = read_binary(path);
            const auto capability = read_capability(manifest);
            auto child = make_callable<CORE_MAX_TENSOR_ARGS>(
                directions.data(), directions.size(), binary.data(), binary.size(), capability
            );
            children.push_back(std::move(child));
        }
        const auto orchestration = read_binary(argv[3]);
        const auto packed = make_chip_callable(
            entry_signature.data(), entry_signature.size(), "aicpu_orchestration_entry", orchestration.data(),
            orchestration.size(), ids.data(), children.data(), children.size(), "aicpu_orchestration_config"
        );
        std::ofstream target(argv[4], std::ios::binary);
        target.write(reinterpret_cast<const char *>(packed.data()), packed.size());
        if (!target) throw std::runtime_error("Cannot write original kernel bundle");
        return 0;
    }
    if ((argc == 5 || argc == 6) && std::string(argv[1]) == "--repack-orchestration") {
        const auto original = read_binary(argv[2]);
        auto orchestration = read_binary(argv[3]);
        if (original.size() < sizeof(ChipCallable)) throw std::runtime_error("Truncated callable");
        const auto *source = reinterpret_cast<const ChipCallable *>(original.data());
        // The host ELF shares this image with the model's machine code. A
        // smaller test entry must not move every kernel to new I-cache sets.
        if (orchestration.size() > source->binary_size()) {
            constexpr const char *message =
                "Host adapter exceeds original orchestration slot; build it without debug symbols";
            throw std::runtime_error(message);
        }
        orchestration.resize(source->binary_size(), 0);
        std::vector<std::vector<uint8_t>> children;
        for (int i = 0; i < source->child_count(); ++i) {
            const auto &child = source->child(i);
            const auto *begin = reinterpret_cast<const uint8_t *>(&child);
            const auto *end = begin + CoreCallable::binary_data_offset() + child.binary_size();
            if (begin < original.data() || end > original.data() + original.size()) {
                throw std::runtime_error("Truncated original kernel");
            }
            children.emplace_back(begin, end);
        }
        std::vector<ArgDirection> signature(source->signature_, source->signature_ + source->sig_count());
        if (argc == 6) signature.insert(signature.end(), std::stoul(argv[5]), ArgDirection::INOUT);
        const auto packed = make_chip_callable(
            signature.data(), signature.size(), source->func_name(), orchestration.data(), orchestration.size(),
            source->child_func_ids_, children.data(), children.size(), source->config_name()
        );
        const auto *replacement = reinterpret_cast<const ChipCallable *>(packed.data());
        for (int i = 0; i < source->child_count(); ++i) {
            if (replacement->child_offset(i) != source->child_offset(i)) {
                throw std::runtime_error("Original kernel image offsets changed");
            }
        }
        std::ofstream target(argv[4], std::ios::binary);
        target.write(reinterpret_cast<const char *>(packed.data()), packed.size());
        if (!target) throw std::runtime_error("Cannot write repacked callable");
        std::cout << "preserved_original_kernels=" << children.size() << '\n';
        return 0;
    }
    bool materialize = false;
    std::string runtime_name = "host_build_graph";
    if (argc < 10) {
        std::cerr << "usage: native-runner BUNDLE RUNTIME_LIB DEVICE RANK ROOTINFO OUTPUT LEVEL WARMUP ROUNDS "
                     "[--materialize] [--runtime=host_build_graph|percounter|tensormap_and_ringbuffer]\n";
        return 2;
    }
    for (int i = 10; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--materialize") materialize = true;
        else if (option == "--runtime=host_build_graph") runtime_name = "host_build_graph";
        else if (option == "--runtime=percounter") runtime_name = "percounter";
        else if (option == "--runtime=tensormap_and_ringbuffer") runtime_name = "tensormap_and_ringbuffer";
        else throw std::runtime_error("Unknown runner option: " + option);
    }
    const fs::path bundle = argv[1], libraries = argv[2], output = argv[6];
    const int device = std::stoi(argv[3]), rank = std::stoi(argv[4]);
    const bool all_levels = std::string(argv[7]) == "all";
    const int level = all_levels ? 0 : std::stoi(argv[7]), warmup = std::stoi(argv[8]), rounds = std::stoi(argv[9]);
    const bool sliced = fs::exists(bundle / "slice.txt");
    const bool snapshot = fs::exists(bundle / "snapshot.txt");
    if (runtime_name == "tensormap_and_ringbuffer" && !fs::exists(bundle / "tmr.json"))
        throw std::runtime_error("Prepare a TMR bundle before selecting AICPU scheduling");
    if ((snapshot && (!sliced || materialize)) || (materialize && !sliced))
        throw std::runtime_error("Invalid snapshot preparation mode");
    const bool capture_plan = sliced && runtime_name == "percounter" && (level == 2 || all_levels);
    if (sliced) {
        std::ifstream cut(bundle / "slice.txt");
        const auto first = read<std::string>(cut), last = read<std::string>(cut);
        setenv("DSV41_FIRST_TASK", first.c_str(), 1);
        setenv("DSV41_LAST_TASK", last.c_str(), 1);
        auto plan = bundle / ("plan-rank" + std::to_string(rank) + ".bin");
        if (capture_plan) {
            fs::create_directories(output);
            const auto captured = output / "replay-plan.bin";
            fs::copy_file(plan, captured);
            plan = captured;
        }
        setenv("DSV41_PLAN_PATH", plan.c_str(), 1);
    }
    if (level < 0 || level > 4 || warmup < 0 || rounds < 1) {
        throw std::runtime_error("Invalid profiling level or iteration count");
    }
    fs::create_directories(output / "host");
    if (HostLogger::get_instance().adopt_state(HostLogger::get_instance().state()) != 0) {
        throw std::runtime_error("Cannot initialize the native process logger");
    }
    HostLogger::get_instance().set_log_directory((output / "host").c_str());
    HostLogger::get_instance().set_level(simpler::log::LogLevel::TIMING);
    std::ifstream manifest(bundle / ("rank" + std::to_string(rank) + ".txt"));
    const auto input_format = read<std::string>(manifest);
    const bool native_moe = input_format == "DSV41_MOE_V1";
    if (!native_moe && input_format != "DSV41_NATIVE_V1") throw std::runtime_error("Invalid input manifest");
    if (native_moe && (sliced || snapshot || materialize))
        throw std::runtime_error("Native MoE requires the original Host orchestration");
    const int ranks = read<int>(manifest);
    const size_t window_bytes = read<size_t>(manifest);
    if (native_moe && (ranks != 2 || window_bytes == 0))
        throw std::runtime_error("Native MoE requires two communication ranks");
    if (snapshot && (ranks != 1 || window_bytes != 0))
        throw std::runtime_error("Local snapshot must not initialize communication");
    if (rank < 0 || rank >= ranks) throw std::runtime_error("Rank outside original workload");
    ChipWorker worker;
    CallConfig config;
    const uint64_t heaps[] = {2ULL << 30, 2ULL << 30, 1ULL << 30, 512ULL << 20};
    for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
        config.runtime_env.ring_task_window[i] = 262144;
        config.runtime_env.ring_heap[i] = heaps[i];
        config.runtime_env.ring_dep_pool[i] = 131072;
    }
    const auto host_runtime = libraries / runtime_name / "libhost_runtime.so";
    worker.init(
        host_runtime.string(), (libraries / runtime_name / "libaicpu_kernel.so").string(),
        (libraries / runtime_name / "aicore_kernel.o").string(),
        (libraries / "../dispatcher/libsimpler_aicpu_dispatcher.so").string(), device, &config
    );
    const auto fill = find_device_memset(host_runtime);
    uint64_t comm = 0, comm_context = 0, window = 0;
    if (window_bytes != 0) {
        comm = worker.comm_init(rank, ranks, argv[5]);
        comm_context = worker.comm_alloc_windows(comm, window_bytes);
        window = worker.comm_get_local_window_base(comm);
        initialize(worker, fill, window, window_bytes, {0}, true);
    }
    auto callable = read_binary(bundle / "callable.bin");
    const int callable_id = worker.register_callable(callable.data(), callable.size());
    const auto *registered = reinterpret_cast<const ChipCallable *>(callable.data());
    auto writable = [&](size_t index) {
        return registered->sig(index) == ArgDirection::OUT || registered->sig(index) == ArgDirection::INOUT;
    };
    ChipStorageTaskArgs args{};
    std::vector<Buffer> buffers;
    const size_t tensor_count = read<size_t>(manifest);
    buffers.reserve(tensor_count);
    for (size_t i = 0; i < tensor_count; ++i) {
        const std::string kind = read<std::string>(manifest);
        const auto dtype = static_cast<DataType>(read<int>(manifest));
        const size_t bytes = read<size_t>(manifest);
        const uint32_t ndims = read<uint32_t>(manifest);
        if (ndims == 0 || ndims > MAX_TENSOR_DIMS) throw std::runtime_error("Invalid tensor rank");
        uint32_t shape[MAX_TENSOR_DIMS]{};
        for (uint32_t dim = 0; dim < ndims; ++dim)
            shape[dim] = read<uint32_t>(manifest);
        Buffer buffer{};
        buffer.bytes = bytes;
        if (kind == "COMM") {
            const size_t offset = read<size_t>(manifest);
            if (offset > window_bytes || bytes > window_bytes - offset) {
                throw std::runtime_error("Communication view outside original window");
            }
            buffer.address = window + offset;
        } else {
            const bool repeat = read<std::string>(manifest) == "REPEAT";
            auto value = read_binary(bundle / read<std::string>(manifest));
            buffer.repeat = repeat;
            if (kind == "HOST") {
                if (value.empty() || (repeat ? bytes % value.size() != 0 : bytes != value.size())) {
                    throw std::runtime_error("Host initializer size mismatch");
                }
                buffer.host.resize(bytes);
                for (size_t j = 0; j < bytes; ++j)
                    buffer.host[j] = value[repeat ? j % value.size() : j];
                buffer.address = reinterpret_cast<uint64_t>(buffer.host.data());
            } else if (kind == "DEVICE") {
                buffer.owned = true;
                buffer.address = worker.malloc(bytes);
                initialize(worker, fill, buffer.address, bytes, value, repeat);
                if (sliced && writable(i)) buffer.initial = std::move(value);
            } else {
                throw std::runtime_error("Unknown tensor storage kind");
            }
        }
        buffers.push_back(std::move(buffer));
        ChipTensor tensor;
        tensor.init_external(
            reinterpret_cast<void *>(buffers.back().address), bytes, shape, ndims, dtype,
            kind == "HOST" ? AddressSpace::HOST : AddressSpace::DEVICE, TensorTransfer::NONE
        );
        args.add_tensor(tensor);
    }
    const size_t scalar_count = read<size_t>(manifest);
    for (size_t i = 0; i < scalar_count; ++i) {
        const auto kind = read<std::string>(manifest);
        if (kind == "RANK") args.add_scalar(rank);
        else if (kind == "COMM") args.add_scalar(comm_context);
        else if (kind == "VALUE") args.add_scalar(read<uint64_t>(manifest));
        else throw std::runtime_error("Unknown scalar kind");
    }
    if (sliced) args.add_scalar(0);
    if (read<std::string>(manifest) != "VALIDATE_ZERO") throw std::runtime_error("Missing original output check");
    std::vector<size_t> checked;
    const auto check_count = read<size_t>(manifest);
    for (size_t i = 0; i < check_count; ++i) {
        const auto index = read<size_t>(manifest);
        if (index >= buffers.size()) throw std::runtime_error("Invalid output index");
        checked.push_back(index);
    }
    auto reset_inputs = [&] {
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto &buffer = buffers[i];
            if (buffer.owned && writable(i))
                initialize(worker, fill, buffer.address, buffer.bytes, buffer.initial, buffer.repeat);
        }
        if (window_bytes) initialize(worker, fill, window, window_bytes, {0}, true);
    };
    // Reference files contain raw bytes or one repeated byte; validation compares data directly.
    auto read_buffer = [&](const Buffer &buffer) {
        std::vector<uint8_t> value(buffer.bytes);
        worker.copy_from(reinterpret_cast<uint64_t>(value.data()), buffer.address, value.size());
        return value;
    };
    auto save_value = [&](const fs::path &path, const std::vector<uint8_t> &value, bool allow_repeat = true) {
        const bool repeat =
            allow_repeat && !value.empty() && std::all_of(value.begin(), value.end(), [&](uint8_t byte) {
                return byte == value.front();
            });
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char *>(value.data()), repeat ? 1 : value.size());
        if (!stream) throw std::runtime_error("Cannot save boundary data");
        return repeat;
    };
    const auto reference_dir = snapshot ? bundle / "reference" : output / "reference-data";
    auto save_reference = [&] {
        fs::create_directories(reference_dir);
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (writable(i) && buffers[i].host.empty())
                save_value(reference_dir / (std::to_string(i) + ".bin"), read_buffer(buffers[i]));
        }
    };
    auto check_reference = [&] {
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (!writable(i) || !buffers[i].host.empty()) continue;
            const auto expected = read_binary(reference_dir / (std::to_string(i) + ".bin"));
            const auto actual = read_buffer(buffers[i]);
            const bool equal = expected.size() == 1 ? std::all_of(
                                                          actual.begin(), actual.end(),
                                                          [&](uint8_t byte) {
                                                              return byte == expected.front();
                                                          }
                                                      ) :
                                                      actual == expected;
            if (!equal) {
                const auto mismatch = output / ("validation-failure-buffer-" + std::to_string(i) + ".bin");
                save_value(mismatch, actual, false);
                throw std::runtime_error(
                    "Isolated case differs from original prefix + case at buffer " + std::to_string(i) +
                    "; actual bytes saved to " + mismatch.string()
                );
            }
        }
    };
    auto save_inputs = [&] {
        fs::create_directories(output / "inputs");
        std::ofstream manifest(output / "inputs.txt");
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (!buffers[i].owned || !writable(i)) continue;
            const bool repeat = save_value(output / "inputs" / (std::to_string(i) + ".bin"), read_buffer(buffers[i]));
            manifest << i << ' ' << (repeat ? "REPEAT" : "RAW") << '\n';
        }
        if (!manifest) throw std::runtime_error("Cannot save boundary manifest");
    };
    uint64_t launch_generation = 0;
    auto launch = [&](uint64_t phase, int profiling, const std::string &label) {
        config.enable_chip_swimlane = profiling;
        config.enable_dep_gen = profiling != 0;
        const auto directory = output / label;
        fs::create_directories(directory);
        if (directory.string().size() >= sizeof(config.output_prefix)) throw std::runtime_error("Output path too long");
        std::strcpy(config.output_prefix, directory.c_str());
        setenv("DSV41_MAPPING_PATH", (directory / "source-task-map.txt").c_str(), 1);
        if (sliced) args.scalars_[scalar_count] = phase;
        const auto run = worker.prepare_native_run(callable_id, &args, config, {0, 0, ++launch_generation});
        try {
            // Both ranks finish Host binding and image upload before either
            // enters Device execution; peer preparation is outside this sample.
            host_barrier(output, "launch-" + label, rank, ranks);
            if (worker.launch_native_run(run) != ChipWorker::NativeLaunch::Launched)
                throw std::runtime_error("Native launch did not acquire diagnostic credit");
            worker.wait_native_run(run);
        } catch (...) {
            const auto error = std::current_exception();
            try {
                worker.finalize_native_run(run);
            } catch (...) {}
            std::rethrow_exception(error);
        }
        worker.finalize_native_run(run);
        const auto mode = worker.last_scheduler_runtime_mode();
        const bool supported = runtime_name == "tensormap_and_ringbuffer" ? mode == 0 :
                               runtime_name == "percounter"               ? mode == 5 :
                                                                            (mode == 1 || mode == 2);
        if (!supported) throw std::runtime_error("Unexpected scheduler mode: " + std::to_string(mode));
        host_barrier(output, "complete-" + label, rank, ranks);
        return mode;
    };
    if (sliced && !snapshot) {
        launch(0, 0, "reference");
        save_reference();
        host_barrier(output, "reference-checked", rank, ranks);
    }
    for (int iteration = 0; iteration < warmup + rounds + (all_levels ? 2 : 0); ++iteration) {
        if (sliced) {
            reset_inputs();
            if (!snapshot) launch(1, 0, "prefix" + std::to_string(iteration));
            if (materialize && rank == 0 && iteration == 0) save_inputs();
        }
        // A single-level run warms the same collection path that it measures.
        int profiling = level;
        if (all_levels && iteration >= warmup + rounds) profiling = iteration == warmup + rounds ? 1 : 3;
        const auto mode = launch(2, profiling, "run" + std::to_string(iteration));
        if (sliced) check_reference();
        for (auto index : checked) {
            const auto &buffer = buffers[index];
            std::vector<uint8_t> actual(buffer.bytes);
            worker.copy_from(reinterpret_cast<uint64_t>(actual.data()), buffer.address, actual.size());
            if (std::any_of(actual.begin(), actual.end(), [](uint8_t byte) {
                    return byte != 0;
                })) {
                throw std::runtime_error("Original zero-weight output check failed");
            }
        }
        std::cout << "run=" << iteration << " scheduler_mode=" << mode << " profiling=" << profiling
                  << " warmup=" << (iteration < warmup) << '\n'
                  << std::flush;
        host_barrier(output, "checked" + std::to_string(iteration), rank, ranks);
    }
    worker.unregister_callable(callable_id);
    for (const auto &buffer : buffers) {
        if (buffer.owned) worker.free(buffer.address);
    }
    if (comm != 0) {
        host_barrier(output, "finished", rank, ranks);
        worker.comm_destroy(comm);
    }
    worker.finalize();
    HostLogger::get_instance().flush();
    std::ofstream result(output / "result.json");
    result << "{\"passed\":true,\"device\":" << device << ",\"rank\":" << rank << ",\"runtime\":\"" << runtime_name
           << "\""
           << ",\"original_kernels\":" << registered->child_count()
           << ",\"isolated_case\":" << (sliced ? "true" : "false")
           << ",\"validated_against_fused_prefix\":" << (sliced ? "true" : "false") << ",\"warmup\":" << warmup
           << ",\"rounds\":" << rounds << ",\"snapshot_inputs\":" << (snapshot ? "true" : "false")
           << ",\"ranks\":" << ranks << ",\"execution\":\"" << (native_moe ? "native_moe_host_control" : "replay")
           << "\""
           << ",\"numerical_validation\":" << (native_moe ? "false" : "true") << "}\n";
    return 0;
}
}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
