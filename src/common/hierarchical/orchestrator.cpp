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

#include "orchestrator.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "../utils/program_input_layout.h"
#include "remote_endpoint.h"
#include "remote_wire.h"
#include "scheduler.h"
#include "worker_manager.h"

void Orchestrator::init(
    TensorMap *tensormap, Ring *allocator, Scope *scope, ReadyQueue *ready_sub_queue,
    NextLevelReadyQueues *ready_next_level_queues, WorkerManager *manager, std::function<void()> ready_notify_cb,
    DirectedSubReadyQueues *targeted_sub_queues
) {
    tensormap_ = tensormap;
    allocator_ = allocator;
    scope_ = scope;
    ready_sub_queue_ = ready_sub_queue;
    targeted_sub_queues_ = targeted_sub_queues;
    ready_next_level_queues_ = ready_next_level_queues;
    manager_ = manager;
    ready_notify_cb_ = std::move(ready_notify_cb);
}

bool Orchestrator::is_terminal(RunPhase phase) { return phase == RunPhase::COMPLETED || phase == RunPhase::FAILED; }

bool Orchestrator::off_scheduler() const {
    return scheduler_ && scheduler_->running() && !scheduler_->on_scheduler_thread();
}

namespace {
constexpr size_t kReclaimBatch = 16;

std::string failure_message(const std::exception_ptr &error, const char *fallback) {
    if (error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception &e) {
            return e.what();
        } catch (...) {}
    }
    return fallback;
}

// Keep a synchronous publication failure even if the user callback catches it.
void record_build_error(RunState &run, std::exception_ptr error) {
    std::lock_guard<std::mutex> lk(run.completion_mu);
    if (!run.submit_build_error) run.submit_build_error = std::move(error);
}

bool matches_mpi_member(
    const TaskSlotState &task, int32_t member, const RunState::DomainIdentity &domain, WorkerManager &manager
) {
    const auto &sidecar = task.remote_sidecar_for(member);
    if (!sidecar.inline_payload.empty() || sidecar.domain_contexts.empty()) return false;
    const auto &args = task.args(member);
    if (!args.ccu_bindings().empty() || sidecar.tensors.size() != static_cast<size_t>(args.tensor_count()))
        return false;
    const int32_t chip = task.target_worker_id(member);
    const auto *worker = manager.get_worker_by_id(WorkerType::NEXT_LEVEL, chip);
    if (!worker) return false;
    const auto &caps = worker->caps();
    if (caps.kind != WorkerEndpointKind::REMOTE_L2 || !caps.supports_frame_staging || caps.max_inflight_tasks < 2)
        return false;
    // Submission validates Device references and pins shared Host mappings.
    // The endpoint withholds native preparation until each Host FD is imported.
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto index = static_cast<size_t>(i);
        const auto &tensor = sidecar.tensors[index];
        const auto &buffer = args.tensor(i).buffer;
        if (args.transfer(i) == TensorTransfer::MAP || !buffer.nbytes || !buffer.identity.generation) return false;
        if (!tensor.present) {
            if (!task.remote_sidecar_for(0).prepare_host || index >= sidecar.host_fds.size() ||
                sidecar.host_fds[index] < 0 || buffer.backend_kind != static_cast<uint8_t>(BackendKind::FORK_SHM)) {
                return false;
            }
        } else if (buffer.backend_kind != static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR) ||
                   tensor.desc.address_space != RemoteAddressSpace::REMOTE_DEVICE ||
                   tensor.desc.owner_worker_id != chip || !tensor.desc.generation || !tensor.desc.nbytes) {
            return false;
        }
    }
    return std::all_of(sidecar.domain_contexts.begin(), sidecar.domain_contexts.end(), [&](const auto &binding) {
        return binding.generation && binding.scalar_index < static_cast<uint32_t>(args.scalar_count()) &&
               std::tie(binding.owner_instance_id, binding.domain_id, binding.generation) == domain;
    });
}

bool matches_retained_mpi_domain(
    const TaskSlotState &task, const RunState::DomainIdentity &domain, WorkerManager &manager
) {
    // The first sidecar owns the group's Host reservation. Bindings and FDs are per member.
    if (task.worker_type != WorkerType::NEXT_LEVEL || task.callable.kind != CallableKind::CHIP_CALLABLE ||
        task.callable.target_namespace != TargetNamespace::LOCAL_CHIP || task.remote_sidecar_for(0).stage_bytes ||
        task.target_worker_ids.size() != static_cast<size_t>(task.group_size()))
        return false;
    for (int32_t i = 0; i < task.group_size(); ++i) {
        if (!matches_mpi_member(task, i, domain, manager)) return false;
    }
    return true;
}

void check_cancel_cleanup(const RunState &run) {
    if (!run.cancel_cleanup_failed) return;
    constexpr const char *reason = "parent cancellation cleanup failed";
    try {
        if (run.first_error) std::rethrow_exception(run.first_error);
    } catch (const std::exception &exc) {
        throw ParentCancelCleanupFailed(std::string(exc.what()) + ": " + reason);
    } catch (...) {
        // The run retains the original exception even when it has no diagnostic text.
    }
    throw ParentCancelCleanupFailed(std::string("parent dispatch failed (peer error 108): ") + reason);
}
}  // namespace

bool Orchestrator::acceptance_ready(const RunState &run) {
    check_cancel_cleanup(run);
    return run.submission_closed && (run.pending_accepts.load(std::memory_order_acquire) == 0 ||
                                     is_terminal(run.phase.load(std::memory_order_acquire)));
}

std::shared_ptr<RunState> Orchestrator::find_run(RunId run_id) const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    auto it = runs_.find(run_id);
    return it == runs_.end() ? nullptr : it->second;
}

std::shared_ptr<RunState> Orchestrator::get_run(RunId run_id) const {
    auto run = find_run(run_id);
    if (run == nullptr) throw std::invalid_argument("Orchestrator: unknown run id");
    return run;
}

std::shared_ptr<RunState> Orchestrator::current_building_run() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    auto it = runs_.find(building_run_id_);
    if (building_run_id_ == INVALID_RUN_ID || it == runs_.end()) {
        throw std::logic_error("Orchestrator: task submission requires an active run");
    }
    if (it->second->declaration) {
        throw std::logic_error("Orchestrator: run resources are sealed");
    }
    return it->second;
}

void Orchestrator::seal_run_resources(
    RunId run_id, const std::vector<uint64_t> &domain_allocation_ids, bool complete, bool runtime_resources_retained,
    std::optional<RunState::DomainIdentity> retained_mpi_domain
) {
    std::lock_guard<std::mutex> lk(runs_mu_);
    auto it = runs_.find(run_id);
    if (it == runs_.end() || building_run_id_ != run_id || it->second->declaration) {
        throw std::logic_error("Orchestrator::seal_run_resources: requires an unsealed building run");
    }
    if (scope_->depth() != 0) {
        throw std::logic_error("Orchestrator::seal_run_resources: close scopes before sealing");
    }
    auto &run = *it->second;
    run.domain_resources = domain_allocation_ids;
    run.declaration = RunState::ResourceDeclaration{complete, runtime_resources_retained, retained_mpi_domain};
}

void Orchestrator::finalize_resources(RunState &run) {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (!run.declaration) return;
    const auto &[complete, runtime_resources_retained, retained_mpi_domain] = *run.declaration;
    auto &domains = run.domain_resources;
    std::sort(domains.begin(), domains.end());
    domains.erase(std::unique(domains.begin(), domains.end()), domains.end());
    run.resources_complete = complete && run.native_resources_complete && !retained_mpi_domain;
    // A retained suffix cannot prove that the entire run used a chip only once.
    if (runtime_resources_retained && run.retired.empty() && (run.native_resources_complete || retained_mpi_domain) &&
        manager_) {
        auto chips = manager_->next_level_worker_ids();
        std::sort(chips.begin(), chips.end());
        std::vector<int32_t> targets;
        targets.reserve(chips.size());
        for (auto slot : run.task_slots) {
            const auto &task = slot_state(slot);
            if (task.run_id != run.id || task.target_worker_ids.empty() ||
                task.target_worker_ids.size() > chips.size() - targets.size() || task.config.diagnostics_any() ||
                task.fanin_count.load(std::memory_order_acquire) != 0 ||
                (retained_mpi_domain && !matches_retained_mpi_domain(task, *retained_mpi_domain, *manager_))) {
                targets.clear();
                break;
            }
            // Sort a copy only. The original order maps logical ranks to their arguments.
            targets.insert(targets.end(), task.target_worker_ids.begin(), task.target_worker_ids.end());
        }
        std::sort(targets.begin(), targets.end());
        const bool targets_are_distinct = std::adjacent_find(targets.begin(), targets.end()) == targets.end();
        const bool targets_are_configured = std::includes(chips.begin(), chips.end(), targets.begin(), targets.end());
        if (!targets.empty() && targets_are_distinct && targets_are_configured) {
            run.ordered_chips = std::move(targets);
            run.ordered_mpi_domain = retained_mpi_domain;
        }
    }
    // Only a single ordinary L3 child call has a complete subtree footprint.
    // Explicit allocations, helpers and a retired prefix invalidate this proof.
    if (run.task_slots.size() == 1 && run.retired.empty() && !run.used_direct_control && run.domain_resources.empty() &&
        !retained_mpi_domain) {
        const auto &task = slot_state(run.task_slots.front());
        if (task.worker_type == WorkerType::NEXT_LEVEL && !task.is_group() && task.target_worker_ids.size() == 1 &&
            task.callable.kind != CallableKind::CHIP_CALLABLE && !task.config.diagnostics_any() &&
            task.remote_sidecar_for(0).domain_contexts.empty()) {
            run.single_subtree = task.target_worker_id(0);
        }
    }
    run.resource_sealed = true;
}

namespace {

void merge_envelope(
    BufferIndex<RunState::TensorResource> &resources, const CanonicalIdentity &id, const RunState::TensorResource &value
) {
    auto [entry, inserted] = resources.insert(id, value);
    if (!inserted) entry->include(value);
}

bool record_resource(
    BufferIndex<RunState::TensorResource> &resources, const Tensor &view, TensorArgType tag, int32_t target
) {
    const auto &d = view.buffer;
    if (!d.nbytes || !d.identity.generation || d.backend_kind == static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR))
        return false;
    // Host helpers can observe the entire backing, including bytes outside the view.
    const auto origin = host_window_origin(d);
    const auto bytes = d.address_space == static_cast<uint8_t>(AddressSpace::DEVICE) ?
                           tensor_byte_range(view) :
                           TensorByteRange{origin, origin + d.nbytes};
    merge_envelope(resources, d.identity, {bytes, target, tag_writes(tag)});
    return true;
}

TensorKey local_tensor_key(const BufferDescriptor &d, int32_t target) {
    return d.address_space == static_cast<uint8_t>(AddressSpace::DEVICE) ? TensorKey::local_child(d.identity, target) :
                                                                           TensorKey::local_host(d.identity);
}

}  // namespace

void GroupAccess::add(const Tensor &view, TensorArgType tag, int32_t target, bool no_dep) {
    if (complete && !record_resource(resources, view, tag, target)) complete = false;
    if (!view.buffer.nbytes) return;
    if (!reads_collected && tag == TensorArgType::INPUT) return;
    dependencies.add(local_tensor_key(view.buffer, target), tensor_footprint(view), tag, reads_collected, no_dep);
}

struct Orchestrator::Inputs {
    const std::vector<TaskArgs> &args;
    const LocalGroupTemplate *group_template;
    const ProgramHostInputs &host;
    mutable int64_t merge_ns{};

    size_t size() const { return group_template ? group_template->workers.size() : args.size(); }
    size_t tensor_count() const {
        if (group_template) return group_template->plan->tensors.size() * size();
        size_t count = 0;
        for (const auto &member : args)
            count += member.tensor_count();
        return count;
    }
    int32_t tensor_count(size_t rank) const {
        return group_template ? static_cast<int32_t>(group_template->plan->tensors.size()) : args[rank].tensor_count();
    }
    TensorArgType tag(size_t rank, int32_t i) const {
        return group_template ? group_template->plan->tensors[i].tag : args[rank].tag(i);
    }
    TensorTransfer host_transfer(size_t rank, int32_t i) const {
        return group_template ? group_template->plan->tensors[i].transfer.value_or(TensorTransfer::H2D) :
                                args[rank].transfer(i);
    }
    const Tensor &tensor(size_t rank, int32_t i, Tensor &scratch) const {
        if (!group_template) return args[rank].tensor(i);
        const auto &column = group_template->plan->tensors[i];
        const Tensor &src = column.sources[column.per_rank ? rank : 0];
        if (!column.offset_bytes && !column.rank_stride_bytes) return src;
        scratch = column.view(rank, size());
        return scratch;
    }
};

void Orchestrator::set_program_input_pool(
    int32_t worker_id, uint64_t address, size_t bytes, const CanonicalIdentity &identity
) {
    if (!address || !bytes || bytes > INT32_MAX || address % RetainedTempBump::kAlignment ||
        bytes > UINTPTR_MAX - address)
        throw std::invalid_argument("Program input mapping must be nonempty and aligned");
    BufferDescriptor descriptor{};
    descriptor.magic = BUFFER_DESCRIPTOR_MAGIC;
    descriptor.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    descriptor.access = static_cast<uint8_t>(AccessMode::READWRITE);
    descriptor.identity = identity;
    descriptor.nbytes = bytes;
    descriptor.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM);
    descriptor.body_len = sizeof(address);
    std::memcpy(descriptor.body, &address, sizeof(address));
    validate_buffer_descriptor(descriptor);
    if (!input_pools_.emplace(worker_id, ProgramInputPool{descriptor, reinterpret_cast<uint8_t *>(address), {}}).second)
        throw std::invalid_argument("Program input mapping already registered for worker");
}

// The builder is the only creator of leases. Reuse requires an explicit
// release from the task owner, paired with the range's acquire read.
ProgramInputLease Orchestrator::ProgramInputPool::reserve(size_t bytes) {
    size_t start = 0;
    auto it = active.begin();
    while (it != active.end()) {
        const auto &occupied = *it;
        if (occupied->reusable()) {
            it = active.erase(it);
            continue;
        }
        if (bytes <= occupied->begin - start) break;
        start = occupied->end;
        ++it;
    }
    if (bytes > descriptor.nbytes - start) return {};
    auto range = std::make_shared<ProgramInputRange>(start, start + bytes);
    ProgramInputLease lease(range);
    active.insert(it, std::move(range));
    return lease;
}

struct Orchestrator::HostSnapshot {
    struct Copy {
        Tensor source;
        uint64_t origin;
        uint64_t heap_offset;
        size_t bytes;
    };
    struct Binding {
        size_t rank;
        int32_t index;
        size_t source;
        const ProgramInputPool *pool;
        size_t offset;
    };
    std::vector<Copy> copies;
    std::vector<Binding> bindings;
    std::vector<ProgramInputLease> packs;
    uint64_t bytes{0};

    static TensorByteRange host_va_range(const Tensor &tensor) {
        uint64_t base;
        std::memcpy(&base, tensor.buffer.body, sizeof(base));
        const auto bytes = tensor_extent_bytes(tensor);
        if (base > UINTPTR_MAX || tensor.byte_offset > UINTPTR_MAX - base ||
            bytes > UINTPTR_MAX - base - tensor.byte_offset)
            throw std::invalid_argument("Host input address range overflows");
        const auto start = base + tensor.byte_offset;
        return {start, start + bytes};
    }

    void bind(
        const Inputs &inputs, Ring &ring, const AllocResult &allocation, std::vector<TaskArgs> &args,
        GroupWireBindings *group = nullptr
    ) const {
        auto store = [&](const Copy &copy, uint8_t *dst) {
            if (is_host_va_buffer(copy.source.buffer)) {
                const auto source = host_va_range(copy.source);
                std::memcpy(dst, reinterpret_cast<const void *>(source.begin), copy.bytes);
            } else {
                inputs.host.copy(copy.source, dst, copy.bytes);
            }
        };
        BufferDescriptor heap{};
        size_t start = 0;
        if (bytes) {
            auto *destination = static_cast<uint8_t *>(allocation.heap_ptr);
            const auto base = reinterpret_cast<uintptr_t>(ring.heap_base(allocation.ring_idx));
            start = reinterpret_cast<uintptr_t>(destination) - base;
            heap = ring.shared_descriptor(
                base, ring.heap_size(allocation.ring_idx), inputs.host.heap_identity(allocation.ring_idx)
            );
            for (const auto &copy : copies)
                if (copy.heap_offset != SIZE_MAX) store(copy, destination + copy.heap_offset);
        }

        if (group) group->columns.resize(inputs.group_template->plan->tensors.size());
        for (const auto &[rank, index, source, pool, offset] : bindings) {
            const auto &copy = copies[source];
            if (pool) {
                auto *dst = pool->base + offset;
                store(copy, dst);
                std::memset(dst + copy.bytes, 0, RetainedTempBump::align_up(copy.bytes) - copy.bytes);
            }
            const auto &buffer = pool ? pool->descriptor : heap;
            const auto byte_offset = pool ? offset : start + copy.heap_offset;
            if (!group) {
                // Discard any original MPI storage reference after dependency inference.
                auto target = inputs.args[rank].tensor(index);
                target.buffer = buffer;
                target.byte_offset = byte_offset;
                args[rank].set_tensor(index, target);
                continue;
            }
            const auto &column = inputs.group_template->plan->tensors[index];
            auto &addresses = group->columns[index];
            // Heap broadcasts share one address until a rank uses its own DMA pack.
            if (addresses.empty()) {
                const bool expand = pool || column.per_rank || column.offset_bytes || column.rank_stride_bytes;
                addresses.resize(expand ? inputs.size() : 1);
            } else if (pool && addresses.size() == 1 && inputs.size() > 1) {
                addresses.resize(inputs.size(), addresses.front());
            }
            addresses[addresses.size() == 1 ? 0 : rank] = GroupWireBindings::Address{buffer, byte_offset};
        }
    }
};

Orchestrator::HostSnapshot
Orchestrator::plan_host_snapshot(const Inputs &inputs, const std::vector<int32_t> *local_targets) {
    HostSnapshot result;
    if (!inputs.host.heap_identity) return result;

    std::vector<TaskSlot> producers;
    auto pending = [&](const Tensor &view) {
        if (tensormap_->empty()) return false;
        // Copying the contiguous extent also reads the gaps of a strided view.
        const auto bytes = tensor_footprint(view).range();
        producers.clear();
        // The registry lock keeps producer slots alive across feedback retirement.
        std::lock_guard<std::mutex> lock(runs_mu_);
        for (const auto id : run_fifo_) {
            tensormap_->lookup_host_writes(id, view.buffer.identity, bytes, producers);
        }
        for (TaskSlot slot : producers) {
            auto *producer = allocator_->slot_state(slot);
            if (!producer) continue;
            const auto state = producer->state.load(std::memory_order_acquire);
            if (state != TaskState::COMPLETED && state != TaskState::CONSUMED) return true;
        }
        return false;
    };

    std::unordered_multimap<CanonicalIdentity, size_t, CanonicalIdentityHash> ranges;
    std::vector<int32_t> writers;
    for (size_t rank = 0; rank < inputs.size(); ++rank) {
        auto it = local_targets ? input_pools_.find((*local_targets)[rank]) : input_pools_.end();
        auto *pool = it == input_pools_.end() ? nullptr : &it->second;
        ProgramInputLayout layout;
        writers.clear();
        for (int32_t i = 0; i < inputs.tensor_count(rank); ++i) {
            if (!tag_writes(inputs.tag(rank, i))) continue;
            Tensor scratch;
            const auto &view = inputs.tensor(rank, i, scratch);
            if (view.buffer.address_space != static_cast<uint8_t>(AddressSpace::HOST)) continue;
            writers.push_back(i);
            if (pool && inputs.tag(rank, i) == TensorArgType::INOUT &&
                inputs.host_transfer(rank, i) == TensorTransfer::H2D) {
                validate_tensor(view);
                layout.add(ArgDirection::INOUT, tensor_extent_bytes(view));
            }
        }
        const auto first_binding = result.bindings.size();
        for (int32_t i = 0; i < inputs.tensor_count(rank); ++i) {
            if (inputs.tag(rank, i) != TensorArgType::INPUT) continue;
            Tensor scratch;
            const auto &view = inputs.tensor(rank, i, scratch);
            if (view.buffer.address_space != static_cast<uint8_t>(AddressSpace::HOST) ||
                view.buffer.backend_kind == static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR))
                continue;
            const auto transfer = inputs.host_transfer(rank, i);
            if (transfer == TensorTransfer::MAP) continue;
            validate_tensor(view);
            const auto extent = tensor_extent_bytes(view);
            const auto offset = transfer == TensorTransfer::H2D ? layout.add(ArgDirection::IN, extent) : std::nullopt;
            if (transfer == TensorTransfer::H2D && !offset) continue;
            const bool upload = pool && offset.has_value();
            if (!host_access_permits(static_cast<AccessMode>(view.buffer.access), ArgDirection::IN))
                throw std::invalid_argument("Program input requires a readable Host buffer");
            const auto original = inputs.group_template ? view : inputs.args[rank].storage_view(i);
            // A Host control view and a device upload have independent
            // values. Rebinding must preserve same-transfer alias checks.
            for (int32_t j : writers) {
                const auto other_transfer = inputs.host_transfer(rank, j);
                if (transfer != other_transfer &&
                    !(transfer == TensorTransfer::H2D && other_transfer == TensorTransfer::MAP))
                    continue;
                Tensor other;
                const auto &writer = inputs.tensor(rank, j, other);
                const auto output = inputs.group_template ? writer : inputs.args[rank].storage_view(j);
                // The Host accessor registers the full extent, including any stride gaps.
                if ((original.buffer.identity == output.buffer.identity &&
                     tensor_footprint(original).range().overlaps(tensor_footprint(output).range())) ||
                    (is_host_va_buffer(view.buffer) && is_host_va_buffer(writer.buffer) &&
                     HostSnapshot::host_va_range(view).overlaps(HostSnapshot::host_va_range(writer))))
                    throw std::invalid_argument("overlapping Host arguments with a writer are unsupported");
            }

            auto [first, last] = ranges.equal_range(original.buffer.identity);
            auto same = std::find_if(first, last, [&](const auto &entry) {
                const auto &copy = result.copies[entry.second];
                return copy.origin == original.byte_offset && copy.source.buffer == view.buffer &&
                       copy.source.byte_offset == view.byte_offset && tensor_extent_bytes(copy.source) == extent;
            });
            const auto source = same != last ? same->second : result.copies.size();
            if (same == last) {
                // Broadcast ranks share one readiness decision even if a
                // producer completes during this pass.
                ranges.emplace(original.buffer.identity, source);
                // orch.alloc returns a runtime-owned intermediate. Its existing
                // producer edge already keeps the slab alive for every consumer.
                const bool deferred = allocator_->owns_heap(original.buffer) || pending(original);
                result.copies.push_back(
                    {view, original.byte_offset, SIZE_MAX, deferred ? 0 : static_cast<size_t>(extent)}
                );
            }
            if (!result.copies[source].bytes) continue;
            result.bindings.push_back({rank, i, source, upload ? pool : nullptr, offset.value_or(0)});
        }

        // A pending read reserves its offset even when L2 will fill the entire pack.
        auto lease = pool && layout.count && layout.fits_shared() ? pool->reserve(layout.span()) : ProgramInputLease{};
        for (size_t j = first_binding; j < result.bindings.size(); ++j) {
            auto &binding = result.bindings[j];
            if (binding.pool && lease) {
                binding.offset += lease.begin();
                continue;
            }
            binding.pool = nullptr;
            auto &copy = result.copies[binding.source];
            if (copy.heap_offset != SIZE_MAX) continue;
            if (result.bytes > SIZE_MAX - HEAP_ALIGN || copy.bytes > SIZE_MAX - HEAP_ALIGN - result.bytes)
                throw std::overflow_error("Host input snapshot exceeds addressable memory");
            copy.heap_offset = result.bytes;
            result.bytes += align_up(copy.bytes, sizeof(uint64_t));
        }
        if (lease) {
            if (result.packs.empty()) result.packs.resize(inputs.size());
            result.packs[rank] = std::move(lease);
        }
    }
    return result;
}

void Orchestrator::collect_run_resources(
    const std::shared_ptr<RunState> &run, WorkerType worker_type, const CallableIdentity &callable,
    const Inputs &inputs, const std::vector<int32_t> &worker_ids,
    const std::vector<RemoteTaskArgsSidecar> &remote_sidecars
) {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (run->declaration) throw std::logic_error("Orchestrator: run resources are sealed");
    // Group and transfer constraints apply even with an incomplete tensor footprint.
    if (worker_type == WorkerType::NEXT_LEVEL && worker_ids.size() > 1) run->has_next_level_group = true;
    if (!remote_sidecars.empty() && (remote_sidecars.front().stage_bytes || !remote_sidecars.front().sub_costs.empty()))
        run->has_chunked_transfer = true;
    // Once a resident prefix has retired, this run cannot prove whole-run
    // disjointness. Same-run dependencies still use the live TensorMap.
    if (!run->retired.empty()) return;
    if (worker_type != WorkerType::NEXT_LEVEL || callable.kind != CallableKind::CHIP_CALLABLE ||
        callable.target_namespace != TargetNamespace::LOCAL_CHIP || !remote_sidecars.empty()) {
        run->native_resources_complete = false;
    }
    auto &resources = run->tensor_resources;
    if (inputs.group_template) {
        const auto start = inputs.group_template->check_start ? simpler::host_trace::now_ns() : 0;
        const auto &group = inputs.group_template->access;
        if (!group.complete || !inputs.args.front().ccu_bindings().empty()) run->native_resources_complete = false;
        if (resources.empty()) {
            resources = group.resources;
        } else {
            for (const auto &[id, value] : group.resources)
                merge_envelope(resources, id, value);
        }
        if (start) inputs.merge_ns = simpler::host_trace::now_ns() - start;
        return;
    }
    if (resources.empty() && inputs.size() > 1) resources.reserve(inputs.tensor_count());
    for (size_t member = 0; member < inputs.size(); ++member) {
        const auto &args = inputs.args[member];
        const int32_t target = member < worker_ids.size() ? worker_ids[member] : -1;
        if (!args.ccu_bindings().empty()) run->native_resources_complete = false;
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            if (args.transfer(i) == TensorTransfer::MAP) run->native_resources_complete = false;
            // A slice or imported alias can have its own handle. Fence the owner's bytes even for no_dep.
            if (!record_resource(resources, args.storage_view(i), args.tag(i), target))
                run->native_resources_complete = false;
        }
    }
}

void Orchestrator::set_comm_execution_fence(uint64_t allocation_id, bool enabled) {
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        if (enabled) {
            comm_execution_fences_.insert(allocation_id);
        } else if (comm_execution_fences_.erase(allocation_id)) {
            // Removing the last fence also makes disjoint L3 calls eligible.
            wake = comm_execution_fences_.empty() && run_fifo_.size() > 1;
        }
        wake = refresh_early_launch_locked() || wake;
    }
    if (wake && ready_notify_cb_) ready_notify_cb_();
}

RunId Orchestrator::begin_run(
    bool hold_activation, bool enqueue_before_success, std::shared_ptr<CompletionCallbackThread> predecessor_callback
) {
    const auto run = begin_root_task(hold_activation, enqueue_before_success, std::move(predecessor_callback));
    return run ? run->id : INVALID_RUN_ID;
}

std::shared_ptr<RunState> Orchestrator::begin_root_task(
    bool hold_activation, bool enqueue_before_success, std::shared_ptr<CompletionCallbackThread> predecessor_callback
) {
    if (enqueue_before_success && !hold_activation)
        throw std::invalid_argument("held enqueue requires an external complete-success activation fence");
    std::shared_ptr<RunState> run;
    {
        std::unique_lock<std::mutex> lk(runs_mu_);
        if (building_run_id_ != INVALID_RUN_ID) {
            throw std::logic_error("Orchestrator::begin_run: another run is still building");
        }
        ++begin_run_waiters_;
        try {
            // Admission is bounded by the FIFO alone. A run takes no native
            // pipeline-slot lease here; `refresh_leases_locked` hands one out
            // when a run reaches a role that can use it.
            runs_cv_.wait(lk, [this] {
                if (run_fifo_.size() < admission_depth_ || cancel_cleanup_failed_ || retirement_error_) return true;
                const auto &head = *runs_.at(run_fifo_.front());
                if (!head.activation_held) return false;
                std::lock_guard<std::mutex> run_lk(head.completion_mu);
                return !head.submission_failed;
            });
        } catch (...) {
            --begin_run_waiters_;
            throw;
        }
        --begin_run_waiters_;
        if (retirement_error_) std::rethrow_exception(retirement_error_);
        if (cancel_cleanup_failed_) throw ParentCancelCleanupFailed("parent cancellation cleanup failed; close worker");
        // The caller can run the predecessor's outer callback only outside
        // its submit lock. No run identity or lease exists until admission.
        if (run_fifo_.size() >= admission_depth_) return nullptr;
        // The pre-wait check was evaluated before the wait released the mutex,
        // so several callers can pass it and wake to find a builder published.
        if (building_run_id_ != INVALID_RUN_ID) {
            throw std::logic_error("Orchestrator::begin_run: another run is still building");
        }
        if (next_run_id_ == INVALID_RUN_ID || next_run_id_ == std::numeric_limits<RunId>::max()) {
            throw std::overflow_error("Orchestrator::begin_run: run id space exhausted");
        }
        const RunId run_id = next_run_id_++;
        bool map_published = false;
        bool fifo_published = false;
        try {
            // Generation zero is the reserved "no slot held" lease encoding.
            run = std::make_shared<RunState>(run_id, PipelineSlotLease{});
            if (level_ == 3) run->submitter.record();
            run->activation_held = hold_activation;
            run->predecessor_callback = std::move(predecessor_callback);
            run->enqueue_before_success = enqueue_before_success;
            bool inserted = runs_.emplace(run_id, run).second;
            if (!inserted) throw std::logic_error("Orchestrator::begin_run: duplicate run id");
            map_published = true;
            if (test_hook_) test_hook_(OrchestratorTestPoint::BEGIN_RUN_MAP_PUBLISHED);

            run_fifo_.push_back(run_id);
            fifo_published = true;
            if (test_hook_) test_hook_(OrchestratorTestPoint::BEGIN_RUN_FIFO_PUBLISHED);

            building_run_id_ = run_id;
            run->phase.store(RunPhase::BUILDING, std::memory_order_release);
        } catch (...) {
            if (fifo_published) run_fifo_.pop_back();
            if (map_published) runs_.erase(run_id);
            // No lease was taken, so none is returned. The notify still owes a
            // waiter the FIFO entry this rollback freed.
            runs_cv_.notify_all();
            throw;
        }
    }

    // The FIFO head may execute while its graph callback is still building.
    // Existing orchestration callbacks use this path to submit device work and
    // wait for L2 communication before returning. Independent successors
    // require closed graphs before their targets can be compared.
    activate_fifo_head();
    return run;
}

void Orchestrator::configure_pipeline_depth(uint32_t granted_sets) {
    if (granted_sets == 0) {
        throw std::invalid_argument("Orchestrator: resource grant must be positive");
    }
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (!runs_.empty() || building_run_id_ != INVALID_RUN_ID || active_run_id_ != INVALID_RUN_ID) {
        throw std::logic_error("Orchestrator: resource grant cannot change after admission starts");
    }
    run_resources_.regrant(granted_sets);
    admission_depth_ = granted_sets;
}

void Orchestrator::note_endpoint_capacity(int32_t worker_id, uint32_t sets) {
    if (sets == 0) return;
    std::lock_guard<std::mutex> lk(runs_mu_);
    endpoint_capacity_[worker_id] = sets;
    endpoint_capacity_pending_ = true;
}

uint32_t Orchestrator::folded_endpoint_capacity_locked() const {
    uint32_t folded = 0;
    for (const auto &[worker_id, sets] : endpoint_capacity_) {
        (void)worker_id;
        if (folded == 0 || sets < folded) folded = sets;
    }
    return folded;
}

bool Orchestrator::apply_admissible_depth_locked(uint32_t sets) {
    const uint32_t grant = run_resources_.granted();
    if (grant == 0) return false;
    const uint32_t clamped = sets == 0 ? 1u : (sets > grant ? grant : sets);
    const bool widened = clamped > admission_depth_;
    admission_depth_ = clamped;
    return widened;
}

void Orchestrator::update_admissible_depth(uint32_t sets) {
    bool widened = false;
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        widened = apply_admissible_depth_locked(sets);
    }
    // A widening can make a run that is already queued leasable, and nothing
    // else would announce that. A narrowing needs no notify: it only removes
    // choices from the next acquisition, and the waiters it affects are already
    // waiting on a queue that has to drain either way.
    if (!widened) return;
    bool leased = false;
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        leased = refresh_leases_locked();
    }
    runs_cv_.notify_all();
    if (leased && ready_notify_cb_) ready_notify_cb_();
    activate_fifo_head();
}

uint32_t Orchestrator::admissible_depth() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    return admission_depth_;
}

bool Orchestrator::acquire_lease_locked(const std::shared_ptr<RunState> &run, bool *assigned) {
    if (run_resources_.owns(run->lease)) return true;
    std::optional<PipelineSlotLease> lease = run_resources_.try_acquire(admission_depth_);
    if (!lease.has_value()) return false;

    // Publishing the lease and restamping the slots already registered under it
    // is one step under `completion_mu`, the same mutex `register_run_slot`
    // holds. A builder registering concurrently therefore either registers
    // before this and is restamped here, or registers after and reads the new
    // lease — no ordering leaves a slot on the invalid encoding while its run
    // owns a pipeline slot.
    {
        std::lock_guard<std::mutex> run_lk(run->completion_mu);
        run->lease = *lease;
        for (TaskSlot slot : run->task_slots) {
            TaskSlotState *state = allocator_->slot_state(slot);
            if (state != nullptr) state->pipeline_lease = run->lease;
        }
    }
    if (assigned != nullptr) *assigned = true;
    return true;
}

bool Orchestrator::refresh_leases_locked() {
    bool assigned = false;
    if (run_fifo_.empty()) return assigned;
    auto head = runs_.find(run_fifo_.front());
    if (head == runs_.end()) return assigned;
    if (is_terminal(head->second->phase.load(std::memory_order_acquire))) return assigned;
    if (!acquire_lease_locked(head->second, &assigned)) return assigned;
    // After a shrink, existing leases may be outside the new slot range.
    // Count them toward capacity even if a lower-numbered slot is now free.
    for (size_t index = 1; index < run_fifo_.size() && index < admission_depth_; ++index) {
        auto successor = runs_.find(run_fifo_[index]);
        if (successor == runs_.end() || successor->second->parent_cancel_requested.load(std::memory_order_acquire))
            break;
        const auto phase = successor->second->phase.load(std::memory_order_acquire);
        if (phase == RunPhase::EXECUTING) continue;  // A disjoint subtree already holds a lease.
        if (phase != RunPhase::PREPARED) break;
        if (!acquire_lease_locked(successor->second, &assigned)) return assigned;
    }
    return assigned;
}

void Orchestrator::finish_run_if_ready(const std::shared_ptr<RunState> &run) {
    if (run->active_tasks.load(std::memory_order_acquire) != 0) return;
    // A waiter may release a failed or empty run as soon as it sees the
    // terminal phase. Remove its FIFO entry before release can erase runs_.
    std::unique_lock<std::mutex> registry(runs_mu_);
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        RunPhase phase = run->phase.load(std::memory_order_acquire);
        if (run->cancel_cleanup_failed || !run->submission_closed ||
            run->active_tasks.load(std::memory_order_acquire) != 0 || is_terminal(phase) ||
            (phase != RunPhase::EXECUTING && !run->submission_failed)) {
            return;
        }
        bool failed = run->submission_failed || static_cast<bool>(run->first_error);
        run->trace_terminal_ns = simpler::host_trace::enabled() ? simpler::host_trace::now_ns() : 0;
        run->phase.store(failed ? RunPhase::FAILED : RunPhase::COMPLETED, std::memory_order_release);
    }
    run->completion_cv.notify_all();
    retire_terminal_run(run, std::move(registry));
}

void Orchestrator::clear_run_ready_queues(RunId run_id) {
    if (ready_sub_queue_ != nullptr) ready_sub_queue_->erase_run(run_id);
    if (targeted_sub_queues_ != nullptr) targeted_sub_queues_->erase_run(run_id);
    if (ready_next_level_queues_ != nullptr) ready_next_level_queues_->erase_run(run_id);
}

void Orchestrator::retire_terminal_run(const std::shared_ptr<RunState> &run, std::unique_lock<std::mutex> registry) {
    if (cancel_cleanup_failed_) return;
    const bool retiring = !run->execution_retired;
    bool fifo_advanced = false;
    if (retiring) {
        // FIFO space and its leases become available together under runs_mu_.
        run->execution_retired = true;
        if (active_run_id_ == run->id) active_run_id_ = INVALID_RUN_ID;
        auto pos = std::find(run_fifo_.begin(), run_fifo_.end(), run->id);
        if (pos != run_fifo_.end()) {
            fifo_advanced = pos == run_fifo_.begin();
            run_fifo_.erase(pos);
        }
        if (run->lease.generation != 0) run_resources_.release(run->lease);
        if (run->group_lease.generation != 0) run_resources_.release(run->group_lease);
    }
    // A final result can carry a different capacity from the physical END.
    bool widened = false;
    if (endpoint_capacity_pending_) {
        widened = apply_admissible_depth_locked(folded_endpoint_capacity_locked());
        endpoint_capacity_pending_ = false;
    }
    const bool refresh = retiring || widened;
    const bool leased_a_successor = refresh && refresh_leases_locked();
    const bool authorized_early_launch = refresh && refresh_early_launch_locked();
    registry.unlock();
    if (retiring) clear_run_ready_queues(run->id);
    // wait_any observes the result even when execution already retired.
    runs_cv_.notify_all();
    // A new head gains preparation-order proof even if it already had a lease
    // and remains activation-held. Physical END need not enqueue completion.
    if ((fifo_advanced || leased_a_successor || authorized_early_launch) && ready_notify_cb_) ready_notify_cb_();
    if (refresh) activate_fifo_head();
}

void Orchestrator::activate_fifo_head() {
    std::shared_ptr<RunState> run;
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        if (active_run_id_ != INVALID_RUN_ID || run_fifo_.empty() || cancel_cleanup_failed_) return;
        auto it = runs_.find(run_fifo_.front());
        if (it == runs_.end()) return;
        run = it->second;
        if (run->activation_held) return;
        RunPhase phase = run->phase.load(std::memory_order_acquire);
        // A disjoint run may already have launched before inheriting the head.
        if (phase != RunPhase::BUILDING && phase != RunPhase::PREPARED &&
            !(phase == RunPhase::EXECUTING && run->single_subtree))
            return;
        // A head with no slot is not dispatchable, so promoting it to
        // EXECUTING would strand the scheduler on a run it cannot reach.
        if (!acquire_lease_locked(run)) {
            run.reset();
            return;
        }
        if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_ACTIVATION_LEASE_ACQUIRED);
        active_run_id_ = run->id;
        run->phase.store(RunPhase::EXECUTING, std::memory_order_release);
        if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_ACTIVATION_PUBLISHED);
        refresh_leases_locked();
        refresh_early_launch_locked();
    }
    // Direct device control waits on this, not only admission does: a prepared
    // successor blocked in copy_to must wake when it becomes the active run.
    runs_cv_.notify_all();
    if (ready_notify_cb_) ready_notify_cb_();
    // A fast endpoint may already have ended every member of this successor
    // while a predecessor still held another endpoint. Promotion is the last
    // missing condition; no later END event is owed for those members.
    retire_execution_if_ready(run);
    finish_run_if_ready(run);
}

void Orchestrator::resolve_held_run(RunId run_id, bool success) {
    if (off_scheduler())
        return scheduler_->invoke([&] {
            resolve_held_run(run_id, success);
        });
    if (!success) {
        {
            std::lock_guard<std::mutex> lk(runs_mu_);
            const auto it = runs_.find(run_id);
            if (it == runs_.end() || !it->second->activation_held ||
                is_terminal(it->second->phase.load(std::memory_order_acquire)))
                return;
        }
        if (manager_ != nullptr) manager_->cancel_staged_run(run_id);
        fail_run_submission(run_id, std::make_exception_ptr(std::runtime_error("predecessor failed")));
        return;
    }
    bool stage_failed = false;
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        const auto it = runs_.find(run_id);
        if (it == runs_.end() || !it->second->activation_held) return;
        std::lock_guard<std::mutex> run_lk(it->second->completion_mu);
        if (it->second->submission_failed) return;
        stage_failed = static_cast<bool>(it->second->first_error);
        if (!stage_failed) it->second->activation_held = false;
    }
    if (stage_failed) {
        resolve_held_run(run_id, false);
    } else {
        activate_fifo_head();
        if (ready_notify_cb_) ready_notify_cb_();
    }
}

void Orchestrator::close_run_submission(RunId run_id) {
    auto run = get_run(run_id);
    // A queued registration may have failed already or may not have run yet.
    // Only the builder's own publication errors belong to submit().
    if (run->submit_build_error) {
        fail_run_submission(run_id, run->submit_build_error);
        std::rethrow_exception(run->submit_build_error);
    }
    const bool enqueue = off_scheduler();
    {
        std::lock_guard<std::mutex> runs_lk(runs_mu_);
        if (building_run_id_ != run_id) {
            throw std::logic_error("Orchestrator::close_run_submission: run is not building");
        }
        if (enqueue) {
            // If posting fails, keep the builder for synchronous cancellation.
            // The command owns this run and never reads the next builder's scope.
            if (test_hook_) test_hook_(OrchestratorTestPoint::BEFORE_RUN_CLOSE_POST);
            scheduler_->post([this, run] {
                try {
                    finish_submission(run);
                } catch (...) {
                    try {
                        fail_run_submission(run->id, std::current_exception());
                    } catch (...) {
                        abandon_from_progress(run->id, std::current_exception());
                    }
                }
            });
        }
        if (!run->success_fences.empty()) run->builder.store(std::thread::id{}, std::memory_order_release);
        building_run_id_ = INVALID_RUN_ID;
    }
    if (!enqueue) finish_submission(run);
}

void Orchestrator::close_registration_locked(RunState &run) {
    run.submission_closed = true;
    if (!run.first_error) return;
    // All submissions already carry their producer IDs. Failed writers that
    // outlived their scopes no longer need to be discoverable by tensor view.
    for (TaskSlot slot : run.task_slots) {
        auto &s = slot_state(slot);
        if (s.state.load(std::memory_order_acquire) == TaskState::CONSUMED && !s.output_keys.empty()) {
            tensormap_->retire_outputs(run.id, slot, std::move(s.output_keys));
        }
    }
}

void Orchestrator::finish_submission(const std::shared_ptr<RunState> &run) {
    if (run->registration_error) {
        fail_run_submission(run->id, run->registration_error);
        return;
    }
    finalize_resources(*run);
    bool cancel_pending = false;
    if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_CLOSE_BUILDER_RELEASED);
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        if (run->submission_closed) {
            throw std::logic_error("Orchestrator::close_run_submission: submission already closed");
        }
        close_registration_locked(*run);
        cancel_pending = run->parent_cancel_requested.load(std::memory_order_relaxed);
        if (cancel_pending) run->submission_failed = true;
        if (run->phase.load(std::memory_order_acquire) == RunPhase::BUILDING) {
            if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_CLOSE_PHASE_OBSERVED);
            // Activation uses runs_mu_, so completion_mu alone cannot protect
            // this transition from overwriting a concurrent EXECUTING state.
            RunPhase expected = RunPhase::BUILDING;
            run->phase.compare_exchange_strong(expected, RunPhase::PREPARED, std::memory_order_acq_rel);
        }
    }
    if (cancel_pending) cancel_unstarted_run(run, failure_message(run->first_error, "run cancelled"));
    run->completion_cv.notify_all();
    {
        // Before the wake, not after: the scheduler's wake is a generation
        // counter, so one consumed while the successor is still lease-less is
        // spent, and `activate_fifo_head` below issues none while a run is
        // active.
        std::lock_guard<std::mutex> runs_lk(runs_mu_);
        refresh_leases_locked();
        // This run's own closing can be the last thing the early-launch
        // predicate was waiting on, when it is the active head.
        refresh_early_launch_locked();
    }
    if (ready_notify_cb_) ready_notify_cb_();
    activate_fifo_head();
    retire_execution_if_ready(run);
    finish_run_if_ready(run);
}

void Orchestrator::fail_run_submission(RunId run_id, std::exception_ptr error) {
    if (off_scheduler())
        return scheduler_->invoke([&] {
            fail_run_submission(run_id, error);
        });
    auto run = get_run(run_id);
    const auto message = failure_message(error, "graph construction failed");
    if (error) record_run_error(run_id, std::move(error));
    Scope abandoned_scopes;
    {
        std::lock_guard<std::mutex> runs_lk(runs_mu_);
        // Failing a run closes it out from whatever state submission reached,
        // so the fence always becomes reachable. Refusing a run that is no
        // longer building would leave its waiter blocked forever.
        if (building_run_id_ == run_id) {
            // An unsuccessful scope-end publication leaves the credits in
            // the builder. Detach them before another run can open a scope.
            std::swap(abandoned_scopes, *scope_);
            if (!run->success_fences.empty()) run->builder.store(std::thread::id{}, std::memory_order_release);
            building_run_id_ = INVALID_RUN_ID;
        }
    }
    while (abandoned_scopes.depth() != 0) {
        for (TaskSlot slot : abandoned_scopes.scope_end())
            release_ref(slot);
    }
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        run->submission_failed = true;
        close_registration_locked(*run);
    }
    // The FIFO head may already be executing while graph construction is
    // open. Cancel only slots that have not started; concurrently running work
    // remains part of the failed run's terminal fence.
    cancel_unstarted_run(run, message);
    run->completion_cv.notify_all();
    finish_run_if_ready(run);
}

void Orchestrator::request_parent_cancel(RunId run_id) {
    if (off_scheduler())
        return scheduler_->invoke([&] {
            request_parent_cancel(run_id);
        });
    cancel_run(run_id, "parent dispatch failed (peer error 108)");
}

void Orchestrator::cancel_run(RunId run_id, const std::string &message) {
    auto run = find_run(run_id);
    if (!run) return;
    bool cancel_pending = false;
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        if (run->cancel_cleanup_failed || is_terminal(run->phase.load(std::memory_order_acquire))) return;
        if (!run->first_error) run->first_error = std::make_exception_ptr(std::runtime_error(message));
        run->parent_cancel_requested.store(true, std::memory_order_release);
        // Submission close sweeps all registrations, including queued commands.
        cancel_pending = run->submission_closed;
        if (cancel_pending) {
            run->submission_failed = true;
        } else {
            // Wake a callback waiting for work that can no longer be dispatched.
            for (TaskSlot slot : run->task_slots) {
                auto &task = slot_state(slot);
                if (!task.completion) continue;
                const auto state = task.state.load(std::memory_order_acquire);
                if (state == TaskState::BUILDING || state == TaskState::PENDING || state == TaskState::READY)
                    task.completion->fail(run->first_error);
            }
        }
    }
    if (manager_ != nullptr) manager_->request_peer_cancel(run_id);
    if (cancel_pending) cancel_unstarted_run(run, message);
    run->completion_cv.notify_all();
    if (ready_notify_cb_) ready_notify_cb_();
    finish_run_if_ready(run);
}

void Orchestrator::abandon_parent_cancel(RunId run_id) {
    if (off_scheduler())
        return scheduler_->invoke([&] {
            abandon_parent_cancel(run_id);
        });
    abandon_from_progress(run_id, nullptr);
}

void Orchestrator::abandon_from_progress(RunId run_id, std::exception_ptr cause) {
    std::lock_guard<std::mutex> lk(runs_mu_);
    const auto failed = runs_.find(run_id);
    if (failed == runs_.end() || cancel_cleanup_failed_) return;
    std::exception_ptr first_error;
    {
        std::lock_guard<std::mutex> run_lk(failed->second->completion_mu);
        if (is_terminal(failed->second->phase.load(std::memory_order_acquire))) return;
        failed->second->cancel_cleanup_failed = true;
        first_error = failed->second->first_error ? failed->second->first_error : cause;
    }
    if (!first_error) {
        // Parent cancellation can fail while allocating its original error.
        try {
            throw std::runtime_error("parent dispatch failed (peer error 108)");
        } catch (...) {
            first_error = std::current_exception();
        }
    }
    // A nonterminal predecessor can no longer return its leases. Wake every
    // admitted waiter without publishing a terminal fence or releasing resources.
    cancel_cleanup_failed_ = true;
    active_run_id_ = INVALID_RUN_ID;
    for (auto &entry : runs_) {
        auto &run = *entry.second;
        std::lock_guard<std::mutex> run_lk(run.completion_mu);
        if (is_terminal(run.phase.load(std::memory_order_acquire))) continue;
        if (!run.first_error) run.first_error = first_error;
        run.cancel_cleanup_failed = true;
        run.parent_cancel_requested.store(true, std::memory_order_release);
        // Physical END can precede result delivery. Retired slots have left
        // task_slots, and TaskCompletion preserves any already published result.
        for (TaskSlot slot : run.task_slots) {
            auto *state = allocator_->slot_state(slot);
            if (state && state->completion) state->completion->fail(run.first_error);
        }
        run.completion_cv.notify_all();
    }
    runs_cv_.notify_all();
}

void Orchestrator::wait_run_accepted(RunId run_id) {
    // A released run is past acceptance by definition, so a waiter that raced
    // the run's completion returns instead of throwing.
    auto run = find_run(run_id);
    if (run) wait_root_accepted(*run);
}

void Orchestrator::wait_root_accepted(RunState &run) {
    std::unique_lock<std::mutex> lk(run.completion_mu);
    run.completion_cv.wait(lk, [&run] {
        return acceptance_ready(run);
    });
}

bool Orchestrator::run_accepted(RunId run_id) const {
    auto run = get_run(run_id);
    std::lock_guard<std::mutex> lk(run->completion_mu);
    return acceptance_ready(*run);
}

void Orchestrator::request_run_observation(RunState &run) {
    if (run.observation_requested.exchange(true, std::memory_order_acq_rel)) return;
    if (manager_ == nullptr) return;
    manager_->request_observation(run.id);
    if (ready_notify_cb_) ready_notify_cb_();
}

void Orchestrator::wait_run(RunId run_id) { wait_root(*get_run(run_id)); }

void Orchestrator::wait_root(RunState &run) {
#if SIMPLER_HOST_STRACE
    std::optional<simpler::host_trace::SpanScope> wait_trace;
    if (simpler::host_trace::enabled() && simpler_host_trace_detail_enabled()) {
        wait_trace.emplace(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::RootWait), run.id, 0, 1,
            "run_id=" + std::to_string(run.id)
        );
    }
#endif
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lk(run.completion_mu);
        if (!is_terminal(run.phase.load(std::memory_order_acquire))) {
            lk.unlock();
            request_run_observation(run);
            if (run.submitter.is_current()) {
                if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_WAIT_POLL);
                // Cancellation can leave the run nonterminal. The locked
                // predicate below checks the outcome of cancellation cleanup.
                while (!is_terminal(run.phase.load(std::memory_order_acquire)) &&
                       !run.parent_cancel_requested.load(std::memory_order_acquire)) {}
            } else if (test_hook_) {
                test_hook_(OrchestratorTestPoint::RUN_WAIT_BLOCK);
            }
            lk.lock();
        }
        run.completion_cv.wait(lk, [&run] {
            check_cancel_cleanup(run);
            return is_terminal(run.phase.load(std::memory_order_acquire));
        });
        error = run.first_error;
    }
    if (error) std::rethrow_exception(error);
}

bool Orchestrator::wait_run_for(RunId run_id, double timeout_seconds) {
    const auto start = std::chrono::steady_clock::now();
    return wait_root_since(*get_run(run_id), start, timeout_seconds);
}

bool Orchestrator::wait_root_for(RunState &run, double timeout_seconds) {
    return wait_root_since(run, std::chrono::steady_clock::now(), timeout_seconds);
}

bool Orchestrator::wait_root_since(RunState &run, std::chrono::steady_clock::time_point start, double timeout_seconds) {
#if SIMPLER_HOST_STRACE
    std::optional<simpler::host_trace::SpanScope> wait_trace;
    if (timeout_seconds > 0 && simpler::host_trace::enabled() && simpler_host_trace_detail_enabled()) {
        wait_trace.emplace(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::RootWait), run.id, 0, 1,
            "run_id=" + std::to_string(run.id)
        );
    }
#endif
    const auto deadline = start + std::chrono::duration<double>(timeout_seconds);
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lk(run.completion_mu);
        if (!is_terminal(run.phase.load(std::memory_order_acquire)) && std::chrono::steady_clock::now() < deadline) {
            lk.unlock();
            request_run_observation(run);
            lk.lock();
        }
        if (!run.completion_cv.wait_until(lk, deadline, [&run] {
                check_cancel_cleanup(run);
                return is_terminal(run.phase.load(std::memory_order_acquire));
            }))
            return false;
        error = run.first_error;
    }
    if (error) std::rethrow_exception(error);
    return true;
}

bool Orchestrator::root_done(RunState &run) const {
    if (is_terminal(run.phase.load(std::memory_order_acquire))) return true;
    std::lock_guard<std::mutex> lk(run.completion_mu);
    return run.cancel_cleanup_failed;
}

bool Orchestrator::run_done(RunId run_id) const {
    return is_terminal(get_run(run_id)->phase.load(std::memory_order_acquire));
}

bool Orchestrator::run_cancel_cleanup_failed(RunId run_id) const {
    const auto run = find_run(run_id);
    if (run == nullptr) return false;
    std::lock_guard<std::mutex> lk(run->completion_mu);
    return run->cancel_cleanup_failed;
}

void Orchestrator::note_l2_draining(RunId run_id) {
    const auto run = find_run(run_id);
    if (run == nullptr) return;
    std::lock_guard<std::mutex> lk(run->completion_mu);
    run->l2_draining = true;
}

bool Orchestrator::run_l2_draining(RunId run_id) const {
    const auto run = get_run(run_id);
    std::lock_guard<std::mutex> lk(run->completion_mu);
    return run->l2_draining;
}

bool Orchestrator::run_observation_requested(RunId run_id) const noexcept {
    const auto run = find_run(run_id);
    return run != nullptr && run->observation_requested.load(std::memory_order_acquire);
}

bool Orchestrator::run_failed(RunId run_id) const {
    auto run = get_run(run_id);
    std::lock_guard<std::mutex> lk(run->completion_mu);
    return run->submission_failed || static_cast<bool>(run->first_error);
}

bool Orchestrator::dispatchable_locked(RunId run_id) const {
    if (cancel_cleanup_failed_) return false;
    auto it = runs_.find(run_id);
    return it != runs_.end() && (active_run_id_ == run_id || it->second->single_subtree) &&
           it->second->phase.load(std::memory_order_acquire) == RunPhase::EXECUTING &&
           !it->second->parent_cancel_requested.load(std::memory_order_acquire) &&
           run_resources_.owns(it->second->lease);
}

bool Orchestrator::can_dispatch_run(RunId run_id) const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    return dispatchable_locked(run_id);
}

RunId Orchestrator::dispatchable_run_id() const {
    // The scheduler asks for a run to dispatch, not merely which run is at the
    // FIFO head: a head whose lease has been released is not dispatchable, and
    // answering with its id would send the scheduler looking for its tasks.
    std::lock_guard<std::mutex> lk(runs_mu_);
    return dispatchable_locked(active_run_id_) ? active_run_id_ : INVALID_RUN_ID;
}

std::vector<RunId> Orchestrator::activate_independent_subtrees(RunId head) {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (run_fifo_.size() < 2 || head != active_run_id_ || !dispatchable_locked(head) || !comm_execution_fences_.empty())
        return {};

    // A closed graph with one child call has an exact execution footprint.
    // Compare against *every* older request, including ones still waiting for a lane.
    std::vector<RunId> ready;
    std::vector<int32_t> targets;
    for (RunId id : run_fifo_) {
        auto it = runs_.find(id);
        if (it == runs_.end()) break;
        auto &run = *it->second;
        std::lock_guard<std::mutex> state(run.completion_mu);
        if (!run.submission_closed || !run.single_subtree || run.activation_held || run.parent_cancel_requested ||
            run.first_error || run.submission_failed || !run_resources_.owns(run.lease))
            break;
        const auto target = *run.single_subtree;
        if (std::find(targets.begin(), targets.end(), target) != targets.end()) continue;
        targets.push_back(target);
        if (id == head || slot_state(run.task_slots.front()).state.load(std::memory_order_acquire) != TaskState::READY)
            continue;
        // An authorized task may need a retry when its lane becomes available.
        if (run.phase.load(std::memory_order_acquire) == RunPhase::PREPARED) {
            run.phase.store(RunPhase::EXECUTING, std::memory_order_release);
        } else if (!dispatchable_locked(id)) {
            break;
        }
        ready.push_back(id);
    }
    return ready;
}

RunId Orchestrator::active_run_id() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    return active_run_id_;
}

uint32_t Orchestrator::nested_depth(RunId id) const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (run_fifo_.size() != 1 || !dispatchable_locked(id)) return 0;
    const auto &run = *runs_.at(id);
    std::lock_guard<std::mutex> run_lk(run.completion_mu);
    if (!run.submission_closed || run.submission_failed || run.first_error || run.cancel_cleanup_failed) return 0;
    // Run retirement normally folds these reports. A long parent request
    // needs the latest physical credit before it has itself retired.
    const auto sets = folded_endpoint_capacity_locked();
    return sets ? std::min(sets, run_resources_.granted()) : admission_depth_;
}

bool Orchestrator::preparable_locked(const RunState &run) const {
    return run.phase.load(std::memory_order_acquire) == RunPhase::PREPARED &&
           !run.parent_cancel_requested.load(std::memory_order_acquire) && run_resources_.owns(run.lease);
}

std::vector<RunId> Orchestrator::preparable_run_ids() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    std::vector<RunId> ids;
    if (run_fifo_.empty()) return ids;
    size_t first = 0;
    if (active_run_id_ != INVALID_RUN_ID) {
        if (!dispatchable_locked(active_run_id_) || run_fifo_.front() != active_run_id_) return ids;
        first = 1;
    }
    // A held head can prepare while its predecessor's semantic completion is
    // still pending. This grants storage and graph preparation, never execution.
    for (size_t index = first; index < run_fifo_.size(); ++index) {
        auto it = runs_.find(run_fifo_[index]);
        if (it == runs_.end() || !preparable_locked(*it->second)) break;
        ids.push_back(it->first);
    }
    return ids;
}

RunId Orchestrator::preparation_ordered_run_id() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (run_fifo_.empty()) return INVALID_RUN_ID;
    const auto &run = runs_.at(run_fifo_.front());
    if (!preparable_locked(*run)) return INVALID_RUN_ID;
    std::lock_guard<std::mutex> run_lk(run->completion_mu);
    if (run->first_error || run->submission_failed) return INVALID_RUN_ID;
    // FIFO removal can follow physical END before semantic completion. It
    // proves only that no earlier dispatch remains to arrive or execute.
    return run->id;
}

bool Orchestrator::can_stage_child_run(RunId run_id, int32_t worker_id) const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    // A child graph receives real arguments and can run Host code. Do not
    // even hand off the second frame until the first graph has been accepted.
    if (run_fifo_.size() < 2 || run_fifo_[1] != run_id) return false;
    const auto candidate = runs_.find(run_id);
    return candidate != runs_.end() && candidate->second->single_subtree == worker_id &&
           launchable_prefix_size_locked() >= 2;
}

bool Orchestrator::can_stage_run_on_worker(RunId run_id, int32_t worker_id) const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    auto candidate = runs_.find(run_id);
    if (candidate == runs_.end() || !preparable_locked(*candidate->second)) return false;
    for (RunId predecessor_id : run_fifo_) {
        if (predecessor_id == run_id) return true;
        const auto &predecessor = runs_.at(predecessor_id);
        std::lock_guard<std::mutex> run_lk(predecessor->completion_mu);
        if (!predecessor->submission_closed) return false;
        for (TaskSlot slot : predecessor->task_slots) {
            const TaskSlotState *task = allocator_->slot_state(slot);
            if (task == nullptr) continue;
            const TaskState state = task->state.load(std::memory_order_acquire);
            if (state != TaskState::PENDING && state != TaskState::READY && state != TaskState::BUILDING) continue;
            if (task->worker_type == WorkerType::NEXT_LEVEL &&
                std::find(task->target_worker_ids.begin(), task->target_worker_ids.end(), worker_id) !=
                    task->target_worker_ids.end()) {
                return false;
            }
        }
    }
    return false;
}

std::vector<RunId> Orchestrator::early_launch_run_ids() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (run_fifo_.size() < 2) return {};
    const auto count = launchable_prefix_size_locked();
    if (count < 2) return {};
    return {run_fifo_.begin() + 1, run_fifo_.begin() + count};
}

bool Orchestrator::run_activation_authorized(RunId run_id) const noexcept {
    try {
        std::lock_guard<std::mutex> lk(runs_mu_);
        if (dispatchable_locked(run_id)) return true;
        const auto end = run_fifo_.begin() + launchable_prefix_size_locked();
        return std::find(run_fifo_.begin(), end, run_id) != end;
    } catch (...) {
        // Losing overlap is preferable to stranding an explicit observer.
        return false;
    }
}

size_t Orchestrator::launchable_prefix_size_locked() const {
    if (run_fifo_.empty() || run_fifo_.front() != active_run_id_ || !dispatchable_locked(active_run_id_)) {
        return 0;
    }
    // Stop at the first gap. A successor must never be submitted ahead of
    // an outstanding predecessor dispatch, even on a different endpoint.
    auto predecessor = runs_.find(active_run_id_);
    size_t count = 1;
    for (; count < run_fifo_.size(); ++count) {
        if (!all_dispatches_accepted(predecessor->second)) break;
        auto candidate = runs_.find(run_fifo_[count]);
        if (candidate == runs_.end() || !preparable_locked(*candidate->second)) break;
        if (candidate->second->activation_held || !comm_allows_early_launch_locked(*candidate->second, count)) break;
        predecessor = candidate;
    }
    return count;
}

bool Orchestrator::quiescent_locked() const { return runs_.empty() && building_run_id_ == INVALID_RUN_ID; }

bool Orchestrator::all_dispatches_accepted(const std::shared_ptr<RunState> &run) {
    if (run == nullptr) return false;
    std::lock_guard<std::mutex> lk(run->completion_mu);
    if (is_terminal(run->phase.load(std::memory_order_acquire))) return false;
    // An error already recorded against this run says its remaining work will
    // not produce the completion a successor would be ordered behind, so it
    // does not open the gate even while its dispatches have all reported.
    if (run->submission_failed || run->first_error) return false;
    return run->submission_closed && run->pending_accepts.load(std::memory_order_acquire) == 0;
}

bool Orchestrator::refresh_early_launch_locked() {
    // Run IDs strictly increase and the FIFO only appends or erases. Any
    // newly authorized successor must therefore extend the previous prefix
    // past its last ID. Keep just that ID across progress callbacks.
    const size_t count = run_fifo_.size() < 2 ? 0 : launchable_prefix_size_locked();
    const RunId last = count > 1 ? run_fifo_[count - 1] : INVALID_RUN_ID;
    // The last ACCEPT can authorize enqueue without authorizing activation.
    const RunId held = held_enqueue_prefix_locked(nullptr);
    const bool newly_authorized = last > last_authorized_successor_ || held > last_held_enqueue_;
    last_held_enqueue_ = held;
    last_authorized_successor_ = last;
    return newly_authorized;
}

std::vector<RunId> Orchestrator::held_enqueue_run_ids() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    std::vector<RunId> result;
    held_enqueue_prefix_locked(&result);
    return result;
}

// A held run occupies a normal pipeline lease. Its child still has to
// acquire the same device resources as an ordinary ordered launch.
RunId Orchestrator::held_enqueue_prefix_locked(std::vector<RunId> *grants) const {
    RunId last = INVALID_RUN_ID;
    for (RunId id : run_fifo_) {
        const auto found = runs_.find(id);
        if (found == runs_.end()) break;
        const auto &run = *found->second;
        if (run.parent_cancel_requested.load(std::memory_order_acquire)) break;
        if (run.activation_held && run.enqueue_before_success && run.resource_sealed && run.resources_complete &&
            preparable_locked(run)) {
            std::lock_guard<std::mutex> run_lk(run.completion_mu);
            if (run.first_error || run.submission_failed) break;
            if (grants) grants->push_back(id);
            last = id;
        }
        // Frame consumption alone does not prove arrival in the child's FIFO.
        if (!all_dispatches_accepted(found->second)) break;
    }
    return last;
}

bool Orchestrator::comm_allows_early_launch_locked(const RunState &successor, size_t index) const {
    if (successor.single_subtree) {
        // The L3 serializes graph construction and owns L2 admission. It
        // can queue a second Run without publishing the first Run's result.
        if (index != 1 || !manager_ || !comm_execution_fences_.empty() || successor.has_chunked_transfer) return false;
        const auto &first = *runs_.at(run_fifo_.front());
        if (first.has_chunked_transfer || first.single_subtree != successor.single_subtree) return false;
        const auto *child = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, *successor.single_subtree);
        return child && child->caps().supports_frame_staging;
    }
    if (successor.has_next_level_group || !comm_execution_fences_.empty()) {
        const auto first = run_fifo_.empty() ? runs_.end() : runs_.find(run_fifo_.front());
        // The child FIFO orders adjacent runs with one call per chip. Runtime lifetime
        // proof is separate from cross-run data independence, which the caller owns.
        if (index == 1 && first != runs_.end() && !successor.ordered_chips.empty() && manager_ &&
            first->second->ordered_chips == successor.ordered_chips &&
            first->second->ordered_mpi_domain == successor.ordered_mpi_domain) {
            // Each MPI member proved staging capacity when the run was sealed.
            // TASK_LAUNCH still requires that L2's own native TASK_STAGE receipt.
            if (successor.ordered_mpi_domain) return true;
            const auto can_queue_locally = [&](int32_t id) {
                const auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
                if (!worker) return false;
                const auto &caps = worker->caps();
                return caps.is_local_chip() && caps.supports_frame_staging && caps.max_inflight_tasks >= 2;
            };
            if (std::all_of(successor.ordered_chips.begin(), successor.ordered_chips.end(), can_queue_locally))
                return true;
            const auto native_staged = [&](int32_t id) {
                auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
                return worker && worker->native_staged(successor.id);
            };
            if (std::all_of(successor.ordered_chips.begin(), successor.ordered_chips.end(), native_staged)) return true;
        }
        // Members may wait for each other even without a communication fence.
        // Never authorize a subset while another member still needs FIFO promotion.
        if (successor.has_next_level_group) return false;
        // A complete declaration can independently authorize overlap even
        // before all chips are ready for ordered activation.
        if (!successor.resources_complete) return false;
        for (size_t i = 0; i < index; ++i) {
            auto earlier = runs_.find(run_fifo_[i]);
            if (earlier == runs_.end() || !earlier->second->resources_complete) return false;
            const auto &prior = *earlier->second;
            for (uint64_t domain : successor.domain_resources) {
                if (std::binary_search(prior.domain_resources.begin(), prior.domain_resources.end(), domain)) {
                    return false;
                }
            }
            for (const auto &[identity, left] : successor.tensor_resources) {
                const auto *right = prior.tensor_resources.find(identity);
                if (right && (left.write || right->write) && left.bytes.overlaps(right->bytes)) return false;
            }
        }
    }
    return true;
}

void Orchestrator::check_retirement_error() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    if (retirement_error_) std::rethrow_exception(retirement_error_);
}

void Orchestrator::compact_if_quiescent() {
    // `begin_run` takes only runs_mu_, and no slot is allocated without a
    // building run, so holding runs_mu_ across both the test and the reset is
    // what stops a run registered mid-compaction from losing its first slot.
    if (test_hook_) test_hook_(OrchestratorTestPoint::BEFORE_COMPACTION);
    std::lock_guard<std::mutex> runs_lk(runs_mu_);
    if (quiescent_locked() && allocator_->active_count() == 0) allocator_->reset_to_empty();
}

void Orchestrator::release_run(RunId run_id) {
    int64_t terminal_ns = 0;
    PipelineSlotLease lease{};
    bool may_compact = false;
    {
        std::unique_lock<std::mutex> lk(runs_mu_);
        auto it = runs_.find(run_id);
        if (it == runs_.end()) throw std::invalid_argument("Orchestrator::release_run: unknown run id");
        if (!is_terminal(it->second->phase.load(std::memory_order_acquire))) {
            throw std::logic_error("Orchestrator::release_run: run is not terminal");
        }
        terminal_ns = it->second->trace_terminal_ns;
        lease = it->second->lease;
        if (off_scheduler() && it->second->single_subtree) {
            lk.unlock();
            return scheduler_->invoke([&] {
                release_run(run_id);
            });
        }
        const bool last = runs_.size() == 1 && building_run_id_ == INVALID_RUN_ID;
        if (off_scheduler()) {
            // A terminal notification can precede the end of fanout traversal.
            // Transfer ownership before erasing the entry so a rejected post
            // leaves the run registered. Even an empty last run can rewind
            // slots retired by earlier commands.
            if (last || !it->second->task_slots.empty()) {
                if (test_hook_) test_hook_(OrchestratorTestPoint::BEFORE_RUN_RETIRE_POST);
                scheduler_->post([this, run = it->second, last] {
                    try {
                        if (!run->task_slots.empty()) allocator_->retire_consumed(*run);
                        if (last) compact_if_quiescent();
                    } catch (...) {
                        // The result is already terminal. Keep draining accepted
                        // work and surface the first failure on admission and close.
                        {
                            std::lock_guard<std::mutex> guard(runs_mu_);
                            if (!retirement_error_) retirement_error_ = std::current_exception();
                        }
                        runs_cv_.notify_all();
                    }
                });
            }
        } else {
            if (!it->second->task_slots.empty()) allocator_->retire_consumed(*it->second);
            may_compact = last;
        }
        runs_.erase(it);
    }
    if (may_compact) compact_if_quiescent();
#if SIMPLER_HOST_STRACE
    if (terminal_ns != 0 && simpler::host_trace::enabled() && simpler_host_trace_detail_enabled()) {
        std::ostringstream retire_attrs;
        retire_attrs << "run_id=" << run_id << " slot_id=" << lease.slot_id << " generation=" << lease.generation
                     << " role=facade ht=Retirement";
        simpler::host_trace::emit(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::PostFenceRetirement), run_id, 0, 0,
            terminal_ns, simpler::host_trace::now_ns() - terminal_ns, retire_attrs.str().c_str()
        );
    }
#endif
}

// Called between Scheduler traversals. Neither the submitter nor an endpoint
// borrows a consumed node. Never shorten a sealed resource proof or treat
// cancellation as a successful predecessor.
void Orchestrator::reclaim_consumed(RunState &run) {
    run.reclaim_queued = false;
    std::lock_guard<std::mutex> registry(runs_mu_);
    if (building_run_id_ != run.id || run.declaration) return;
    std::lock_guard<std::mutex> lk(run.completion_mu);
    if (run.first_error || run.submit_build_error || run.parent_cancel_requested) return;
    if (run.consumed_count < kReclaimBatch || run.consumed_count * 2 < run.task_slots.size()) return;

    size_t keep = 0;
    for (size_t i = 0; i < run.task_slots.size(); ++i) {
        const auto id = run.task_slots[i];
        auto &s = slot_state(id);
        if (s.state.load(std::memory_order_acquire) == TaskState::CONSUMED && s.failure_message.empty()) {
            try {
                run.retired.insert(id);
                allocator_->retire_consumed(id);
                continue;
            } catch (const std::bad_alloc &) {
                // Without a success record this task must stay addressable.
                // Keep the node and finish compacting any previous holes.
            }
        }
        run.task_slots[keep++] = id;
    }
    run.task_slots.resize(keep);
    run.consumed_count = 0;
    run.native_resources_complete = false;
    run.tensor_resources.clear();
}

void Orchestrator::register_run_slot(const std::shared_ptr<RunState> &run, TaskSlot slot, size_t members) {
    auto &state = slot_state(slot);
    if (members > 1) state.ended_members.assign(members, 0);
    state.pending_ends = members;
    std::lock_guard<std::mutex> lk(run->completion_mu);
    if (run->parent_cancel_requested.load(std::memory_order_relaxed)) {
        check_cancel_cleanup(*run);
        std::rethrow_exception(run->first_error);
    }
    // Registration and the identity stamp are one step, paired with the
    // publication in `acquire_lease_locked`: whichever of the two runs second
    // sees the other's effect.
    state.pipeline_lease = run->lease;
    // The task_slots append must not allocate after issued.insert succeeds.
    if (run->task_slots.size() == run->task_slots.capacity()) run->task_slots.reserve(2 * run->task_slots.size() + 1);
    run->issued.insert(slot);
    run->task_slots.push_back(slot);
    ++run->pending_physical_tasks;
    run->active_tasks.fetch_add(1, std::memory_order_relaxed);
}

void Orchestrator::cancel_unstarted_run(const std::shared_ptr<RunState> &run, const std::string &message) {
    // Graph close and the cancel lane can both resume an interrupted sweep.
    std::lock_guard<std::mutex> sweep(run->cancel_sweep_mu);
    std::vector<TaskSlot> slots;
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        check_cancel_cleanup(*run);
        slots.assign(run->task_slots.begin(), run->task_slots.end());
    }

    // Only the slots this call actually cancelled. A slot already RUNNING is
    // owned by the device: it keeps reading its producers' outputs until it
    // completes, and its normal completion path releases those references.
    //
    // BUILDING at submission close means construction or registration failed.
    // No later command can publish it, so the cancellation sweep owns cleanup.
    struct FailurePropagation {
        TaskSlot slot{INVALID_SLOT};
        std::vector<TaskSlot> producers;
        bool owns_releases{false};
    };
    std::vector<FailurePropagation> cancelled;
    cancelled.reserve(slots.size());
    for (TaskSlot slot : slots) {
        TaskSlotState &state = slot_state(slot);
        std::optional<TaskState> claimed = claim_task_failure(state, message);
        if (claimed.has_value() && *claimed != TaskState::BUILDING) {
            // Cancellation is the sole propagation owner for a READY/PENDING
            // claim it won. Publish retryable debt before any preparation can
            // throw; scheduler-owned claims deliberately expose no such debt.
            state.failure_propagation_pending.store(true, std::memory_order_release);
        }
        // A failed registration or an earlier interrupted sweep can leave
        // propagation debt. Commit only after all snapshots succeed.
        bool owed = state.failure_propagation_pending.load(std::memory_order_acquire);
        if (!claimed.has_value() && !owed) continue;
        mark_group_members_skipped(state, message);
        if (test_hook_) test_hook_(OrchestratorTestPoint::FAILURE_FANIN_SNAPSHOT);
        FailurePropagation propagation;
        propagation.slot = slot;
        propagation.producers = state.fanin_producers;
        cancelled.push_back(std::move(propagation));
    }
    // Every step that could still fail recoverably is done, and each of them is
    // idempotent, so an exception above leaves the debt for a retry to resume
    // from. Cancellation owns every debt in this batch exclusively; the
    // exchange settles each debt immediately before its non-repeatable
    // releases.
    for (FailurePropagation &propagation : cancelled) {
        propagation.owns_releases = commit_failure_propagation(slot_state(propagation.slot));
    }
    for (const FailurePropagation &propagation : cancelled) {
        if (propagation.owns_releases) try_consume(propagation.slot);
    }
    // Releasing a producer reference held by a slot that is still RUNNING would
    // let the producer reach CONSUMED — and its HeapRing output be reclaimed —
    // while the device is still reading it, and its real completion would then
    // release the same reference a second time.
    for (const FailurePropagation &propagation : cancelled) {
        if (!propagation.owns_releases) continue;
        for (TaskSlot producer : propagation.producers)
            try_consume(producer);
    }
}

void Orchestrator::decrement_run_tasks(RunId run_id) {
    auto run = find_run(run_id);
    if (run == nullptr) return;
    int32_t remaining = run->active_tasks.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (remaining < 0) {
        // Reaching the fence is what lets the caller observe the failure, so a
        // count mismatch is surfaced as the run's error rather than thrown:
        // this runs on the scheduler thread, where an escaping exception is
        // fatal to the process.
        run->active_tasks.store(0, std::memory_order_release);
        record_run_error(run, std::make_exception_ptr(std::logic_error("Orchestrator: run task count underflow")));
    }
    // Drop storage only after the current fanout traversal has returned.
    if (++run->consumed_count % kReclaimBatch == 0 && scheduler_ && scheduler_->on_scheduler_thread() &&
        !run->reclaim_queued && !run->submission_closed) {
        try {
            scheduler_->post([this, run] {
                reclaim_consumed(*run);
            });
            run->reclaim_queued = true;
        } catch (const std::bad_alloc &) {
            // Retry optional compaction at the next batch. The heap credit
            // has already been returned and the record is still addressable.
        }
    }
    if (remaining <= 0) finish_run_if_ready(run);
}

void Orchestrator::decrement_run_accepts(RunId run_id) {
    auto run = find_run(run_id);
    if (run == nullptr) return;
    bool notify = false;
    bool underflow = false;
    {
        // acceptance_ready() is evaluated under this mutex, so the decrement
        // that can satisfy it happens under the same one — otherwise it lands
        // between the waiter's predicate check and its block, and the notify
        // below is lost.
        std::lock_guard<std::mutex> lk(run->completion_mu);
        int32_t remaining = run->pending_accepts.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (remaining < 0) {
            run->pending_accepts.store(0, std::memory_order_release);
            underflow = true;
            remaining = 0;
        }
        notify = remaining == 0;
    }
    // record_run_error takes completion_mu, so it runs outside the block above.
    if (underflow) {
        record_run_error(
            run, std::make_exception_ptr(std::logic_error("Orchestrator: run acceptance count underflow"))
        );
    }
    if (notify) run->completion_cv.notify_all();
    if (!notify) return;
    // The count reaching zero is what completes "no further dispatch of this
    // run can be issued", so it is evaluated here — outside completion_mu,
    // because the predicate takes it under `runs_mu_`.
    bool authorized_early_launch = false;
    {
        std::lock_guard<std::mutex> runs_lk(runs_mu_);
        authorized_early_launch = refresh_early_launch_locked();
    }
    if (authorized_early_launch && ready_notify_cb_) ready_notify_cb_();
}

void Orchestrator::notify_run_staged(RunId run_id) {
    if (run_id == INVALID_RUN_ID) return;
    bool authorized_early_launch = false;
    {
        std::lock_guard<std::mutex> runs_lk(runs_mu_);
        authorized_early_launch = refresh_early_launch_locked();
    }
    if (authorized_early_launch && ready_notify_cb_) ready_notify_cb_();
}

void Orchestrator::record_run_error(const std::shared_ptr<RunState> &run, std::exception_ptr error) {
    if (run == nullptr || !error) return;
    std::lock_guard<std::mutex> lk(run->completion_mu);
    if (!run->first_error) run->first_error = std::move(error);
}

void Orchestrator::record_run_error(RunId run_id, std::exception_ptr error) {
    if (!error) return;
    record_run_error(find_run(run_id), std::move(error));
}

bool Orchestrator::current_building_run_failed_for_test() const {
    auto run = current_building_run();
    std::lock_guard<std::mutex> lk(run->completion_mu);
    return static_cast<bool>(run->first_error);
}

size_t Orchestrator::begin_run_waiter_count_for_test() const {
    std::lock_guard<std::mutex> lk(runs_mu_);
    return begin_run_waiters_;
}

void Orchestrator::report_task_error(TaskSlot slot, const std::string &message) {
    TaskSlotState &task = slot_state(slot);
    // A local chip can already be communicating when a peer fails to prepare.
    // Stop the callback and queued work before another dispatch can join it.
    if (manager_ && task.worker_type == WorkerType::NEXT_LEVEL && !task.target_worker_ids.empty() &&
        std::all_of(task.target_worker_ids.begin(), task.target_worker_ids.end(), [this](int32_t id) {
            const auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
            return worker && worker->caps().is_local_chip();
        })) {
        auto run = find_run(task.run_id);
        if (!run || run->parent_cancel_requested.load(std::memory_order_acquire)) return;
        try {
            cancel_run(task.run_id, message);
        } catch (...) {
            // Never unwind through a member completion. An interrupted sweep
            // cannot prove which references are safe to retire.
            if (scheduler_) scheduler_->stop_dispatch_from_progress();
            abandon_from_progress(task.run_id, std::current_exception());
        }
        return;
    }
    record_run_error(task.run_id, std::make_exception_ptr(std::runtime_error(message)));
}

void Orchestrator::retire_execution_if_ready(const std::shared_ptr<RunState> &run) {
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        if (!run->submission_closed || run->pending_physical_tasks) return;
        const auto phase = run->phase.load(std::memory_order_acquire);
        if (phase != RunPhase::EXECUTING && !run->submission_failed) return;
    }
    std::unique_lock<std::mutex> registry(runs_mu_);
    if (!run->execution_retired) retire_terminal_run(run, std::move(registry));
}

void Orchestrator::mark_task_ended(TaskSlot slot, int32_t group_index) {
    const auto run_id = allocator_->end_task_member(slot, group_index);
    if (run_id == INVALID_RUN_ID) return;
    auto run = find_run(run_id);
    if (run == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        if (--run->pending_physical_tasks || !run->submission_closed) return;
    }
    retire_execution_if_ready(run);
}

void Orchestrator::mark_task_accepted(TaskSlot slot) {
    // Reached from a WorkerThread, where an escaping exception is fatal to the
    // process, so an unknown slot degrades to "no fence advance" instead of
    // throwing; the dispatch's completion still reports the failure.
    decrement_run_accepts(allocator_->slot_run_id(slot));
}

void Orchestrator::await_run_admission(RunId run_id) {
    // Direct device control — malloc / free / copy_* / domain and region
    // creation — reaches a child without a TaskSlot, so the ready-queue FIFO
    // does not order it and the mailbox mutex only serialises one command at a
    // time. A prepared successor that freed or overwrote child memory the
    // active run is still reading would break the whole-run ordering the FIFO
    // exists to provide.
    //
    // The run is named by the caller rather than read from building_run_id_:
    // that field says a graph callback is open *somewhere*, not that this
    // thread is inside it, and a public Worker.copy_* on another thread must
    // not be charged to whichever run happens to be building.
    if (run_id == INVALID_RUN_ID) return;
    std::unique_lock<std::mutex> lk(runs_mu_);
    auto building = runs_.find(run_id);
    if (building != runs_.end()) building->second->used_direct_control = true;
    if (building != runs_.end() && building->second->activation_held) {
        throw std::logic_error(
            "direct device control is unavailable in a success-held callback; "
            "allocate and copy resources during preparation before submitting the dependent run"
        );
    }
    runs_cv_.wait(lk, [this, run_id] {
        if (cancel_cleanup_failed_) throw ParentCancelCleanupFailed("parent cancellation cleanup failed; close worker");
        if (active_run_id_ == run_id) return true;
        auto it = runs_.find(run_id);
        if (it == runs_.end() || is_terminal(it->second->phase.load(std::memory_order_acquire))) return true;
        // The callback holds the submission lock. Authorizing an earlier
        // held run can require its caller to finish a predecessor outside it.
        for (RunId id : run_fifo_) {
            if (id >= run_id) break;
            auto earlier = runs_.find(id);
            if (earlier != runs_.end() && earlier->second->activation_held &&
                !is_terminal(earlier->second->phase.load(std::memory_order_acquire))) {
                throw std::logic_error(
                    "direct device control requires waiting for the earlier success predecessor "
                    "before submitting this run"
                );
            }
        }
        return false;
    });
}

uint64_t Orchestrator::committed_device_memory(int worker_id) {
    auto *wt = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (!wt) throw std::runtime_error("Orchestrator::committed_device_memory: invalid worker_id");
    return wt->control_committed_device_memory();
}

DeviceMemoryInfo Orchestrator::device_memory_info(int worker_id) {
    auto *wt = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (!wt) throw std::runtime_error("Orchestrator::device_memory_info: invalid worker_id");
    return wt->control_device_memory_info();
}

DfxFlushReport Orchestrator::flush_diagnostics(int worker_id, double timeout_s) {
    auto *wt = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
    if (!wt) throw std::runtime_error("Orchestrator::flush_diagnostics: invalid worker_id");
    return wt->control_dfx_flush(timeout_s);
}

TaskSlotState &Orchestrator::slot_state(TaskSlot s) {
    TaskSlotState *p = allocator_->slot_state(s);
    if (!p) throw std::runtime_error("Orchestrator::slot_state: invalid slot id");
    return *p;
}

// ---------------------------------------------------------------------------
// alloc(shape, dtype) — user-facing intermediate buffer from the HeapRing
// ---------------------------------------------------------------------------

uint64_t Orchestrator::output_alloc_bytes(const ChipTensor &t) { return align_up(t.nbytes(), HEAP_ALIGN); }

uint64_t Orchestrator::alloc(const std::vector<uint32_t> &shape, DataType dtype, const CanonicalIdentity &identity) {
    auto run = current_building_run();
    if (shape.empty()) {
        // Rank-0 tensors are not supported across the ABI, and a buffer no
        // consumer can name is not worth allocating or registering.
        throw std::invalid_argument("Orchestrator::alloc: shape must have at least one dimension");
    }
    if (shape.size() > MAX_WIRE_TENSOR_DIMS) {
        throw std::invalid_argument("Orchestrator::alloc: shape exceeds MAX_WIRE_TENSOR_DIMS");
    }

    uint64_t numel = 1;
    for (uint32_t d : shape)
        numel *= static_cast<uint64_t>(d);
    uint64_t bytes = numel * get_element_size(dtype);
    uint64_t aligned = align_up(bytes, HEAP_ALIGN);

    // Inherit the caller's scope depth so alloc buffers land in the same
    // ring as any tasks submitted inside that scope — an alloc inside a
    // nested `with orch.scope():` uses the nested ring and reclaims
    // independently of the outer ring (Strict-1).
    AllocResult ar = allocator_->alloc(aligned, scope_->current_depth());
    if (ar.slot == INVALID_SLOT) {
        throw std::runtime_error("Orchestrator::alloc: allocator shutdown");
    }

    TaskSlotState &s = slot_state(ar.slot);
    s.reset();
    s.run_id = run->id;
    // From the moment the run owns this slot until COMPLETED publication, a
    // failed alloc must remain claimable by run cancellation. FREE would make
    // cancellation skip the registered slot and strand active_tasks forever.
    s.state.store(TaskState::BUILDING, std::memory_order_release);
    try {
        if (test_hook_) test_hook_(OrchestratorTestPoint::ALLOC_RUN_SLOT_REGISTERING);
        register_run_slot(run, ar.slot);
    } catch (...) {
        // Registration itself has strong ownership semantics: push_back either
        // published the slot or threw without changing the run. On the latter
        // path no cancellation can discover it, so release the Ring claim here.
        s.state.store(TaskState::CONSUMED, std::memory_order_release);
        allocator_->release(ar.slot);
        allocator_->retire_consumed(ar.slot);
        throw;
    }

    try {
        // No fanin — alloc has no work to wait on.
        s.fanin_count.store(0, std::memory_order_relaxed);
        s.fanin_released.store(0, std::memory_order_relaxed);

        // Initial fanout_total = scope_ref. Tensor-derived consumers that retain
        // this slot increment fanout_total during Scheduler registration.
        const int32_t scope_ref = (scope_->depth() > 0) ? 1 : 0;
        if (scope_ref > 0) {
            // Register before charging fanout_total. If registration throws, scope
            // teardown cannot release this slot, so charging first would leave a
            // reference neither scope_end nor cancellation can satisfy.
            scope_->register_task(ar.slot);
            if (test_hook_) test_hook_(OrchestratorTestPoint::SCOPE_REGISTERED);
        }
        s.fanout_total = scope_ref;

        uint64_t ptr = reinterpret_cast<uint64_t>(ar.heap_ptr);
        // A 0-byte request has no buffer for anyone to depend on, so registering a
        // mapping would only wire a consumer to a backing that does not exist.
        if (ptr != 0) {
            TensorKey key = TensorKey::local_host(identity);
            // Prepare the cleanup journal before publishing the TensorMap entry.
            // A failed insert then leaves either no mapping or a mapping cancellation
            // can erase; the reverse order can leak an unjournaled producer entry.
            s.output_keys.push_back(key);
            if (test_hook_) test_hook_(OrchestratorTestPoint::ALLOC_OUTPUT_KEY_PREPARED);
            // The allocation covers its whole backing, which is what a default TensorFootprint
            // spans — so every view a consumer later takes of it resolves back to this slot.
            tensormap_->insert(run->id, key, TensorFootprint{}, ar.slot);
        }

        auto publish = [this, id = ar.slot] {
            auto &node = slot_state(id);
            node.fanout_released.store(1, std::memory_order_relaxed);
            node.state.store(TaskState::COMPLETED, std::memory_order_release);
        };
        if (test_hook_) test_hook_(OrchestratorTestPoint::BEFORE_ALLOC_COMPLETION_POST);
        if (off_scheduler()) scheduler_->post(publish);
        else publish();
        return ptr;
    } catch (...) {
        // A caught allocation error leaves the run responsible for its BUILDING slot.
        // Normal close must cancel the slot even if the callback returns successfully.
        record_build_error(*run, std::current_exception());
        throw;
    }
}

// =============================================================================
// User-facing submit_* — thin wrappers around submit_impl
// =============================================================================

SubmitResult Orchestrator::submit_next_level(
    const CallableIdentity &callable, const TaskArgs &args, const CallConfig &config, int32_t worker_id,
    const std::vector<int32_t> &eligible_worker_ids, const RemoteTaskArgsSidecar &remote_sidecar,
    std::shared_ptr<TaskCompletion> completion, const ProgramHostInputs &host
) {
    std::vector<int32_t> target_worker_ids{worker_id};
    std::vector<std::vector<int32_t>> worker_id_sets;
    if (!eligible_worker_ids.empty()) worker_id_sets = {eligible_worker_ids};
    std::vector<RemoteTaskArgsSidecar> sidecars;
    if (!remote_sidecar.tensors.empty() || !remote_sidecar.empty()) sidecars = {remote_sidecar};
    return submit_impl(
        WorkerType::NEXT_LEVEL, callable, config, {args}, std::move(target_worker_ids), std::move(worker_id_sets),
        std::move(sidecars), std::move(completion), nullptr, host
    );
}

SubmitResult Orchestrator::submit_next_level_group(
    const CallableIdentity &callable, std::vector<TaskArgs> args_list, const CallConfig &config,
    const std::vector<int32_t> &worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids,
    const std::vector<RemoteTaskArgsSidecar> &remote_sidecars, std::shared_ptr<TaskCompletion> completion,
    const ProgramHostInputs &host
) {
    return submit_impl(
        WorkerType::NEXT_LEVEL, callable, config, std::move(args_list), worker_ids, eligible_worker_ids,
        remote_sidecars, std::move(completion), nullptr, host
    );
}

std::optional<LocalGroupTemplate> LocalGroupTemplate::prepare(
    const GroupTaskArgs &source, const std::vector<int32_t> &workers, const GroupTaskArgs::Contexts &contexts,
    const std::string &token, const ChipCallable *chip
) {
    // Moving a vector would leave caller-held element references pointing
    // into the validated snapshot. Only the binding owns a copy-on-write plan.
    return prepare_snapshot(std::make_shared<const GroupTaskArgs>(source), workers, contexts, token, chip, {});
}

std::optional<LocalGroupTemplate> LocalGroupTemplate::prepare_snapshot(
    std::shared_ptr<const GroupTaskArgs> plan, std::vector<int32_t> workers, GroupTaskArgs::Contexts contexts,
    std::string token, const ChipCallable *chip, const BufferVisitor &visit_buffer, GroupRequirements needs
) {
    const size_t count = workers.size();
    if (!plan || !count) throw std::invalid_argument("GroupTaskArgs requires a plan and at least one worker");
    const auto check_start = simpler::host_trace::enabled() ? simpler::host_trace::now_ns() : 0;
    GroupAccess access;
    access.complete = needs.envelope;
    access.reads_collected = needs.reads;
    if (needs.envelope) access.resources.reserve(plan->tensors.size() * count);
    if (needs.reads) access.dependencies.reads.reserve(plan->tensors.size() * count);
    for (size_t rank = 0; rank < count; ++rank) {
        HostControlViews controls;
        for (size_t i = 0; i < plan->tensors.size(); ++i) {
            TensorTransfer request;
            const Tensor view = plan->checked_tensor(i, rank, workers[rank], count, &request);
            const auto kind = static_cast<BackendKind>(view.buffer.backend_kind);
            if (request == TensorTransfer::MAP || kind == BackendKind::REMOTE_SIDECAR) return std::nullopt;
            const auto &column = plan->tensors[i];
            if (chip && rank == 0) validate_call_direction(chip, static_cast<int32_t>(i), column.tag);
            if (request == TensorTransfer::NONE &&
                view.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST))
                controls.add(view, column.tag);
            if (visit_buffer) visit_buffer(rank, i, workers[rank], view.buffer);
            access.add(view, column.tag, workers[rank], column.no_dep);
        }
    }
    size_t descriptors = 0;
    const size_t bytes = group_wire_size(*plan, count, &descriptors);
    LocalGroupTemplate group(std::move(plan), std::move(workers), std::move(contexts), std::move(token), bytes);
    group.descriptors = descriptors;
    group.check_start = check_start;
    group.check_ns = check_start ? simpler::host_trace::now_ns() - check_start : 0;
    group.access = std::move(access);
    return group;
}

GroupRequirements Orchestrator::group_requirements() const {
    // The callback is the only producer. Concurrent consumption can remove
    // writers but cannot add one or restore coverage after prefix retirement.
    const auto run = current_building_run();
    const bool reads = !tensormap_->empty(run->id);
    std::lock_guard<std::mutex> registry(runs_mu_);
    return {reads, run->retired.empty()};
}

SubmitResult Orchestrator::submit_next_level_group(
    const CallableIdentity &callable, const LocalGroupTemplate &group, const CallConfig &config,
    const std::vector<std::vector<int32_t>> &eligible_worker_ids, std::shared_ptr<TaskCompletion> completion,
    const ProgramHostInputs &host
) {
    if (!group.plan || group.workers.empty() || callable.kind != CallableKind::CHIP_CALLABLE ||
        callable.target_namespace != TargetNamespace::LOCAL_CHIP)
        throw std::invalid_argument("Group templates require local CHIP workers");
    if constexpr (TaskArgs::kFullValidation) {
        // The overlap diagnostic is per member, never between two ranks.
        for (size_t rank = 0; rank < group.workers.size(); ++rank) {
            validate_write_overlaps({group.plan->resolve(rank, group.workers, group.contexts)});
        }
    }
    return submit_impl(
        WorkerType::NEXT_LEVEL, callable, config, {group.plan->dependencies}, group.workers, eligible_worker_ids, {},
        std::move(completion), &group, host
    );
}

void Orchestrator::plan_sub_hosts(
    const std::vector<TaskArgs> &members, std::optional<int32_t> worker_id, std::vector<RemoteTaskArgsSidecar> &sidecars
) const {
    if (!manager_ || !manager_->mpi_sub_pool()) {
        if (!sidecars.empty()) throw std::invalid_argument("Host FD arguments require an MPI SUB pool");
        return;
    }
    for (const auto &sidecar : sidecars) {
        if (sidecar.domain_contexts.empty()) continue;
        if (!worker_id || members.size() != 1 || sidecars.size() != 1)
            throw std::invalid_argument("SubWorker domain requires an explicit target");
        const auto &args = members.front();
        std::vector<bool> seen(args.scalar_count(), false);
        for (const auto &binding : sidecar.domain_contexts) {
            const auto index = binding.scalar_index;
            if (index >= seen.size() || seen[index] || args.scalar(index) != 0)
                throw std::invalid_argument("invalid SubWorker domain scalar slot");
            seen[index] = true;
        }
    }
    if (members.empty() || members.size() > manager_->sub_count())
        throw std::invalid_argument("Direct MPI SUB group size must fit the SubWorker pool");
    const auto *target = worker_id ? manager_->get_worker_by_id(WorkerType::SUB, *worker_id) : nullptr;
    if (worker_id && (!target || members.size() != 1)) throw std::invalid_argument("invalid SUB target");
    if (!sidecars.empty() && sidecars.size() != members.size())
        throw std::invalid_argument("invalid SUB sidecar count");
    const auto fd_count = target ? static_cast<size_t>(target->supports_sub_host_fd()) : manager_->sub_host_fd_count();
    const bool mixed = !target && fd_count && fd_count < manager_->sub_count() && !sidecars.empty();
    RemoteTaskArgsSidecar empty;
    const size_t budget = RemoteTaskArgsSidecar::STAGE_BUDGET;
    size_t reservation = 0;
    bool imports = false;
    std::vector<SubHostCost> costs;
    if (mixed) costs.reserve(members.size());
    for (size_t i = 0; i < members.size(); ++i) {
        const auto &args = members[i];
        const auto &sidecar = sidecars.empty() ? empty : sidecars[i];
        if (!sidecar.host_fds.empty() && sidecar.host_fds.size() != static_cast<size_t>(args.tensor_count()))
            throw std::invalid_argument("invalid SUB Host FD count");
        const bool share = fd_count && !sidecar.host_fds.empty();
        imports |= share;
        const auto bytes = RemoteL3Endpoint::sub_host_staging_bytes(args, sidecar, share);
        if (!mixed) {
            if (bytes > budget - reservation)
                throw std::invalid_argument("Direct MPI group exceeds the Worker Host staging budget");
            reservation += bytes;
            continue;
        }
        size_t copy = bytes;
        if (share) {
            // The shared plan already checked every view. Its copy-only
            // counterpart may exceed a per-task staging or writeback limit.
            try {
                copy = RemoteL3Endpoint::sub_host_staging_bytes(args, sidecar, false);
            } catch (const remote_l3::HostStageLimit &) {
                copy = budget + 1;
            }
        }
        costs.push_back({i, bytes, copy});
    }
    // A local FD can only remove staging bytes. Allocate the available
    // imports to mandatory members, then to the largest savings.
    std::stable_sort(costs.begin(), costs.end(), [](const auto &a, const auto &b) {
        return a.copy - a.local > b.copy - b.local;
    });
    for (size_t i = 0; i < costs.size(); ++i) {
        const auto bytes = i < fd_count ? costs[i].local : costs[i].copy;
        if (bytes > budget) throw std::invalid_argument("Direct MPI SUB exceeds 512 MiB on available targets");
        if (bytes > budget - reservation)
            throw std::invalid_argument("Direct MPI group exceeds the Worker Host staging budget");
        reservation += bytes;
    }
    if (imports || reservation) {
        sidecars.resize(members.size());
        auto &plan = sidecars.front();
        plan.prepare_host = true;
        plan.stage_bytes = reservation;
        plan.sub_costs = std::move(costs);
    }
}

SubmitResult Orchestrator::submit_sub(
    const CallableIdentity &callable, const TaskArgs &args, std::optional<int32_t> worker_id,
    std::shared_ptr<TaskCompletion> completion, std::vector<RemoteTaskArgsSidecar> sidecars
) {
    std::vector<int32_t> targets;
    if (worker_id) targets.push_back(*worker_id);
    return submit_impl(
        WorkerType::SUB, callable, CallConfig{}, {args}, std::move(targets), {}, std::move(sidecars),
        std::move(completion)
    );
}

SubmitResult Orchestrator::submit_sub_group(
    const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
    std::vector<RemoteTaskArgsSidecar> sidecars
) {
    return submit_impl(WorkerType::SUB, callable, CallConfig{}, args_list, {}, {}, std::move(sidecars));
}

// =============================================================================
// submit_impl — shared 7-step submit machinery
// =============================================================================

SubmitResult Orchestrator::submit_impl(
    WorkerType worker_type, const CallableIdentity &callable, const CallConfig &config, std::vector<TaskArgs> args_list,
    std::vector<int32_t> target_worker_ids, std::vector<std::vector<int32_t>> eligible_worker_ids,
    std::vector<RemoteTaskArgsSidecar> remote_sidecars, std::shared_ptr<TaskCompletion> completion,
    const LocalGroupTemplate *group_template, const ProgramHostInputs &host
) {
    auto run = current_building_run();
    if (args_list.empty()) throw std::invalid_argument("Orchestrator: args_list must not be empty");
    config.validate();
    validate_worker_eligibility(
        worker_type, callable, args_list, target_worker_ids, eligible_worker_ids, group_template
    );
    if (worker_type == WorkerType::SUB) {
        plan_sub_hosts(
            args_list, target_worker_ids.empty() ? std::nullopt : std::optional{target_worker_ids.front()},
            remote_sidecars
        );
    } else {
        validate_remote_sidecars(args_list, remote_sidecars, target_worker_ids, eligible_worker_ids);
    }
    validate_explicit_deps(*run, args_list);
    validate_submit_access(
        args_list, worker_type == WorkerType::NEXT_LEVEL && callable.kind == CallableKind::CHIP_CALLABLE
    );
    if constexpr (TaskArgs::kFullValidation) validate_write_overlaps(args_list);

    if (run->parent_cancel_requested.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(run->completion_mu);
        check_cancel_cleanup(*run);
        std::rethrow_exception(run->first_error);
    }
    if (run->submit_build_error) std::rethrow_exception(run->submit_build_error);
    if (completion) {
        // A building run can only lose upstream gates. Record them once,
        // and keep active callbacks off the run-registry lock.
        if (run->phase.load(std::memory_order_acquire) == RunPhase::BUILDING &&
            run->builder.load(std::memory_order_relaxed) == std::thread::id{}) {
            std::lock_guard<std::mutex> lk(runs_mu_);
            for (RunId id : run_fifo_) {
                const auto &pending = runs_.at(id);
                if (pending->activation_held) run->success_fences.emplace_back(pending);
                if (id == run->id) break;
            }
            run->builder.store(std::this_thread::get_id(), std::memory_order_release);
        }
        completion->attach(run);
    }
    try {
        return build_task_slot(
            run, worker_type, callable, config, std::move(args_list), std::move(target_worker_ids),
            std::move(remote_sidecars), completion, group_template, host, eligible_worker_ids
        );
    } catch (...) {
        auto error = std::current_exception();
        record_build_error(*run, error);
        if (completion) completion->fail(error);
        throw;
    }
}

bool Orchestrator::assign_group_lease(RunState &run, TaskSlotState &next, const TaskSlotState &prev, bool device_edge) {
    if (!manager_ || !prev.is_group() || prev.worker_type != WorkerType::NEXT_LEVEL) return false;
    // Every target names this same previous slot. With unique worker IDs,
    // equal counts imply equal chip sets, regardless of logical rank order.
    if (next.target_worker_ids.size() != prev.target_worker_ids.size()) return false;
    const auto state = prev.state.load(std::memory_order_acquire);
    // A Device consumer can wait for dispatch. Independent work must still
    // be able to pass a blocked Group without a synthetic dependency.
    if (state != TaskState::RUNNING && state != TaskState::READY && !(device_edge && state == TaskState::PENDING))
        return false;
    const TaskSlotState *pair[] = {&next, &prev};
    for (const auto *task : pair) {
        if (task->callable.kind != CallableKind::CHIP_CALLABLE ||
            task->callable.target_namespace != TargetNamespace::LOCAL_CHIP || !task->remote_sidecars.empty())
            return false;
        if (task->config.diagnostics_any()) return false;
        // LocalGroupTemplate admits only local views without MAP or remote sidecars.
        // Its per-rank TaskArgs exist only in the chip workers.
        for (size_t rank = 0; rank < task->task_args_list.size(); ++rank) {
            if (!task->task_args_list[rank].supports_local_device_order(task->target_worker_ids[rank])) return false;
        }
    }
    for (int32_t id : next.target_worker_ids) {
        auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
        if (!worker || worker->caps().kind != WorkerEndpointKind::LOCAL_MAILBOX ||
            !worker->caps().supports_frame_staging || worker->caps().max_inflight_tasks < 2)
            return false;
    }
    std::lock_guard<std::mutex> lock(runs_mu_);
    if (active_run_id_ != run.id || run.activation_held || admission_depth_ < 2 || !run_resources_.owns(run.lease))
        return false;
    // The outer run can span many Groups. Respect a narrower endpoint
    // report now, without revoking a lease used by an in-flight Group.
    if (folded_endpoint_capacity_locked() == 1) return false;
    if (!run.group_lease.generation) {
        auto other = run_resources_.try_acquire(admission_depth_);
        if (!other) return false;
        run.group_lease = *other;
    }
    next.pipeline_lease = prev.pipeline_lease.slot_id == run.lease.slot_id ? run.group_lease : run.lease;
    return true;
}

SubmitResult Orchestrator::build_task_slot(
    const std::shared_ptr<RunState> &run, WorkerType worker_type, const CallableIdentity &callable,
    const CallConfig &config, std::vector<TaskArgs> args_list, std::vector<int32_t> target_worker_ids,
    std::vector<RemoteTaskArgsSidecar> remote_sidecars, const std::shared_ptr<TaskCompletion> &completion,
    const LocalGroupTemplate *group_template, const ProgramHostInputs &host,
    const std::vector<std::vector<int32_t>> &eligible_worker_ids
) {
    if (completion) request_run_observation(*run);
    const Inputs inputs{args_list, group_template, host};
    const size_t count = inputs.size();
    const bool local_chip = worker_type == WorkerType::NEXT_LEVEL && callable.kind == CallableKind::CHIP_CALLABLE &&
                            callable.target_namespace == TargetNamespace::LOCAL_CHIP && remote_sidecars.empty();
    auto snapshot = plan_host_snapshot(inputs, local_chip ? &target_worker_ids : nullptr);
    if (!snapshot.bindings.empty() && !remote_sidecars.empty()) {
        // A local MPI FD names the caller's original mapping. Inline and
        // chunked staging both read the scheduler-owned copy instead.
        // Program inputs share an exact snapshot, but distinct overlapping
        // views can have disjoint heap slots. Reserve their post-bind layout
        // before allocating the heap or publishing the group.
        std::vector<std::vector<uint64_t>> offsets(count);
        for (const auto &binding : snapshot.bindings) {
            auto &row = offsets[binding.rank];
            if (row.empty()) row.resize(args_list[binding.rank].tensor_count(), UINT64_MAX);
            row[binding.index] = snapshot.copies[binding.source].heap_offset;
            auto &fds = remote_sidecars[binding.rank].host_fds;
            if (!fds.empty()) fds.at(binding.index) = -1;
        }
        remote_sidecars.front().prepare_host = false;
        validate_remote_sidecars(args_list, remote_sidecars, target_worker_ids, eligible_worker_ids, offsets);
    }
    size_t stage_bytes = group_template ? group_template->wire_bytes : 0;
#if SIMPLER_HOST_STRACE
    int64_t stage_start = 0;
    int64_t stage_ns = 0;
#endif
    auto stage = [&](const GroupWireBindings *bindings) {
#if SIMPLER_HOST_STRACE
        if (simpler::host_trace::enabled()) stage_start = simpler::host_trace::now_ns();
#endif
        auto staged = group_pool_.stage(
            *group_template->plan, count, group_template->contexts, group_template->shm_token, stage_bytes, bindings
        );
#if SIMPLER_HOST_STRACE
        if (stage_start) stage_ns = simpler::host_trace::now_ns() - stage_start;
#endif
        return staged;
    };
    // Bind snapshots to their final offsets before publishing the template.
    auto payload = group_template && snapshot.bindings.empty() ? stage(nullptr) : nullptr;
    AllocResult ar = allocator_->alloc(snapshot.bytes, scope_->current_depth());
    if (ar.slot == INVALID_SLOT) {
        throw std::runtime_error("Orchestrator: allocator shutdown");
    }
    TaskSlot slot = ar.slot;

#if SIMPLER_HOST_STRACE
    std::optional<simpler::host_trace::SpanScope> submit_trace;
    uint64_t trace_callable_hash = 0;
#endif

    TaskSlotState &s = slot_state(slot);
    s.reset();
    s.run_id = run->id;
    s.worker_type = worker_type;
    s.completion = completion;
    // Cancellation can account for the reserved node if payload construction
    // fails before the registration reaches the Scheduler.
    s.state.store(TaskState::BUILDING, std::memory_order_release);
    try {
        if (group_template && !snapshot.bindings.empty()) {
            GroupWireBindings bindings;
            snapshot.bind(inputs, *allocator_, ar, args_list, &bindings);
            stage_bytes = group_wire_size(*group_template->plan, count, nullptr, &bindings);
            payload = stage(&bindings);
        }
#if SIMPLER_HOST_STRACE
        if (worker_type == WorkerType::NEXT_LEVEL && simpler::host_trace::enabled()) {
            std::memcpy(&trace_callable_hash, callable.digest.data(), sizeof(trace_callable_hash));
            std::ostringstream trace_attrs;
            trace_attrs << "run_id=" << run->id << " task_slot=" << slot << " group_index=" << (count == 1 ? 0 : -1)
                        << " group_size=" << count;
            if (group_template) {
                using namespace simpler::host_trace;
                trace_attrs << " group_template=1 group_stage_ns=" << stage_ns << " group_bytes=" << stage_bytes;
                // Each interval owns its attributes so the fixed Host Span record fits even for large Groups.
                if (group_template->check_start) {
                    std::ostringstream attrs;
                    attrs << "task_slot=" << slot << " operands=" << inputs.tensor_count()
                          << " descriptors=" << group_template->descriptors
                          << " domains=" << group_template->contexts.size()
                          << " envelopes=" << group_template->access.resources.size()
                          << " reads=" << group_template->access.dependencies.reads.size()
                          << " writes=" << group_template->access.dependencies.writes.size();
                    emit(
                        host_span_name(HostSpan::GroupCheck), run->id, trace_callable_hash, 0,
                        group_template->check_start, group_template->check_ns, attrs.str().c_str()
                    );
                }
                if (stage_start) {
                    const auto stats = group_pool_.stats();
                    std::ostringstream attrs;
                    size_t packed = 0, bytes = 0;
                    for (const auto &binding : snapshot.bindings) {
                        if (!binding.pool) continue;
                        ++packed;
                        bytes += snapshot.copies[binding.source].bytes;
                    }
                    const auto packed_ranks =
                        std::count_if(snapshot.packs.begin(), snapshot.packs.end(), [](const auto &pack) {
                            return static_cast<bool>(pack);
                        });
                    attrs << "task_slot=" << slot << " group_blocks=" << stats.blocks
                          << " group_pool_bytes=" << stats.bytes << " group_created=" << stats.created
                          << " input_pack_tensors=" << packed << " input_pack_bytes=" << bytes
                          << " input_pack_ranks=" << packed_ranks;
                    emit(
                        host_span_name(HostSpan::GroupStage), run->id, trace_callable_hash, 0, stage_start, stage_ns,
                        attrs.str().c_str()
                    );
                }
            }
            if (target_worker_ids.size() == 1) trace_attrs << " worker_id=" << target_worker_ids.front();
            trace_attrs << " role=facade";
            submit_trace.emplace(
                simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::Submit), run->id,
                trace_callable_hash, 0, trace_attrs.str()
            );
        }
#endif

        if (test_hook_) test_hook_(OrchestratorTestPoint::SUBMIT_RUN_SLOT_REGISTERING);
        collect_run_resources(run, worker_type, callable, inputs, target_worker_ids, remote_sidecars);
        register_run_slot(run, slot, count);
    } catch (...) {
        // The run never acquired this slot, so cancellation cannot discover
        // it. Return the combined slot/HeapRing reservation directly.
        s.state.store(TaskState::CONSUMED, std::memory_order_release);
        allocator_->release(slot);
        allocator_->retire_consumed(slot);
        throw;
    }
    // Charge a scope credit only after scope_end can find this slot.
    int32_t scope_ref = (scope_->depth() > 0) ? 1 : 0;
    if (scope_ref > 0) {
        scope_->register_task(slot);
        if (test_hook_) test_hook_(OrchestratorTestPoint::SCOPE_REGISTERED);
    }
    s.fanout_total = scope_ref;

    s.callable = callable;
    s.config = config;
    // Resolve the submitted views before moving their storage.
    std::vector<ProducerDependency> producers;
#if SIMPLER_HOST_STRACE
    const auto dep_start = stage_start ? simpler::host_trace::now_ns() : 0;
#endif
    infer_deps(slot, inputs, target_worker_ids, remote_sidecars, producers, s.output_keys);
#if SIMPLER_HOST_STRACE
    if (dep_start) {
        using namespace simpler::host_trace;
        const auto duration = now_ns() - dep_start;
        std::ostringstream attrs;
        attrs << "task_slot=" << slot << " producers=" << producers.size() << " merge_locked_ns=" << inputs.merge_ns;
        emit(
            host_span_name(HostSpan::GroupDependencies), run->id, trace_callable_hash, 1, dep_start, duration,
            attrs.str().c_str()
        );
    }
#endif

    if (!group_template && !snapshot.bindings.empty()) snapshot.bind(inputs, *allocator_, ar, args_list);

    // The slot owns either the explicit arguments or the shared template.
    std::vector<GroupMemberState> group_member_states;
    std::vector<EndpointOutcome> group_member_outcomes;
    if (count > 1) {
        // Scheduler dispatch must not allocate after it publishes RUNNING: a
        // failure there would leave neither dispatch nor cancellation owning
        // the slot. Prepare both vectors while BUILDING and commit them only
        // after both allocations succeed.
        group_member_states.assign(count, GroupMemberState::NOT_DISPATCHED);
        if (test_hook_) test_hook_(OrchestratorTestPoint::GROUP_MEMBER_STATES_PREPARED);
        group_member_outcomes.assign(count, EndpointOutcome::SKIPPED);
    }
    if (count == 1) {
        s.is_group_ = false;
        s.task_args = std::move(args_list.front());
        if (!remote_sidecars.empty()) s.remote_sidecar = std::move(remote_sidecars.front());
    } else {
        std::lock_guard<std::mutex> lk(s.group_mu);
        s.is_group_ = true;
        if (!group_template) s.task_args_list = std::move(args_list);
        s.remote_sidecars = std::move(remote_sidecars);
        s.group_member_states.swap(group_member_states);
        s.group_member_outcomes.swap(group_member_outcomes);
    }
    s.target_worker_ids = std::move(target_worker_ids);
    s.group_payload = std::move(payload);
    s.input_packs = std::move(snapshot.packs);
    if (!off_scheduler()) {
        register_dependencies(run, slot, producers);
    } else {
        // The reserved node owns all per-rank arguments. Only move edge ids
        // across the FIFO. The builder never looks up a producer node.
        scheduler_->post([this, run, slot, producers = std::move(producers)] {
            if (!run->registration_error) {
                try {
                    register_dependencies(run, slot, producers);
                    return;
                } catch (...) {
                    run->registration_error = std::current_exception();
                    record_run_error(run, run->registration_error);
                }
            }
            // A resident callback can wait for feedback before posting close.
            // Leave partially registered slots to the cancellation sweep.
            auto &node = slot_state(slot);
            if (node.completion) node.completion->fail(run->registration_error);
        });
    }
    return SubmitResult{run->id, slot};
}

void Orchestrator::register_dependencies(
    const std::shared_ptr<RunState> &run, TaskSlot slot, const std::vector<ProducerDependency> &producers
) {
    auto &s = slot_state(slot);
#if SIMPLER_HOST_STRACE
    const bool trace_registration = s.worker_type == WorkerType::NEXT_LEVEL && simpler::host_trace::enabled();
    const int64_t registration_start_ns = trace_registration ? simpler::host_trace::now_ns() : 0;
#endif
    const TaskSlot previous =
        s.worker_type == WorkerType::NEXT_LEVEL ? run->record_chip_submission(slot, s.target_worker_ids) : INVALID_SLOT;
    if (previous != INVALID_SLOT && s.is_group()) {
        // Queue placement is independent of DAG membership. An explicit or Host
        // edge must still observe success even if it also aliases device storage.
        const auto edge = std::find_if(producers.begin(), producers.end(), [previous](const auto &dep) {
            return dep.slot == previous;
        });
        // Feedback retirement can already have reclaimed the last slot on an idle chip.
        const auto *prev = allocator_->slot_state(previous);
        if (prev && (edge == producers.end() || edge->device_only) &&
            assign_group_lease(*run, s, *prev, edge != producers.end())) {
            s.queued_after = previous;
        }
    }

    // Terminal inputs need no wait. A completed allocation can still be
    // retained by this consumer until it returns its last reference.
    int32_t live_fanins = 0;
    bool poisoned_by_failed_producer = false;
    std::string poison_message;
    for (const ProducerDependency &dependency : producers) {
        TaskSlot prod = dependency.slot;
        if (run->retired.contains(prod)) continue;
        TaskSlotState &ps = slot_state(prod);

        TaskState ps_state = ps.state.load(std::memory_order_acquire);
        if (ps_state == TaskState::CONSUMED) {
            if (!ps.failure_message.empty()) {
                poisoned_by_failed_producer = true;
                if (poison_message.empty()) poison_message = ps.failure_message;
            }
            continue;
        }
        if (!dependency.retain && (ps_state == TaskState::COMPLETED || ps_state == TaskState::FAILED)) {
            if (ps_state == TaskState::FAILED) {
                poisoned_by_failed_producer = true;
                if (poison_message.empty()) poison_message = ps.failure_message;
            }
            continue;
        }
        // Keep failure propagation and ownership even for a device edge.
        // A completed producer has already walked its fanout. Only the
        // retaining credit and the consumer's reverse edge are needed.
        if (ps_state != TaskState::COMPLETED) ps.fanout_consumers.push_back(slot);
        if (dependency.retain) {
            ps.fanout_total++;
            try {
                if (test_hook_) test_hook_(OrchestratorTestPoint::PRODUCER_FORWARD_EDGE_PUBLISHED);
                s.fanin_producers.push_back(prod);
            } catch (...) {
                ps.fanout_total--;
                if (ps_state != TaskState::COMPLETED) ps.fanout_consumers.pop_back();
                throw;
            }
        }
        if (ps_state == TaskState::FAILED || !ps.failure_message.empty()) {
            poisoned_by_failed_producer = true;
            if (poison_message.empty()) poison_message = ps.failure_message;
        } else if (ps_state != TaskState::COMPLETED) {
            if (prod == s.queued_after) {
                // A READY producer may still be on its way to the FIFO.
                if (ps_state == TaskState::RUNNING) continue;
                ps.dispatch_consumer = slot;
            }
            live_fanins++;
        }
    }

    // Completions and registration run on the same thread. No completion
    // can observe half of this fanin list or race the acceptance charge.
    const bool ready_now = live_fanins == 0;
    if (!poisoned_by_failed_producer) {
        s.fanin_count.store(live_fanins, std::memory_order_relaxed);
        run->pending_accepts.fetch_add(s.group_size(), std::memory_order_relaxed);
        s.state.store(ready_now ? TaskState::READY : TaskState::PENDING, std::memory_order_release);
    }

#if SIMPLER_HOST_STRACE
    if (trace_registration) {
        const int64_t duration_ns = simpler::host_trace::now_ns() - registration_start_ns;
        const char *state = poisoned_by_failed_producer ? "FAILED" : (ready_now ? "READY" : "PENDING");
        char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
        std::snprintf(
            attrs, sizeof(attrs), "role=scheduler run_id=%llu task_slot=%d state=%s live_fanins=%d",
            static_cast<unsigned long long>(run->id), slot, state, live_fanins
        );
        uint64_t callable_hash = 0;
        std::memcpy(&callable_hash, s.callable.digest.data(), sizeof(callable_hash));
        simpler::host_trace::emit(
            simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::RegisterDependencies), run->id,
            callable_hash, 1, registration_start_ns, duration_ns, attrs
        );
    }
#endif

    if (poisoned_by_failed_producer) {
        (void)claim_task_failure(s, poison_message.empty() ? "producer task failed" : poison_message);
        const auto &message = s.failure_message;
        // Preserve retryable release debt until all fallible preparation succeeds.
        mark_group_members_skipped(s, message);
        record_run_error(run->id, std::make_exception_ptr(std::runtime_error(message)));
        const auto &fanin_producers = s.fanin_producers;
        if (commit_failure_propagation(s)) {
            try_consume(slot);
            for (TaskSlot prod : fanin_producers) {
                try_consume(prod);
            }
        }
        return;
    }

    if (ready_now) {
        enqueue_ready(slot);
        if (!scheduler_ && ready_notify_cb_) ready_notify_cb_();
    } else {
        // A staged successor can suppress idle result delivery while it waits
        // for this run to advance. Only COMPLETED releases this task's fanin.
        request_run_observation(*run);
    }
}

void Orchestrator::enqueue_ready(TaskSlot slot) {
    TaskSlotState &s = slot_state(slot);
    if (s.worker_type == WorkerType::NEXT_LEVEL && ready_next_level_queues_ == nullptr) {
        throw std::runtime_error("Orchestrator::enqueue_ready: NEXT_LEVEL queues are not initialized");
    }
    // Physical END can close the partition before the result is terminal.
    // Hold runs_mu_ across the check and push so a late requeue cannot reopen it.
    std::lock_guard<std::mutex> lk(runs_mu_);
    auto it = runs_.find(s.run_id);
    if (it == runs_.end() || it->second->execution_retired) return;
    if (s.worker_type == WorkerType::NEXT_LEVEL) {
        if (s.is_group()) {
            ready_next_level_queues_->push_group(s.run_id, slot);
        } else {
            ready_next_level_queues_->push_single(s.target_worker_id(0), s.run_id, slot);
        }
        return;
    }
    if (s.target_worker_ids.empty()) {
        ready_sub_queue_->push(s.run_id, slot);
    } else {
        targeted_sub_queues_->push_single(s.target_worker_id(0), s.run_id, slot);
    }
}

void Orchestrator::validate_worker_eligibility(
    WorkerType worker_type, const CallableIdentity &callable, const std::vector<TaskArgs> &args_list,
    const std::vector<int32_t> &target_worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids,
    const LocalGroupTemplate *group_template
) const {
    const auto args_count = group_template ? group_template->workers.size() : args_list.size();
    if (worker_type == WorkerType::SUB) {
        for (const auto &args : args_list) {
            if (!args.callable_refs().empty())
                throw std::invalid_argument("SubWorker arguments cannot carry callable references");
        }
        if (!eligible_worker_ids.empty() || (!target_worker_ids.empty() && args_count != 1)) {
            throw std::invalid_argument("Orchestrator: SUB worker selection requires a single target and task");
        }
        if (!target_worker_ids.empty()) {
            const int32_t worker_id = target_worker_ids.front();
            if (targeted_sub_queues_ == nullptr || manager_ == nullptr ||
                manager_->get_worker_by_id(WorkerType::SUB, worker_id) == nullptr) {
                throw std::invalid_argument("Orchestrator: unknown SUB worker id " + std::to_string(worker_id));
            }
        }
        return;
    }

    if (target_worker_ids.size() != args_count) {
        throw std::invalid_argument(
            "Orchestrator: NEXT_LEVEL target count " + std::to_string(target_worker_ids.size()) +
            " does not match args length " + std::to_string(args_count)
        );
    }
    if (!eligible_worker_ids.empty() && eligible_worker_ids.size() != args_count) {
        throw std::invalid_argument(
            "Orchestrator: eligible worker-id set length " + std::to_string(eligible_worker_ids.size()) +
            " does not match args length " + std::to_string(args_count)
        );
    }

    std::unordered_set<int32_t> unique_targets;
    for (int32_t worker_id : target_worker_ids) {
        if (worker_id < 0) {
            throw std::invalid_argument("Orchestrator: NEXT_LEVEL worker id must be non-negative");
        }
        if (args_count > 1 && !unique_targets.insert(worker_id).second) {
            throw std::invalid_argument("Orchestrator: duplicate NEXT_LEVEL worker id " + std::to_string(worker_id));
        }
    }

    const std::vector<int32_t> empty_eligible;
    for (size_t i = 0; i < args_count; ++i) {
        const auto &eligible = eligible_worker_ids.empty() ? empty_eligible : eligible_worker_ids[i];
        const TaskArgs &args = args_list[group_template ? 0 : i];
        if (!args.callable_refs().empty() &&
            (callable.kind == CallableKind::CHIP_CALLABLE || callable.target_namespace == TargetNamespace::LOCAL_CHIP))
            throw std::invalid_argument("chip arguments cannot carry callable references");
        if (!eligible_worker_ids.empty() && eligible.empty()) {
            throw std::invalid_argument(
                "Orchestrator: final eligible worker-id set is empty for member " + std::to_string(i)
            );
        }
        if (manager_ != nullptr) {
            for (int32_t worker_id : eligible) {
                if (manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id) == nullptr) {
                    throw std::invalid_argument(
                        "Orchestrator: eligible worker-id " + std::to_string(worker_id) + " is not a registered worker"
                    );
                }
            }
            auto *target = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, target_worker_ids[i]);
            if (target == nullptr) {
                throw std::invalid_argument(
                    "Orchestrator: target worker " + std::to_string(target_worker_ids[i]) +
                    " is not a registered worker"
                );
            }
            const auto endpoint = target->caps().kind;
            if (group_template && endpoint != WorkerEndpointKind::LOCAL_MAILBOX)
                throw std::invalid_argument("Group template requires local mailbox endpoints");
            if (endpoint == WorkerEndpointKind::LOCAL_MAILBOX) {
                // The Group image is shared separately. Each member still has
                // the same argument budget as a plain task on its target.
                const size_t bytes = group_template ?
                                         mailbox_member_bytes(
                                             group_template->plan->tensors.size(), group_template->plan->scalars.size()
                                         ) :
                                         task_args_blob_size(args);
                if (bytes > target->caps().mailbox_layout.args_capacity)
                    throw std::invalid_argument("args blob exceeds mailbox capacity");
            }
            if (!args.callable_refs().empty() && endpoint == WorkerEndpointKind::REMOTE_L2)
                throw std::invalid_argument("chip arguments cannot carry callable references");
            // A collective needs every member. Reject a blocked group before queuing it.
            if (args_count > 1) {
                if (const char *reason = target->task_publication_blocker()) throw TaskPublicationRefused(reason);
            }
        }

        if (!eligible_worker_ids.empty()) {
            bool allowed = false;
            for (int32_t id : eligible) {
                if (id == target_worker_ids[i]) {
                    allowed = true;
                    break;
                }
            }
            if (!allowed) {
                throw std::invalid_argument(
                    "Orchestrator: target worker " + std::to_string(target_worker_ids[i]) +
                    " is not in the slot's final eligible worker-id set"
                );
            }
        }
    }
}

void Orchestrator::validate_remote_sidecars(
    const std::vector<TaskArgs> &args_list, std::vector<RemoteTaskArgsSidecar> &remote_sidecars,
    const std::vector<int32_t> &target_worker_ids, const std::vector<std::vector<int32_t>> &eligible_worker_ids,
    const std::vector<std::vector<uint64_t>> &snapshot_offsets
) const {
    if (remote_sidecars.empty()) return;
    auto &reservation = remote_sidecars.front().stage_bytes;
    reservation = 0;
    if (remote_sidecars.size() != args_list.size()) {
        throw std::invalid_argument(
            "Orchestrator: remote sidecar length " + std::to_string(remote_sidecars.size()) +
            " does not match args length " + std::to_string(args_list.size())
        );
    }
    if (eligible_worker_ids.empty()) {
        throw std::invalid_argument("Orchestrator: remote sidecars require an explicit eligible worker-id set");
    }
    for (size_t g = 0; g < args_list.size(); ++g) {
        const TaskArgs &args = args_list[g];
        const RemoteTaskArgsSidecar &sidecar = remote_sidecars[g];
        if (sidecar.inline_payload.size() > remote_l3::MAX_INLINE_PAYLOAD_BYTES) {
            throw std::invalid_argument("Orchestrator: Host tensor staging exceeds the inline byte limit");
        }
        if (sidecar.empty() && args.tensor_count() == 0) continue;
        if (sidecar.empty() && manager_ != nullptr && !eligible_worker_ids[g].empty()) {
            const bool local_only =
                std::all_of(eligible_worker_ids[g].begin(), eligible_worker_ids[g].end(), [this](int32_t worker_id) {
                    const auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
                    return worker != nullptr && !worker->caps().remote;
                });
            if (local_only) continue;
        }
        if (sidecar.tensors.size() != static_cast<size_t>(args.tensor_count())) {
            throw std::invalid_argument("Orchestrator: remote sidecar tensor count does not match TaskArgs");
        }
        bool stages_host = false;
        for (int32_t worker_id : eligible_worker_ids[g]) {
            if (manager_ == nullptr) continue;
            WorkerThread *wt = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
            if (wt == nullptr) {
                throw std::invalid_argument(
                    "Orchestrator: remote sidecar names an unknown worker " + std::to_string(worker_id)
                );
            }
            if (!wt->caps().remote) {
                throw std::invalid_argument(
                    "Orchestrator: remote sidecar cannot be submitted to local worker " + std::to_string(worker_id)
                );
            }
        }
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            const Tensor &ref = args.tensor(i);
            const RemoteTensorSidecar &tensor_sidecar = sidecar.tensors[static_cast<size_t>(i)];
            if (tensor_sidecar.present) {
                // Only the endpoint may encode TaskArgs direction, transfer and staging metadata.
                if (tensor_sidecar.desc.flags != 0)
                    throw std::invalid_argument("Orchestrator: remote sidecar cannot supply task argument flags");
                if (tensor_sidecar.desc.address_space == RemoteAddressSpace::HOST_INLINE && tag_writes(args.tag(i)))
                    throw std::invalid_argument("Orchestrator: an inline remote tensor has no writeback destination");
            }
            if (tensor_sidecar.present && args.storage_reference(static_cast<size_t>(i))) {
                throw std::invalid_argument("operand has both local and remote storage origins");
            }
            // A remote arg carries no local backing: its Tensor is a placeholder (nbytes 0 or a
            // REMOTE_SIDECAR backend) and the real descriptor lives in the sidecar.
            bool has_local_backing =
                ref.buffer.nbytes != 0 && ref.buffer.backend_kind != static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
            if (tensor_sidecar.present && has_local_backing) {
                throw std::invalid_argument("Orchestrator: remote tensor metadata must not carry a local backing");
            }
            if (!tensor_sidecar.present && has_local_backing) {
                // MPI builds the wire backing at dispatch time. Keep the local
                // descriptor here so the dependency graph uses the original identity.
                const auto &targets = eligible_worker_ids[g];
                const bool mapped = args.transfer(i) == TensorTransfer::MAP &&
                                    ref.buffer.backend_kind == static_cast<uint8_t>(BackendKind::SHARED_FD_SLICE);
                if ((mapped || is_host_va_buffer(ref.buffer)) && manager_ != nullptr && !targets.empty() &&
                    std::all_of(targets.begin(), targets.end(), [this](int32_t id) {
                        return manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id)->caps().supports_host_staging;
                    })) {
                    stages_host = true;
                    continue;
                }
                throw std::invalid_argument("Orchestrator: remote tensor uses a local backing without sidecar");
            }
            if (args.tag(i) == TensorArgType::OUTPUT && !has_local_backing && !tensor_sidecar.present) {
                throw std::invalid_argument("Orchestrator: remote OUTPUT tensor requires a RemoteTensorRef sidecar");
            }
            if (ref.buffer.address_space == static_cast<uint8_t>(AddressSpace::DEVICE) && !tensor_sidecar.present) {
                throw std::invalid_argument("Orchestrator: remote device-memory tensor requires a sidecar");
            }
            if (tensor_sidecar.present && tensor_sidecar.desc.address_space != RemoteAddressSpace::HOST_INLINE) {
                if (tensor_sidecar.desc.owner_worker_id < 0) {
                    throw std::invalid_argument("Orchestrator: remote tensor sidecar has invalid owner worker");
                }
                bool has_allowed_worker = false;
                for (int32_t worker_id : eligible_worker_ids[g]) {
                    has_allowed_worker = true;
                    if (tensor_sidecar.desc.address_space == RemoteAddressSpace::REMOTE_DEVICE &&
                        worker_id != tensor_sidecar.desc.owner_worker_id) {
                        throw std::invalid_argument(
                            "Orchestrator: remote tensor sidecar requires IMPORT_BUFFER before submitting to worker " +
                            std::to_string(worker_id)
                        );
                    }
                }
                if (!has_allowed_worker) {
                    throw std::invalid_argument("Orchestrator: remote tensor has no final eligible worker");
                }
            }
        }
        if (stages_host) {
            // The callable may be eligible on both hosts. Reserve for the exact dispatch target.
            const auto &caps = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, target_worker_ids[g])->caps();
            const std::vector<uint64_t> no_offsets;
            const auto layout = remote_l3::plan_host_staging(
                args, sidecar, caps.kind == WorkerEndpointKind::REMOTE_L3, caps.supports_host_none, caps.local_host,
                remote_l3::HostViewLayout::COMPACT, snapshot_offsets.empty() ? no_offsets : snapshot_offsets[g]
            );
            for (const auto &range : layout.ranges)
                if (range.fd >= 0) remote_sidecars.front().prepare_host = true;
            if (layout.stage_bytes > RemoteTaskArgsSidecar::STAGE_BUDGET - reservation)
                throw std::invalid_argument("Direct MPI group exceeds the Worker Host staging budget");
            reservation += layout.stage_bytes;
        }
    }
    if (reservation || remote_sidecars.front().prepare_host) {
        remote_sidecars.front().prepare_host = true;
        // Every member must participate in the same pre-dispatch barrier.
        for (int32_t id : target_worker_ids) {
            const auto *worker = manager_->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
            if (!worker || !worker->caps().supports_host_stage_barrier)
                throw std::invalid_argument(
                    "large Host arguments require deferred Direct MPI progress on every member"
                );
        }
    }
}

void Orchestrator::validate_explicit_deps(const RunState &run, const std::vector<TaskArgs> &args_list) const {
    for (const TaskArgs &args : args_list) {
        for (int32_t i = 0; i < args.explicit_dep_count(); ++i) {
            const TaskHandle &dep = args.explicit_dep(i);
            if (dep.run_id != run.id) {
                throw std::invalid_argument("Orchestrator: explicit dependency belongs to another run");
            }
            if (!run.issued.contains(dep.task_slot)) {
                throw std::invalid_argument("Orchestrator: explicit dependency names an unknown task");
            }
        }
    }
}

// =============================================================================
// infer_deps — tag-driven dependency inference
// =============================================================================

void Orchestrator::infer_deps(
    TaskSlot slot, const Inputs &inputs, const std::vector<int32_t> &target_worker_ids,
    const std::vector<RemoteTaskArgsSidecar> &remote_sidecars, std::vector<ProducerDependency> &producers,
    std::vector<TensorKey> &output_keys
) {
    RunId run_id = slot_state(slot).run_id;
    std::unordered_map<TaskSlot, size_t> producer_indices;
    const size_t tensor_count_hint = inputs.tensor_count();
    size_t explicit_dep_count_hint = 0;
    for (const TaskArgs &args : inputs.args) {
        explicit_dep_count_hint += static_cast<size_t>(args.explicit_dep_count());
    }
    // The callback is the only producer. A group's own writes are published after all reads.
    const bool has_producers = tensor_count_hint && !tensormap_->empty(run_id);
    // Never publish a snapshot without reads against an intervening writer.
    if (has_producers && inputs.group_template && !inputs.group_template->access.reads_collected)
        throw std::logic_error("Group preparation no longer matches the live writers");
    const size_t reads =
        inputs.group_template ? inputs.group_template->access.dependencies.reads.size() : tensor_count_hint;
    const size_t hint = (has_producers ? reads : 0) + explicit_dep_count_hint;
    if (hint) producer_indices.reserve(hint);

    auto add_unique_producer = [&](TaskSlot p, bool retain, bool device_only = false) {
        if (p == slot) return;
        auto [it, inserted] = producer_indices.try_emplace(p, producers.size());
        if (inserted) {
            producers.push_back(ProducerDependency{p, retain, device_only});
        } else {
            auto &existing = producers[it->second];
            existing.retain |= retain;
            existing.device_only &= device_only;
        }
    };

    for (const TaskArgs &args : inputs.args) {
        for (int32_t i = 0; i < args.explicit_dep_count(); ++i) {
            add_unique_producer(args.explicit_dep(i).task_slot, args.explicit_dep_retain(i));
        }
    }

    auto resolve = [&](const TensorMap::Accesses &accesses) {
        output_keys.reserve(output_keys.size() + accesses.writes.size());
        tensormap_->resolve_task(
            run_id, slot, accesses,
            [&](TaskSlot producer, TensorAddressKind kind) {
                add_unique_producer(producer, true, kind == TensorAddressKind::LOCAL_CHILD);
            },
            [&](const TensorKey &key) {
                output_keys.push_back(key);
                if (test_hook_) test_hook_(OrchestratorTestPoint::SUBMIT_OUTPUT_KEY_PREPARED);
            }
        );
    };
    if (inputs.group_template) return resolve(inputs.group_template->access.dependencies);

    TensorMap::Accesses accesses;
    if (has_producers) accesses.reads.reserve(tensor_count_hint);

    // Tag-driven dependency inference — mirrors L2
    // (src/a2a3/runtime/tensormap_and_ringbuffer/runtime/orchestrator.cpp
    //  steps B and 4):
    //   INPUT            → lookup only (RaW)
    //   INOUT            → lookup + insert (RaW + WaW)
    //   OUTPUT_EXISTING, OUTPUT → insert only. A pure overwrite still needs
    //                      a manual dependency on outstanding readers or writers.
    //   no_dep suppresses automatic edges. Host writes still guard early snapshot reads.
    for (size_t g = 0; g < inputs.size(); ++g) {
        int32_t worker_id = (g < target_worker_ids.size()) ? target_worker_ids[g] : -1;
        const TaskArgs &a = inputs.args[g];
        for (int32_t i = 0; i < a.tensor_count(); ++i) {
            const TensorArgType tag = a.tag(i);
            if (tag == TensorArgType::INPUT && (a.no_dep(i) || !has_producers)) continue;
            const Tensor &r = a.tensor(i);
            TensorKey key{};
            // The bytes this arg touches inside the backing its key names. Two args under one
            // key conflict only where their views intersect, which is what keeps two disjoint
            // slices of one buffer — `x[0]` and `x[1]` of a rank-major tensor, or two column
            // blocks whose bounding boxes interleave — independent.
            TensorFootprint view{};
            bool has_key = false;
            if (const auto *storage = a.storage_reference(static_cast<size_t>(i))) {
                const auto &identity = storage->identity;
                key = r.buffer.address_space == static_cast<uint8_t>(AddressSpace::DEVICE) ?
                          TensorKey::local_child(identity, storage->source_worker_id) :
                          TensorKey::local_host(identity);
                view = tensor_footprint(r);
                view.byte_offset = tensor_add_sat(storage->byte_origin, view.byte_offset);
                view.backing_nbytes = storage->nbytes;
                has_key = true;
            } else if (!remote_sidecars.empty()) {
                const auto &sidecar = remote_sidecars[g];
                if (static_cast<size_t>(i) < sidecar.tensors.size() &&
                    sidecar.tensors[static_cast<size_t>(i)].present) {
                    const RemoteTensorDesc &desc = sidecar.tensors[static_cast<size_t>(i)].desc;
                    TensorAddressKind kind = desc.address_space == RemoteAddressSpace::HOST_INLINE ?
                                                 TensorAddressKind::HOST_INLINE :
                                                 TensorAddressKind::REMOTE_BUFFER;
                    const bool inline_payload = desc.address_space == RemoteAddressSpace::HOST_INLINE;
                    key = TensorKey::remote_buffer(
                        kind, desc.owner_worker_id, desc.buffer_id, desc.generation, inline_payload ? desc.offset : 0
                    );
                    if (!inline_payload) {
                        view = tensor_footprint(r);
                        // Imported ranges use the owner's byte origin, not the import's local origin.
                        view.byte_offset = desc.offset;
                        view.backing_nbytes = tensor_add_sat(desc.offset, desc.nbytes);
                    }
                    has_key = true;
                }
            }
            if (!has_key) {
                if (r.buffer.nbytes == 0) continue;  // placeholder / null ref — nothing to track
                key = local_tensor_key(r.buffer, worker_id);
                view = tensor_footprint(r);
            }
            accesses.add(key, view, tag, has_producers, a.no_dep(i));
        }
    }
    resolve(accesses);
}

// =============================================================================
// Scope
// =============================================================================

void Orchestrator::scope_begin() {
    (void)current_building_run();
    scope_->scope_begin();
}

void Orchestrator::scope_end() {
    if (off_scheduler()) {
        const auto &tasks = scope_->current_tasks();
        if (!tasks.empty()) {
            // Keep the IDs in the builder until both command construction
            // and enqueue succeed. Cancellation can then close any open frame.
            if (test_hook_) test_hook_(OrchestratorTestPoint::BEFORE_SCOPE_RELEASE_POST);
            scheduler_->post([this, slots = tasks] {
                for (auto slot : slots)
                    release_ref(slot);
            });
        }
        scope_->scope_end();
        return;
    }
    auto slots = scope_->scope_end();
    if (slots.empty()) return;
    auto run = find_run(allocator_->slot_run_id(slots.front()));
    for (auto slot : slots)
        release_ref(slot);
    if (!scheduler_ && run) reclaim_consumed(*run);
}

// =============================================================================
// Reference release helpers
// =============================================================================

void Orchestrator::release_ref(TaskSlot slot) { try_consume(slot); }

void Orchestrator::try_consume(TaskSlot slot) {
    TaskSlotState &s = slot_state(slot);
    int32_t released = s.fanout_released.fetch_add(1, std::memory_order_acq_rel) + 1;
    const int32_t total = s.fanout_total;
    // Threshold matches Scheduler::try_consume. fanout_total counts
    // scope_ref + N consumer refs; the extra +1 is the terminal self
    // release. These refs can be released from completion, poison, or
    // scope_end paths in different orders.
    TaskState state = s.state.load(std::memory_order_acquire);
    if (released >= total + 1 && (state == TaskState::COMPLETED || state == TaskState::FAILED)) {
        on_consumed(slot);
    }
}

bool Orchestrator::on_consumed(TaskSlot slot) {
    TaskSlotState &s = slot_state(slot);

    const auto state = s.state.load(std::memory_order_acquire);
    if (state != TaskState::COMPLETED && state != TaskState::FAILED) return false;
    if (s.fanout_total && s.fanout_released.load(std::memory_order_acquire) <= s.fanout_total) return false;
    s.state.store(TaskState::CONSUMED, std::memory_order_release);

    s.group_payload.reset();
    s.input_packs.clear();
    RunId run_id = s.run_id;
    mark_task_ended(slot);
    // A failed writer still supplies the error for later overlapping reads.
    // A covering write supersedes it using the normal TensorMap rules.
    bool keep_writer = false;
    if (state == TaskState::FAILED && !s.output_keys.empty()) {
        std::lock_guard<std::mutex> registry(runs_mu_);
        keep_writer = building_run_id_ == run_id;
    }
    if (!keep_writer) tensormap_->retire_outputs(run_id, slot, std::move(s.output_keys));

    // HeapRing-owned OUTPUT slabs are reclaimed implicitly when the allocator
    // advances last_alive past this slot — no per-slot munmap needed.
    allocator_->release(slot);

    decrement_run_tasks(run_id);
    return true;
}

RunId Orchestrator::wait_any_run(const std::vector<RunId> &run_ids, double timeout_seconds) {
    std::unique_lock<std::mutex> lk(runs_mu_);
    std::vector<std::shared_ptr<RunState>> selected;
    selected.reserve(run_ids.size());
    for (RunId id : run_ids) {
        const auto found = runs_.find(id);
        // A concurrent explicit waiter can finish Python cleanup and release
        // this identity between the caller's handle snapshot and this lock.
        if (found == runs_.end()) return id;
        selected.push_back(found->second);
    }
    if (completion_wait_cancelled_) return INVALID_RUN_ID;
    // The existing observer path also notifies endpoints and the scheduler.
    // Setting only the persistent flag can strand a run that already ended.
    // Keep strong RunState references while dropping the registry lock: the
    // endpoint callout must not invert runs_mu_ with its progress locks.
    lk.unlock();
    for (const auto &run : selected) {
        if (!is_terminal(run->phase.load(std::memory_order_acquire))) request_run_observation(*run);
    }
    lk.lock();
    RunId ready_id = INVALID_RUN_ID;
    auto ready = [&] {
        if (completion_wait_cancelled_ || completion_wait_wake_) return true;
        // Under runs_mu_, abandonment records a failure on every nonterminal
        // run without certifying that execution has stopped.
        for (const auto &run : selected) {
            if (cancel_cleanup_failed_ || is_terminal(run->phase.load(std::memory_order_acquire))) {
                ready_id = run->id;
                return true;
            }
        }
        return false;
    };
    if (timeout_seconds < 0) {
        if (test_hook_) test_hook_(OrchestratorTestPoint::RUN_WAIT_BLOCK);
        runs_cv_.wait(lk, ready);
    } else if (!runs_cv_.wait_for(lk, std::chrono::duration<double>(timeout_seconds), ready)) {
        return INVALID_RUN_ID;
    }
    if (completion_wait_cancelled_) return INVALID_RUN_ID;
    if (completion_wait_wake_) {
        completion_wait_wake_ = false;
        return INVALID_RUN_ID;
    }
    return ready_id;
}

void Orchestrator::wake_wait_any() {
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        completion_wait_wake_ = true;
    }
    runs_cv_.notify_all();
}

void Orchestrator::cancel_wait_any() {
    {
        std::lock_guard<std::mutex> lk(runs_mu_);
        completion_wait_cancelled_ = true;
    }
    runs_cv_.notify_all();
}
