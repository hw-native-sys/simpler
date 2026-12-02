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

#include "remote_endpoint.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "ring.h"

namespace {

std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest_array(const uint8_t *digest) {
    if (digest == nullptr) throw std::invalid_argument("RemoteL3Endpoint: null callable digest");
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> out{};
    std::memcpy(out.data(), digest, out.size());
    return out;
}

void put_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

void put_i32(std::vector<uint8_t> &out, int32_t v) { put_u32(out, static_cast<uint32_t>(v)); }

void put_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

uint64_t get_u64(const std::vector<uint8_t> &data, size_t &offset) {
    if (offset > data.size() || data.size() - offset < 8) {
        throw std::runtime_error("RemoteL3Endpoint: truncated uint64 result");
    }
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<uint64_t>(data[offset++]) << (8 * i);
    return v;
}

int32_t get_i32(const std::vector<uint8_t> &data, size_t &offset) {
    if (offset > data.size() || data.size() - offset < 4) {
        throw std::runtime_error("RemoteL3Endpoint: truncated int32 result");
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(data[offset++]) << (8 * i);
    return static_cast<int32_t>(v);
}

void validate_remote_buffer_relative_range(
    const char *op_name, const RemoteBufferHandle &handle, uint64_t offset, uint64_t size
) {
    if (handle.nbytes == 0) {
        throw std::invalid_argument(std::string(op_name) + ": handle size must be non-zero");
    }
    if (offset > handle.nbytes || size > handle.nbytes - offset) {
        throw std::out_of_range(std::string(op_name) + ": range exceeds remote buffer");
    }
}

void validate_remote_buffer_export_range(
    const char *op_name, const RemoteBufferHandle &handle, uint64_t offset, uint64_t size
) {
    if (handle.nbytes == 0) {
        throw std::invalid_argument(std::string(op_name) + ": handle size must be non-zero");
    }
    if (handle.offset > handle.nbytes) {
        throw std::invalid_argument(std::string(op_name) + ": handle offset exceeds size");
    }
    uint64_t available = handle.nbytes - handle.offset;
    if (offset > available || size > available - offset) {
        throw std::out_of_range(std::string(op_name) + ": range exceeds remote buffer");
    }
}

RemoteAddressSpace decode_remote_address_space(int32_t raw, const char *field_name) {
    switch (static_cast<RemoteAddressSpace>(raw)) {
    case RemoteAddressSpace::HOST_INLINE:
    case RemoteAddressSpace::REMOTE_HOST:
    case RemoteAddressSpace::REMOTE_DEVICE:
    case RemoteAddressSpace::REMOTE_WINDOW:
    case RemoteAddressSpace::UB_LDST:
        return static_cast<RemoteAddressSpace>(raw);
    default:
        throw std::runtime_error(std::string("RemoteL3Endpoint: unknown ") + field_name);
    }
}

void validate_owner_buffer_handle(const RemoteBufferHandle &handle, size_t requested_size) {
    if (handle.buffer_id == 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: buffer_id must be non-zero");
    }
    if (handle.generation == 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: generation must be non-zero");
    }
    if (handle.import_id != 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: import_id must be zero");
    }
    if (handle.address_space != RemoteAddressSpace::REMOTE_HOST) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: owner allocation must be REMOTE_HOST");
    }
    if (handle.nbytes == 0 || handle.nbytes != static_cast<uint64_t>(requested_size)) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: result size mismatch");
    }
    if (handle.offset != 0) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: owner allocation offset must be zero");
    }
}

}  // namespace

RemoteL3Endpoint::RemoteL3Endpoint(
    int32_t worker_id, uint64_t session_id, std::string transport_name, std::unique_ptr<RemoteL3Transport> transport,
    WorkerEndpointKind endpoint_kind, uint32_t resource_sets, uint32_t process_id
) :
    session_id_(session_id),
    route_id_(endpoint_kind == WorkerEndpointKind::REMOTE_SUB ? remote_l3::SUB_ROUTE_BIT | worker_id : worker_id),
    transport_(std::move(transport)) {
    if (worker_id < 0 || worker_id >= remote_l3::SUB_ROUTE_BIT)
        throw std::invalid_argument("MPI endpoint: worker id is outside its worker namespace");
    if (session_id == 0) throw std::invalid_argument("RemoteL3Endpoint: session_id must be non-zero");
    if (!transport_) throw std::invalid_argument("RemoteL3Endpoint: null transport");
    process_id_ = process_id;
    caps_.kind = endpoint_kind;
    if (endpoint_kind == WorkerEndpointKind::REMOTE_L2) {
        caps_.max_inflight_tasks = resource_sets;
        caps_.supports_frame_staging = resource_sets > 1;
    }
    caps_.worker_id = worker_id;
    caps_.remote = true;
    caps_.supports_task_dispatch = true;
    caps_.supports_control = true;
    caps_.transport = std::move(transport_name);
}

remote_l3::TaskPayloadWire
RemoteL3Endpoint::build_task_payload(const TaskSlotState &slot, const WorkerDispatch &dispatch) const {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest = slot.callable.digest;
    payload.config = slot.config;
    payload.dispatch = {
        slot.run_id, dispatch.dispatch_id, static_cast<uint32_t>(dispatch.task_slot),
        static_cast<uint32_t>(dispatch.group_index), static_cast<uint32_t>(slot.group_size())
    };

    const auto group_index = dispatch.group_index;
    const TaskArgs &a = slot.args(group_index);
    if (!a.ccu_bindings().empty()) {
        if (caps_.kind != WorkerEndpointKind::REMOTE_L2)
            throw std::invalid_argument("CCU bindings require an L2 chip executor");
        payload.args.ccu_bindings = a.ccu_bindings();
    }
    const RemoteTaskArgsSidecar &sidecar = slot.remote_sidecar_for(group_index);
    if (!sidecar.tensors.empty() && sidecar.tensors.size() != static_cast<size_t>(a.tensor_count())) {
        throw std::runtime_error(
            "RemoteL3Endpoint::build_task_payload: remote sidecar tensor count does not match TaskArgs"
        );
    }
    payload.args.inline_payload = sidecar.inline_payload;
    payload.args.domain_contexts = sidecar.domain_contexts;
    if (caps_.kind == WorkerEndpointKind::REMOTE_SUB && !sidecar.domain_contexts.empty())
        throw std::invalid_argument("SUB cannot resolve a device-context scalar");
    payload.args.tensors.reserve(static_cast<size_t>(a.tensor_count()));
    payload.args.remote_desc.reserve(static_cast<size_t>(a.tensor_count()));

    for (int32_t i = 0; i < a.tensor_count(); ++i) {
        const Tensor &ref = a.tensor(i);
        if (caps_.kind == WorkerEndpointKind::REMOTE_SUB &&
            (ref.buffer.address_space != static_cast<uint8_t>(AddressSpace::HOST) ||
             a.transfer(i) == TensorTransfer::MAP))
            throw std::invalid_argument("SUB requires ordinary host-accessible tensors");
        RemoteTensorSidecar tensor_sidecar{};
        if (!sidecar.tensors.empty()) tensor_sidecar = sidecar.tensors[static_cast<size_t>(i)];
        const bool named_shm = ref.buffer.body_len > 0 &&
                               (ref.buffer.backend_kind == static_cast<uint8_t>(BackendKind::POSIX_SHM) ||
                                ref.buffer.backend_kind == static_cast<uint8_t>(BackendKind::NAMED_SHM_SLICE)) &&
                               ref.buffer.address_space == static_cast<uint8_t>(AddressSpace::HOST);
        if (caps_.kind == WorkerEndpointKind::REMOTE_SUB && !named_shm)
            throw std::invalid_argument("SUB tensor requires named host storage");
        if (named_shm) {
            if (tensor_sidecar.present) {
                throw std::runtime_error("RemoteL3Endpoint::build_task_payload: duplicate backing for named HOST shm");
            }
        } else {
            if (ref.buffer.backend_kind != static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR)) {
                throw std::runtime_error(
                    "RemoteL3Endpoint::build_task_payload: a remote task arg must carry no local backing"
                );
            }
            if (!tensor_sidecar.present) {
                throw std::runtime_error(
                    "RemoteL3Endpoint::build_task_payload: tensor submitted without remote sidecar"
                );
            }
        }
        payload.args.tensors.push_back(ref);
        payload.args.transfers.push_back(a.transfer(i));
        payload.args.remote_desc.push_back(tensor_sidecar);
    }
    payload.args.scalars.reserve(static_cast<size_t>(a.scalar_count()));
    for (int32_t i = 0; i < a.scalar_count(); ++i)
        payload.args.scalars.push_back(a.scalar(i));
    return payload;
}

MpiTaskReceipt RemoteL3Endpoint::PendingTask::receipt(uint64_t sequence) const {
    const auto phase = ended ? MpiTaskPhase::Ended : (accepted ? MpiTaskPhase::Launched : MpiTaskPhase::Pending);
    return {sequence, run_id,   dispatch, slot,        generation,      leaf_dispatch,
            capacity, accepted, phase,    preparation, activation_sent, group_size};
}

MpiChipSnapshot RemoteL3Endpoint::chip_snapshot() {
    std::lock_guard<std::mutex> lock(command_mu_);
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) throw std::invalid_argument("expected an MPI chip endpoint");
    MpiChipSnapshot snapshot;
    snapshot.process_id = process_id_;
    snapshot.tasks.assign(terminal_receipts_.begin(), terminal_receipts_.end());
    for (const auto &[sequence, task] : tasks_)
        snapshot.tasks.push_back(task.receipt(sequence));
    return snapshot;
}

void RemoteL3Endpoint::finish_progress_command(uint64_t sequence) {
    tasks_.erase(sequence);
    command_cv_.notify_all();
}

void RemoteL3Endpoint::submit_progress(Ring *ring, const WorkerDispatch &dispatch) {
    if (ring == nullptr) throw std::invalid_argument("RemoteL3Endpoint::submit_progress: null ring");
    TaskSlotState *slot = ring->slot_state(dispatch.task_slot);
    if (slot == nullptr) throw std::out_of_range("RemoteL3Endpoint::submit_progress: invalid task slot");
    auto payload = remote_l3::encode_task_payload(build_task_payload(*slot, dispatch));

    std::lock_guard<std::mutex> command_lk(command_mu_);
    if (!available_task_credit_locked() || command_lane_.in_flight()) {
        throw std::runtime_error("RemoteL3Endpoint::submit_progress: command lane is occupied");
    }
    uint64_t sequence = command_lane_.reserve_sequence();
    tasks_.emplace(sequence, PendingTask{dispatch, slot->run_id, static_cast<uint32_t>(slot->group_size())});
    last_installed_sequence_ = sequence;
    try {
        remote_l3::FrameHeader header;
        header.frame_type = dispatch.prepare_only ? remote_l3::FrameType::TASK_STAGE : remote_l3::FrameType::TASK;
        header.session_id = session_id_;
        header.worker_id = route_id_;
        header.sequence = sequence;
        auto frame = remote_l3::encode_frame(header, payload);
        transport_->submit_progress_frame(frame);
    } catch (...) {
        tasks_.erase(sequence);
        throw;
    }
}

size_t RemoteL3Endpoint::available_task_credit_locked() const {
    const size_t limit = caps_.max_inflight_tasks;
    const size_t terminal_reserve = caps_.supports_frame_staging ? MPI_RETAINED_RUN_RESERVE : 0;
    if (tasks_.size() >= limit + terminal_reserve) return 0;
    const size_t executing = std::count_if(tasks_.begin(), tasks_.end(), [](const auto &entry) {
        return !entry.second.ended;
    });
    return std::min(limit - std::min(limit, executing), limit + terminal_reserve - tasks_.size());
}

size_t RemoteL3Endpoint::available_request_transport() {
    std::lock_guard<std::mutex> lk(command_mu_);
    return available_task_credit_locked();
}

bool RemoteL3Endpoint::signal_run(RunId run, remote_l3::FrameType type) {
    std::lock_guard<std::mutex> lk(command_mu_);
    bool found = false;
    for (auto &[sequence, pending] : tasks_) {
        if (pending.run_id != run) continue;
        if (type == remote_l3::FrameType::TASK_ACTIVATE) {
            if (!pending.dispatch.prepare_only) continue;
            if (pending.activation_sent) return true;
            pending.activation_sent = true;
        }
        remote_l3::FrameHeader header{type, session_id_, route_id_, sequence};
        transport_->submit_progress_frame(remote_l3::encode_frame(header, {}));
        found = true;
    }
    return found;
}

bool RemoteL3Endpoint::activate_progress(RunId run) {
    return caps_.supports_frame_staging && signal_run(run, remote_l3::FrameType::TASK_ACTIVATE);
}
void RemoteL3Endpoint::request_observation(RunId run) {
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) return;
    std::unique_lock<std::mutex> lk(command_mu_);
    const uint64_t installation = last_installed_sequence_;
    std::vector<std::pair<uint64_t, RunId>> successors;
    for (const auto &[sequence, task] : tasks_) {
        if (task.run_id > run && task.dispatch.prepare_only && !task.activation_sent &&
            task.preparation != WorkerPreparationDisposition::VALIDATED_ONLY)
            successors.emplace_back(sequence, task.run_id);
    }
    for (const auto &[sequence, successor] : successors) {
        lk.unlock();
        bool authorized = false;
        if (activation_permission_) {
            try {
                authorized = activation_permission_(successor);
            } catch (const std::exception &) {}
        }
        lk.lock();
        if (last_installed_sequence_ != installation) return;
        auto later = tasks_.find(sequence);
        if (authorized && later != tasks_.end() && !later->second.activation_sent &&
            later->second.preparation != WorkerPreparationDisposition::VALIDATED_ONLY)
            return;
    }
    for (auto &[sequence, task] : tasks_) {
        if (task.run_id != run || task.observation_sent) continue;
        remote_l3::FrameHeader header{remote_l3::FrameType::TASK_OBSERVE, session_id_, route_id_, sequence};
        transport_->submit_progress_frame(remote_l3::encode_frame(header, {}));
        task.observation_sent = true;
    }
}
void RemoteL3Endpoint::progress_observations() {
    if (!caps_.supports_frame_staging || !observation_demand_) return;
    std::vector<RunId> candidates;
    {
        std::lock_guard<std::mutex> lk(command_mu_);
        for (const auto &[sequence, task] : tasks_)
            if (!task.observation_sent) candidates.push_back(task.run_id);
    }
    for (const auto run : candidates)
        if (observation_demand_(run)) request_observation(run);
}
void RemoteL3Endpoint::request_peer_cancel(RunId run) {
    if (caps_.kind == WorkerEndpointKind::REMOTE_L2) signal_run(run, remote_l3::FrameType::TASK_CANCEL);
}

bool RemoteL3Endpoint::poll_progress(WorkerEndpointProgress &progress) {
    std::lock_guard<std::mutex> command_lk(command_mu_);
    if (tasks_.empty()) return false;
    auto entry = tasks_.begin();
    auto set_dispatch = [&]() {
        progress.dispatch = entry->second.dispatch;
        progress.completion.task_slot = progress.dispatch.task_slot;
        progress.completion.group_index = progress.dispatch.group_index;
        progress.completion.worker_id = caps_.worker_id;
    };
    progress.kind = WorkerProgressKind::COMPLETED;
    try {
        if (progress_stop_requested_) throw std::runtime_error(progress_stop_reason_);
        std::vector<uint8_t> reply_bytes;
        const bool staged = caps_.supports_frame_staging;
        if (!transport_->poll_progress_reply(
                staged ? remote_l3::FrameType::TASK_PROGRESS : remote_l3::FrameType::COMPLETION,
                staged ? 0 : entry->first, reply_bytes
            ))
            return false;
        const auto frame = remote_l3::decode_frame(reply_bytes);
        auto match = tasks_.find(frame.header.sequence);
        if (match == tasks_.end() || frame.header.session_id != session_id_ || frame.header.worker_id != route_id_)
            throw std::runtime_error("MPI task receipt names an unknown dispatch");
        entry = match;
        set_dispatch();
        if (frame.header.frame_type == remote_l3::FrameType::TASK_PROGRESS) {
            if (!staged || frame.payload.size() != 26) throw std::runtime_error("invalid MPI chip progress payload");
            const auto kind = static_cast<WorkerProgressKind>(frame.payload[0]);
            const auto disposition = static_cast<WorkerPreparationDisposition>(frame.payload[1]);
            size_t offset = 2;
            const auto proved = static_cast<uint32_t>(get_i32(frame.payload, offset));
            const auto slot = static_cast<uint32_t>(get_i32(frame.payload, offset));
            const auto generation = get_u64(frame.payload, offset);
            const auto leaf_dispatch = get_u64(frame.payload, offset);
            if (proved > caps_.max_inflight_tasks || (proved && kind != WorkerProgressKind::ENDED) ||
                slot >= caps_.max_inflight_tasks || (generation == 0) != (leaf_dispatch == 0) ||
                (generation == 0 && (slot != 0 || kind != WorkerProgressKind::FRAME_STAGED))) {
                throw std::runtime_error("invalid MPI chip lease receipt");
            }
            auto &pending = entry->second;
            if (pending.generation &&
                (pending.slot != slot || pending.generation != generation || pending.leaf_dispatch != leaf_dispatch)) {
                throw std::runtime_error("MPI chip lease changed during dispatch");
            }
            pending.slot = slot;
            pending.generation = generation;
            pending.leaf_dispatch = leaf_dispatch;
            if (kind == WorkerProgressKind::FRAME_STAGED && pending.dispatch.prepare_only && !pending.accepted &&
                (disposition == WorkerPreparationDisposition::VALIDATED_ONLY ||
                 disposition == WorkerPreparationDisposition::NATIVE_PREPARED) &&
                disposition > pending.preparation) {
                pending.preparation = disposition;
                progress.preparation_disposition = disposition;
            } else if (kind == WorkerProgressKind::ACCEPTED && !pending.accepted &&
                       (!pending.dispatch.prepare_only ||
                        (pending.preparation != WorkerPreparationDisposition::NONE && pending.activation_sent))) {
                pending.accepted = true;
            } else if (kind == WorkerProgressKind::ENDED && pending.accepted && !pending.ended) {
                pending.ended = true;
                pending.capacity = proved;
                progress.completion.admissible_run_resource_sets = proved;
            } else {
                throw std::runtime_error("unexpected MPI chip progress transition");
            }
            progress.kind = kind;
            return true;
        }
        if (frame.header.frame_type != remote_l3::FrameType::COMPLETION)
            throw std::runtime_error("expected MPI chip completion");
        auto result = remote_l3::decode_completion(frame.payload.data(), frame.payload.size(), entry->first);
        progress.completion.outcome = result.error_code ? EndpointOutcome::TASK_FAILURE : EndpointOutcome::SUCCESS;
        progress.completion.error_message = result.error_message;
        if (result.admissible_run_resource_sets > caps_.max_inflight_tasks ||
            (result.admissible_run_resource_sets && caps_.kind != WorkerEndpointKind::REMOTE_L2))
            throw std::runtime_error("invalid chip completion capacity");
        progress.completion.admissible_run_resource_sets = result.admissible_run_resource_sets;
    } catch (const std::exception &e) {
        set_dispatch();
        progress.completion.outcome = EndpointOutcome::ENDPOINT_FAILURE;
        progress.completion.error_message = e.what();
        progress_stop_requested_ = true;
        progress_stop_reason_ = e.what();
    }
    if (caps_.kind == WorkerEndpointKind::REMOTE_L2) {
        auto receipt = entry->second.receipt(entry->first);
        receipt.phase =
            progress.completion.outcome == EndpointOutcome::SUCCESS ? MpiTaskPhase::Completed : MpiTaskPhase::Failed;
        receipt.capacity = progress.completion.admissible_run_resource_sets;
        if (terminal_receipts_.size() >= static_cast<size_t>(caps_.max_inflight_tasks) + 2)
            terminal_receipts_.pop_front();
        terminal_receipts_.push_back(receipt);
    }
    finish_progress_command(entry->first);
    return true;
}

void RemoteL3Endpoint::request_progress_stop() noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint progress stopped";
        command_cv_.notify_all();
        // Worker::close() stops Scheduler progress before WorkerManager owns
        // child shutdown. Keep an idle transport alive across that handoff so
        // shutdown_child() can still submit the lifecycle SHUTDOWN frame. An
        // in-flight task cannot be drained by normal shutdown and still needs
        // transport cancellation to terminalize its progress lane.
        if (!tasks_.empty()) transport_->shutdown();
    } catch (...) {}
}

void RemoteL3Endpoint::report_progress_error(const std::string &reason) noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint progress driver failed: " + reason;
        command_cv_.notify_all();
        transport_->shutdown();
    } catch (...) {}
}

bool RemoteL3Endpoint::report_submission_error(const WorkerDispatch &dispatch, const std::string &reason) noexcept {
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        const bool endpoint_owned = std::any_of(tasks_.begin(), tasks_.end(), [&](const auto &e) {
            return e.second.dispatch.dispatch_id == dispatch.dispatch_id;
        });
        progress_stop_requested_ = true;
        progress_stop_reason_ = "RemoteL3Endpoint submission failed: " + reason;
        command_cv_.notify_all();
        transport_->shutdown();
        return endpoint_owned;
    } catch (...) {
        return false;
    }
}

remote_l3::ControlReplyPayload RemoteL3Endpoint::run_control(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, std::optional<double> timeout_s
) {
    std::unique_lock<std::mutex> command_lk(command_mu_);
    command_cv_.wait(command_lk, [this] {
        return tasks_.empty() || progress_stop_requested_;
    });
    if (progress_stop_requested_) {
        throw std::runtime_error(
            progress_stop_reason_.empty() ? "RemoteL3Endpoint progress stopped" : progress_stop_reason_
        );
    }
    const auto start = std::chrono::steady_clock::now();
    auto remaining = [&]() -> std::optional<double> {
        if (!timeout_s) return std::nullopt;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return std::max(0.0, *timeout_s - elapsed);
    };
    uint64_t sequence = 0;
    try {
        sequence = command_lane_.begin_command();
        remote_l3::ControlPayload control;
        control.control_name = control_name;
        control.control_version = 1;
        control.command_bytes = command_bytes;
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::CONTROL;
        header.session_id = session_id_;
        header.worker_id = route_id_;
        header.sequence = sequence;
        transport_->submit_frame(remote_l3::encode_frame(header, remote_l3::encode_control(control)), remaining());

        auto reply_bytes = transport_->wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, sequence, remaining());
        auto reply = remote_l3::decode_frame(reply_bytes);
        if (reply.header.session_id != session_id_ || reply.header.worker_id != route_id_) {
            throw std::runtime_error("RemoteL3Endpoint::control: reply session or worker mismatch");
        }
        auto decoded =
            remote_l3::decode_control_reply(reply.payload.data(), reply.payload.size(), sequence, control_name, 1);
        command_lane_.finish_reply(sequence);
        if (decoded.error_code != 0) {
            throw std::runtime_error(decoded.error_message);
        }
        return decoded;
    } catch (...) {
        if (sequence != 0 && command_lane_.in_flight()) {
            try {
                command_lane_.finish_reply(sequence);
            } catch (...) {}
        }
        throw;
    }
}

void RemoteL3Endpoint::control_remote_prepare_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
    const void *payload, size_t payload_size
) {
    if (payload == nullptr && payload_size != 0) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_prepare_register: null payload");
    }
    std::vector<uint8_t> bytes;
    const auto *payload_bytes = static_cast<const uint8_t *>(payload);
    if (payload_size > 0) bytes.assign(payload_bytes, payload_bytes + payload_size);
    run_control(
        remote_l3::ControlName::PREPARE_REGISTER_CALLABLE,
        remote_l3::encode_register_callable_command(target_registry, callable_kind, digest_array(digest), 1, bytes)
    );
}

void RemoteL3Endpoint::control_prepare(const uint8_t *digest) {
    const bool remote_chip = caps_.kind == WorkerEndpointKind::REMOTE_L2;
    run_control(
        remote_l3::ControlName::PREPARE_CALLABLE,
        remote_l3::encode_digest_callable_command(
            remote_chip ? remote_l3::RemoteRegistryTarget::REMOTE_CHIP_WORKER :
                          remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER,
            remote_chip ? CallableKind::CHIP_CALLABLE : CallableKind::PYTHON_IMPORT, digest_array(digest)
        )
    );
}

void RemoteL3Endpoint::control_remote_commit_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::COMMIT_REGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

void RemoteL3Endpoint::control_remote_abort_register(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::ABORT_REGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

void RemoteL3Endpoint::control_remote_unregister(
    remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
) {
    run_control(
        remote_l3::ControlName::UNREGISTER_CALLABLE,
        remote_l3::encode_digest_callable_command(target_registry, callable_kind, digest_array(digest))
    );
}

DfxFlushReport RemoteL3Endpoint::control_dfx_flush(double timeout_s) {
    if (caps_.kind != WorkerEndpointKind::REMOTE_L2) {
        throw std::runtime_error("control_dfx_flush requires an L2 rank");
    }
    const uint64_t budget_ms = child_dfx_flush_budget_ms(timeout_s);
    std::vector<uint8_t> command;
    put_u64(command, budget_ms);
    // Native collector budgets use a signed millisecond count even without a caller deadline.
    const double max_wait = static_cast<double>(std::numeric_limits<int>::max()) / 1000.0 + 1.0;
    auto reply = run_control(
        remote_l3::ControlName::DFX_FLUSH, command, timeout_s < 0.0 ? max_wait : std::min(timeout_s, max_wait)
    );
    if (reply.result_bytes.size() != 4 * sizeof(uint64_t)) throw std::runtime_error("invalid DFX flush report");
    size_t offset = 0;
    return {
        get_u64(reply.result_bytes, offset), get_u64(reply.result_bytes, offset), get_u64(reply.result_bytes, offset),
        get_u64(reply.result_bytes, offset)
    };
}

uint64_t RemoteL3Endpoint::control_committed_device_memory() {
    auto reply = run_control(remote_l3::ControlName::COMMITTED_DEVICE_MEMORY, {});
    if (reply.result_bytes.size() != sizeof(uint64_t)) {
        throw std::runtime_error("invalid committed device memory reply");
    }
    size_t offset = 0;
    return get_u64(reply.result_bytes, offset);
}

DeviceMemoryInfo RemoteL3Endpoint::control_device_memory_info() {
    auto reply = run_control(remote_l3::ControlName::DEVICE_MEMORY_INFO, {});
    if (reply.result_bytes.size() != 2 * sizeof(uint64_t)) {
        throw std::runtime_error("invalid device memory info reply");
    }
    size_t offset = 0;
    return DeviceMemoryInfo{get_u64(reply.result_bytes, offset), get_u64(reply.result_bytes, offset)};
}

RemoteBufferHandle RemoteL3Endpoint::control_remote_malloc(size_t size) {
    if (size == 0) throw std::invalid_argument("RemoteL3Endpoint::control_remote_malloc: size must be non-zero");
    std::vector<uint8_t> command;
    put_u64(command, static_cast<uint64_t>(size));
    auto reply = run_control(remote_l3::ControlName::ALLOC_REMOTE_BUFFER, command);
    size_t offset = 0;
    RemoteBufferHandle handle;
    handle.worker_id = get_i32(reply.result_bytes, offset);
    handle.owner_worker_id = handle.worker_id;
    handle.buffer_id = get_u64(reply.result_bytes, offset);
    handle.generation = get_u64(reply.result_bytes, offset);
    handle.import_id = 0;
    handle.address_space =
        decode_remote_address_space(get_i32(reply.result_bytes, offset), "ALLOC_REMOTE_BUFFER address_space");
    handle.nbytes = get_u64(reply.result_bytes, offset);
    handle.offset = 0;
    handle.remote_addr = get_u64(reply.result_bytes, offset);
    handle.rkey_or_token = get_u64(reply.result_bytes, offset);
    handle.ub_ldst_va = get_u64(reply.result_bytes, offset);
    handle.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ_WRITE;
    if (handle.worker_id != caps_.worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: worker mismatch in result");
    }
    if (offset != reply.result_bytes.size()) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_malloc: trailing bytes in result");
    }
    validate_owner_buffer_handle(handle, size);
    return handle;
}

void RemoteL3Endpoint::control_remote_free(const RemoteBufferHandle &handle) {
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    run_control(remote_l3::ControlName::FREE_REMOTE_BUFFER, command);
}

void RemoteL3Endpoint::control_remote_copy_to(
    const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size
) {
    if (src == nullptr && size != 0) throw std::invalid_argument("control_remote_copy_to: null src");
    validate_remote_buffer_relative_range("control_remote_copy_to", handle, offset, static_cast<uint64_t>(size));
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    put_u64(command, offset);
    put_u64(command, static_cast<uint64_t>(size));
    const auto *bytes = static_cast<const uint8_t *>(src);
    if (size > 0) command.insert(command.end(), bytes, bytes + size);
    run_control(remote_l3::ControlName::COPY_TO_REMOTE, command);
}

void RemoteL3Endpoint::control_remote_copy_from(
    void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size
) {
    if (dst == nullptr && size != 0) throw std::invalid_argument("control_remote_copy_from: null dst");
    validate_remote_buffer_relative_range("control_remote_copy_from", handle, offset, static_cast<uint64_t>(size));
    std::vector<uint8_t> command;
    put_i32(command, handle.worker_id);
    put_u64(command, handle.buffer_id);
    put_u64(command, handle.generation);
    put_u64(command, offset);
    put_u64(command, static_cast<uint64_t>(size));
    auto reply = run_control(remote_l3::ControlName::COPY_FROM_REMOTE, command);
    if (reply.result_bytes.size() != size) {
        throw std::runtime_error("control_remote_copy_from: result size mismatch");
    }
    if (size > 0) std::memcpy(dst, reply.result_bytes.data(), size);
}

RemoteBufferExport RemoteL3Endpoint::control_remote_export(
    const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
    const std::string &transport_profile
) {
    validate_remote_buffer_export_range("RemoteL3Endpoint::control_remote_export", handle, offset, size);
    const int32_t owner_worker_id = handle.owner_worker_id >= 0 ? handle.owner_worker_id : handle.worker_id;
    if (owner_worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_export: worker is not the owner");
    }
    remote_l3::ExportBufferRequest request;
    request.owner_worker_id = owner_worker_id;
    request.buffer_id = handle.buffer_id;
    request.generation = handle.generation;
    request.offset = handle.offset + offset;
    request.nbytes = size;
    request.access_flags = access_flags;
    request.transport_profile = transport_profile;
    auto reply = run_control(remote_l3::ControlName::EXPORT_BUFFER, remote_l3::encode_export_buffer_request(request));
    auto result = remote_l3::decode_export_buffer_result(reply.result_bytes.data(), reply.result_bytes.size());
    if (result.owner_worker_id != owner_worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_export: owner worker mismatch in result");
    }
    return result;
}

RemoteBufferHandle RemoteL3Endpoint::control_remote_import(
    int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
) {
    if (importer_worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_import: worker is not the importer");
    }
    remote_l3::ImportBufferRequest request;
    request.importer_worker_id = importer_worker_id;
    request.requested_access_flags = requested_access_flags;
    request.export_desc = export_desc;
    auto reply = run_control(remote_l3::ControlName::IMPORT_BUFFER, remote_l3::encode_import_buffer_request(request));
    auto handle = remote_l3::decode_import_buffer_result(reply.result_bytes.data(), reply.result_bytes.size());
    if (handle.worker_id != importer_worker_id) {
        throw std::runtime_error("RemoteL3Endpoint::control_remote_import: importer worker mismatch in result");
    }
    return handle;
}

void RemoteL3Endpoint::control_remote_release_import(const RemoteBufferHandle &handle) {
    if (handle.worker_id != caps_.worker_id) {
        throw std::invalid_argument("RemoteL3Endpoint::control_remote_release_import: worker is not the importer");
    }
    remote_l3::ReleaseImportRequest request;
    request.importer_worker_id = handle.worker_id;
    request.owner_worker_id = handle.owner_worker_id;
    request.buffer_id = handle.buffer_id;
    request.generation = handle.generation;
    request.import_id = handle.import_id;
    run_control(remote_l3::ControlName::RELEASE_IMPORT, remote_l3::encode_release_import_request(request));
}

std::vector<uint8_t> RemoteL3Endpoint::control_remote_resource(
    remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes
) {
    return run_control(control_name, command_bytes).result_bytes;
}

void RemoteL3Endpoint::shutdown_child() {
    if (!transport_) return;
    try {
        std::lock_guard<std::mutex> command_lk(command_mu_);
        if (!tasks_.empty()) {
            progress_stop_requested_ = true;
            progress_stop_reason_ = "RemoteL3Endpoint shut down with a task in flight";
            command_cv_.notify_all();
            transport_->shutdown();
            return;
        }
        uint64_t sequence = command_lane_.begin_command();
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::SHUTDOWN;
        header.session_id = session_id_;
        header.worker_id = route_id_;
        header.sequence = sequence;
        transport_->submit_frame(remote_l3::encode_frame(header, {}));
        command_lane_.finish_reply(sequence);
        transport_->shutdown();
    } catch (...) {}
}
