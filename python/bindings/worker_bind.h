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

/**
 * Nanobind bindings for the distributed runtime (Worker, Orchestrator).
 *
 * Compiled into the same _task_interface extension module as task_interface.cpp.
 * Call bind_worker(m) from the NB_MODULE definition in task_interface.cpp.
 *
 * Python callers register sub-workers via `add_next_level_worker(mailbox_ptr, mailbox_bytes)`
 * / `add_sub_worker(mailbox_ptr, mailbox_bytes)`. Each registration carries the byte extent of
 * the MAP_SHARED region it names, which is checked against the grant's
 * `mailbox_size(granted_sets)`; the real worker (a `ChipWorker` for NEXT_LEVEL, a Python
 * callable for SUB) lives in a forked Python child consuming the mailbox via
 * `_chip_process_loop` / `_sub_worker_loop`.
 */

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "chip_run_lane.h"
#include "ring.h"
#include "mpi_direct_transport.h"
#include "mpi_group_mailbox.h"
#include "orchestrator.h"
#include "types.h"
#include "worker.h"
#include "worker_manager.h"
#ifdef SIMPLER_NATIVE_MPI
#include "mpi_direct_progress.h"
#endif

namespace nb = nanobind;

class PyBufferView {
public:
    explicit PyBufferView(nb::handle obj) {
        if (PyObject_GetBuffer(obj.ptr(), &view_, PyBUF_CONTIG_RO) != 0) {
            throw nb::python_error();
        }
    }

    ~PyBufferView() { PyBuffer_Release(&view_); }

    PyBufferView(const PyBufferView &) = delete;
    PyBufferView &operator=(const PyBufferView &) = delete;

    const void *data() const { return view_.buf; }
    Py_ssize_t size() const { return view_.len; }

private:
    Py_buffer view_{};
};

inline uint64_t checked_remote_range_end(const char *op_name, uint64_t base, uint64_t offset, uint64_t size) {
    uint64_t max = std::numeric_limits<uint64_t>::max();
    if (offset > max - size || base > max - offset - size) {
        throw std::invalid_argument(std::string(op_name) + ": remote buffer range overflows");
    }
    return base + offset + size;
}

inline uint64_t
validated_handle_nbytes(uint64_t nbytes, const char *op_name, uint64_t base, uint64_t offset, uint64_t size) {
    uint64_t minimum = checked_remote_range_end(op_name, base, offset, size);
    if (nbytes < minimum) {
        throw std::invalid_argument(std::string(op_name) + ": handle_nbytes is smaller than requested range");
    }
    return nbytes;
}

inline std::string buffer_to_string(nb::handle obj, const char *field_name) {
    PyBufferView view(obj);
    if (view.size() < 0) {
        throw std::invalid_argument(std::string(field_name) + " must not have negative length");
    }
    if (view.size() == 0) return {};
    return std::string(static_cast<const char *>(view.data()), static_cast<size_t>(view.size()));
}

inline CallableKind parse_callable_kind(const std::string &kind) {
    if (kind == "CHIP_CALLABLE") return CallableKind::CHIP_CALLABLE;
    if (kind == "PYTHON_SERIALIZED") return CallableKind::PYTHON_SERIALIZED;
    if (kind == "PYTHON_IMPORT") return CallableKind::PYTHON_IMPORT;
    throw std::invalid_argument("CALLABLE_KIND_UNSUPPORTED: " + kind);
}

inline TargetNamespace parse_target_namespace(const std::string &target_namespace) {
    if (target_namespace == "LOCAL_CHIP") return TargetNamespace::LOCAL_CHIP;
    if (target_namespace == "LOCAL_PYTHON") return TargetNamespace::LOCAL_PYTHON;
    if (target_namespace == "REMOTE_TASK_DISPATCHER") return TargetNamespace::REMOTE_TASK_DISPATCHER;
    throw std::invalid_argument("unsupported callable target namespace: " + target_namespace);
}

inline remote_l3::RemoteRegistryTarget parse_remote_registry_target(const std::string &target_registry) {
    if (target_registry == "REMOTE_TASK_DISPATCHER") return remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER;
    if (target_registry == "INNER_L3_WORKER") return remote_l3::RemoteRegistryTarget::INNER_L3_WORKER;
    if (target_registry == "REMOTE_CHIP_WORKER") return remote_l3::RemoteRegistryTarget::REMOTE_CHIP_WORKER;
    throw std::invalid_argument("unsupported remote registry target: " + target_registry);
}

inline CallableIdentity
make_callable_identity(nb::bytes digest, const std::string &kind, const std::string &target_namespace) {
    PyBufferView view(digest);
    if (view.size() != static_cast<Py_ssize_t>(CALLABLE_HASH_DIGEST_SIZE)) {
        throw std::invalid_argument("callable digest must be exactly 32 bytes");
    }
    CallableIdentity out;
    std::memcpy(out.digest.data(), view.data(), CALLABLE_HASH_DIGEST_SIZE);
    out.kind = parse_callable_kind(kind);
    out.target_namespace = parse_target_namespace(target_namespace);
    return out;
}

inline std::optional<CalendarGroupSpec> parse_calendar_group(nb::object value) {
    if (value.is_none()) return std::nullopt;
    auto fields = nb::cast<nb::dict>(value);
    const bool has_samples = fields.contains("samples");
    if (nb::len(fields) != (has_samples ? 7u : 6u)) throw std::invalid_argument("invalid Calendar group fields");
    CalendarGroupSpec spec{};
    if (has_samples) spec.samples = nb::cast<uint32_t>(fields["samples"]);
    spec.version = nb::cast<uint32_t>(fields["version"]);
    spec.workers = nb::cast<std::vector<int32_t>>(fields["workers"]);
    spec.domain = nb::cast<uint64_t>(fields["domain"]);
    spec.generation = nb::cast<uint64_t>(fields["generation"]);
    spec.completion_covers_reset = nb::cast<bool>(fields["completion_covers_reset"]);
    using Use = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, bool, uint64_t>;
    for (auto [owner, allocation, generation, slot, write, epoch] : nb::cast<std::vector<Use>>(fields["storage"])) {
        spec.storage.push_back({owner, allocation, generation, slot, write, epoch});
    }
    return spec;
}

inline std::string bytes_from_digest_arg(nb::object digest) {
    std::string out = buffer_to_string(digest, "callable digest");
    if (out.size() != CALLABLE_HASH_DIGEST_SIZE) {
        throw std::invalid_argument("callable digest must be exactly 32 bytes");
    }
    return out;
}

inline std::vector<uint8_t> bytes_to_u8_vector(nb::handle obj, const char *field_name) {
    PyBufferView view(obj);
    if (view.size() < 0) {
        throw std::invalid_argument(std::string(field_name) + " must not have negative length");
    }
    if (view.size() == 0) return {};
    auto *begin = static_cast<const uint8_t *>(view.data());
    return std::vector<uint8_t>(begin, begin + static_cast<size_t>(view.size()));
}

inline RemoteAddressSpace parse_remote_address_space(nb::handle value) {
    int v = nb::cast<int>(value);
    switch (v) {
    case static_cast<int>(RemoteAddressSpace::HOST_INLINE):
        return RemoteAddressSpace::HOST_INLINE;
    case static_cast<int>(RemoteAddressSpace::REMOTE_DEVICE):
        return RemoteAddressSpace::REMOTE_DEVICE;
    case static_cast<int>(RemoteAddressSpace::REMOTE_WINDOW):
        return RemoteAddressSpace::REMOTE_WINDOW;
    case static_cast<int>(RemoteAddressSpace::UB_LDST):
        return RemoteAddressSpace::UB_LDST;
    default:
        throw std::invalid_argument("unknown RemoteAddressSpace value: " + std::to_string(v));
    }
}

inline RemoteTensorSidecar parse_remote_tensor_sidecar(nb::handle obj) {
    RemoteTensorSidecar sidecar{};
    if (obj.is_none()) return sidecar;

    sidecar.present = nb::cast<bool>(obj.attr("present"));
    if (!sidecar.present) return sidecar;

    nb::object desc = obj.attr("desc");
    sidecar.desc.address_space = parse_remote_address_space(desc.attr("address_space"));
    sidecar.desc.owner_worker_id = nb::cast<int32_t>(desc.attr("owner_worker_id"));
    sidecar.desc.buffer_id = nb::cast<uint64_t>(desc.attr("buffer_id"));
    sidecar.desc.offset = nb::cast<uint64_t>(desc.attr("offset"));
    sidecar.desc.nbytes = nb::cast<uint64_t>(desc.attr("nbytes"));
    sidecar.desc.remote_addr = nb::cast<uint64_t>(desc.attr("remote_addr"));
    sidecar.desc.rkey_or_token = nb::cast<uint64_t>(desc.attr("rkey_or_token"));
    sidecar.desc.generation = nb::cast<uint64_t>(desc.attr("generation"));
    sidecar.desc.inline_payload_offset = nb::cast<uint64_t>(desc.attr("inline_payload_offset"));
    sidecar.desc.inline_payload_len = nb::cast<uint64_t>(desc.attr("inline_payload_len"));
    sidecar.desc.flags = nb::cast<uint64_t>(desc.attr("flags"));
    return sidecar;
}

inline RemoteTaskArgsSidecar parse_remote_task_args_sidecar(nb::handle obj) {
    RemoteTaskArgsSidecar sidecar{};
    if (obj.is_none()) return sidecar;

    nb::object tensors_obj = obj.attr("tensors");
    for (nb::handle item : nb::borrow<nb::iterable>(tensors_obj)) {
        sidecar.tensors.push_back(parse_remote_tensor_sidecar(item));
    }
    sidecar.inline_payload = bytes_to_u8_vector(obj.attr("inline_payload"), "remote sidecar inline_payload");
    for (nb::handle item : nb::borrow<nb::iterable>(obj.attr("domain_contexts"))) {
        DomainContextBinding binding{};
        auto owner = bytes_to_u8_vector(item.attr("owner_instance_id"), "domain context owner");
        if (owner.size() != binding.owner_instance_id.size())
            throw nb::value_error("domain context owner must contain eight bytes");
        std::memcpy(binding.owner_instance_id.data(), owner.data(), owner.size());
        binding.domain_id = nb::cast<uint64_t>(item.attr("domain_id"));
        binding.generation = nb::cast<uint64_t>(item.attr("generation"));
        binding.domain_rank = nb::cast<uint32_t>(item.attr("domain_rank"));
        binding.scalar_index = nb::cast<uint32_t>(item.attr("scalar_index"));
        sidecar.domain_contexts.push_back(binding);
    }
    for (nb::handle item : nb::borrow<nb::iterable>(obj.attr("host_directions"))) {
        sidecar.host_directions.push_back(nb::cast<ArgDirection>(item));
    }
    sidecar.host_socket = nb::cast<int>(obj.attr("host_socket"));
    for (nb::handle fd : nb::borrow<nb::iterable>(obj.attr("host_fds"))) {
        sidecar.host_fds.push_back(nb::cast<int>(fd));
    }
    return sidecar;
}

inline std::vector<RemoteTaskArgsSidecar> parse_remote_task_args_sidecars(nb::handle obj) {
    std::vector<RemoteTaskArgsSidecar> sidecars;
    if (obj.is_none()) return sidecars;
    for (nb::handle item : nb::borrow<nb::iterable>(obj)) {
        sidecars.push_back(parse_remote_task_args_sidecar(item));
    }
    return sidecars;
}

// ---------------------------------------------------------------------------
// Mailbox acquire/release helpers (exposed to Python as _mailbox_load_i32 /
// _mailbox_store_i32, consumed by simpler.worker and
// simpler.mpi_group_mailbox). Mirror WorkerThread::read_mailbox_state /
// write_mailbox_state in worker_manager.cpp so the Python side of the mailbox
// handshake uses the same memory order as the C++ side. Without these, a
// plain struct.pack_into("i", ...) on the Python child followed by the parent
// C++ acquire-load on aarch64 can observe the state flip before the
// preceding error-field writes are visible.
inline int32_t mailbox_load_i32(uint64_t addr) {
    volatile int32_t *ptr = reinterpret_cast<volatile int32_t *>(addr);
    int32_t v;
#if defined(__aarch64__)
    __asm__ volatile("ldar %w0, [%1]" : "=r"(v) : "r"(ptr) : "memory");
#elif defined(__x86_64__)
    v = *ptr;
    __asm__ volatile("" ::: "memory");
#else
    __atomic_load(ptr, &v, __ATOMIC_ACQUIRE);
#endif
    return v;
}

inline void mailbox_store_i32(uint64_t addr, int32_t v) {
    volatile int32_t *ptr = reinterpret_cast<volatile int32_t *>(addr);
#if defined(__aarch64__)
    __asm__ volatile("stlr %w0, [%1]" : : "r"(v), "r"(ptr) : "memory");
#elif defined(__x86_64__)
    __asm__ volatile("" ::: "memory");
    *ptr = v;
#else
    __atomic_store(ptr, &v, __ATOMIC_RELEASE);
#endif
}

// The 64-bit pair, for the generation words the two sides exchange: an entry's
// own generation and the request-frame generation the child echoes back. Same
// memory order as the 32-bit pair above, for the same reason — the echo is what
// releases the frame, and the parent's acquire-load of it must not be reordered
// ahead of the copy it reports.
inline uint64_t mailbox_load_u64(uint64_t addr) {
    volatile uint64_t *ptr = reinterpret_cast<volatile uint64_t *>(addr);
    uint64_t v;
#if defined(__aarch64__)
    __asm__ volatile("ldar %0, [%1]" : "=r"(v) : "r"(ptr) : "memory");
#elif defined(__x86_64__)
    v = *ptr;
    __asm__ volatile("" ::: "memory");
#else
    __atomic_load(ptr, &v, __ATOMIC_ACQUIRE);
#endif
    return v;
}

inline void mailbox_store_u64(uint64_t addr, uint64_t v) {
    volatile uint64_t *ptr = reinterpret_cast<volatile uint64_t *>(addr);
#if defined(__aarch64__)
    __asm__ volatile("stlr %0, [%1]" : : "r"(v), "r"(ptr) : "memory");
#elif defined(__x86_64__)
    __asm__ volatile("" ::: "memory");
    *ptr = v;
#else
    __atomic_store(ptr, &v, __ATOMIC_RELEASE);
#endif
}

inline void mailbox_spin_pause() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

inline void bind_worker(nb::module_ &m) {
    nb::exception<ParentCancelCleanupFailed>(m, "_ParentCancelCleanupFailed", PyExc_RuntimeError);
    nb::exception<DeviceLeaseControlNotSent>(m, "_DeviceLeaseControlNotSent", PyExc_RuntimeError);
    nb::exception<DeviceLeaseReplyPending>(m, "_DeviceLeaseReplyPending", PyExc_RuntimeError);
    nb::exception<DeviceLeaseRejected>(m, "_DeviceLeaseRejected", PyExc_RuntimeError);
    m.attr("_REMOTE_DEVICE_LEASE_RETRY") = remote_l3::DEVICE_LEASE_RETRY;
    m.attr("_REMOTE_FRAME_HEADER_BYTES") = remote_l3::FRAME_HEADER_BYTES;
    m.attr("_REMOTE_MAX_FRAME_PAYLOAD_BYTES") = remote_l3::MAX_FRAME_PAYLOAD_BYTES;
    nb::enum_<MpiDirectTag>(m, "_MpiDirectTag")
        .value("COMMAND_REQUEST", MpiDirectTag::COMMAND_REQUEST)
        .value("COMMAND_REPLY", MpiDirectTag::COMMAND_REPLY)
        .value("HEALTH", MpiDirectTag::HEALTH)
        .value("LIFECYCLE", MpiDirectTag::LIFECYCLE);

    nb::class_<MpiDirectTransportHub>(m, "_MpiDirectTransportHub")
        .def(nb::init<size_t>(), nb::arg("max_pending_frame_bytes"))
        .def(
            "register_route", &MpiDirectTransportHub::register_route, nb::arg("worker_id"), nb::arg("mpi_rank"),
            nb::arg("session_id"), nb::arg("comm_profile"), nb::arg("staging_limit") = 0
        )
        .def(
            "poll_outbound",
            [](MpiDirectTransportHub &self, double timeout_s) -> nb::object {
                std::optional<MpiDirectOutboundFrame> result;
                {
                    nb::gil_scoped_release release;
                    result = self.poll_outbound(timeout_s);
                }
                if (!result.has_value()) return nb::none();
                const auto &frame = result->frame;
                return nb::make_tuple(
                    result->ticket, result->target_rank, result->tag,
                    nb::bytes(reinterpret_cast<const char *>(frame.data()), frame.size())
                );
            },
            nb::arg("timeout_s") = 0.0
        )
        .def(
            "complete_outbound", &MpiDirectTransportHub::complete_outbound, nb::arg("ticket"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "deliver",
            [](MpiDirectTransportHub &self, int32_t source_rank, int32_t raw_tag, nb::bytes frame) {
                if (raw_tag < static_cast<int32_t>(MpiDirectTag::COMMAND_REQUEST) ||
                    raw_tag > static_cast<int32_t>(MpiDirectTag::LIFECYCLE)) {
                    throw std::invalid_argument("MPI direct tag is outside the fixed transport lanes");
                }
                const auto *begin = reinterpret_cast<const uint8_t *>(frame.c_str());
                std::vector<uint8_t> native_frame(begin, begin + frame.size());
                {
                    nb::gil_scoped_release release;
                    self.deliver(source_rank, static_cast<MpiDirectTag>(raw_tag), native_frame);
                }
            },
            nb::arg("source_rank"), nb::arg("tag"), nb::arg("frame")
        )
        .def("fail", &MpiDirectTransportHub::fail, nb::arg("message"))
        .def(
            "check_health", &MpiDirectTransportHub::check_health, nb::arg("timeout_s"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("close", &MpiDirectTransportHub::close)
        .def(
            "session_snapshot",
            [](const MpiDirectTransportHub &self) {
                auto snapshot = self.session_snapshot();
                return nb::make_tuple(snapshot.closed, snapshot.terminal_error, snapshot.unavailable_workers);
            }
        )
        .def_prop_ro("staging_grant", &MpiDirectTransportHub::staging_grant)
        .def_prop_ro("pending_frame_bytes", &MpiDirectTransportHub::pending_frame_bytes)
        .def_prop_ro("terminal", &MpiDirectTransportHub::terminal)
        .def_prop_ro("all_routes_shutdown", &MpiDirectTransportHub::all_routes_shutdown)
        .def_prop_ro("terminal_error", &MpiDirectTransportHub::terminal_error);

#ifdef SIMPLER_NATIVE_MPI
    nb::class_<MpiDirectProgress>(m, "_MpiDirectProgress")
        .def(nb::init<std::shared_ptr<MpiDirectTransportHub>, int, size_t, double>())
        .def_static("library_version", &MpiDirectProgress::library_version)
        .def("disable_job_abort", &MpiDirectProgress::disable_job_abort)
        .def("bootstrap", &MpiDirectProgress::bootstrap, nb::call_guard<nb::gil_scoped_release>())
        .def("drain", &MpiDirectProgress::drain, nb::call_guard<nb::gil_scoped_release>())
        .def("fail", &MpiDirectProgress::fail, nb::call_guard<nb::gil_scoped_release>())
        .def("bind_parent", &MpiDirectProgress::bind_parent)
        .def(
            "send_to_parent",
            [](MpiDirectProgress &progress, int tag, nb::bytes frame, double timeout_s) {
                const auto *first = reinterpret_cast<const uint8_t *>(frame.c_str());
                std::vector<uint8_t> bytes(first, first + frame.size());
                nb::gil_scoped_release release;
                progress.send_to_parent(tag, std::move(bytes), timeout_s);
            }
        )
        .def(
            "receive_from_parent",
            [](MpiDirectProgress &progress, double timeout_s, bool health) -> nb::object {
                std::optional<std::pair<int, std::vector<uint8_t>>> received;
                {
                    nb::gil_scoped_release release;
                    received = progress.receive_from_parent(timeout_s, health);
                }
                if (!received) return nb::none();
                const auto &[tag, frame] = *received;
                return nb::make_tuple(tag, nb::bytes(reinterpret_cast<const char *>(frame.data()), frame.size()));
            }
        )
        .def("request_scheduler_abort", &MpiDirectProgress::request_scheduler_abort);
#endif

    // --- WorkerType ---
    nb::enum_<WorkerType>(m, "WorkerType").value("NEXT_LEVEL", WorkerType::NEXT_LEVEL).value("SUB", WorkerType::SUB);

    nb::class_<ControlResult>(m, "ControlResult")
        .def_ro("worker_type", &ControlResult::worker_type)
        .def_ro("worker_id", &ControlResult::worker_id)
        .def_ro("ok", &ControlResult::ok)
        .def_ro("error_message", &ControlResult::error_message);

    // --- TaskState ---
    nb::enum_<TaskState>(m, "TaskState")
        .value("FREE", TaskState::FREE)
        .value("BUILDING", TaskState::BUILDING)
        .value("PENDING", TaskState::PENDING)
        .value("READY", TaskState::READY)
        .value("RUNNING", TaskState::RUNNING)
        .value("COMPLETED", TaskState::COMPLETED)
        .value("FAILED", TaskState::FAILED)
        .value("CONSUMED", TaskState::CONSUMED);

    nb::class_<TaskCompletion>(m, "TaskCompletion")
        .def(nb::init<>())
        .def_prop_ro("done", &TaskCompletion::done)
        .def(
            "wait", &TaskCompletion::wait, nb::arg("timeout") = nb::none(), nb::call_guard<nb::gil_scoped_release>(),
            "Return true on success, false on timeout, or raise the task error."
        );

    // --- Orchestrator (DAG builder, exposed via Worker.get_orchestrator()) ---
    // Bound as `_Orchestrator` because the Python user-facing `Orchestrator`
    // wrapper (simpler.orchestrator.Orchestrator) holds a borrowed reference
    // to this C++ type.
    nb::class_<Orchestrator>(m, "_Orchestrator")
        .def(
            "submit_next_level",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const TaskArgs &args, const CallConfig &config, int32_t worker_id,
               const std::vector<int32_t> &eligible_worker_ids, nb::object remote_sidecar,
               std::shared_ptr<TaskCompletion> completion) -> TaskHandle {
                return self.submit_next_level(
                    make_callable_identity(digest, kind, target_namespace), args, config, worker_id,
                    eligible_worker_ids, parse_remote_task_args_sidecar(remote_sidecar), std::move(completion)
                );
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args"), nb::arg("config"),
            nb::arg("worker"), nb::arg("eligible_worker_ids") = std::vector<int32_t>{},
            nb::arg("remote_sidecar") = nb::none(), nb::arg("completion").none() = nb::none(),
            "Submit a NEXT_LEVEL task by registered callable digest. "
            "worker= selects the exact stable NEXT_LEVEL worker id."
        )
        .def(
            "submit_next_level_group",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const std::vector<TaskArgs> &args_list, const CallConfig &config, const std::vector<int32_t> &worker_ids,
               const std::vector<std::vector<int32_t>> &eligible_worker_ids, nb::object remote_sidecars,
               nb::object calendar_group, const std::vector<nb::bytes> &member_digests) -> TaskHandle {
                std::vector<CallableIdentity> members;
                for (const auto &entry : member_digests)
                    members.push_back(make_callable_identity(entry, kind, target_namespace));
                return self.submit_next_level_group(
                    make_callable_identity(digest, kind, target_namespace), args_list, config, worker_ids,
                    eligible_worker_ids, parse_remote_task_args_sidecars(remote_sidecars),
                    parse_calendar_group(calendar_group), std::move(members)
                );
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args_list"), nb::arg("config"),
            nb::arg("workers"), nb::arg("eligible_worker_ids") = std::vector<std::vector<int32_t>>{},
            nb::arg("remote_sidecars") = nb::none(), nb::arg("calendar_group") = nb::none(),
            nb::arg("member_digests") = std::vector<nb::bytes>{},
            "Submit a group of NEXT_LEVEL tasks by registered callable digest. "
            "workers= selects one exact stable NEXT_LEVEL worker id per member."
        )
        .def(
            "submit_sub",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const TaskArgs &args, std::optional<int32_t> worker, std::shared_ptr<TaskCompletion> completion) {
                self.submit_sub(
                    make_callable_identity(digest, kind, target_namespace), args, worker, std::move(completion)
                );
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args"),
            nb::arg("worker") = nb::none(), nb::arg("completion").none() = nb::none(),
            "Submit a SUB task by registered callable digest. Tags drive dependency inference."
        )
        .def(
            "submit_sub_group",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const std::vector<TaskArgs> &args_list) {
                self.submit_sub_group(make_callable_identity(digest, kind, target_namespace), args_list);
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args_list"),
            "Submit a group of SUB tasks: N args -> N workers, 1 DAG node."
        )
        .def(
            "await_run_admission",
            [](Orchestrator &self, uint64_t run_id) {
                self.await_run_admission(static_cast<RunId>(run_id));
            },
            nb::arg("run_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Block until run_id holds the whole-run FIFO head, or is terminal. Releases "
            "the GIL: the wait is unbounded, and holding it would stop the very threads "
            "that let the active run finish."
        )
        .def(
            "committed_device_memory",
            [](Orchestrator &self, int worker_id) {
                return self.committed_device_memory(worker_id);
            },
            nb::arg("worker_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Total device HBM (bytes) committed by next-level worker's MemoryAllocator "
            "(tensors + pooled arenas + runtime buffers)."
        )
        .def(
            "device_memory_info",
            [](Orchestrator &self, int worker_id) {
                return self.device_memory_info(worker_id);
            },
            nb::arg("worker_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Device-wide ACL_HBM_MEM free/total byte snapshot for a next-level worker."
        )
        .def(
            "flush_diagnostics",
            [](Orchestrator &self, int worker_id, double timeout_s) {
                // The GIL is released around the native wait only, not around
                // the whole lambda: this blocks on a child's control ack, so
                // holding it would stop the forked children's progress
                // threads, but `nb::make_tuple` builds Python objects and
                // needs the GIL held. A whole-lambda `call_guard` gives the
                // tuple no GIL at all.
                DfxFlushReport report{};
                {
                    nb::gil_scoped_release released;
                    report = self.flush_diagnostics(worker_id, timeout_s);
                }
                return nb::make_tuple(report.session_id, report.watermark_epoch, report.published, report.failed);
            },
            nb::arg("worker_id"), nb::arg("timeout_s"),
            "Publish every diagnostic run a next-level worker has closed; raises when a promised file is missing."
        )
        .def(
            "alloc",
            [](Orchestrator &self, const std::vector<uint32_t> &shape, DataType dtype,
               const CanonicalIdentity &identity) {
                return self.alloc(shape, dtype, identity);
            },
            nb::arg("shape"), nb::arg("dtype"), nb::arg("identity"),
            "Managed HeapRing intermediate (MAP_SHARED, visible to forked children) registered under the "
            "identity's canonical hash; returns its heap VA. The caller wraps the VA as a FORK_SHM "
            "Buffer carrying `identity` so a ref dependency-wires to this slot (the alloc->Tensor "
            "bridge)."
        )
        .def(
            "_alloc_shared_buffer",
            [](Orchestrator &self, const std::vector<uint32_t> &shape, DataType dtype,
               const CanonicalIdentity &identity) {
                uint64_t bytes = get_element_size(dtype);
                for (const auto dimension : shape)
                    bytes = tensor_mul_sat(bytes, dimension);
                if (bytes == UINT64_MAX) throw std::invalid_argument("shared buffer size overflows uint64");
                const uint64_t address = self.alloc(shape, dtype, identity);
                if (bytes == 0) return nb::make_tuple(address, nb::none());
                return nb::make_tuple(address, self.describe_shared_buffer(address, bytes, identity));
            },
            nb::arg("shape"), nb::arg("dtype"), nb::arg("identity")
        )
        .def(
            "scope_begin", &Orchestrator::scope_begin, "Open a nested scope. Max nesting depth = MAX_SCOPE_DEPTH (64)."
        )
        .def("scope_end", &Orchestrator::scope_end, "Close the innermost scope. Non-blocking.")
        .def("_scope_begin", &Orchestrator::scope_begin)
        .def("_scope_end", &Orchestrator::scope_end)
        .def_prop_ro("_admissible_depth", &Orchestrator::admissible_depth, "Current FIFO admission capacity.")
        .def_prop_ro("_active_run_id", &Orchestrator::active_run_id, "Current active run, or INVALID_RUN_ID.")
        .def(
            "_begin_run", &Orchestrator::begin_run, nb::arg("hold_activation") = false,
            nb::arg("enqueue_before_success") = false, nb::call_guard<nb::gil_scoped_release>()
        )
        .def("_resolve_held_run", &Orchestrator::resolve_held_run, nb::call_guard<nb::gil_scoped_release>())
        .def("_wait_any_run", &Orchestrator::wait_any_run, nb::call_guard<nb::gil_scoped_release>())
        .def("_wake_wait_any", &Orchestrator::wake_wait_any)
        .def("_cancel_wait_any", &Orchestrator::cancel_wait_any)
        .def("_set_comm_execution_fence", &Orchestrator::set_comm_execution_fence)
        .def(
            "_seal_run_resources", &Orchestrator::seal_run_resources, nb::arg("run_id"),
            nb::arg("domain_allocation_ids"), nb::arg("complete") = false
        )
        .def("_run_activation_authorized", &Orchestrator::run_activation_authorized)
        .def(
            "_request_parent_cancel", &Orchestrator::request_parent_cancel, nb::arg("run_id"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("_close_run_submission", &Orchestrator::close_run_submission, nb::arg("run_id"))
        .def(
            "_abandon_parent_cancel", &Orchestrator::abandon_parent_cancel, nb::arg("run_id"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "_fail_run_submission",
            [](Orchestrator &self, RunId run_id, const std::string &message) {
                self.fail_run_submission(
                    run_id,
                    message.empty() ? std::exception_ptr{} : std::make_exception_ptr(std::runtime_error(message))
                );
            },
            nb::arg("run_id"), nb::arg("message") = std::string(),
            "Close a run whose submission failed. A non-empty message becomes the run's first error."
        )
        .def(
            "_wait_run", &Orchestrator::wait_run, nb::arg("run_id"), nb::call_guard<nb::gil_scoped_release>(),
            "Block until one run is terminal and raise only that run's error."
        )
        .def(
            "_wait_run_accepted", &Orchestrator::wait_run_accepted, nb::arg("run_id"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Block until every dispatch in one closed run has crossed its endpoint acceptance boundary."
        )
        .def("_run_accepted", &Orchestrator::run_accepted, nb::arg("run_id"))
        .def(
            "_wait_run_for", &Orchestrator::wait_run_for, nb::arg("run_id"), nb::arg("timeout_seconds"),
            nb::call_guard<nb::gil_scoped_release>(), "Wait up to timeout_seconds for one run to become terminal."
        )
        .def("_run_done", &Orchestrator::run_done, nb::arg("run_id"))
        .def("_run_cancel_cleanup_failed", &Orchestrator::run_cancel_cleanup_failed, nb::arg("run_id"))
        .def(
            "_current_run_failed_for_test", &Orchestrator::current_building_run_failed_for_test,
            "Report whether an asynchronous failure has reached the run whose graph is still being built."
        )
        .def(
            "_begin_run_waiter_count_for_test", &Orchestrator::begin_run_waiter_count_for_test,
            "Return the number of begin_run calls waiting for FIFO admission."
        )
        .def("_release_run", &Orchestrator::release_run, nb::arg("run_id"));

    // --- Worker ---
    // Bound as `_Worker` because the Python user-facing `Worker` factory
    // (simpler.worker.Worker) wraps this C++ class.
    nb::class_<Worker>(m, "_Worker")
        .def(
            nb::init<int32_t, uint64_t, const std::vector<int> &>(), nb::arg("level"), nb::arg("heap_ring_size"),
            nb::arg("heap_fds")
        )
        .def("_shared_heap_fds", &Worker::shared_heap_fds)
        .def(
            "_map_mailbox",
            [](Worker &self, int fd, size_t bytes) {
                return reinterpret_cast<uint64_t>(self.map_mailbox(fd, bytes));
            },
            nb::arg("fd"), nb::arg("bytes"), "Own a shared mailbox mapping until native Worker destruction."
        )
        .def(
            nb::init<int32_t, uint64_t>(), nb::arg("level"), nb::arg("heap_ring_size") = DEFAULT_HEAP_RING_SIZE,
            "Create a Worker for the given hierarchy level (3=L3, 4=L4, …). "
            "`heap_ring_size` selects the per-ring MAP_SHARED heap mmap'd in the ctor "
            "(default 1 GiB; total VA = 4 × heap_ring_size)."
        )

        .def(
            "add_next_level_worker",
            [](Worker &self, uint64_t mailbox_ptr, uint64_t mailbox_bytes, int child_pid, uint32_t granted_sets,
               bool supports_cohort_prepare) {
                self.add_worker(
                    WorkerType::NEXT_LEVEL, reinterpret_cast<void *>(mailbox_ptr), static_cast<size_t>(mailbox_bytes),
                    child_pid, granted_sets, supports_cohort_prepare
                );
            },
            nb::arg("mailbox_ptr"), nb::arg("mailbox_bytes"), nb::arg("child_pid") = -1, nb::arg("granted_sets") = 1,
            nb::arg("supports_cohort_prepare") = false,
            "Add a NEXT_LEVEL sub-worker. `mailbox_ptr` is the address of a MAP_SHARED region and "
            "`mailbox_bytes` is how much of it the caller mapped, which must cover "
            "`mailbox_size(granted_sets)`; the child process loop is "
            "Python-managed (child bootstrap + _chip_process_loop). `child_pid` is that "
            "forked child, used to detect an exit before mailbox completion."
        )
        .def(
            "add_next_level_worker_at",
            [](Worker &self, int32_t worker_id, uint64_t mailbox_ptr, uint64_t mailbox_bytes, int child_pid,
               uint32_t granted_sets, bool supports_cohort_prepare) {
                self.add_next_level_worker(
                    worker_id, reinterpret_cast<void *>(mailbox_ptr), static_cast<size_t>(mailbox_bytes), child_pid,
                    granted_sets, supports_cohort_prepare
                );
            },
            nb::arg("worker_id"), nb::arg("mailbox_ptr"), nb::arg("mailbox_bytes"), nb::arg("child_pid") = -1,
            nb::arg("granted_sets") = 1, nb::arg("supports_cohort_prepare") = false,
            "Add a NEXT_LEVEL sub-worker with an explicit worker id."
        )
        .def(
            "configure_pipeline_depth", &Worker::configure_pipeline_depth, nb::arg("granted_sets"),
            "Initialize run admission from the common resource grant before worker initialization."
        )
        .def(
            "add_sub_worker",
            [](Worker &self, uint64_t mailbox_ptr, uint64_t mailbox_bytes, int child_pid) {
                self.add_worker(
                    WorkerType::SUB, reinterpret_cast<void *>(mailbox_ptr), static_cast<size_t>(mailbox_bytes),
                    child_pid
                );
            },
            nb::arg("mailbox_ptr"), nb::arg("mailbox_bytes"), nb::arg("child_pid") = -1,
            "Add a SUB sub-worker. `mailbox_ptr` is the address of a MAP_SHARED region and "
            "`mailbox_bytes` is how much of it the caller mapped, which must cover `mailbox_size(1)`; "
            "the child process loop is "
            "Python-managed (fork + _sub_worker_loop). `child_pid` is that "
            "forked child, used to detect an exit before mailbox completion."
        )
        .def(
            "malloc",
            [](Worker &self, int worker_id, size_t size) {
                return self.malloc(worker_id, size);
            },
            nb::arg("worker_id"), nb::arg("size"), nb::call_guard<nb::gil_scoped_release>(),
            "Allocate device memory on next-level worker."
        )
        .def(
            "free",
            [](Worker &self, int worker_id, uint64_t ptr) {
                self.free(worker_id, ptr);
            },
            nb::arg("worker_id"), nb::arg("ptr"), nb::call_guard<nb::gil_scoped_release>(),
            "Free device memory on next-level worker."
        )
        .def(
            "copy_to",
            [](Worker &self, int worker_id, const BufferDescriptor &dst, const BufferDescriptor &src, uint64_t nbytes,
               uint64_t dst_offset, uint64_t src_offset) {
                self.copy_to(worker_id, dst, src, CopySpan{nbytes, dst_offset, src_offset});
            },
            nb::arg("worker_id"), nb::arg("dst"), nb::arg("src"), nb::arg("nbytes"), nb::arg("dst_offset") = 0,
            nb::arg("src_offset") = 0, nb::call_guard<nb::gil_scoped_release>(),
            "H2D copy: `nbytes` from `src_offset` in host `src` into `dst_offset` in device `dst`, both "
            "named by descriptor. The child resolves each through its ImportRegistry and applies the "
            "offset itself, so neither end is an address minted in this process."
        )
        .def(
            "copy_from",
            [](Worker &self, int worker_id, const BufferDescriptor &dst, const BufferDescriptor &src, uint64_t nbytes,
               uint64_t dst_offset, uint64_t src_offset) {
                self.copy_from(worker_id, dst, src, CopySpan{nbytes, dst_offset, src_offset});
            },
            nb::arg("worker_id"), nb::arg("dst"), nb::arg("src"), nb::arg("nbytes"), nb::arg("dst_offset") = 0,
            nb::arg("src_offset") = 0, nb::call_guard<nb::gil_scoped_release>(),
            "D2H copy: `nbytes` from `src_offset` in device `src` into `dst_offset` in host `dst`, both "
            "named by descriptor."
        )
        .def(
            "add_remote_l3_socket",
            [](Worker &self, int32_t worker_id, uint64_t session_id, const std::string &transport_name,
               const std::string &host, uint16_t port, const std::string &health_host, uint16_t health_port,
               double attach_timeout_s, double runtime_timeout_s) {
                nb::gil_scoped_release release;
                self.add_remote_l3_socket(
                    worker_id, session_id, transport_name, host, port, health_host, health_port, attach_timeout_s,
                    runtime_timeout_s
                );
            },
            nb::arg("worker_id"), nb::arg("session_id"), nb::arg("transport_name"), nb::arg("host"), nb::arg("port"),
            nb::arg("health_host"), nb::arg("health_port"), nb::arg("attach_timeout_s") = 30.0,
            nb::arg("runtime_timeout_s") = 30.0, "Register a REMOTE_L3 endpoint after the session reports HELLO READY."
        )
        .def(
            "add_mpi_group_mailbox",
            [](Worker &self, const std::vector<int32_t> &worker_ids, const std::vector<uint64_t> &session_ids,
               uint64_t mailbox_ptr, size_t mailbox_bytes, int mpirun_pid, double runtime_timeout_s) {
                nb::gil_scoped_release release;
                self.add_mpi_group_mailbox(
                    worker_ids, session_ids, reinterpret_cast<void *>(mailbox_ptr), mailbox_bytes, mpirun_pid,
                    runtime_timeout_s
                );
            },
            nb::arg("worker_ids"), nb::arg("session_ids"), nb::arg("mailbox_ptr"), nb::arg("mailbox_bytes"),
            nb::arg("mpirun_pid"), nb::arg("runtime_timeout_s") = 30.0,
            "Register one shared-memory MPI group endpoint for each worker id."
        )
        .def(
            "add_remote_l3_mpi",
            [](Worker &self, int32_t worker_id, uint64_t session_id, const std::string &transport_name,
               const std::shared_ptr<MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
               int32_t remote_worker_level, bool stage_l3_host_buffers, bool stage_l2_host_none, bool local_host) {
                nb::gil_scoped_release release;
                self.add_remote_l3_mpi(
                    worker_id, session_id, transport_name, hub, attach_timeout_s, runtime_timeout_s,
                    remote_worker_level, stage_l3_host_buffers, stage_l2_host_none, local_host
                );
            },
            nb::arg("worker_id"), nb::arg("session_id"), nb::arg("transport_name"), nb::arg("hub"),
            nb::arg("attach_timeout_s") = 30.0, nb::arg("runtime_timeout_s") = 30.0, nb::arg("remote_worker_level") = 3,
            nb::arg("stage_l3_host_buffers") = false, nb::arg("stage_l2_host_none") = false,
            nb::arg("local_host") = false, "Register a directed MPI-backed L2 or L3 endpoint after HELLO READY."
        )

#ifdef SIMPLER_NATIVE_MPI
        .def(
            "set_mpi_direct_progress",
            [](Worker &self, const std::shared_ptr<MpiDirectProgress> &progress) {
                self.set_transport_progress(progress);
            }
        )
#endif
        // Python lifecycle admission and init-owner affinity are enforced by Worker.
        // Release the GIL while starting and joining the native Scheduler.
        .def("init", &Worker::init, nb::call_guard<nb::gil_scoped_release>(), "Start the Scheduler thread.")
        .def("stop_dispatch_for_close", &Worker::stop_dispatch_for_close, nb::call_guard<nb::gil_scoped_release>())
        .def("close", &Worker::close, nb::call_guard<nb::gil_scoped_release>(), "Stop the Scheduler thread.")

        .def(
            "get_orchestrator", &Worker::get_orchestrator, nb::rv_policy::reference_internal,
            "Return the Orchestrator handle (lifetime tied to this Worker)."
        )

        // --- Mailbox control plane (parent side) ---
        // These hold the per-WorkerThread mailbox_mu_ inside C++, so they
        // serialize against task-frame publication without any Python-side lock.
        // Release the GIL during the spin-poll wait so other Python threads
        // (e.g. a concurrent Worker.run) can keep running.
        .def(
            "control_prepare",
            [](Worker &self, int worker_id, nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                self.control_prepare(worker_id, reinterpret_cast<const uint8_t *>(digest_bytes.data()));
            },
            nb::arg("worker_id"), nb::arg("digest"), "Prewarm a NEXT_LEVEL child by callable digest."
        )
        .def(
            "broadcast_register_all",
            [](Worker &self, uint64_t blob_ptr, uint64_t blob_size, nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.broadcast_register_all(
                    blob_ptr, blob_size, reinterpret_cast<const uint8_t *>(digest_bytes.data())
                );
            },
            nb::arg("blob_ptr"), nb::arg("blob_size"), nb::arg("digest"),
            "Stage `blob_size` bytes from `blob_ptr` into a POSIX shm and broadcast "
            "CTRL_REGISTER to every NEXT_LEVEL child in parallel. Returns per-child status."
        )
        .def(
            "control_digest_only",
            [](Worker &self, WorkerType worker_type, int worker_id, uint64_t sub_cmd, nb::object digest,
               nb::object timeout_s) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                double timeout_val = timeout_s.is_none() ? -1.0 : nb::cast<double>(timeout_s);
                nb::gil_scoped_release release;
                return self.control_digest_only(
                    worker_type, worker_id, sub_cmd, reinterpret_cast<const uint8_t *>(digest_bytes.data()), timeout_val
                );
            },
            nb::arg("worker_type"), nb::arg("worker_id"), nb::arg("sub_cmd"), nb::arg("digest"),
            nb::arg("timeout_s") = nb::none(),
            "Drive one selected worker through a digest-only CONTROL_REQUEST. "
            "Used by registration cleanup after partial broadcast failures."
        )
        .def(
            "remote_prepare_register",
            [](Worker &self, int worker_id, const std::string &target_registry, const std::string &kind,
               nb::object payload, nb::object digest) {
                std::string payload_bytes;
                if (!payload.is_none()) {
                    payload_bytes = buffer_to_string(payload, "payload");
                }
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.remote_prepare_register(
                    worker_id, parse_remote_registry_target(target_registry), parse_callable_kind(kind),
                    payload_bytes.data(), payload_bytes.size(), reinterpret_cast<const uint8_t *>(digest_bytes.data())
                );
            },
            nb::arg("worker_id"), nb::arg("target_registry"), nb::arg("kind"), nb::arg("payload"), nb::arg("digest"),
            "Send PREPARE_REGISTER_CALLABLE to one remote endpoint."
        )
        .def(
            "remote_commit_register",
            [](Worker &self, int worker_id, const std::string &target_registry, const std::string &kind,
               nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.remote_commit_register(
                    worker_id, parse_remote_registry_target(target_registry), parse_callable_kind(kind),
                    reinterpret_cast<const uint8_t *>(digest_bytes.data())
                );
            },
            nb::arg("worker_id"), nb::arg("target_registry"), nb::arg("kind"), nb::arg("digest"),
            "Send COMMIT_REGISTER_CALLABLE to one remote endpoint."
        )
        .def(
            "remote_abort_register",
            [](Worker &self, int worker_id, const std::string &target_registry, const std::string &kind,
               nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.remote_abort_register(
                    worker_id, parse_remote_registry_target(target_registry), parse_callable_kind(kind),
                    reinterpret_cast<const uint8_t *>(digest_bytes.data())
                );
            },
            nb::arg("worker_id"), nb::arg("target_registry"), nb::arg("kind"), nb::arg("digest"),
            "Send ABORT_REGISTER_CALLABLE to one remote endpoint."
        )
        .def(
            "remote_unregister",
            [](Worker &self, int worker_id, const std::string &target_registry, const std::string &kind,
               nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.remote_unregister(
                    worker_id, parse_remote_registry_target(target_registry), parse_callable_kind(kind),
                    reinterpret_cast<const uint8_t *>(digest_bytes.data())
                );
            },
            nb::arg("worker_id"), nb::arg("target_registry"), nb::arg("kind"), nb::arg("digest"),
            "Send UNREGISTER_CALLABLE to one remote endpoint."
        )
        .def(
            "remote_malloc",
            [](Worker &self, int worker_id, size_t size) {
                RemoteBufferHandle h;
                {
                    nb::gil_scoped_release release;
                    h = self.remote_malloc(worker_id, size);
                }
                return nb::make_tuple(
                    h.worker_id, h.buffer_id, h.generation, static_cast<int32_t>(h.address_space), h.nbytes,
                    h.remote_addr, h.rkey_or_token, h.ub_ldst_va
                );
            },
            nb::arg("worker_id"), nb::arg("size"), "Allocate a remote buffer and return handle fields."
        )
        .def(
            "remote_free",
            [](Worker &self, int worker_id, uint64_t buffer_id, uint64_t generation) {
                RemoteBufferHandle h;
                h.worker_id = worker_id;
                h.buffer_id = buffer_id;
                h.generation = generation;
                nb::gil_scoped_release release;
                self.remote_free(h);
            },
            nb::arg("worker_id"), nb::arg("buffer_id"), nb::arg("generation"), "Free a remote buffer."
        )
        .def(
            "remote_copy_to",
            [](Worker &self, int worker_id, uint64_t buffer_id, uint64_t generation, uint64_t offset, uint64_t src,
               size_t size, uint64_t handle_nbytes) {
                RemoteBufferHandle h;
                h.worker_id = worker_id;
                h.buffer_id = buffer_id;
                h.generation = generation;
                h.nbytes = validated_handle_nbytes(handle_nbytes, "remote_copy_to", 0, offset, size);
                nb::gil_scoped_release release;
                self.remote_copy_to(h, offset, reinterpret_cast<const void *>(src), size);
            },
            nb::arg("worker_id"), nb::arg("buffer_id"), nb::arg("generation"), nb::arg("offset"), nb::arg("src"),
            nb::arg("size"), nb::arg("handle_nbytes"), "Copy host bytes into a remote buffer."
        )
        .def(
            "remote_copy_from",
            [](Worker &self, uint64_t dst, int worker_id, uint64_t buffer_id, uint64_t generation, uint64_t offset,
               size_t size, uint64_t handle_nbytes) {
                RemoteBufferHandle h;
                h.worker_id = worker_id;
                h.buffer_id = buffer_id;
                h.generation = generation;
                h.nbytes = validated_handle_nbytes(handle_nbytes, "remote_copy_from", 0, offset, size);
                nb::gil_scoped_release release;
                self.remote_copy_from(reinterpret_cast<void *>(dst), h, offset, size);
            },
            nb::arg("dst"), nb::arg("worker_id"), nb::arg("buffer_id"), nb::arg("generation"), nb::arg("offset"),
            nb::arg("size"), nb::arg("handle_nbytes"), "Copy remote buffer bytes into host memory."
        )
        .def(
            "remote_export",
            [](Worker &self, int owner_worker_id, uint64_t buffer_id, uint64_t generation, uint64_t handle_offset,
               uint64_t offset, uint64_t size, uint32_t access_flags, const std::string &transport_profile,
               uint64_t handle_nbytes) {
                RemoteBufferHandle h;
                h.worker_id = owner_worker_id;
                h.owner_worker_id = owner_worker_id;
                h.buffer_id = buffer_id;
                h.generation = generation;
                h.offset = handle_offset;
                h.nbytes = validated_handle_nbytes(handle_nbytes, "remote_export", handle_offset, offset, size);
                RemoteBufferExport e;
                {
                    nb::gil_scoped_release release;
                    e = self.remote_export(h, offset, size, access_flags, transport_profile);
                }
                return nb::make_tuple(
                    e.owner_worker_id, e.buffer_id, e.generation, static_cast<int32_t>(e.address_space), e.offset,
                    e.nbytes, e.export_id, e.remote_addr, e.rkey_or_token, e.ub_ldst_va, e.access_flags,
                    e.transport_profile,
                    nb::bytes(
                        reinterpret_cast<const char *>(e.transport_descriptor.data()), e.transport_descriptor.size()
                    )
                );
            },
            nb::arg("owner_worker_id"), nb::arg("buffer_id"), nb::arg("generation"), nb::arg("handle_offset"),
            nb::arg("offset"), nb::arg("size"), nb::arg("access_flags"), nb::arg("transport_profile"),
            nb::arg("handle_nbytes"), "Export a remote buffer range and return export descriptor fields."
        )
        .def(
            "remote_import",
            [](Worker &self, int importer_worker_id, int owner_worker_id, uint64_t buffer_id, uint64_t generation,
               int address_space, uint64_t offset, uint64_t size, uint64_t export_id, uint64_t remote_addr,
               uint64_t rkey_or_token, uint64_t ub_ldst_va, uint32_t access_flags, const std::string &transport_profile,
               nb::object transport_descriptor, uint32_t requested_access_flags) {
                RemoteBufferExport e;
                e.owner_worker_id = owner_worker_id;
                e.buffer_id = buffer_id;
                e.generation = generation;
                e.address_space = parse_remote_address_space(nb::int_(address_space));
                e.offset = offset;
                e.nbytes = size;
                e.export_id = export_id;
                e.remote_addr = remote_addr;
                e.rkey_or_token = rkey_or_token;
                e.ub_ldst_va = ub_ldst_va;
                e.access_flags = access_flags;
                e.transport_profile = transport_profile;
                e.transport_descriptor = bytes_to_u8_vector(transport_descriptor, "transport_descriptor");
                RemoteBufferHandle h;
                {
                    nb::gil_scoped_release release;
                    h = self.remote_import(importer_worker_id, e, requested_access_flags);
                }
                return nb::make_tuple(
                    h.worker_id, h.owner_worker_id, h.buffer_id, h.generation, h.import_id,
                    static_cast<int32_t>(h.address_space), h.nbytes, h.offset, h.remote_addr, h.rkey_or_token,
                    h.ub_ldst_va, h.access_flags
                );
            },
            nb::arg("importer_worker_id"), nb::arg("owner_worker_id"), nb::arg("buffer_id"), nb::arg("generation"),
            nb::arg("address_space"), nb::arg("offset"), nb::arg("size"), nb::arg("export_id"), nb::arg("remote_addr"),
            nb::arg("rkey_or_token"), nb::arg("ub_ldst_va"), nb::arg("access_flags"), nb::arg("transport_profile"),
            nb::arg("transport_descriptor"), nb::arg("requested_access_flags"),
            "Import a remote buffer export into an endpoint."
        )
        .def(
            "remote_release_import",
            [](Worker &self, int importer_worker_id, int owner_worker_id, uint64_t buffer_id, uint64_t generation,
               uint64_t import_id) {
                RemoteBufferHandle h;
                h.worker_id = importer_worker_id;
                h.owner_worker_id = owner_worker_id;
                h.buffer_id = buffer_id;
                h.generation = generation;
                h.import_id = import_id;
                nb::gil_scoped_release release;
                self.remote_release_import(h);
            },
            nb::arg("importer_worker_id"), nb::arg("owner_worker_id"), nb::arg("buffer_id"), nb::arg("generation"),
            nb::arg("import_id"), "Release an imported remote buffer mapping."
        )
        .def(
            "remote_domain_control",
            [](Worker &self, int worker_id, uint32_t control_name, nb::bytes command, bool group_target) {
                std::vector<uint8_t> command_bytes(
                    reinterpret_cast<const uint8_t *>(command.c_str()),
                    reinterpret_cast<const uint8_t *>(command.c_str()) + command.size()
                );
                std::vector<uint8_t> result;
                {
                    nb::gil_scoped_release release;
                    result = self.remote_domain_control(
                        worker_id, static_cast<remote_l3::ControlName>(control_name), command_bytes, group_target
                    );
                }
                return nb::bytes(reinterpret_cast<const char *>(result.data()), result.size());
            },
            nb::arg("worker_id"), nb::arg("control_name"), nb::arg("command"), nb::arg("group_target") = false,
            "Send one Global CommDomain control to a remote L3 endpoint. With group_target, a "
            "group-capable transport delivers the control to every rank of the worker's group."
        )
        .def(
            "local_host_control",
            [](Worker &self, int worker_id, uint32_t name, nb::bytes command) {
                const auto *begin = reinterpret_cast<const uint8_t *>(command.c_str());
                const std::vector<uint8_t> data(begin, begin + command.size());
                nb::gil_scoped_release release;
                self.local_host_control(worker_id, static_cast<remote_l3::ControlName>(name), data);
            }
        )
        .def(
            "remote_l2_memory_control",
            [](Worker &self, int worker_id, uint32_t control_name, nb::bytes command) {
                const auto *begin = reinterpret_cast<const uint8_t *>(command.c_str());
                const std::vector<uint8_t> command_bytes(begin, begin + command.size());
                std::vector<uint8_t> result;
                {
                    nb::gil_scoped_release release;
                    result = self.remote_l2_memory_control(
                        worker_id, static_cast<remote_l3::ControlName>(control_name), command_bytes
                    );
                }
                return nb::bytes(reinterpret_cast<const char *>(result.data()), result.size());
            },
            nb::arg("worker_id"), nb::arg("control_name"), nb::arg("command")
        )
        .def(
            "broadcast_unregister_all",
            [](Worker &self, nb::object digest) {
                std::string digest_bytes = bytes_from_digest_arg(digest);
                nb::gil_scoped_release release;
                return self.broadcast_unregister_all(reinterpret_cast<const uint8_t *>(digest_bytes.data()));
            },
            nb::arg("digest"),
            "Best-effort broadcast of CTRL_UNREGISTER to every NEXT_LEVEL child in parallel. "
            "Returns a list of per-child error strings (empty on full success)."
        )
        .def(
            "broadcast_control_all",
            [](Worker &self, WorkerType worker_type, uint64_t sub_cmd, nb::object payload, nb::object digest,
               nb::object timeout_s, const std::vector<int32_t> &workers) {
                std::string payload_bytes;
                const void *payload_ptr = nullptr;
                size_t payload_size = 0;
                if (!payload.is_none()) {
                    payload_bytes = buffer_to_string(payload, "payload");
                    payload_ptr = payload_bytes.data();
                    payload_size = payload_bytes.size();
                }
                std::string digest_bytes;
                const uint8_t *digest_ptr = nullptr;
                if (!digest.is_none()) {
                    digest_bytes = bytes_from_digest_arg(digest);
                    digest_ptr = reinterpret_cast<const uint8_t *>(digest_bytes.data());
                }
                double timeout_val = timeout_s.is_none() ? -1.0 : nb::cast<double>(timeout_s);
                nb::gil_scoped_release release;
                return self.broadcast_control_all(
                    worker_type, sub_cmd, payload_ptr, payload_size, digest_ptr, timeout_val, workers
                );
            },
            nb::arg("worker_type"), nb::arg("sub_cmd"), nb::arg("payload") = nb::none(), nb::arg("digest") = nb::none(),
            nb::arg("timeout_s") = nb::none(), nb::arg("workers") = std::vector<int32_t>{},
            "Broadcast an arbitrary CONTROL_REQUEST to the selected worker pool. "
            "If payload is a Python buffer, C++ stages it in POSIX shm and writes the shm name "
            "into the mailbox. Returns per-child ControlResult entries."
        )
        .def(
            "check_control_payloads_retired", &Worker::check_control_payloads_retired,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "control_payload",
            [](Worker &self, WorkerType worker_type, int worker_id, uint64_t sub_cmd, nb::object payload,
               nb::object timeout_s, bool retiring) {
                std::string payload_bytes = buffer_to_string(payload, "payload");
                double timeout_val = timeout_s.is_none() ? -1.0 : nb::cast<double>(timeout_s);
                std::vector<uint8_t> result;
                {
                    nb::gil_scoped_release release;
                    result = self.control_payload(
                        worker_type, worker_id, sub_cmd, payload_bytes.data(), payload_bytes.size(), timeout_val,
                        retiring
                    );
                }
                return nb::bytes(reinterpret_cast<const char *>(result.data()), result.size());
            },
            nb::arg("worker_type"), nb::arg("worker_id"), nb::arg("sub_cmd"), nb::arg("payload"),
            nb::arg("timeout_s") = nb::none(), nb::arg("retiring") = false,
            "Drive one local worker control with a mutable staged payload and return its final bytes."
        )
        .def(
            "control_alloc_domain", &Worker::control_alloc_domain, nb::arg("worker_id"), nb::arg("request_shm_name"),
            nb::arg("reply_shm_name"), nb::call_guard<nb::gil_scoped_release>(),
            "Drive one NEXT_LEVEL chip child through CTRL_ALLOC_DOMAIN.  Holds mailbox_mu_ "
            "so it serialises with task dispatch on the same mailbox.  Caller fans out to all "
            "participating chips in parallel (one Python thread per chip)."
        )
        .def(
            "control_release_domain", &Worker::control_release_domain, nb::arg("worker_id"),
            nb::arg("request_shm_name"), nb::call_guard<nb::gil_scoped_release>(),
            "Drive one NEXT_LEVEL chip child through CTRL_RELEASE_DOMAIN.  Same serialisation "
            "semantics as control_alloc_domain."
        )
        .def(
            "control_comm_init", &Worker::control_comm_init, nb::arg("worker_id"), nb::arg("request_shm_name"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Drive one NEXT_LEVEL chip child through CTRL_COMM_INIT (lazy base comm init)."
        );

    m.attr("DEFAULT_HEAP_RING_SIZE") = static_cast<uint64_t>(DEFAULT_HEAP_RING_SIZE);
    m.attr("MAILBOX_SIZE") = static_cast<uint64_t>(MAILBOX_SIZE);
    m.attr("MAILBOX_REQUEST_FRAMES") = static_cast<uint64_t>(MAILBOX_REQUEST_FRAMES);
    // Every run-state entry field's real offset, taken with offsetof rather than
    // recomputed. The Python child reads and writes these words in the parent's
    // address space, so a field it places differently is a silently misdirected
    // store in a live process — not something any compiler can catch.
    nb::dict entry_offsets;
    entry_offsets["state"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, state));
    entry_offsets["error"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, error));
    entry_offsets["accepted"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, accepted));
    entry_offsets["preparation_disposition"] =
        static_cast<uint64_t>(offsetof(MailboxRunEntry, preparation_disposition));
    entry_offsets["entry_generation"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, entry_generation));
    entry_offsets["frame_consumed_generation"] =
        static_cast<uint64_t>(offsetof(MailboxRunEntry, frame_consumed_generation));
    entry_offsets["protocol"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, protocol));
    entry_offsets["run_id"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, run_id));
    entry_offsets["slot_id"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, slot_id));
    entry_offsets["generation"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, generation));
    entry_offsets["dispatch_id"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, dispatch_id));
    entry_offsets["task_slot"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, task_slot));
    entry_offsets["group_index"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, group_index));
    entry_offsets["group_size"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, group_size));
    entry_offsets["error_text"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, error_text));
    entry_offsets["admissible_run_resource_sets"] =
        static_cast<uint64_t>(offsetof(MailboxRunEntry, admissible_run_resource_sets));
    entry_offsets["observation_requested"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, observation_requested));
    entry_offsets["calendar"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, calendar));
    entry_offsets["calendar_bytes"] = static_cast<uint64_t>(sizeof(CalendarPermit));
    entry_offsets["peer_cancel_requested"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, peer_cancel_requested));
    entry_offsets["prepare_ordered"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, prepare_ordered));
    entry_offsets["enqueue_before_success"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, enqueue_before_success));
    m.attr("MAILBOX_RUN_ENTRY_OFFSETS") = entry_offsets;
    nb::dict frame_offsets;
    frame_offsets["entry_index"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_ENTRY_INDEX);
    frame_offsets["entry_generation"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_ENTRY_GENERATION);
    frame_offsets["frame_generation"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_GENERATION);
    m.attr("MAILBOX_REQUEST_FRAME_OFFSETS") = frame_offsets;
    m.attr("MAILBOX_RUN_ENTRY_STRIDE") = static_cast<uint64_t>(MAILBOX_RUN_ENTRY_STRIDE);
    m.attr("MAILBOX_RUN_ENTRY_TABLE_OFFSET") = static_cast<uint64_t>(MAILBOX_RUN_ENTRY_TABLE_OFFSET);
    m.def(
        "mailbox_run_entry_count",
        [](uint64_t granted_sets) {
            return static_cast<uint64_t>(mailbox_run_entry_count(granted_sets));
        },
        nb::arg("granted_sets"),
        "Run-state entries one endpoint holds for this grant: one per run it may hold, plus the "
        "hand-offs in flight."
    );
    m.def(
        "mailbox_size",
        [](uint64_t granted_sets) {
            // `size_t` throughout, and bounded here by the same cap the
            // registration applies, read from the same place — so the facade
            // cannot size a region for a grant the registration will refuse.
            const uint64_t bytes = static_cast<uint64_t>(mailbox_size_for_grant(granted_sets));
            if (bytes == 0) {
                throw std::invalid_argument(
                    "mailbox_size: a run-resource grant of " + std::to_string(granted_sets) +
                    " is outside the admitted range [1, " + std::to_string(MAILBOX_MAX_GRANTED_SETS) + "]"
                );
            }
            return bytes;
        },
        nb::arg("granted_sets"),
        "Bytes one endpoint's mailbox occupies for this grant: one control frame, the request "
        "frames, and one run-state entry per run it may hold plus the hand-offs in flight. The "
        "facade that creates the shared-memory region sizes it through this, so both ends derive "
        "the size from the same place. A grant outside the admitted range is refused rather than "
        "sized."
    );
    m.attr("MAILBOX_FRAME_SIZE") = static_cast<int>(MAILBOX_FRAME_SIZE);
    m.attr("MAILBOX_OFF_ERROR_MSG") = static_cast<int>(MAILBOX_OFF_ERROR_MSG);
    m.attr("MAILBOX_ERROR_MSG_SIZE") = static_cast<int>(MAILBOX_ERROR_MSG_SIZE);
    m.attr("MAILBOX_ERROR_DEFERRED") = static_cast<int>(MAILBOX_ERROR_DEFERRED);
    // The MailboxState values as the C++ side defines them, keyed by
    // enumerator name. They are a cross-process wire contract: the word at
    // MAILBOX_OFF_STATE is written by a parent and read by its forked child,
    // so a Python constant that disagrees with this table is a protocol
    // mismatch between two live processes, not a compile error. simpler.worker
    // declares its own constants for use in hot paths and checks them against
    // this table at import.
    nb::dict mailbox_states;
    mailbox_states["IDLE"] = static_cast<int32_t>(MailboxState::IDLE);
    mailbox_states["TASK_READY"] = static_cast<int32_t>(MailboxState::TASK_READY);
    mailbox_states["TASK_DONE"] = static_cast<int32_t>(MailboxState::TASK_DONE);
    mailbox_states["SHUTDOWN"] = static_cast<int32_t>(MailboxState::SHUTDOWN);
    mailbox_states["CONTROL_REQUEST"] = static_cast<int32_t>(MailboxState::CONTROL_REQUEST);
    mailbox_states["CONTROL_DONE"] = static_cast<int32_t>(MailboxState::CONTROL_DONE);
    mailbox_states["INIT_READY"] = static_cast<int32_t>(MailboxState::INIT_READY);
    mailbox_states["INIT_FAILED"] = static_cast<int32_t>(MailboxState::INIT_FAILED);
    mailbox_states["FRAME_STAGED"] = static_cast<int32_t>(MailboxState::FRAME_STAGED);
    mailbox_states["TASK_LAUNCHED"] = static_cast<int32_t>(MailboxState::TASK_LAUNCHED);
    mailbox_states["TASK_ENDED"] = static_cast<int32_t>(MailboxState::TASK_ENDED);
    mailbox_states["CANCEL_STAGED"] = static_cast<int32_t>(MailboxState::CANCEL_STAGED);
    mailbox_states["TASK_FAILED"] = static_cast<int32_t>(MailboxState::TASK_FAILED);
    mailbox_states["ACTIVATE"] = static_cast<int32_t>(MailboxState::ACTIVATE);
    mailbox_states["PREPARE_READY"] = static_cast<int32_t>(MailboxState::PREPARE_READY);
    mailbox_states["ACTIVE_PREPARE_READY"] = static_cast<int32_t>(MailboxState::ACTIVE_PREPARE_READY);
    m.attr("MAILBOX_STATE_VALUES") = mailbox_states;
    nb::dict mailbox_dispositions;
    mailbox_dispositions["NONE"] = static_cast<int32_t>(MailboxPreparationDisposition::NONE);
    mailbox_dispositions["VALIDATED_ONLY"] = static_cast<int32_t>(MailboxPreparationDisposition::VALIDATED_ONLY);
    mailbox_dispositions["NATIVE_PREPARED"] = static_cast<int32_t>(MailboxPreparationDisposition::NATIVE_PREPARED);
    m.attr("MAILBOX_PREPARATION_DISPOSITION_VALUES") = mailbox_dispositions;
    // The teardown record's placement and size, so the Python producer and
    // consumer cannot drift from the C++ trailer layout.
    m.attr("MAILBOX_OFF_TEARDOWN_REPORT") = static_cast<int>(MAILBOX_OFF_TEARDOWN_REPORT);
    m.attr("SIMPLER_TEARDOWN_REPORT_BYTES") = static_cast<int>(SIMPLER_TEARDOWN_REPORT_BYTES);
    m.attr("TEARDOWN_REPORT_SCHEMA") = static_cast<int>(TEARDOWN_REPORT_SCHEMA);
    m.attr("MAILBOX_ARGS_CAPACITY") = static_cast<int>(MAILBOX_ARGS_CAPACITY);
    m.attr("MAILBOX_TASK_PROTOCOL_VERSION") = static_cast<uint32_t>(MAILBOX_TASK_PROTOCOL_VERSION);
    m.attr("MAX_RING_DEPTH") = static_cast<int32_t>(MAX_RING_DEPTH);
    m.attr("MAX_SCOPE_DEPTH") = static_cast<int32_t>(MAX_SCOPE_DEPTH);

    // Private mailbox acquire/release helpers — only for simpler.worker. The
    // underscore prefix keeps them out of the public surface; they do not
    // appear in task_interface.__all__.
    m.def(
        "_mailbox_load_i32",
        [](uint64_t addr) -> int32_t {
            return mailbox_load_i32(addr);
        },
        nb::arg("addr"), "Acquire-load a 32-bit mailbox word at `addr`."
    );
    m.def(
        "_mailbox_store_i32",
        [](uint64_t addr, int32_t value) {
            mailbox_store_i32(addr, value);
        },
        nb::arg("addr"), nb::arg("value"), "Release-store a 32-bit mailbox word at `addr`."
    );
    m.def(
        "_mailbox_load_u64",
        [](uint64_t addr) -> uint64_t {
            return mailbox_load_u64(addr);
        },
        nb::arg("addr"), "Acquire-load a 64-bit mailbox word at `addr`."
    );
    m.def(
        "_mailbox_store_u64",
        [](uint64_t addr, uint64_t value) {
            mailbox_store_u64(addr, value);
        },
        nb::arg("addr"), nb::arg("value"), "Release-store a 64-bit mailbox word at `addr`."
    );
    m.def(
        "_publish_staged_and_wait_activate",
        [](ChipRun &chip_run, uint64_t mailbox_addr, uint64_t state_addr, uint64_t shutdown_addr, uint64_t entry_addr,
           const std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>
               &expected_identity,
           bool direct_activate, uint32_t max_spin_us) -> int32_t {
            const auto
                [exp_protocol, exp_run_id, exp_slot_id, exp_gen, exp_dispatch_id, exp_task_slot, exp_group_idx,
                 exp_group_size] = expected_identity;
            int32_t outcome = 0;
            {
                nb::gil_scoped_release release;
                constexpr int32_t idle_state = static_cast<int32_t>(MailboxState::IDLE);
                constexpr int32_t staged_state = static_cast<int32_t>(MailboxState::FRAME_STAGED);
                constexpr int32_t activate_state = static_cast<int32_t>(MailboxState::ACTIVATE);
                const uint64_t state_offset = state_addr - mailbox_addr;
                const uint64_t entry_state_addr = entry_addr + offsetof(MailboxRunEntry, state);
                const uint64_t peer_cancel_addr = entry_addr + offsetof(MailboxRunEntry, peer_cancel_requested);

                mailbox_store_i32(entry_state_addr, staged_state);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(max_spin_us);
                uint32_t spins = 0;
                for (;;) {
                    const int32_t cur = mailbox_load_i32(entry_state_addr);
                    if (cur == activate_state) {
                        if (mailbox_load_i32(peer_cancel_addr) != 0) {
                            outcome = 1;
                            break;
                        }
                        const bool identity_ok =
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, protocol)) == exp_protocol &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, run_id)) == exp_run_id &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, slot_id)) == exp_slot_id &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, generation)) == exp_gen &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, dispatch_id)) == exp_dispatch_id &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, task_slot)) == exp_task_slot &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, group_index)) == exp_group_idx &&
                            mailbox_load_u64(entry_addr + offsetof(MailboxRunEntry, group_size)) == exp_group_size;
                        if (!identity_ok || !direct_activate) {
                            outcome = 1;
                            break;
                        }
                        chip_run.activate();
                        outcome = 2;
                        break;
                    }
                    if (cur != staged_state || mailbox_load_i32(peer_cancel_addr) != 0 ||
                        mailbox_load_i32(state_addr) != idle_state || mailbox_load_i32(shutdown_addr) != 0) {
                        break;
                    }
                    bool new_frame = false;
                    for (size_t f = 0; f < MAILBOX_REQUEST_FRAMES; ++f) {
                        const uint64_t req_state_addr =
                            mailbox_addr + (MAILBOX_FIRST_TASK_FRAME + f) * MAILBOX_FRAME_SIZE + state_offset;
                        if (mailbox_load_i32(req_state_addr) != idle_state) {
                            new_frame = true;
                            break;
                        }
                    }
                    if (new_frame) break;
                    if ((++spins & 63U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
                    mailbox_spin_pause();
                }
            }
            return outcome;
        },
        nb::arg("chip_run"), nb::arg("mailbox_addr"), nb::arg("state_addr"), nb::arg("shutdown_addr"),
        nb::arg("entry_addr"), nb::arg("expected_identity"), nb::arg("direct_activate"),
        nb::arg("max_spin_us") = 50000U,
        "Publish FRAME_STAGED and spin for ACTIVATE with the GIL released, activating directly in C++ when eligible."
    );
    m.def(
        "_mailbox_wait_i32",
        [](uint64_t addr, int32_t expected, double timeout_s) {
            nb::gil_scoped_release release;
            mpi_group_mailbox::wait_word(reinterpret_cast<int32_t *>(addr), expected, timeout_s);
        },
        nb::arg("addr"), nb::arg("expected"), nb::arg("timeout_s"),
        "Block (GIL released) until the mailbox word at `addr` differs from `expected`, a peer "
        "wakes the word, or `timeout_s` elapses. May return spuriously; callers re-check the word."
    );
    m.def(
        "_mailbox_wait_i32_result_for_test",
        [](uint64_t addr, int32_t expected, double timeout_s) {
            nb::gil_scoped_release release;
            switch (mpi_group_mailbox::wait_word(reinterpret_cast<int32_t *>(addr), expected, timeout_s)) {
            case mpi_group_mailbox::WaitWordResult::NO_WAIT:
                return std::string("no_wait");
            case mpi_group_mailbox::WaitWordResult::VALUE_MISMATCH:
                return std::string("value_mismatch");
            case mpi_group_mailbox::WaitWordResult::WOKEN:
                return std::string("woken");
            case mpi_group_mailbox::WaitWordResult::TIMED_OUT:
                return std::string("timed_out");
            case mpi_group_mailbox::WaitWordResult::INTERRUPTED:
                return std::string("interrupted");
            case mpi_group_mailbox::WaitWordResult::ERROR:
                return std::string("error");
            }
            return std::string("error");
        },
        nb::arg("addr"), nb::arg("expected"), nb::arg("timeout_s"),
        "Return why a mailbox-word wait ended, for deterministic timeout tests."
    );
    m.def(
        "_mpi_mailbox_layout",
        []() {
            using namespace mpi_group_mailbox;
            nb::dict layout;
            layout["MAGIC"] = nb::bytes(reinterpret_cast<const char *>(MAGIC), sizeof(MAGIC));
            layout["HEADER_BYTES"] = HEADER_BYTES;
            layout["PAYLOAD_BYTES"] = PAYLOAD_BYTES;
            layout["ERROR_BYTES"] = ERROR_BYTES;
            layout["REQUEST_OFFSET"] = REQUEST_OFFSET;
            layout["RESPONSE_OFFSET"] = RESPONSE_OFFSET;
            layout["ERROR_OFFSET"] = ERROR_OFFSET;
            layout["MAILBOX_BYTES"] = MAILBOX_BYTES;
            layout["OFF_MAGIC"] = OFF_MAGIC;
            layout["OFF_HEADER_BYTES"] = OFF_HEADER_BYTES;
            layout["OFF_MAILBOX_BYTES"] = OFF_MAILBOX_BYTES;
            layout["OFF_WORLD_SIZE"] = OFF_WORLD_SIZE;
            layout["OFF_GROUP_STATE"] = OFF_GROUP_STATE;
            layout["OFF_REQUEST_STATE"] = OFF_REQUEST_STATE;
            layout["OFF_SEQUENCE_ID"] = OFF_SEQUENCE_ID;
            layout["OFF_OPCODE"] = OFF_OPCODE;
            layout["OFF_TARGET"] = OFF_TARGET;
            layout["OFF_TARGET_RANK"] = OFF_TARGET_RANK;
            layout["OFF_REQUEST_COUNT"] = OFF_REQUEST_COUNT;
            layout["OFF_REQUEST_BYTES"] = OFF_REQUEST_BYTES;
            layout["OFF_RESPONSE_COUNT"] = OFF_RESPONSE_COUNT;
            layout["OFF_RESPONSE_BYTES"] = OFF_RESPONSE_BYTES;
            layout["OFF_ERROR_BYTES"] = OFF_ERROR_BYTES;
            layout["OFF_CANCEL_SEQUENCE"] = OFF_CANCEL_SEQUENCE;
            layout["OFF_FIRST_ERROR_BYTES"] = OFF_FIRST_ERROR_BYTES;
            layout["OFF_LAUNCHER_EXIT_STATUS"] = OFF_LAUNCHER_EXIT_STATUS;
            layout["OFF_LAUNCHER_EXITED"] = OFF_LAUNCHER_EXITED;
            layout["RESERVED_OFFSET"] = RESERVED_OFFSET;
            layout["GROUP_STATE_INITIALIZING"] = static_cast<int32_t>(GroupState::INITIALIZING);
            layout["GROUP_STATE_READY"] = static_cast<int32_t>(GroupState::READY);
            layout["GROUP_STATE_TERMINAL"] = static_cast<int32_t>(GroupState::TERMINAL);
            layout["GROUP_STATE_CLOSED"] = static_cast<int32_t>(GroupState::CLOSED);
            layout["REQUEST_STATE_IDLE"] = static_cast<int32_t>(RequestState::IDLE);
            layout["REQUEST_STATE_REQUEST_READY"] = static_cast<int32_t>(RequestState::REQUEST_READY);
            layout["REQUEST_STATE_TASK_ACCEPTED"] = static_cast<int32_t>(RequestState::TASK_ACCEPTED);
            layout["REQUEST_STATE_TASK_DONE"] = static_cast<int32_t>(RequestState::TASK_DONE);
            layout["REQUEST_STATE_TASK_FAILED"] = static_cast<int32_t>(RequestState::TASK_FAILED);
            layout["REQUEST_STATE_SHUTDOWN_READY"] = static_cast<int32_t>(RequestState::SHUTDOWN_READY);
            layout["REQUEST_STATE_SHUTDOWN_DONE"] = static_cast<int32_t>(RequestState::SHUTDOWN_DONE);
            layout["OPCODE_TASK"] = static_cast<uint32_t>(Opcode::TASK);
            layout["OPCODE_CONTROL"] = static_cast<uint32_t>(Opcode::CONTROL);
            layout["OPCODE_PING"] = static_cast<uint32_t>(Opcode::PING);
            layout["OPCODE_SHUTDOWN"] = static_cast<uint32_t>(Opcode::SHUTDOWN);
            layout["TARGET_GROUP"] = static_cast<uint32_t>(Target::GROUP);
            layout["TARGET_RANK"] = static_cast<uint32_t>(Target::RANK);
            layout["TARGET_PER_RANK"] = static_cast<uint32_t>(Target::PER_RANK);
            return layout;
        },
        "The MPI group mailbox wire layout as declared by mpi_group_mailbox.h, keyed by constant "
        "name. Backs the Python/C++ layout-agreement test."
    );
    m.def(
        "_read_control_copy_request",
        [](uint64_t frame_addr) {
            ControlCopyRequest request = read_control_copy_request(reinterpret_cast<const char *>(frame_addr));
            return nb::make_tuple(
                request.dst, request.src, request.span.nbytes, request.span.dst_offset, request.span.src_offset
            );
        },
        nb::arg("frame_addr"),
        "Decode the CTRL_COPY_TO / CTRL_COPY_FROM payload on the control frame at `frame_addr` into "
        "`(dst_descriptor, src_descriptor, nbytes, dst_offset, src_offset)`. Both descriptors are "
        "validated on the way out, and each offset+length is bounded against the backing it arrived with."
    );
}
