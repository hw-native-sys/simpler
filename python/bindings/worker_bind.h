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
 * Python registers the MPI routes for child workers before initialization.
 */

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ring.h"
#include "mpi_direct_transport.h"
#include "orchestrator.h"
#include "types.h"
#include "worker.h"
#include "worker_manager.h"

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
    case static_cast<int>(RemoteAddressSpace::REMOTE_HOST):
        return RemoteAddressSpace::REMOTE_HOST;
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

    for (nb::handle item : nb::borrow<nb::iterable>(obj.attr("domain_contexts"))) {
        nb::tuple ref = nb::cast<nb::tuple>(item);
        if (ref.size() != 5) throw std::invalid_argument("invalid remote domain context reference");
        sidecar.domain_contexts.push_back(
            {nb::cast<uint32_t>(ref[0]), nb::cast<uint64_t>(ref[1]), nb::cast<uint64_t>(ref[2]),
             nb::cast<uint64_t>(ref[3]), nb::cast<uint32_t>(ref[4])}
        );
    }
    nb::object tensors_obj = obj.attr("tensors");
    for (nb::handle item : nb::borrow<nb::iterable>(tensors_obj)) {
        sidecar.tensors.push_back(parse_remote_tensor_sidecar(item));
    }
    sidecar.inline_payload = bytes_to_u8_vector(obj.attr("inline_payload"), "remote sidecar inline_payload");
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
inline void bind_worker(nb::module_ &m) {
    m.attr("_REMOTE_PROTOCOL_VERSION") = remote_l3::PROTOCOL_VERSION;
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
            nb::arg("session_id"), nb::arg("comm_profile")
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
        .def_prop_ro("pending_frame_bytes", &MpiDirectTransportHub::pending_frame_bytes)
        .def_prop_ro("terminal", &MpiDirectTransportHub::terminal)
        .def_prop_ro("all_routes_shutdown", &MpiDirectTransportHub::all_routes_shutdown)
        .def_prop_ro("terminal_error", &MpiDirectTransportHub::terminal_error);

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

    // --- Orchestrator (DAG builder, exposed via Worker.get_orchestrator()) ---
    // Bound as `_Orchestrator` because the Python user-facing `Orchestrator`
    // wrapper (simpler.orchestrator.Orchestrator) holds a borrowed reference
    // to this C++ type.
    nb::class_<Orchestrator>(m, "_Orchestrator")
        .def(
            "submit_next_level",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const TaskArgs &args, const CallConfig &config, int32_t worker_id,
               const std::vector<int32_t> &eligible_worker_ids, nb::object remote_sidecar) -> TaskHandle {
                return self.submit_next_level(
                    make_callable_identity(digest, kind, target_namespace), args, config, worker_id,
                    eligible_worker_ids, parse_remote_task_args_sidecar(remote_sidecar)
                );
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args"), nb::arg("config"),
            nb::arg("worker"), nb::arg("eligible_worker_ids") = std::vector<int32_t>{},
            nb::arg("remote_sidecar") = nb::none(),
            "Submit a NEXT_LEVEL task by registered callable digest. "
            "worker= selects the exact stable NEXT_LEVEL worker id."
        )
        .def(
            "submit_next_level_group",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const std::vector<TaskArgs> &args_list, const CallConfig &config, const std::vector<int32_t> &worker_ids,
               const std::vector<std::vector<int32_t>> &eligible_worker_ids, nb::object remote_sidecars) -> TaskHandle {
                return self.submit_next_level_group(
                    make_callable_identity(digest, kind, target_namespace), args_list, config, worker_ids,
                    eligible_worker_ids, parse_remote_task_args_sidecars(remote_sidecars)
                );
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args_list"), nb::arg("config"),
            nb::arg("workers"), nb::arg("eligible_worker_ids") = std::vector<std::vector<int32_t>>{},
            nb::arg("remote_sidecars") = nb::none(),
            "Submit a group of NEXT_LEVEL tasks by registered callable digest. "
            "workers= selects one exact stable NEXT_LEVEL worker id per member."
        )
        .def(
            "submit_sub",
            [](Orchestrator &self, nb::bytes digest, const std::string &kind, const std::string &target_namespace,
               const TaskArgs &args) {
                self.submit_sub(make_callable_identity(digest, kind, target_namespace), args);
            },
            nb::arg("digest"), nb::arg("kind"), nb::arg("target_namespace"), nb::arg("args"),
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
                // holding it would stop the Python transport from advancing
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
            "Managed HeapRing intermediate (named shared storage for same-host ranks) registered under the "
            "identity's canonical hash; returns its heap VA. A named ring slice carries the "
            "allocation identity for dependency tracking (the alloc->Tensor "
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
        .def("_begin_run", &Orchestrator::begin_run, nb::call_guard<nb::gil_scoped_release>())
        .def("_close_run_submission", &Orchestrator::close_run_submission, nb::arg("run_id"))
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
        .def(
            "_current_run_failed_for_test", &Orchestrator::current_building_run_failed_for_test,
            "Report whether an asynchronous failure has reached the run whose graph is still being built."
        )
        .def(
            "_begin_run_waiter_count_for_test", &Orchestrator::begin_run_waiter_count_for_test,
            "Return the number of begin_run calls currently waiting for a pipeline slot."
        )
        .def("_release_run", &Orchestrator::release_run, nb::arg("run_id"));

    // --- Worker ---
    // Bound as `_Worker` because the Python user-facing `Worker` factory
    // (simpler.worker.Worker) wraps this C++ class.
    nb::enum_<MpiTaskPhase>(m, "_MpiTaskPhase")
        .value("PENDING", MpiTaskPhase::Pending)
        .value("LAUNCHED", MpiTaskPhase::Launched)
        .value("ENDED", MpiTaskPhase::Ended)
        .value("COMPLETED", MpiTaskPhase::Completed)
        .value("FAILED", MpiTaskPhase::Failed);
    nb::class_<MpiTaskReceipt>(m, "_MpiTaskReceipt")
        .def_ro("sequence", &MpiTaskReceipt::sequence)
        .def_ro("parent_run", &MpiTaskReceipt::parent_run)
        .def_ro("slot", &MpiTaskReceipt::slot)
        .def_ro("generation", &MpiTaskReceipt::generation)
        .def_ro("leaf_dispatch", &MpiTaskReceipt::leaf_dispatch)
        .def_ro("phase", &MpiTaskReceipt::phase)
        .def_ro("activation_sent", &MpiTaskReceipt::activation_sent)
        .def_ro("group_size", &MpiTaskReceipt::group_size)
        .def_prop_ro(
            "preparation",
            [](const MpiTaskReceipt &r) {
                return static_cast<int32_t>(r.preparation);
            }
        )
        .def_ro("accepted", &MpiTaskReceipt::accepted)
        .def_ro("capacity", &MpiTaskReceipt::capacity)
        .def_prop_ro(
            "task_slot",
            [](const MpiTaskReceipt &r) {
                return r.dispatch.task_slot;
            }
        )
        .def_prop_ro("group_index", [](const MpiTaskReceipt &r) {
            return r.dispatch.group_index;
        });

    nb::class_<Worker>(m, "_Worker")
        .def(
            "_chip_snapshot",
            [](Worker &worker, int32_t worker_id) {
                auto snapshot = worker.chip_snapshot(worker_id);
                return nb::make_tuple(snapshot.process_id, snapshot.tasks);
            }
        )
        .def(
            nb::init<int32_t, uint64_t, const std::vector<int> &, const std::vector<std::string> &>(), nb::arg("level"),
            nb::arg("heap_ring_size"), nb::arg("heap_fds"), nb::arg("heap_names") = std::vector<std::string>{}
        )
        .def("_shared_heap_fds", &Worker::shared_heap_fds)
        .def(
            nb::init<int32_t, uint64_t>(), nb::arg("level"), nb::arg("heap_ring_size") = DEFAULT_HEAP_RING_SIZE,
            "Create a Worker for the given hierarchy level (3=L3, 4=L4, …). "
            "`heap_ring_size` selects the per-ring MAP_SHARED heap mmap'd in the ctor "
            "(default 1 GiB; total VA = 4 × heap_ring_size)."
        )

        .def(
            "configure_pipeline_depth", &Worker::configure_pipeline_depth, nb::arg("depth"),
            nb::arg("pending_depth") = 0, nb::arg("launch_depth") = 1, nb::arg("initial_admission_depth") = 0,
            "Set run admission depth from the minimum direct-chip runtime capability before init. "
            "`pending_depth` bounds non-terminal logical runs instead, and 0 derives it from `depth`. "
            "`launch_depth` bounds how many runs may have their device work launched at once; 1 keeps a "
            "successor's work off the device until its predecessor is terminal."
        )
        .def(
            "add_mpi_sub_worker", &Worker::add_mpi_sub_worker, nb::arg("worker_id"), nb::arg("session_id"),
            nb::arg("hub"), nb::arg("startup_timeout_s"), nb::arg("runtime_timeout_s"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "remote_register_sub",
            [](Worker &self, int32_t worker_id, nb::object digest, nb::bytes blob) {
                const std::string identity = bytes_from_digest_arg(digest);
                std::vector<uint8_t> payload(identity.begin(), identity.end());
                const auto *data = reinterpret_cast<const uint8_t *>(blob.c_str());
                payload.insert(payload.end(), data, data + blob.size());
                nb::gil_scoped_release release;
                self.control_sub(worker_id, remote_l3::ControlName::REGISTER_SUB_CALLABLE, payload);
            },
            nb::arg("worker_id"), nb::arg("digest"), nb::arg("blob")
        )
        .def(
            "remote_unregister_sub",
            [](Worker &self, int32_t worker_id, nb::object digest) {
                const std::string identity = bytes_from_digest_arg(digest);
                std::vector<uint8_t> payload(identity.begin(), identity.end());
                nb::gil_scoped_release release;
                self.control_sub(worker_id, remote_l3::ControlName::UNREGISTER_SUB_CALLABLE, payload);
            },
            nb::arg("worker_id"), nb::arg("digest")
        )
        .def(
            "add_remote_l3_mpi",
            [](Worker &self, int32_t worker_id, uint64_t session_id, const std::string &transport_name,
               const std::shared_ptr<MpiDirectTransportHub> &hub, double attach_timeout_s, double runtime_timeout_s,
               int32_t remote_worker_level) {
                remote_l3::HelloPayload hello;
                {
                    nb::gil_scoped_release release;
                    hello = self.add_remote_l3_mpi(
                        worker_id, session_id, transport_name, hub, attach_timeout_s, runtime_timeout_s,
                        remote_worker_level
                    );
                }
                return nb::make_tuple(hello.feature_flags, hello.pipeline_depth, hello.resource_sets);
            },
            nb::arg("worker_id"), nb::arg("session_id"), nb::arg("transport_name"), nb::arg("hub"),
            nb::arg("attach_timeout_s") = 30.0, nb::arg("runtime_timeout_s") = 30.0, nb::arg("remote_worker_level") = 3,
            "Register a directed MPI-backed L2 or L3 endpoint after HELLO READY."
        )

        // Python lifecycle admission and init-owner affinity are enforced by
        // Worker before native init/close. Both release the GIL: close may wait
        // for outbound credit supplied by a Python transport progress thread.
        .def("init", &Worker::init, nb::call_guard<nb::gil_scoped_release>(), "Start the Scheduler thread.")
        .def("close", &Worker::close, nb::call_guard<nb::gil_scoped_release>(), "Stop the Scheduler thread.")

        .def(
            "get_orchestrator", &Worker::get_orchestrator, nb::rv_policy::reference_internal,
            "Return the Orchestrator handle (lifetime tied to this Worker)."
        )

        // Directed MPI controls wait for rank acknowledgements without holding the GIL.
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
            "remote_resource_control",
            [](Worker &self, int worker_id, uint32_t control_name, nb::bytes command) {
                std::vector<uint8_t> command_bytes(
                    reinterpret_cast<const uint8_t *>(command.c_str()),
                    reinterpret_cast<const uint8_t *>(command.c_str()) + command.size()
                );
                std::vector<uint8_t> result;
                {
                    nb::gil_scoped_release release;
                    result = self.remote_resource_control(
                        worker_id, static_cast<remote_l3::ControlName>(control_name), command_bytes
                    );
                }
                return nb::bytes(reinterpret_cast<const char *>(result.data()), result.size());
            },
            nb::arg("worker_id"), nb::arg("control_name"), nb::arg("command"),
            "Send one Global CommDomain control to a remote L3 endpoint. The worker id selects the executor."
        );

    m.attr("DEFAULT_HEAP_RING_SIZE") = static_cast<uint64_t>(DEFAULT_HEAP_RING_SIZE);
    m.attr("SIMPLER_TEARDOWN_REPORT_BYTES") = static_cast<int>(SIMPLER_TEARDOWN_REPORT_BYTES);
    m.attr("TEARDOWN_REPORT_SCHEMA") = static_cast<int>(TEARDOWN_REPORT_SCHEMA);
    m.attr("MAX_RING_DEPTH") = static_cast<int32_t>(MAX_RING_DEPTH);
    m.attr("MAX_SCOPE_DEPTH") = static_cast<int32_t>(MAX_SCOPE_DEPTH);
}
