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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <nanobind/nanobind.h>

#include "chip_worker.h"
#include "mailbox_layout.h"

namespace nb = nanobind;

inline nb::object mailbox_identity_dict(const MailboxEndpointIdentity &identity) {
    if (identity.magic == 0) return nb::none();
    nb::dict out;
    out["magic"] = identity.magic;
    out["kind"] = identity.kind;
    out["op"] = identity.op;
    out["device_id"] = identity.device_id;
    out["provider_resource_id"] = identity.provider_resource_id;
    return out;
}

inline void bind_chip_communication(nb::class_<ChipWorker> &worker) {
    worker
        .def(
            "_take_endpoint_failure_identity",
            [](ChipWorker &self, uint64_t run_id, uint64_t slot_id, uint64_t generation,
               uint64_t dispatch_id) -> nb::object {
                const EndpointFailureIdentity identity =
                    self.take_run_endpoint_failure(run_id, slot_id, generation, dispatch_id);
                if (!endpoint_failure_identity_trusted(identity)) return nb::none();
                nb::dict out;
                out["magic"] = identity.magic;
                out["kind"] = identity.kind;
                out["op"] = identity.op;
                out["provider_resource_id"] = identity.provider_resource_id;
                return out;
            },
            nb::arg("run_id"), nb::arg("slot_id"), nb::arg("generation"), nb::arg("dispatch_id"),
            "Take this run's endpoint identity, or None when it published none. A second call returns None."
        )
        .def_prop_ro("_host_ddr_mapping_supported", &ChipWorker::host_ddr_mapping_supported)
        .def(
            "_register_program_input_pool", &ChipWorker::register_program_input_pool,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("_map_host_ddr", &ChipWorker::map_host_ddr, nb::call_guard<nb::gil_scoped_release>())
        .def("_unmap_host_ddr", &ChipWorker::unmap_host_ddr, nb::call_guard<nb::gil_scoped_release>())
        .def("_quiesce_host_uses", &ChipWorker::quiesce_host_uses, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro(
            "supports_joined_native_launch", &ChipWorker::supports_joined_native_launch,
            "Whether this worker may order one run's native submission behind another's right now. "
            "Both a runtime capability and a moment-to-moment fact about the device streams."
        )
        .def(
            "set_exported_device_regions_live", &ChipWorker::set_exported_device_regions_live, nb::arg("live"),
            nb::arg("all_host_retained") = false,
            "Declare whether this worker's host side still owns exported device regions. While it "
            "does, no run is ordered behind another: those regions are released before the child's "
            "device reset."
        );
}

inline void bind_mailbox_entries(nb::module_ &m) {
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
    entry_offsets["peer_cancel_requested"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, peer_cancel_requested));
    entry_offsets["prepare_ordered"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, prepare_ordered));
    entry_offsets["enqueue_before_success"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, enqueue_before_success));
    entry_offsets["input_pack_offset"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, input_pack_offset));
    entry_offsets["endpoint_identity_magic"] =
        static_cast<uint64_t>(offsetof(MailboxRunEntry, endpoint_identity_magic));
    entry_offsets["endpoint_kind"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, endpoint_kind));
    entry_offsets["endpoint_op"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, endpoint_op));
    entry_offsets["endpoint_device_id"] = static_cast<uint64_t>(offsetof(MailboxRunEntry, endpoint_device_id));
    entry_offsets["endpoint_provider_resource_id"] =
        static_cast<uint64_t>(offsetof(MailboxRunEntry, endpoint_provider_resource_id));
    m.attr("MAILBOX_RUN_ENTRY_OFFSETS") = entry_offsets;
    nb::dict frame_offsets;
    frame_offsets["entry_index"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_ENTRY_INDEX);
    frame_offsets["entry_generation"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_ENTRY_GENERATION);
    frame_offsets["frame_generation"] = static_cast<int64_t>(MAILBOX_OFF_FRAME_GENERATION);
    m.attr("MAILBOX_REQUEST_FRAME_OFFSETS") = frame_offsets;
    m.attr("MAILBOX_RUN_ENTRY_STRIDE") = static_cast<uint64_t>(MAILBOX_RUN_ENTRY_STRIDE);
    m.attr("MAILBOX_RUN_ENTRY_TABLE_OFFSET") = static_cast<uint64_t>(MAILBOX_RUN_ENTRY_TABLE_OFFSET);
}

inline void bind_mailbox_reports(nb::module_ &m) {
    // The teardown record's placement and size, so the Python producer and
    // consumer cannot drift from the C++ trailer layout.
    m.attr("MAILBOX_OFF_TEARDOWN_REPORT") = static_cast<int>(MAILBOX_OFF_TEARDOWN_REPORT);
    m.attr("SIMPLER_TEARDOWN_REPORT_BYTES") = static_cast<int>(SIMPLER_TEARDOWN_REPORT_BYTES);
    m.attr("TEARDOWN_REPORT_SCHEMA") = static_cast<int>(TEARDOWN_REPORT_SCHEMA);
    m.attr("MAILBOX_ARGS_CAPACITY") = static_cast<int>(MAILBOX_ARGS_CAPACITY);
    m.attr("MAILBOX_OFF_SWEEP_REPORT") = static_cast<int>(MAILBOX_OFF_SWEEP_REPORT);
    m.attr("MAILBOX_SWEEP_REPORT_BYTES") = static_cast<int>(MAILBOX_SWEEP_REPORT_BYTES);
    m.attr("MAILBOX_SWEEP_REPORT_CAPACITY") = static_cast<int>(MAILBOX_SWEEP_REPORT_CAPACITY);
    m.attr("SWEEP_REPORT_MAGIC") = static_cast<int>(SWEEP_REPORT_MAGIC);
    m.attr("SWEEP_REPORT_SCHEMA") = static_cast<int>(SWEEP_REPORT_SCHEMA);
    m.attr("SWEEP_PART_NOT_RUN") = static_cast<int>(SWEEP_PART_NOT_RUN);
    m.attr("SWEEP_PART_RELEASED") = static_cast<int>(SWEEP_PART_RELEASED);
    m.attr("SWEEP_PART_FAILED") = static_cast<int>(SWEEP_PART_FAILED);
    m.attr("_ENDPOINT_FAILURE_IDENTITY_MAGIC") = kEndpointFailureIdentityMagic;
    m.def(
        "_decode_mailbox_endpoint_identity",
        [](nb::bytes raw) {
            if (raw.size() < sizeof(MailboxRunEntry)) {
                throw std::invalid_argument("mailbox run entry is short");
            }
            MailboxRunEntry entry{};
            std::copy_n(raw.c_str(), sizeof(entry), reinterpret_cast<char *>(&entry));
            return mailbox_identity_dict(read_mailbox_endpoint_identity(entry));
        },
        nb::arg("entry")
    );
}
