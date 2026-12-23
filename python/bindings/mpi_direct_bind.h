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

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <stdexcept>
#include <vector>

#include "mpi_direct_transport.h"

namespace nb = nanobind;

inline nb::bytes
mpi_direct_region_exchange(MpiDirectTransportHub &self, int32_t worker_id, nb::bytes request, double timeout_s) {
    const auto *begin = reinterpret_cast<const uint8_t *>(request.c_str());
    std::vector<uint8_t> payload(begin, begin + request.size());
    auto result = [&] {
        nb::gil_scoped_release release;
        return self.region_exchange(worker_id, payload, timeout_s);
    }();
    return nb::bytes(result.data(), result.size());
}

inline nb::object mpi_direct_poll_outbound(MpiDirectTransportHub &self, double timeout_s) {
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
}

inline void mpi_direct_deliver(MpiDirectTransportHub &self, int32_t source_rank, int32_t raw_tag, nb::bytes frame) {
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
}

inline void bind_mpi_direct_hub(nb::module_ &m) {
    nb::enum_<MpiDirectTag>(m, "_MpiDirectTag")
        .value("COMMAND_REQUEST", MpiDirectTag::COMMAND_REQUEST)
        .value("COMMAND_REPLY", MpiDirectTag::COMMAND_REPLY)
        .value("HEALTH", MpiDirectTag::HEALTH)
        .value("LIFECYCLE", MpiDirectTag::LIFECYCLE);

    nb::class_<MpiDirectTransportHub> hub(m, "_MpiDirectTransportHub");
    hub.def(nb::init<size_t>(), nb::arg("max_pending_frame_bytes"))
        .def(
            "register_route", &MpiDirectTransportHub::register_route, nb::arg("worker_id"), nb::arg("mpi_rank"),
            nb::arg("session_id"), nb::arg("comm_profile"), nb::arg("staging_limit") = 0
        )
        .def(
            "region_exchange", &mpi_direct_region_exchange, nb::arg("worker_id"), nb::arg("request"),
            nb::arg("timeout_s")
        )
        .def("poll_outbound", &mpi_direct_poll_outbound, nb::arg("timeout_s") = 0.0)
        .def(
            "complete_outbound", &MpiDirectTransportHub::complete_outbound, nb::arg("ticket"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("deliver", &mpi_direct_deliver, nb::arg("source_rank"), nb::arg("tag"), nb::arg("frame"));
    hub.def("fail", &MpiDirectTransportHub::fail, nb::arg("message"))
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
}
