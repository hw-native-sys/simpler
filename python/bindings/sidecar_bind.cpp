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

#include <nanobind/nanobind.h>

#include <string_view>
#include <vector>

#include "host/sidecar_cpu_device.h"
#include "host/sidecar_host.h"

namespace nb = nanobind;

void bind_sidecar(nb::module_ &m) {
    using namespace simpler;

    nb::enum_<SidecarResult>(m, "SidecarResult")
        .value("READY", SidecarResult::READY)
        .value("PENDING", SidecarResult::PENDING)
        .value("BUSY", SidecarResult::BUSY)
        .value("FAILED", SidecarResult::FAILED)
        .value("CANCELLED", SidecarResult::CANCELLED)
        .value("TIMEOUT", SidecarResult::TIMEOUT)
        .value("INVALID", SidecarResult::INVALID);

    nb::class_<SidecarTicket>(m, "SidecarTicket")
        .def_ro("epoch", &SidecarTicket::epoch)
        .def_ro("sequence", &SidecarTicket::sequence);

    nb::class_<SidecarHost>(m, "_SidecarHost")
        .def(
            "__init__",
            [](SidecarHost *self, uintptr_t address, size_t bytes, uint32_t request_capacity,
               uint32_t response_capacity) {
                new (self) SidecarHost(reinterpret_cast<void *>(address), bytes, request_capacity, response_capacity);
            }
        )
        .def_static("storage_bytes", &SidecarHost::storage_bytes)
        .def_prop_ro("epoch", &SidecarHost::epoch)
        .def(
            "sidecar_take",
            [](SidecarHost &self, uint64_t timeout_ns) {
                SidecarRequest request;
                SidecarResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.sidecar_take(request, timeout_ns);
                }
                if (result != SidecarResult::READY) return nb::make_tuple(result, nb::none());
                return nb::make_tuple(
                    result,
                    nb::make_tuple(
                        request.ticket, request.opcode, nb::bytes(request.payload.data(), request.payload.size())
                    )
                );
            }
        )
        .def(
            "sidecar_reply",
            [](SidecarHost &self, SidecarTicket ticket, int32_t status, nb::bytes payload) {
                return self.sidecar_reply(ticket, status, std::string_view{payload.c_str(), payload.size()});
            }
        )
        .def("sidecar_consumed", &SidecarHost::sidecar_consumed)
        .def("sidecar_cancel", &SidecarHost::sidecar_cancel)
        .def("sidecar_close", &SidecarHost::sidecar_close);

    nb::class_<CpuSidecarDevice>(m, "_SidecarCpuDevice")
        .def(
            "__init__",
            [](CpuSidecarDevice *self, uintptr_t address) {
                new (self) CpuSidecarDevice(CpuSidecarMemory{reinterpret_cast<uint64_t *>(address)});
            }
        )
        .def("sidecar_open", &CpuSidecarDevice::sidecar_open)
        .def(
            "sidecar_submit",
            [](CpuSidecarDevice &self, uint32_t opcode, nb::bytes payload) {
                SidecarTicket ticket{};
                auto result = self.sidecar_submit(
                    opcode, reinterpret_cast<const uint8_t *>(payload.c_str()), payload.size(), ticket
                );
                return nb::make_tuple(result, ticket);
            }
        )
        .def(
            "sidecar_wait",
            [](CpuSidecarDevice &self, SidecarTicket ticket, uint32_t capacity, uint64_t timeout_ns) {
                std::vector<uint8_t> payload(capacity);
                uint32_t size{};
                int32_t status{};
                SidecarResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.sidecar_wait(ticket, payload.data(), capacity, size, status, timeout_ns);
                }
                if (result != SidecarResult::READY && result != SidecarResult::FAILED)
                    return nb::make_tuple(result, 0, nb::bytes("", 0));
                const auto *data = size ? reinterpret_cast<const char *>(payload.data()) : "";
                return nb::make_tuple(result, status, nb::bytes(data, size));
            }
        )
        .def("sidecar_consume", &CpuSidecarDevice::sidecar_consume);
}
