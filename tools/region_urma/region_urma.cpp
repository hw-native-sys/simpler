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
#include "region_urma.h"
#include <ub/umdk/urma/urma_api.h>

#include <arpa/inet.h>
#include <sys/random.h>

#include <algorithm>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <string_view>
#include <cstdlib>
#include <string>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <type_traits>

namespace {
using Clock = std::chrono::steady_clock;
// One Region chunk plus the largest protocol prefix.
constexpr uint32_t FRAME_OVERHEAD = 64;
constexpr uint32_t MAX_FRAME = (1u << 20) + FRAME_OVERHEAD;
constexpr uint32_t MTU = 4096;
struct Header {
    uint32_t seq, offset, length;
};
static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
constexpr uint32_t DATA = MTU - sizeof(Header);
constexpr uint32_t DEPTH = 512;
constexpr uint32_t PAGE_ALIGNMENT = 1u << 16;
constexpr uint32_t PRIORITY = 2;
constexpr uint32_t RNR_RETRY = 6;
constexpr uint32_t ERROR_TIMEOUT = 14;
constexpr uint32_t SLOT_BYTES = MTU * DEPTH;
constexpr size_t BUFFER_BYTES = 2 * SLOT_BYTES;  // Disjoint send and receive rings.
constexpr size_t ERROR_BYTES = 256;
constexpr size_t EID_BYTES = 16;
constexpr size_t IDENTITY_BYTES = EID_BYTES + 3 * sizeof(uint32_t);
static_assert(DATA * DEPTH >= MAX_FRAME && BUFFER_BYTES % PAGE_ALIGNMENT == 0);
std::mutex init_mutex;
unsigned users = 0;
bool owns_runtime = false;
thread_local char error[ERROR_BYTES]{};

void acquire() {
    std::lock_guard<std::mutex> lock(init_mutex);
    if (!users) {
        // ACL can own the process-wide runtime before the first Region opens.
        const auto status = urma_init(nullptr);
        if (status != URMA_SUCCESS && status != URMA_EEXIST) {
            throw std::runtime_error("urma_init failed: " + std::to_string(status));
        }
        owns_runtime = status == URMA_SUCCESS;
    }
    ++users;
}

template <typename F>
const char *handle(F f) {
    try {
        f();
        return nullptr;
    } catch (const std::exception &e) {
        const std::string_view reason(e.what());
        const auto count = reason.copy(error, sizeof(error) - 1);
        error[count] = '\0';
        return error;
    }
}
template <typename T>
T *checked(T *p, const char *name) {
    if (!p) {
        throw std::system_error(errno ? errno : EIO, std::generic_category(), name);
    }
    return p;
}

struct Identity {
    unsigned char eid[EID_BYTES];
    uint32_t uasid, id, token;
};
static_assert(std::is_trivially_copyable_v<Identity> && std::is_standard_layout_v<Identity>);
static_assert(sizeof(Identity) == IDENTITY_BYTES && sizeof(urma_eid_t) == EID_BYTES);
struct Endpoint {
    urma_context_t *ctx = nullptr;
    urma_jfc_t *txcq = nullptr, *rxcq = nullptr;
    urma_jfs_t *tx = nullptr;
    urma_jfr_t *rx = nullptr;
    urma_target_seg_t *segment = nullptr;
    urma_target_jetty_t *target = nullptr;
    unsigned char *buf = nullptr;
    bool active = false, failed = false;
    uint32_t send_seq = 0, recv_seq = 0;
    uint64_t posted = 0, received = 0, sent = 0;
    uintptr_t slot(uint64_t i, bool input) {
        return reinterpret_cast<uintptr_t>(buf + (input ? SLOT_BYTES : 0) + i % DEPTH * MTU);
    }

    const char *close() {
        if (target && urma_unimport_jfr(target) != URMA_SUCCESS) {
            return "urma_unimport_jfr failed";
        }
        target = nullptr;
        if (tx && urma_delete_jfs(tx) != URMA_SUCCESS) {
            return "urma_delete_jfs failed";
        }
        tx = nullptr;
        if (rx && urma_delete_jfr(rx) != URMA_SUCCESS) {
            return "urma_delete_jfr failed";
        }
        rx = nullptr;
        if (segment && urma_unregister_seg(segment) != URMA_SUCCESS) {
            return "urma_unregister_seg failed";
        }
        segment = nullptr;
        std::free(buf);
        buf = nullptr;
        if (txcq && urma_delete_jfc(txcq) != URMA_SUCCESS) {
            return "urma_delete_jfc(tx) failed";
        }
        txcq = nullptr;
        if (rxcq && urma_delete_jfc(rxcq) != URMA_SUCCESS) {
            return "urma_delete_jfc(rx) failed";
        }
        rxcq = nullptr;
        if (ctx && urma_delete_context(ctx) != URMA_SUCCESS) {
            return "urma_delete_context failed";
        }
        ctx = nullptr;
        if (active) {
            std::lock_guard<std::mutex> lock(init_mutex);
            if (users == 1 && owns_runtime && urma_uninit() != URMA_SUCCESS) {
                return "urma_uninit failed";
            }
            --users;
            active = false;
        }
        return nullptr;
    }

    void post() {
        auto addr = slot(posted, true);
        ++posted;
        if (urma_recv(rx, segment, addr, MTU, posted) != URMA_SUCCESS) {
            throw std::runtime_error("urma_recv failed");
        }
    }
    void setup(const char *device, uint32_t index) {
        acquire();
        active = true;
        auto *dev = checked(urma_get_device_by_name(const_cast<char *>(device)), "urma_get_device_by_name");
        if (dev->type != URMA_TRANSPORT_UB) {
            throw std::runtime_error("expected hardware UB");
        }
        ctx = checked(urma_create_context(dev, index), "urma_create_context");
        urma_jfc_cfg_t cq{};
        cq.depth = DEPTH;
        txcq = checked(urma_create_jfc(ctx, &cq), "urma_create_jfc(tx)");
        rxcq = checked(urma_create_jfc(ctx, &cq), "urma_create_jfc(rx)");
        urma_jfs_cfg_t s{};
        s.depth = DEPTH;
        s.trans_mode = URMA_TM_RM;
        s.max_sge = 1;
        s.priority = PRIORITY;
        s.max_rsge = 1;
        s.rnr_retry = RNR_RETRY;
        s.err_timeout = ERROR_TIMEOUT;
        s.jfc = txcq;
        tx = checked(urma_create_jfs(ctx, &s), "urma_create_jfs");
    }

    Identity open(const char *device, uint32_t index) {
        setup(device, index);
        urma_jfr_cfg_t r{};
        r.depth = DEPTH;
        r.trans_mode = URMA_TM_RM;
        r.max_sge = 1;
        r.jfc = rxcq;
        r.flag.bs.token_policy = URMA_TOKEN_PLAIN_TEXT;
        if (getrandom(&r.token_value.token, sizeof(r.token_value.token), 0) != sizeof(r.token_value.token)) {
            throw std::runtime_error("token unavailable");
        }
        rx = checked(urma_create_jfr(ctx, &r), "urma_create_jfr");
        buf = checked(static_cast<unsigned char *>(std::aligned_alloc(PAGE_ALIGNMENT, BUFFER_BYTES)), "alloc");
        urma_seg_cfg_t mem{};
        mem.va = reinterpret_cast<uintptr_t>(buf);
        mem.len = BUFFER_BYTES;
        mem.flag.bs.access = URMA_ACCESS_LOCAL_ONLY;
        segment = checked(urma_register_seg(ctx, &mem), "urma_register_seg");
        for (uint32_t i = 0; i < DEPTH; ++i) {
            post();
        }
        Identity me{};
        std::copy_n(reinterpret_cast<const unsigned char *>(&rx->jfr_id.eid), EID_BYTES, me.eid);
        me.id = htonl(rx->jfr_id.id);
        me.uasid = htonl(rx->jfr_id.uasid);
        me.token = htonl(r.token_value.token);
        return me;
    }

    void connect(const Identity &peer) {
        urma_rjfr_t j{};
        std::copy_n(peer.eid, EID_BYTES, reinterpret_cast<unsigned char *>(&j.jfr_id.eid));
        j.jfr_id.id = ntohl(peer.id);
        j.jfr_id.uasid = ntohl(peer.uasid);
        j.trans_mode = URMA_TM_RM;
        j.tp_type = URMA_CTP;
        j.flag.bs.token_policy = URMA_TOKEN_PLAIN_TEXT;
        urma_token_t token{ntohl(peer.token)};
        target = checked(urma_import_jfr(ctx, &j, &token), "urma_import_jfr");
    }
    bool wait(urma_jfc_t *cq, uint64_t seq, Clock::time_point deadline, urma_cr_t &cr) {
        do {
            int n = urma_poll_jfc(cq, 1, &cr);
            if (n < 0) {
                throw std::runtime_error("urma_poll_jfc failed");
            }
            if (n == 1) {
                if (cr.status != URMA_CR_SUCCESS || cr.user_ctx != seq) {
                    throw std::runtime_error("unexpected URMA completion, status " + std::to_string(cr.status));
                }
                return true;
            }
        } while (Clock::now() < deadline);
        return false;
    }
};
}  // namespace

const char *region_urma_open(const char *device, uint32_t index, void **out, void *identity, uint32_t size) {
    if (!identity || size != sizeof(Identity) || !device || !out || *out) {
        return "invalid URMA open";
    }
    return handle([&] {
        auto p = std::make_unique<Endpoint>();
        try {
            const Identity local = p->open(device, index);
            std::copy_n(
                reinterpret_cast<const unsigned char *>(&local), sizeof(local), static_cast<unsigned char *>(identity)
            );
        } catch (...) {
            if (auto err = p->close()) {
                *out = p.release();
                throw std::runtime_error(err);
            }
            throw;
        }
        *out = p.release();
    });
}

const char *region_urma_connect(void *obj, const void *identity, uint32_t size) {
    auto *p = static_cast<Endpoint *>(obj);
    if (!p || p->failed || p->target || !identity || size != sizeof(Identity)) {
        return "invalid URMA connect";
    }
    return handle([&] {
        Identity peer{};
        std::copy_n(
            static_cast<const unsigned char *>(identity), sizeof(peer), reinterpret_cast<unsigned char *>(&peer)
        );
        p->connect(peer);
    });
}

const char *region_urma_send(void *obj, const void *data, uint32_t n, uint32_t ms) {
    auto *p = static_cast<Endpoint *>(obj);
    if (!p || p->failed || !p->target || !data || !n || n > MAX_FRAME || !ms) {
        return "invalid URMA send";
    }
    p->failed = true;
    return handle([&] {
        auto deadline = Clock::now() + std::chrono::milliseconds(ms);
        auto first = p->sent;
        ++p->send_seq;
        urma_jfs_wr_flag_t flag{};
        flag.bs.complete_enable = 1;
        for (uint32_t off = 0; off < n; off += DATA) {
            auto addr = p->slot(p->sent, false);
            Header h{htonl(p->send_seq), htonl(off), htonl(n)};
            uint32_t size = std::min(DATA, n - off);
            auto *dst = reinterpret_cast<unsigned char *>(addr);
            std::copy_n(reinterpret_cast<const unsigned char *>(&h), sizeof(h), dst);
            std::copy_n(static_cast<const unsigned char *>(data) + off, size, dst + sizeof(h));
            ++p->sent;
            if (urma_send(p->tx, p->target, p->segment, addr, size + sizeof(h), flag, p->sent) != URMA_SUCCESS) {
                throw std::runtime_error("urma_send failed");
            }
        }
        for (uint64_t i = first; i < p->sent; ++i) {
            urma_cr_t cr{};
            if (!p->wait(p->txcq, i + 1, deadline, cr)) {
                throw std::runtime_error("URMA send timed out");
            }
        }
        p->failed = false;
    });
}
const char *region_urma_recv(void *obj, void *data, uint32_t capacity, uint32_t *n, uint32_t ms) {
    auto *p = static_cast<Endpoint *>(obj);
    if (!p || p->failed || !p->target || !data || !capacity || !n || !ms) {
        return "invalid URMA receive";
    }
    *n = 0;
    p->failed = true;
    return handle([&] {
        auto deadline = Clock::now() + std::chrono::milliseconds(ms);
        uint32_t total = 0;
        std::bitset<DEPTH> seen;
        do {
            urma_cr_t cr{};
            if (!p->wait(p->rxcq, p->received + 1, deadline, cr)) {
                if (*n) {
                    throw std::runtime_error("URMA truncated frame");
                }
                break;
            }
            if (cr.opcode != URMA_CR_OPC_SEND || cr.completion_len <= sizeof(Header) || cr.completion_len > MTU) {
                throw std::runtime_error("invalid URMA completion");
            }
            const auto *src = reinterpret_cast<const unsigned char *>(p->slot(p->received, true));
            ++p->received;
            Header h{};
            std::copy_n(src, sizeof(h), reinterpret_cast<unsigned char *>(&h));
            if (*n == 0) {
                total = ntohl(h.length);
                ++p->recv_seq;
            }
            auto offset = ntohl(h.offset);
            if (ntohl(h.seq) != p->recv_seq || ntohl(h.length) != total || total > capacity || total > MAX_FRAME ||
                offset >= total || offset % DATA != 0 || seen.test(offset / DATA) ||
                cr.completion_len != sizeof(h) + std::min(DATA, total - offset)) {
                throw std::runtime_error("invalid URMA fragment");
            }
            seen.set(offset / DATA);
            std::copy_n(src + sizeof(h), cr.completion_len - sizeof(h), static_cast<unsigned char *>(data) + offset);
            *n += cr.completion_len - sizeof(h);
            p->post();
        } while (*n < total);
        p->failed = false;
    });
}

const char *region_urma_close(void **obj) {
    if (!obj || !*obj) {
        return nullptr;
    }
    auto *p = static_cast<Endpoint *>(*obj);
    p->failed = true;
    if (auto err = p->close()) {
        return err;
    }
    delete p;
    *obj = nullptr;
    return nullptr;
}
