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

#include "ccu_domain_backend_hcomm.h"

#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "acl/acl.h"
#include "hccl/hccl_ccu_res.h"
#include "hccl/hccl_channel.h"
#include "hccl/hccl_rank_graph.h"
#include "hccl/hccl_res.h"
#include "hcomm/ccu/ccu_launch.h"
#include "hcomm/ccu/ccu_res.h"

#include "ccu_domain_registration_hcomm.h"
#include "ccu_run_lifecycle_hcomm.h"
#include "common/unified_log.h"

extern "C" CcuResult CcuNotifyWait(ChannelHandle channel, uint32_t local_notify_index, uint16_t mask);

namespace simpler::ccu {

bool query_window_token(uint64_t address, uint64_t size, uint64_t &token) {
    return HcommCcuGetMemToken(address, size, &token) == HCCL_SUCCESS;
}
namespace {

[[noreturn]] void fail(const char *operation, int code) {
    throw std::runtime_error(std::string(operation) + " failed with code " + std::to_string(code));
}

void check(int code, const char *operation) {
    if (code != 0) fail(operation, code);
}

uint32_t hccl_expansion_mode(CommCcuMode mode) {
    // HcclCommConfig uses 5/6, distinct from the HcclOpExpansionMode enum values.
    switch (mode) {
    case COMM_CCU_MODE_MS:
        return 5;
    case COMM_CCU_MODE_SCHED:
        return 6;
    }
    throw std::invalid_argument("invalid CCU mode");
}

void check_communicator(int code, const char *operation, CommCcuMode mode) {
    if (code != 0) {
        const std::string context = std::string(operation) + " mode=" + (mode == COMM_CCU_MODE_MS ? "ms" : "sched");
        fail(context.c_str(), code);
    }
}

CcuResult probe_channel_die(const ChannelHandle *channel) { return CcuNotifyWait(*channel, 0, 1); }

std::string sibling_trigger_binary() {
    Dl_info info{};
    if (::dladdr(reinterpret_cast<const void *>(&prepare_hcomm_ccu_callable), &info) == 0 || info.dli_fname == nullptr)
        throw std::runtime_error("cannot locate the A5 host runtime for the CCU trigger binary");
    std::string path(info.dli_fname);
    const size_t slash = path.find_last_of('/');
    return (slash == std::string::npos ? std::string(".") : path.substr(0, slash)) + "/ccu_event_trigger.o";
}

bool same_physical_port(const EndpointDesc &a, const EndpointDesc &b) {
    return a.commAddr.type == b.commAddr.type &&
           std::memcmp(a.commAddr.raws, b.commAddr.raws, sizeof(a.commAddr.raws)) == 0 &&
           a.loc.locType == b.loc.locType && std::memcmp(a.loc.raws, b.loc.raws, sizeof(a.loc.raws)) == 0;
}

bool endpoint_port_less(const EndpointDesc &a, const EndpointDesc &b) {
    if (a.commAddr.type != b.commAddr.type) return a.commAddr.type < b.commAddr.type;
    const int addr_cmp = std::memcmp(a.commAddr.raws, b.commAddr.raws, sizeof(a.commAddr.raws));
    if (addr_cmp != 0) return addr_cmp < 0;
    if (a.loc.locType != b.loc.locType) return a.loc.locType < b.loc.locType;
    return std::memcmp(a.loc.raws, b.loc.raws, sizeof(a.loc.raws)) < 0;
}

bool canonical_link_less(const CommLink &a, const CommLink &b) {
    const bool a_swap = endpoint_port_less(a.dstEndpointDesc, a.srcEndpointDesc);
    const bool b_swap = endpoint_port_less(b.dstEndpointDesc, b.srcEndpointDesc);
    const EndpointDesc &a_lo = a_swap ? a.dstEndpointDesc : a.srcEndpointDesc;
    const EndpointDesc &a_hi = a_swap ? a.srcEndpointDesc : a.dstEndpointDesc;
    const EndpointDesc &b_lo = b_swap ? b.dstEndpointDesc : b.srcEndpointDesc;
    const EndpointDesc &b_hi = b_swap ? b.srcEndpointDesc : b.dstEndpointDesc;
    if (endpoint_port_less(a_lo, b_lo)) return true;
    if (endpoint_port_less(b_lo, a_lo)) return false;
    return endpoint_port_less(a_hi, b_hi);
}

std::vector<CommLink> collect_ctp_links(HcclComm communicator, uint32_t layer, uint32_t src, uint32_t dst) {
    std::vector<CommLink> out;
    CommLink *links = nullptr;
    uint32_t link_count = 0;
    if (HcclRankGraphGetLinks(communicator, layer, src, dst, &links, &link_count) != HCCL_SUCCESS) return out;
    for (uint32_t i = 0; i < link_count; ++i) {
        if (links[i].linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP) out.push_back(links[i]);
    }
    std::stable_sort(out.begin(), out.end(), canonical_link_less);
    return out;
}

struct AnnotatedCtpLink {
    CommLink link{};
    uint32_t src_die = 0;
    uint32_t dst_die = 0;
};

bool query_endpoint_die_id(HcclComm communicator, uint32_t owner_rank, const EndpointDesc &ep, uint32_t &die_out) {
    EndpointAttrDieId die_id = 0;
    const HcclResult rc =
        HcclRankGraphGetEndpointInfo(communicator, owner_rank, &ep, ENDPOINT_ATTR_DIE_ID, sizeof(die_id), &die_id);
    if (rc != HCCL_SUCCESS) {
        LOG_INFO(
            "[ccu] HcclRankGraphGetEndpointInfo(DIE_ID) failed for owner_rank=%u rc=%d", owner_rank,
            static_cast<int>(rc)
        );
        return false;
    }
    if (die_id >= 2u) {
        LOG_INFO(
            "[ccu] HcclRankGraphGetEndpointInfo(DIE_ID) unexpected die_id=%u for owner_rank=%u", die_id, owner_rank
        );
        return false;
    }
    die_out = static_cast<uint32_t>(die_id);
    return true;
}

bool solve_die_assignment_2sat(uint32_t rank_count, const std::vector<uint8_t> &avail, std::vector<uint32_t> &die_of) {
    // Prefer homogeneous die 0, then homogeneous die 1, before general 2-SAT.
    for (uint32_t uniform_die = 0; uniform_die < 2u; ++uniform_die) {
        const uint8_t bit = static_cast<uint8_t>(1u << (uniform_die * 2u + uniform_die));
        bool ok = true;
        for (uint32_t a = 0; a < rank_count && ok; ++a) {
            for (uint32_t b = a + 1u; b < rank_count; ++b) {
                if ((avail[static_cast<size_t>(a) * rank_count + b] & bit) == 0u) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            die_of.assign(rank_count, uniform_die);
            return true;
        }
    }

    const uint32_t node_count = rank_count * 2u;
    std::vector<std::vector<uint32_t>> adj(node_count);
    for (uint32_t a = 0; a < rank_count; ++a) {
        for (uint32_t b = a + 1u; b < rank_count; ++b) {
            const uint8_t mask = avail[static_cast<size_t>(a) * rank_count + b];
            for (uint32_t da = 0; da < 2u; ++da) {
                for (uint32_t db = 0; db < 2u; ++db) {
                    if ((mask & static_cast<uint8_t>(1u << (da * 2u + db))) == 0u) {
                        adj[a * 2u + da].push_back(b * 2u + (1u - db));
                        adj[b * 2u + db].push_back(a * 2u + (1u - da));
                    }
                }
            }
        }
    }

    std::vector<int32_t> index(node_count, -1);
    std::vector<int32_t> lowlink(node_count, 0);
    std::vector<int32_t> comp(node_count, -1);
    std::vector<bool> on_stack(node_count, false);
    std::vector<uint32_t> stack;
    int32_t next_index = 0;
    int32_t comp_count = 0;

    std::function<void(uint32_t)> dfs = [&](uint32_t v) {
        index[v] = lowlink[v] = next_index++;
        stack.push_back(v);
        on_stack[v] = true;
        for (uint32_t w : adj[v]) {
            if (index[w] == -1) {
                dfs(w);
                if (lowlink[w] < lowlink[v]) lowlink[v] = lowlink[w];
            } else if (on_stack[w]) {
                if (index[w] < lowlink[v]) lowlink[v] = index[w];
            }
        }
        if (lowlink[v] == index[v]) {
            for (;;) {
                const uint32_t w = stack.back();
                stack.pop_back();
                on_stack[w] = false;
                comp[w] = comp_count;
                if (w == v) break;
            }
            ++comp_count;
        }
    };

    for (uint32_t v = 0; v < node_count; ++v) {
        if (index[v] == -1) dfs(v);
    }

    die_of.assign(rank_count, 0u);
    for (uint32_t r = 0; r < rank_count; ++r) {
        if (comp[r * 2u] == comp[r * 2u + 1u]) return false;
        die_of[r] = comp[r * 2u + 1u] < comp[r * 2u] ? 1u : 0u;
    }
    return true;
}

bool select_single_die_ctp_channels(
    HcclComm communicator, const uint32_t *layers, uint32_t layer_count, bool include_layer0, uint32_t rank,
    uint32_t rank_count, std::vector<HcclChannelDesc> &descriptors, std::vector<uint32_t> &peers
) {
    std::vector<std::vector<AnnotatedCtpLink>> pair_links(static_cast<size_t>(rank_count) * rank_count);
    std::vector<uint8_t> avail(static_cast<size_t>(rank_count) * rank_count, 0u);

    for (uint32_t a = 0; a < rank_count; ++a) {
        for (uint32_t b = a + 1u; b < rank_count; ++b) {
            auto &ab_links = pair_links[static_cast<size_t>(a) * rank_count + b];
            auto &ba_links = pair_links[static_cast<size_t>(b) * rank_count + a];
            uint8_t pair_mask = 0u;
            for (uint32_t li = 0; li < layer_count; ++li) {
                if (!include_layer0 && layers[li] == 0u) continue;
                const auto fwd_list = collect_ctp_links(communicator, layers[li], a, b);
                const auto rev_list = collect_ctp_links(communicator, layers[li], b, a);
                for (const auto &fwd : fwd_list) {
                    const CommLink *matched_rev = nullptr;
                    for (const auto &rev : rev_list) {
                        if (same_physical_port(fwd.dstEndpointDesc, rev.srcEndpointDesc) &&
                            same_physical_port(fwd.srcEndpointDesc, rev.dstEndpointDesc)) {
                            matched_rev = &rev;
                            break;
                        }
                    }
                    if (matched_rev == nullptr) continue;
                    uint32_t da = 0;
                    uint32_t db = 0;
                    if (!query_endpoint_die_id(communicator, a, fwd.srcEndpointDesc, da) ||
                        !query_endpoint_die_id(communicator, b, fwd.dstEndpointDesc, db)) {
                        return false;
                    }
                    ab_links.push_back(AnnotatedCtpLink{fwd, da, db});
                    ba_links.push_back(AnnotatedCtpLink{*matched_rev, db, da});
                    pair_mask = static_cast<uint8_t>(pair_mask | (1u << (da * 2u + db)));
                }
            }
            if (pair_mask == 0u) return false;
            avail[static_cast<size_t>(a) * rank_count + b] = pair_mask;
        }
    }

    std::vector<uint32_t> die_of;
    if (!solve_die_assignment_2sat(rank_count, avail, die_of)) return false;

    descriptors.clear();
    peers.clear();
    for (uint32_t peer = 0; peer < rank_count; ++peer) {
        if (peer == rank) continue;
        std::vector<CommLink> candidates;
        for (const auto &entry : pair_links[static_cast<size_t>(rank) * rank_count + peer]) {
            if (entry.src_die == die_of[rank] && entry.dst_die == die_of[peer]) {
                candidates.push_back(entry.link);
            }
        }
        if (candidates.empty()) return false;
        std::stable_sort(candidates.begin(), candidates.end(), canonical_link_less);
        HcclChannelDesc descriptor{};
        check(HcclChannelDescInit(&descriptor, 1), "HcclChannelDescInit");
        descriptor.remoteRank = peer;
        descriptor.notifyNum = 4;
        descriptor.channelProtocol = COMM_PROTOCOL_UBC_CTP;
        descriptor.localEndpoint = candidates.front().srcEndpointDesc;
        descriptor.remoteEndpoint = candidates.front().dstEndpointDesc;
        descriptors.push_back(descriptor);
        peers.push_back(peer);
    }
    return true;
}

bool pick_paired_ctp_link(
    const std::vector<std::vector<CommLink>> &pair_links, uint32_t rank_count, uint32_t src, uint32_t dst,
    const EndpointDesc &src_port, CommLink &out
) {
    const auto &fwd_list = pair_links[static_cast<size_t>(src) * rank_count + dst];
    const auto &rev_list = pair_links[static_cast<size_t>(dst) * rank_count + src];
    for (const auto &fwd : fwd_list) {
        if (!same_physical_port(fwd.srcEndpointDesc, src_port)) continue;
        for (const auto &rev : rev_list) {
            if (same_physical_port(fwd.dstEndpointDesc, rev.srcEndpointDesc) &&
                same_physical_port(fwd.srcEndpointDesc, rev.dstEndpointDesc)) {
                out = fwd;
                return true;
            }
        }
    }
    return false;
}

bool select_complete_uplink_rail(
    HcclComm communicator, uint32_t layer, uint32_t rank, uint32_t rank_count,
    std::vector<HcclChannelDesc> &descriptors, std::vector<uint32_t> &peers
) {
    std::vector<std::vector<CommLink>> pair_links(static_cast<size_t>(rank_count) * rank_count);
    for (uint32_t src = 0; src < rank_count; ++src) {
        for (uint32_t dst = 0; dst < rank_count; ++dst) {
            if (src == dst) continue;
            pair_links[static_cast<size_t>(src) * rank_count + dst] = collect_ctp_links(communicator, layer, src, dst);
            if (pair_links[static_cast<size_t>(src) * rank_count + dst].empty()) return false;
        }
    }
    std::vector<EndpointDesc> rank0_ports;
    for (const auto &link : pair_links[1]) {
        bool seen = false;
        for (const auto &p : rank0_ports) {
            if (same_physical_port(p, link.srcEndpointDesc)) {
                seen = true;
                break;
            }
        }
        if (!seen) rank0_ports.push_back(link.srcEndpointDesc);
    }
    std::stable_sort(rank0_ports.begin(), rank0_ports.end(), endpoint_port_less);
    for (const auto &r0_port : rank0_ports) {
        std::vector<EndpointDesc> rail_ports(rank_count);
        rail_ports[0] = r0_port;
        bool valid = true;
        for (uint32_t r = 1; r < rank_count; ++r) {
            CommLink link{};
            if (!pick_paired_ctp_link(pair_links, rank_count, 0, r, r0_port, link)) {
                valid = false;
                break;
            }
            rail_ports[r] = link.dstEndpointDesc;
        }
        if (!valid) continue;
        for (uint32_t a = 0; a < rank_count && valid; ++a) {
            for (uint32_t b = 0; b < rank_count && valid; ++b) {
                if (a == b) continue;
                CommLink link{};
                if (!pick_paired_ctp_link(pair_links, rank_count, a, b, rail_ports[a], link) ||
                    !same_physical_port(link.dstEndpointDesc, rail_ports[b])) {
                    valid = false;
                }
            }
        }
        if (!valid) continue;
        descriptors.clear();
        peers.clear();
        for (uint32_t peer = 0; peer < rank_count; ++peer) {
            if (peer == rank) continue;
            CommLink link{};
            if (!pick_paired_ctp_link(pair_links, rank_count, rank, peer, rail_ports[rank], link)) return false;
            HcclChannelDesc descriptor{};
            check(HcclChannelDescInit(&descriptor, 1), "HcclChannelDescInit");
            descriptor.remoteRank = peer;
            descriptor.notifyNum = 4;
            descriptor.channelProtocol = COMM_PROTOCOL_UBC_CTP;
            descriptor.localEndpoint = link.srcEndpointDesc;
            descriptor.remoteEndpoint = link.dstEndpointDesc;
            descriptors.push_back(descriptor);
            peers.push_back(peer);
        }
        return true;
    }
    return false;
}

std::array<uint64_t, SIMPLER_CCU_MAX_RANKS>
acquire_peer_channels(HcclComm communicator, uint32_t rank, uint32_t rank_count) {
    std::vector<HcclChannelDesc> descriptors;
    std::vector<uint32_t> peers;
    bool all_layer0 = true;
    for (uint32_t peer = 0; peer < rank_count; ++peer) {
        if (peer == rank) continue;
        CommLink *links = nullptr;
        uint32_t link_count = 0;
        check(HcclRankGraphGetLinks(communicator, 0, rank, peer, &links, &link_count), "HcclRankGraphGetLinks");
        bool found = false;
        for (uint32_t i = 0; i < link_count; ++i) {
            if (links[i].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP) continue;
            HcclChannelDesc descriptor{};
            check(HcclChannelDescInit(&descriptor, 1), "HcclChannelDescInit");
            descriptor.remoteRank = peer;
            descriptor.notifyNum = 4;
            descriptor.channelProtocol = COMM_PROTOCOL_UBC_CTP;
            descriptor.localEndpoint = links[i].srcEndpointDesc;
            descriptor.remoteEndpoint = links[i].dstEndpointDesc;
            descriptors.push_back(descriptor);
            peers.push_back(peer);
            found = true;
            break;
        }
        if (!found) {
            all_layer0 = false;
            break;
        }
    }
    if (!all_layer0) {
        descriptors.clear();
        peers.clear();
        uint32_t *layers = nullptr;
        uint32_t layer_count = 0;
        bool rail_selected = false;
        if (HcclRankGraphGetLayers(communicator, &layers, &layer_count) == HCCL_SUCCESS && layers != nullptr) {
            // Prefer a globally consistent single-IO-die assignment via ENDPOINT_ATTR_DIE_ID
            // (uplink layers first, then all layers if intra-node peers only exist on layer 0).
            rail_selected = select_single_die_ctp_channels(
                communicator, layers, layer_count, false, rank, rank_count, descriptors, peers
            );
            if (!rail_selected) {
                rail_selected = select_single_die_ctp_channels(
                    communicator, layers, layer_count, true, rank, rank_count, descriptors, peers
                );
            }
            if (!rail_selected) {
                for (uint32_t li = 0; li < layer_count; ++li) {
                    if (layers[li] == 0) continue;
                    if (select_complete_uplink_rail(communicator, layers[li], rank, rank_count, descriptors, peers)) {
                        rail_selected = true;
                        break;
                    }
                }
            }
            if (!rail_selected) {
                for (uint32_t peer = 0; peer < rank_count; ++peer) {
                    if (peer == rank) continue;
                    std::vector<CommLink> matched;
                    for (uint32_t li = 0; li < layer_count; ++li) {
                        if (layers[li] == 0) continue;
                        const auto fwd_list = collect_ctp_links(communicator, layers[li], rank, peer);
                        const auto rev_list = collect_ctp_links(communicator, layers[li], peer, rank);
                        for (const auto &fwd : fwd_list) {
                            for (const auto &rev : rev_list) {
                                if (same_physical_port(fwd.dstEndpointDesc, rev.srcEndpointDesc) &&
                                    same_physical_port(fwd.srcEndpointDesc, rev.dstEndpointDesc)) {
                                    matched.push_back(fwd);
                                    break;
                                }
                            }
                        }
                    }
                    if (matched.empty()) throw std::runtime_error("CCU peer has no UBC_CTP link");
                    std::stable_sort(matched.begin(), matched.end(), canonical_link_less);
                    HcclChannelDesc descriptor{};
                    check(HcclChannelDescInit(&descriptor, 1), "HcclChannelDescInit");
                    descriptor.remoteRank = peer;
                    descriptor.notifyNum = 4;
                    descriptor.channelProtocol = COMM_PROTOCOL_UBC_CTP;
                    descriptor.localEndpoint = matched.front().srcEndpointDesc;
                    descriptor.remoteEndpoint = matched.front().dstEndpointDesc;
                    descriptors.push_back(descriptor);
                    peers.push_back(peer);
                }
            }
        }
        if (peers.size() + 1 != rank_count) throw std::runtime_error("CCU peer has no UBC_CTP link");
    }
    std::vector<ChannelHandle> handles(peers.size());
    check(
        HcclChannelAcquire(communicator, COMM_ENGINE_CCU, descriptors.data(), descriptors.size(), handles.data()),
        "HcclChannelAcquire(all peers)"
    );
    std::array<uint64_t, SIMPLER_CCU_MAX_RANKS> channels{};
    for (size_t i = 0; i < peers.size(); ++i) {
        if (handles[i] == 0) throw std::runtime_error("HcclChannelAcquire returned a null peer channel");
        channels[peers[i]] = handles[i];
    }
    return channels;
}

uint32_t find_channel_die(ChannelHandle channel) {
    int32_t selected = -1;
    const void *arguments[] = {&channel};
    for (uint32_t die = 0; die < 2; ++die) {
        HcommCcuResDescHandle descriptor{};
        check(HcommCcuInsResDescCreate(die, &descriptor), "HcommCcuInsResDescCreate(probe)");
        const int query =
            HcommCcuKernelQueryResReq(reinterpret_cast<const void *>(probe_channel_die), arguments, 1, descriptor);
        check(HcommCcuInsResDescDestroy(descriptor), "HcommCcuInsResDescDestroy(probe)");
        if (query == CCU_SUCCESS) {
            if (selected >= 0) throw std::runtime_error("CCU channel maps to multiple IO dies");
            selected = static_cast<int32_t>(die);
        } else if (query != CCU_E_PARA && query != CCU_E_UNAVAIL) {
            fail("HcommCcuKernelQueryResReq(channel probe)", query);
        }
    }
    if (selected < 0) throw std::runtime_error("CCU channel has no usable IO die");
    return static_cast<uint32_t>(selected);
}

SimplerCcuRegistrationBinding binding_for(
    uint32_t rank, uint32_t rank_count, const std::array<uint64_t, SIMPLER_CCU_MAX_RANKS> &channels, uint32_t ccu_id,
    const std::array<CcuEventHandle, 3> &events
) {
    SimplerCcuRegistrationBinding binding{
        sizeof(SimplerCcuRegistrationBinding), ccu_id, rank, rank_count, {}, events[0], events[1], events[2]
    };
    std::copy(channels.begin(), channels.end(), binding.channels);
    return binding;
}

class HcommDomainResourceBackend final : public HcommDomainSession {
public:
    HcclComm communicator{};
    std::shared_ptr<HcommDomainChannels> shared_channels;
    bool owns_channels = false;
    bool owns_registration_communicator = true;
    uint64_t domain_id{};
    CcuInsHandle unassigned_instance{};
    CcuInsHandle staging_instance{};
    bool instance_assigned{false};
    std::array<uint64_t, SIMPLER_CCU_MAX_RANKS> channels{};
    std::vector<HcommMissionStream> streams;
    HcommMissionStreamPool *stream_pool{};
    std::map<uint64_t, ThreadHandle> thread_bindings;
    aclrtBinHandle trigger_binary{};
    aclrtFuncHandle trigger_function{};
    aclrtStream trigger_stream{};

    uint64_t prepare(const std::vector<HcommPreparedMission> &missions, uint64_t generation) override {
        if (generation == 0 || prepared_.count(generation) != 0 || closed_ || abort_attempted_)
            throw std::runtime_error("invalid or duplicate CCU preparation generation");
        allocation_generation_ = generation;
        auto &prepared = prepared_[generation];
        try {
            const uint64_t event_result = allocate(sizeof(uint64_t), 64);
            prepared.event_result = event_result;
            auto &resources = prepared.resources;
            std::vector<SimplerCcuControl> descriptors;
            for (const auto &mission : missions) {
                const auto parameter_address =
                    allocate(std::max<uint64_t>(mission.parameter_size, 1), mission.parameter_alignment);
                const auto parameter_token = token(parameter_address, std::max<uint64_t>(mission.parameter_size, 1));
                SimplerCcuLaunchArguments arguments{parameter_address, parameter_token};
                resources.push_back(
                    {mission.ccu_id,
                     mission.program_handle,
                     mission.stream_handle,
                     arguments,
                     {mission.ready_gate_address, SIMPLER_CCU_EVENT_MASK}}
                );
                SimplerCcuControl descriptor{};
                descriptor.struct_size = sizeof(descriptor);
                descriptor.run_generation = generation;
                descriptor.ccu_id = mission.ccu_id;
                descriptor.parameter_alignment = mission.parameter_alignment;
                descriptor.parameter_addr = parameter_address;
                descriptor.parameter_size = mission.parameter_size;
                descriptor.parameter_token = parameter_token;
                descriptor.ready = {mission.ready_gate_address, SIMPLER_CCU_EVENT_MASK};
                descriptor.trigger = {mission.trigger_gate_address, SIMPLER_CCU_EVENT_MASK};
                descriptor.done = {mission.done_gate_address, SIMPLER_CCU_EVENT_MASK};
                if (descriptors.size() <= mission.ccu_id) descriptors.resize(mission.ccu_id + 1);
                descriptors[mission.ccu_id] = descriptor;
            }
            const uint64_t table = allocate(descriptors.size() * sizeof(descriptors.front()), 64);
            copy_to_device(table, descriptors.data(), descriptors.size() * sizeof(descriptors.front()));
            SimplerCcuWorkspace workspace{};
            workspace.struct_size = sizeof(workspace);
            workspace.ccu_count = descriptors.size();
            workspace.run_generation = generation;
            workspace.controls_addr = table;
            workspace.control_size = sizeof(descriptors.front());
            const uint64_t workspace_address = allocate(sizeof(workspace), 64);
            copy_to_device(workspace_address, &workspace, sizeof(workspace));
            prepared.workspace = workspace_address;
            return workspace_address;
        } catch (...) {
            discard(generation);
            throw;
        }
    }

    void discard(uint64_t generation) override {
        if (abort_attempted_ && !abort_confirmed_)
            throw std::runtime_error("cannot discard a CCU preparation after an unconfirmed abort");
        if (generation == active_generation_ && run_ && !run_->confirmed_stopped())
            throw std::runtime_error("cannot discard an executing CCU preparation");
        release_memory(generation);
        prepared_.erase(generation);
    }

    uint64_t begin(
        DomainCcuOwner &owner, const std::vector<HcommPreparedMission> &missions, uint64_t generation, uint64_t
    ) override {
        if (closed_ || abort_attempted_ || !owner.lifecycle().admission_open())
            throw std::runtime_error("CCU domain admission is closed");
        if (run_ && !run_->confirmed_stopped()) throw std::runtime_error("CCU prior run has no confirmed stop");
        if (generation == active_generation_) throw std::runtime_error("CCU generation was already activated");
        auto found = prepared_.find(generation);
        if (found == prepared_.end()) throw std::runtime_error("CCU run was not prepared");
        run_.reset();
        sdk_.reset();
        if (active_generation_ != 0) discard(active_generation_);
        active_generation_ = generation;
        auto &prepared = found->second;
        auto event_action = [this,
                             event_result = prepared.event_result](uint64_t address, uint64_t value, uint64_t *result) {
            uint64_t arguments[]{address, value, event_result};
            aclrtLaunchKernelAttr engine{};
            engine.id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
            engine.value.engineType = ACL_RT_ENGINE_TYPE_AIV;
            aclrtLaunchKernelCfg configuration{&engine, 1};
            int rc = aclrtLaunchKernelWithHostArgs(
                trigger_function, 1, trigger_stream, &configuration, arguments, sizeof(arguments), nullptr, 0
            );
            if (rc == 0) rc = aclrtSynchronizeStreamWithTimeout(trigger_stream, 10000);
            if (rc == 0)
                rc = aclrtMemcpy(
                    result, sizeof(*result), reinterpret_cast<void *>(event_result), sizeof(*result),
                    ACL_MEMCPY_DEVICE_TO_HOST
                );
            return rc;
        };
        for (const auto &mission : missions) {
            for (const auto address :
                 {mission.ready_gate_address, mission.trigger_gate_address, mission.done_gate_address}) {
                uint64_t value{};
                check(event_action(address, 0, &value), "reset CCU Event at execution boundary");
                if (value != 0) throw std::runtime_error("CCU Event reset is unconfirmed");
            }
        }
        try {
            streams.reserve(missions.size());
            for (size_t i = 0; i < missions.size(); ++i) {
                auto stream = stream_pool->acquire();
                streams.push_back(stream);
                auto &thread = thread_bindings[stream.handle];
                if (!thread) {
                    check(
                        HcclThreadAcquireWithStream(communicator, COMM_ENGINE_CCU, stream.stream, 1, &thread),
                        "HcclThreadAcquireWithStream(CCU pooled mission)"
                    );
                }
                streams.back().thread = thread;
                prepared.resources[i].stream_handle = stream.handle;
            }
            sdk_ = std::make_unique<HcommRunLifecycleSdk>(streams, [](uint64_t, uint64_t, bool *) {
                return -1;
            });
            run_ = owner.begin_run(generation, prepared.resources, *sdk_);
            run_->launch_all();
        } catch (...) {
            if (!run_) release_streams();
            throw;
        }
        return prepared.workspace;
    }

    bool stop() override {
        if (abort_attempted_) return abort_confirmed_;
        if (!run_) return true;
        if (run_->confirmed_stopped()) return release_streams();
        const bool complete = run_->poll_terminal();
        if (const auto *failure = run_->primary_failure())
            throw std::runtime_error(failure->operation + ": " + std::to_string(failure->native_error));
        return complete && release_streams();
    }

    bool finish_completed_requests() override {
        if (abort_attempted_) return abort_confirmed_;
        if (!run_) return true;
        if (run_->confirmed_stopped()) return release_streams();
        const bool complete = run_->finish_completed_requests();
        if (const auto *failure = run_->primary_failure())
            throw std::runtime_error(failure->operation + ": " + std::to_string(failure->native_error));
        return complete && release_streams();
    }

    bool abort_pending() const noexcept override { return abort_attempted_ && !abort_failed_ && !abort_confirmed_; }

    bool abort() override try {
        if (abort_confirmed_) return true;
        if (abort_failed_) return false;
        abort_attempted_ = true;
        bool stopped = !run_ || run_->abort();
        if (!stopped && !run_->abort_pending()) abort_failed_ = true;
        if (trigger_stream != nullptr && !trigger_abort_confirmed_) {
            if (!trigger_abort_attempted_) {
                trigger_abort_attempted_ = true;
                const auto rc = aclrtStreamAbort(trigger_stream);
                if (rc != ACL_SUCCESS) {
                    LOG_ERROR("[ccu] trigger stream abort failed: %d", rc);
                    abort_failed_ = true;
                }
            }
            aclrtStreamStatus state = ACL_STREAM_STATUS_RESERVED;
            const auto query = aclrtStreamQuery(trigger_stream, &state);
            if (query != ACL_SUCCESS || (state != ACL_STREAM_STATUS_COMPLETE && state != ACL_STREAM_STATUS_NOT_READY)) {
                LOG_ERROR("[ccu] trigger stream stop unconfirmed: query=%d state=%d", query, state);
                abort_failed_ = true;
            }
            trigger_abort_confirmed_ = query == ACL_SUCCESS && state == ACL_STREAM_STATUS_COMPLETE;
            stopped = trigger_abort_confirmed_ && stopped;
        }
        if (!stopped || abort_failed_) return false;
        if (!release_streams()) return false;
        abort_confirmed_ = true;
        return true;
    } catch (...) {
        abort_failed_ = true;
        throw;
    }

    bool drained() const override {
        if (closed_) return false;
        if (abort_attempted_) return abort_confirmed_;
        if (run_ && !run_->confirmed_stopped()) return false;
        for (const auto &mission : streams) {
            if (mission.stream == nullptr) continue;
            aclrtStreamStatus state{};
            if (aclrtStreamQuery(mission.stream, &state) != ACL_SUCCESS || state != ACL_STREAM_STATUS_COMPLETE)
                return false;
        }
        if (trigger_stream != nullptr) {
            aclrtStreamStatus state{};
            if (aclrtStreamQuery(trigger_stream, &state) != ACL_SUCCESS || state != ACL_STREAM_STATUS_COMPLETE)
                return false;
        }
        return true;
    }

    bool close() override {
        if (closed_) return true;
        if (!drained()) return false;
        if (staging_instance != 0) {
            if (HcommCcuInsDestroy(staging_instance) != CCU_SUCCESS) return false;
            staging_instance = 0;
        }
        if (!instance_assigned && unassigned_instance != 0) {
            if (HcommCcuInsDestroy(unassigned_instance) != CCU_SUCCESS) return false;
            unassigned_instance = 0;
        }
        // The communicator owns an assigned instance, the channel and acquired CCU threads.
        if (communicator != nullptr && owns_registration_communicator) {
            if (HcclCommDestroy(communicator) != HCCL_SUCCESS) return false;
            communicator = nullptr;
            instance_assigned = false;
            unassigned_instance = 0;
            channels.fill(0);
        }
        if (!release_streams()) return false;
        thread_bindings.clear();
        if (trigger_stream != nullptr && aclrtDestroyStream(trigger_stream) != ACL_SUCCESS) return false;
        trigger_stream = nullptr;
        trigger_function = nullptr;
        if (trigger_binary != nullptr && aclrtBinaryUnLoad(trigger_binary) != ACL_SUCCESS) return false;
        trigger_binary = nullptr;
        communicator = nullptr;
        if (owns_channels && shared_channels && !shared_channels->close()) return false;
        shared_channels.reset();
        for (const auto &entry : prepared_)
            release_memory(entry.first);
        prepared_.clear();
        run_.reset();
        sdk_.reset();
        closed_ = true;
        return true;
    }

private:
    bool release_streams() {
        bool complete = true;
        for (auto &stream : streams) {
            if (stream.handle == 0) continue;
            const auto result = stream_pool->release(stream.handle);
            if (result == MissionStreamReleaseResult::FAILED)
                throw std::runtime_error("CCU mission pool return failed");
            if (result == MissionStreamReleaseResult::PENDING) {
                complete = false;
                continue;
            }
            stream.handle = 0;
            stream.stream = nullptr;
        }
        if (complete) streams.clear();
        return complete;
    }

    static void copy_to_device(uint64_t address, const void *source, size_t bytes) {
        check(
            aclrtMemcpy(reinterpret_cast<void *>(address), bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "CCU initialize GM"
        );
    }
    uint64_t allocate(uint64_t bytes, uint32_t alignment) {
        alignment = std::max<uint32_t>(alignment, 64);
        if (bytes > std::numeric_limits<size_t>::max() - alignment)
            throw std::overflow_error("CCU GM allocation overflow");
        void *base{};
        check(aclrtMalloc(&base, bytes + alignment - 1, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(CCU run)");
        try {
            allocations_[allocation_generation_].push_back(base);
        } catch (...) {
            (void)aclrtFree(base);
            throw;
        }
        const uint64_t address = reinterpret_cast<uint64_t>(base);
        return (address + alignment - 1) & ~(uint64_t(alignment) - 1);
    }
    static uint64_t token(uint64_t address, uint64_t bytes) {
        uint64_t result{};
        check(HcommCcuGetMemToken(address, bytes, &result), "HcommCcuGetMemToken");
        return result;
    }
    void release_memory(uint64_t generation) {
        for (auto &allocation : allocations_[generation]) {
            if (allocation) check(aclrtFree(allocation), "aclrtFree(CCU run)");
            allocation = nullptr;
        }
        allocations_.erase(generation);
    }
    struct PreparedRun {
        uint64_t workspace{};
        uint64_t event_result{};
        std::vector<MissionRunResources> resources;
    };
    std::map<uint64_t, std::vector<void *>> allocations_;
    std::map<uint64_t, PreparedRun> prepared_;
    uint64_t allocation_generation_{};
    uint64_t active_generation_{};
    std::unique_ptr<HcommRunLifecycleSdk> sdk_;
    std::unique_ptr<DomainRun> run_;
    bool abort_attempted_{false};
    bool abort_confirmed_{false};
    bool abort_failed_{false};
    bool trigger_abort_attempted_{false};
    bool trigger_abort_confirmed_{false};
    bool closed_{false};
};

}  // namespace

bool HcommDomainChannels::close() {
    if (communicator && HcclCommDestroy(communicator) != HCCL_SUCCESS) return false;
    communicator = nullptr;
    channels.fill(0);
    return true;
}

void create_hcomm_domain_channels(
    HcclComm base, uint64_t allocation_id, const std::vector<uint32_t> &ranks, uint32_t rank,
    std::shared_ptr<HcommDomainChannels> &result, CommCcuMode mode
) {
    if (!base || ranks.size() < 2 || ranks.size() > SIMPLER_CCU_MAX_RANKS || rank >= ranks.size())
        throw std::invalid_argument("invalid CCU domain channels");
    if (result) throw std::invalid_argument("CCU domain channels already exist");
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclOpExpansionMode = hccl_expansion_mode(mode);
    result = std::make_shared<HcommDomainChannels>();
    result->mode = mode;
    // URMA uses the default child name for the same allocation ID. Keep CCU's
    // topology distinct, including across different parent communicators.
    char parent_name[COMM_NAME_MAX_LENGTH]{};
    check(HcclGetCommName(base, parent_name), "HcclGetCommName(CCU parent)");
    const size_t parent_length = strnlen(parent_name, sizeof(parent_name));
    const std::string name = "ccu_" + std::string(parent_name, parent_length) + "_" + std::to_string(allocation_id);
    if (parent_length == sizeof(parent_name) || name.size() >= sizeof(config.hcclCommName))
        throw std::invalid_argument("CCU communicator name exceeds HCOMM capacity");
    std::copy(name.begin(), name.end(), config.hcclCommName);
    config.hcclCommName[name.size()] = '\0';
    auto members = ranks;
    check_communicator(
        HcclCreateSubCommConfig(
            &base, members.size(), members.data(), allocation_id, rank, &config, &result->communicator
        ),
        "HcclCreateSubCommConfig(CCU)", mode
    );
    try {
        result->channels = acquire_peer_channels(result->communicator, rank, ranks.size());
        uint32_t die = UINT32_MAX;
        for (const auto channel : result->channels) {
            if (channel == 0) continue;
            const auto peer_die = find_channel_die(channel);
            if (die != UINT32_MAX && die != peer_die) throw std::runtime_error("CCU domain channels span IO dies");
            die = peer_die;
        }
        result->die = die;
        return;
    } catch (...) {
        // The caller must retain a failed domain when communicator destruction fails.
        if (!result->close()) throw std::runtime_error("CCU channel rollback is unconfirmed");
        throw;
    }
}

std::vector<HcommPreparedMission> prepare_hcomm_ccu_callable(
    HcclComm base_communicator, uint64_t domain_id, const std::vector<uint32_t> &rank_ids, uint32_t domain_rank,
    const ExpectedBuildIdentity &expected_identity, const std::vector<std::vector<uint8_t>> &module_bytes,
    const std::string &program_namespace, std::unique_ptr<DomainCcuOwner> &owner, HcommDomainSession *&session,
    std::shared_ptr<HcommDomainChannels> domain_channels, uint32_t selected_ccu_id, HcommMissionStreamPool &stream_pool
) {
    if (owner) throw std::invalid_argument("CCU domain already has an owner");
    if (base_communicator == nullptr || rank_ids.size() < 2 || domain_rank >= rank_ids.size() || module_bytes.empty() ||
        program_namespace.empty())
        throw std::invalid_argument("invalid A5 CCU domain preparation request");

    auto &module_cache = native_module_cache();
    std::vector<std::shared_ptr<NativeModule>> modules;
    std::vector<NativeKernelDefinition> kernels;
    std::vector<uint32_t> kernel_modules;
    for (const auto &bytes : module_bytes) {
        auto module = module_cache.load(bytes, expected_identity);
        for (const auto &kernel : module->kernels()) {
            kernels.push_back(kernel);
            kernel_modules.push_back(static_cast<uint32_t>(modules.size()));
        }
        modules.push_back(std::move(module));
    }
    if (kernels.size() > 1024) throw std::invalid_argument("too many CCU kernels");
    if (kernels.empty()) throw std::invalid_argument("the callable has no CCU kernels");

    if (selected_ccu_id != UINT32_MAX) {
        if (selected_ccu_id >= kernels.size()) throw std::invalid_argument("CCU definition ID is out of range");
        const auto kernel = kernels[selected_ccu_id];
        const auto module_index = kernel_modules[selected_ccu_id];
        kernels = {kernel};
        kernel_modules = {module_index};
    }
    for (const auto &kernel : kernels)
        if (kernel.record.required_rank_count != 0 && kernel.record.required_rank_count != rank_ids.size())
            throw std::invalid_argument("CCU rank specialization does not match the domain");
    auto owned_backend = std::make_unique<HcommDomainResourceBackend>();
    auto *backend = owned_backend.get();
    backend->domain_id = domain_id;
    backend->stream_pool = &stream_pool;
    owner = std::make_unique<DomainCcuOwner>(std::move(owned_backend));
    session = backend;
    for (auto &module : modules)
        owner->retain_module(std::move(module));
    try {
        backend->shared_channels = std::move(domain_channels);
        if (!backend->shared_channels) {
            // Creation can retain a communicator whose rollback failed. Publish
            // ownership before that call so the registration keeps it reachable.
            backend->owns_channels = true;
            backend->owns_registration_communicator = false;
            create_hcomm_domain_channels(
                base_communicator, domain_id, rank_ids, domain_rank, backend->shared_channels, COMM_CCU_MODE_SCHED
            );
        }
        const auto &channels = backend->shared_channels;
        if (backend->owns_registration_communicator) {
            HcclCommConfig config{};
            HcclCommConfigInit(&config);
            config.hcclOpExpansionMode = hccl_expansion_mode(channels->mode);
            // Program resources are local; channels retain the full ordered domain topology.
            uint32_t member = rank_ids[domain_rank];
            check_communicator(
                HcclCreateSubCommConfig(&base_communicator, 1, &member, domain_id, 0, &config, &backend->communicator),
                "HcclCreateSubCommConfig(local CCU registration)", channels->mode
            );
            LOG_INFO(
                "[ccu] local registration context=%llu base_rank=%u domain_rank=%u domain_size=%zu",
                static_cast<unsigned long long>(domain_id), member, domain_rank, rank_ids.size()
            );
        } else {
            backend->communicator = channels->communicator;
        }
        backend->channels = channels->channels;
        const uint32_t die = channels->die;

        auto &staging = backend->staging_instance;
        HcommCcuResDescHandle staging_descriptor{};
        check(HcommCcuInsResDescCreate(die, &staging_descriptor), "create staging resource descriptor");
        try {
            // Query executes definitions without reserving their program resources; only bound Events are live.
            check(
                HcommCcuInsResDescSetNum(staging_descriptor, HCOMM_CCU_RES_TYPE_EVENT, kernels.size() * 3),
                "size staging Events"
            );
            const HcommCcuResDescHandle descriptors[]{staging_descriptor};
            check(HcommCcuInsCreate(descriptors, 1, &staging), "HcommCcuInsCreate(staging Events)");
        } catch (...) {
            (void)HcommCcuInsResDescDestroy(staging_descriptor);
            throw;
        }
        check(HcommCcuInsResDescDestroy(staging_descriptor), "destroy staging resource descriptor");
        try {
            HcommDomainRegistrationSdk sizing(staging, die);
            for (uint32_t i = 0; i < kernels.size(); ++i) {
                std::array<CcuEventHandle, 3> events{};
                for (auto &event : events)
                    check(HcommCcuEventAlloc(staging, die, 1, &event), "allocate sizing Event");
                const auto binding = binding_for(
                    domain_rank, static_cast<uint32_t>(rank_ids.size()), backend->channels,
                    selected_ccu_id == UINT32_MAX ? i : selected_ccu_id, events
                );
                const void *arguments[] = {&binding};
                check(
                    sizing.query_resources(kernels[i].entry, arguments, SIMPLER_CCU_REGISTRATION_ARGUMENT_COUNT),
                    "HcommCcuKernelQueryResReq(sizing)"
                );
            }

            HcommCcuResDescHandle descriptor{};
            check(HcommCcuInsResDescCreate(die, &descriptor), "HcommCcuInsResDescCreate(sized)");
            try {
                for (size_t type = 0; type < sizing.required_resources().size(); ++type) {
                    uint64_t count = sizing.required_resources()[type];
                    if (type == HCOMM_CCU_RES_TYPE_EVENT) count += kernels.size() * 3;
                    if (count > std::numeric_limits<uint32_t>::max())
                        throw std::overflow_error("CCU resource requirement exceeds SDK width");
                    check(
                        HcommCcuInsResDescSetNum(
                            descriptor, static_cast<HcommCcuResType>(type), static_cast<uint32_t>(count)
                        ),
                        "HcommCcuInsResDescSetNum"
                    );
                }
                check(HcommCcuInsDestroy(staging), "HcommCcuInsDestroy(staging)");
                staging = 0;
                const HcommCcuResDescHandle descriptors[] = {descriptor};
                check(HcommCcuInsCreate(descriptors, 1, &backend->unassigned_instance), "HcommCcuInsCreate(sized)");
            } catch (...) {
                (void)HcommCcuInsResDescDestroy(descriptor);
                throw;
            }
            check(HcommCcuInsResDescDestroy(descriptor), "HcommCcuInsResDescDestroy(sized)");
        } catch (...) {
            throw;
        }

        DomainRegistrationRequest request{};
        request.domain_id = domain_id;
        request.rank_id = domain_rank;
        request.rank_count = static_cast<uint32_t>(rank_ids.size());
        request.channels = backend->channels;
        request.program_namespace = program_namespace;
        if (selected_ccu_id != UINT32_MAX) request.ccu_ids = {selected_ccu_id};
        std::vector<HcommPreparedMission> missions;
        missions.reserve(kernels.size());
        for (uint32_t i = 0; i < kernels.size(); ++i) {
            std::array<CcuEventHandle, 3> events{};
            std::array<uint64_t, 3> addresses{};
            for (uint32_t j = 0; j < 3; ++j) {
                check(HcommCcuEventAlloc(backend->unassigned_instance, die, 1, &events[j]), "allocate CCU Event");
                check(HcommCcuEventGetAddr(events[j], 0, &addresses[j]), "map CCU Event");
            }
            const auto &kernel = kernels[i];
            request.missions.push_back({events[0], events[1], events[2]});
            HcommPreparedMission mission{};
            mission.ccu_id = selected_ccu_id == UINT32_MAX ? i : selected_ccu_id;
            mission.kernel_id = kernel.record.kernel_id;
            mission.module_index = kernel_modules[i];
            mission.ready_event_handle = events[0];
            mission.trigger_event_handle = events[1];
            mission.done_event_handle = events[2];
            mission.ready_gate_address = addresses[0];
            mission.trigger_gate_address = addresses[1];
            mission.done_gate_address = addresses[2];
            mission.parameter_size = kernel.record.parameter_size;
            mission.parameter_alignment = kernel.record.parameter_alignment;
            missions.push_back(mission);
        }

        HcommDomainRegistrationSdk registration(backend->unassigned_instance, die);
        const auto registered = register_domain_kernels(kernels, request, registration);
        for (auto &mission : missions) {
            mission.program_handle = registered.at(&mission - missions.data()).program_handle;
            if (mission.program_handle == 0) throw std::runtime_error("missing registered CCU mission program");
            LOG_INFO(
                "[ccu] HCOMM register domain=%llu ccu_id=%u program=%llu", static_cast<unsigned long long>(domain_id),
                mission.ccu_id, static_cast<unsigned long long>(mission.program_handle)
            );
        }

        check(aclrtCreateStream(&backend->trigger_stream), "aclrtCreateStream(CCU trigger)");
        const std::string binary_path = sibling_trigger_binary();
        check(
            aclrtBinaryLoadFromFile(binary_path.c_str(), nullptr, &backend->trigger_binary),
            "aclrtBinaryLoadFromFile(CCU trigger)"
        );
        check(
            aclrtBinaryGetFunction(backend->trigger_binary, "simpler_ccu_event_trigger", &backend->trigger_function),
            "aclrtBinaryGetFunction(CCU trigger)"
        );
        check(HcclCommAssignCcuIns(backend->communicator, backend->unassigned_instance), "HcclCommAssignCcuIns");
        backend->instance_assigned = true;
        owner->set_registered_kernels(registered);
        return missions;
    } catch (...) {
        // Keep the owner attached to the allocation when SDK cleanup cannot be confirmed.
        if (owner->close()) {
            owner.reset();
            session = nullptr;
        }
        throw;
    }
}

}  // namespace simpler::ccu
