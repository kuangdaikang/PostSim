/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "congestion_unaware/PhysicalNetwork.hh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

using namespace AstraSim;
using namespace AstraSimAnalyticalCongestionUnaware;
using namespace NetworkAnalytical;

PhysicalNetwork::PhysicalNetwork(const YAML::Node& config, const int ranks) {
    const auto nodes = config["nodes"];
    const auto mapping = config["rank_to_node"];
    const auto edges = config["links"];
    if (!nodes.IsSequence() || !mapping.IsSequence() || !edges.IsSequence() ||
        mapping.size() != static_cast<size_t>(ranks)) {
        throw std::invalid_argument("physical_network requires nodes, links and one rank_to_node entry per NPU");
    }

    std::map<int, int> indices;
    std::vector<int> ids;
    std::vector<std::string> kinds;
    for (const auto& node : nodes) {
        const auto id = node["id"].as<int>();
        const auto kind = node["kind"].as<std::string>();
        if (id < 0 || !indices.emplace(id, ids.size()).second ||
            (kind != "gpu" && kind != "switch" && kind != "nvswitch")) {
            throw std::invalid_argument("Invalid or duplicate physical network node");
        }
        ids.push_back(id);
        kinds.push_back(kind);
    }
    std::vector<int> rank_nodes;
    std::set<int> mapped_nodes;
    for (const auto& value : mapping) {
        const auto id = value.as<int>();
        const auto node = indices.find(id);
        if (node == indices.end() || kinds[node->second] != "gpu" ||
            !mapped_nodes.insert(id).second) {
            throw std::invalid_argument("rank_to_node must map NPUs to distinct physical GPUs");
        }
        rank_nodes.push_back(node->second);
    }

    const auto read_cost = [](const YAML::Node& value) {
        const auto bandwidth = value["bandwidth_bytes_per_s"].as<double>();
        const auto latency = value["latency_ns"].as<double>();
        if (!std::isfinite(bandwidth) || bandwidth <= 0 ||
            !std::isfinite(latency) || latency < 0) {
            throw std::invalid_argument("Physical links require positive finite bandwidth and nonnegative finite latency");
        }
        return Cost{bandwidth / 1e9, latency};
    };
    const std::map<std::string, ComType> collective_names = {
        {"all_reduce", ComType::All_Reduce},
        {"all_gather", ComType::All_Gather},
        {"reduce_scatter", ComType::Reduce_Scatter},
        {"all_to_all", ComType::All_to_All}};
    // Each adjacency entry stores the neighbour and the shared bidirectional
    // link index. Link weights never affect the native shortest-hop routing.
    std::vector<std::vector<std::pair<int, int>>> adjacency(nodes.size());
    std::set<std::pair<int, int>> connected;
    for (const auto& edge : edges) {
        const auto source = indices.find(edge["source"].as<int>());
        const auto target = indices.find(edge["target"].as<int>());
        if (source == indices.end() || target == indices.end() || source == target) {
            throw std::invalid_argument("Physical link endpoints must be distinct declared nodes");
        }
        const auto src = source->second;
        const auto dst = target->second;
        if (!connected.emplace(std::min(src, dst), std::max(src, dst)).second) {
            throw std::invalid_argument("Duplicate bidirectional physical link");
        }
        Link link{read_cost(edge), {}};
        const auto overrides = edge["collective_overrides"];
        if (overrides && !overrides.IsMap()) {
            throw std::invalid_argument("Physical collective_overrides must be a map");
        }
        if (overrides) {
            for (const auto& entry : overrides) {
                const auto name = collective_names.find(entry.first.as<std::string>());
                if (name == collective_names.end() ||
                    !link.collective_overrides.emplace(name->second, read_cost(entry.second)).second) {
                    throw std::invalid_argument("Unknown or duplicate physical collective override");
                }
            }
        }
        const auto index = static_cast<int>(links.size());
        links.push_back(std::move(link));
        adjacency[src].emplace_back(dst, index);
        adjacency[dst].emplace_back(src, index);
    }

    routes.resize(ranks, std::vector<std::vector<int>>(ranks));
    for (int dst_rank = 0; dst_rank < ranks; ++dst_rank) {
        const auto destination = rank_nodes[dst_rank];
        std::vector<int> distance(nodes.size(), -1);
        std::vector<std::vector<std::pair<int, int>>> next_hops(nodes.size());
        std::vector<int> queue{destination};
        distance[destination] = 0;
        for (size_t i = 0; i < queue.size(); ++i) {
            const auto current = queue[i];
            for (const auto& [neighbour, link] : adjacency[current]) {
                if (distance[neighbour] == -1) {
                    distance[neighbour] = distance[current] + 1;
                    if (kinds[neighbour] != "gpu") {
                        queue.push_back(neighbour);
                    }
                }
                if (distance[neighbour] != distance[current] + 1) {
                    continue;
                }
                // Match SimAI CalculateRoute: among shortest paths, prefer
                // an NVSwitch next hop. FlowSim requires the result to be unique.
                auto& candidates = next_hops[neighbour];
                if (!candidates.empty()) {
                    const auto previous_is_nv = kinds[candidates.front().first] == "nvswitch";
                    const auto current_is_nv = kinds[current] == "nvswitch";
                    if (previous_is_nv && !current_is_nv) {
                        continue;
                    }
                    if (current_is_nv && !previous_is_nv) {
                        candidates.clear();
                    }
                }
                candidates.emplace_back(current, link);
            }
        }
        for (int src_rank = 0; src_rank < ranks; ++src_rank) {
            auto current = rank_nodes[src_rank];
            while (current != destination) {
                const auto& candidates = next_hops[current];
                if (candidates.size() != 1) {
                    throw std::invalid_argument("Physical network requires a unique shortest route from GPU " +
                        std::to_string(ids[rank_nodes[src_rank]]) + " to GPU " +
                        std::to_string(ids[destination]) +
                        (candidates.empty() ? ": disconnected" : ": ambiguous next hop"));
                }
                routes[src_rank][dst_rank].push_back(candidates.front().second);
                current = candidates.front().first;
            }
        }
    }
}

EventTime PhysicalNetwork::send(const int src, const int dst, const uint64_t bytes,
                               const ComType collective) const {
    assert(src >= 0 && static_cast<size_t>(src) < routes.size());
    assert(dst >= 0 && static_cast<size_t>(dst) < routes.size());
    assert(src != dst && bytes > 0);
    auto bandwidth = std::numeric_limits<double>::infinity();
    double latency = 0;
    for (const auto index : routes[src][dst]) {
        const auto& link = links[index];
        const auto selected = link.collective_overrides.find(collective);
        const auto& cost = selected == link.collective_overrides.end() ? link.common : selected->second;
        bandwidth = std::min(bandwidth, cost.bandwidth_bytes_per_ns);
        latency += cost.latency_ns;
    }
    // Preserve the analytical backend's cut-through, congestion-unaware model.
    // Endpoint and local reduction work remain in ASTRA's existing MemBus path.
    return static_cast<EventTime>(latency + static_cast<double>(bytes) / bandwidth);
}
