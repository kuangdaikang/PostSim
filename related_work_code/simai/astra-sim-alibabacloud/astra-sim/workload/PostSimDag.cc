#include "PostSimDag.hh"
#include "PostSimEvents.hh"
#include "astra-sim/system/DataSet.hh"
#include "astra-sim/system/IntData.hh"
#include "astra-sim/system/Sys.hh"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#ifdef NS3_MTP
#include "ns3/core-module.h"
#endif

namespace AstraSim {
namespace {
[[noreturn]] void invalid(const std::string& message) {
  std::cerr << "PostSim DAG: " << message << std::endl;
  std::exit(EXIT_FAILURE);
}
#ifdef NS3_MTP
// This pool runs on the same single-LP ns-3 clock as SimCCL. It models
// pipelined host links, not PCIe packets or CPU submission service.
class HostTransfers {
 public:
  struct Resource { double bandwidth; Tick latency; };
  std::map<int, Resource> resources;

  void configure(int id, double bandwidth, Tick latency) {
    if (!std::isfinite(bandwidth) || bandwidth <= 0) invalid("invalid transfer bandwidth");
    auto old = resources.find(id);
    if (old != resources.end() &&
        (old->second.bandwidth != bandwidth || old->second.latency != latency)) {
      invalid("ranks disagree on transfer resources");
    }
    resources[id] = {bandwidth, latency};
  }

  Tick latency(const std::vector<int>& path) const {
    Tick result = 0;
    for (int id : path) result += resources.at(id).latency;
    return result;
  }

  void start(uint64_t bytes, const std::vector<int>& path, std::function<void()> done) {
    advance();
    flows.emplace(next_id++, Flow{static_cast<double>(bytes), 0, path, std::move(done)});
    schedule();
  }

 private:
  struct Flow {
    double remaining, rate;
    std::vector<int> path;
    std::function<void()> done;
  };
  std::map<int, Flow> flows;
  int next_id = 0;
  int64_t last_time = 0;
  ns3::EventId completion;

  void advance() {
    int64_t now = ns3::Simulator::Now().GetNanoSeconds();
    for (auto& entry : flows) entry.second.remaining -= entry.second.rate * (now - last_time);
    last_time = now;
  }

  void schedule() {
    ns3::Simulator::Cancel(completion);
    if (flows.empty()) return;
    // Progressive filling gives max-min fairness even when paths have
    // different private bottlenecks and share only some links.
    std::set<int> active;
    std::map<int, double> residual;
    for (auto& entry : flows) { entry.second.rate = 0; active.insert(entry.first); }
    for (const auto& entry : resources) residual[entry.first] = entry.second.bandwidth;
    while (!active.empty()) {
      std::map<int, int> users;
      for (int id : active) for (int link : flows.at(id).path) ++users[link];
      double delta = std::numeric_limits<double>::infinity();
      for (const auto& entry : users) delta = std::min(delta, residual.at(entry.first) / entry.second);
      if (!std::isfinite(delta)) invalid("transfer without a resource path");
      for (int id : active) flows.at(id).rate += delta;
      std::set<int> saturated;
      for (const auto& entry : users) {
        residual[entry.first] -= delta * entry.second;
        if (residual[entry.first] <= resources.at(entry.first).bandwidth * 1e-12) saturated.insert(entry.first);
      }
      for (auto it = active.begin(); it != active.end();) {
        const auto& path = flows.at(*it).path;
        if (std::any_of(path.begin(), path.end(), [&](int link) { return saturated.count(link); })) {
          it = active.erase(it);
        } else ++it;
      }
    }
    double next = std::numeric_limits<double>::infinity();
    for (const auto& entry : flows) {
      if (entry.second.rate <= 0) invalid("transfer cannot make progress");
      next = std::min(next, entry.second.remaining / entry.second.rate);
    }
    const int64_t delay = static_cast<int64_t>(std::max(0.0, std::ceil(next)));
    completion = ns3::Simulator::Schedule(ns3::NanoSeconds(delay), &HostTransfers::finish, this);
  }

  void finish() {
    advance();
    std::vector<std::function<void()>> completed;
    for (auto it = flows.begin(); it != flows.end();) {
      if (it->second.remaining <= 1e-6) {
        completed.push_back(std::move(it->second.done));
        it = flows.erase(it);
      } else ++it;
    }
    // No native time elapses in callbacks; newly submitted dependent copies
    // participate in the same bandwidth update.
    for (auto& done : completed) done();
    schedule();
  }
};
HostTransfers host_transfers;
#endif
}

PostSimDag::PostSimDag(Sys* sys, const std::string& path) : sys(sys) {
#ifndef NS3_MTP
  invalid("this frontend requires the native ns-3/MTP build");
#endif
  // Sys instances are constructed sequentially before simulation starts.
  // Parse one global graph, then transfer each rank's nodes without copying.
  static std::map<std::string, ParsedGraph> parsed_graphs;
  auto found = parsed_graphs.find(path);
  if (found == parsed_graphs.end()) {
    found = parsed_graphs.emplace(path, load(path, sys->all_gpus[0])).first;
  }
  auto& graph = found->second;
  if (graph.gpu_count != sys->all_gpus[0]) invalid("ranks disagree on GPU count");
  groups = graph.groups;
  // Switch Sys instances have no GPU operations, but still finish normally.
  if (sys->id < graph.gpu_count) nodes = std::move(graph.rank_nodes.at(sys->id));
  for (auto& entry : nodes) {
    auto& node = entry.second;
    node.remaining = node.parents.size();
    for (int parent : node.parents) {
      auto found = nodes.find(parent);
      if (found == nodes.end()) invalid("dependency must name a node on the same rank");
      found->second.children.push_back(entry.first);
    }
    if (node.remaining == 0) ready.insert(entry.first);
  }
}

PostSimDag::ParsedGraph PostSimDag::load(const std::string& path, int gpu_count) {
  std::ifstream input(path);
  std::string tag, line;
  int ranks, count, resources, group_count;
  if (!(input >> tag >> ranks >> count >> resources >> group_count) || tag != "POSTSIM_DAG_V4" ||
      ranks != gpu_count || count < 1 || resources < 0 || group_count < 1) {
    invalid("invalid header or GPU count");
  }
  ParsedGraph graph;
  graph.gpu_count = ranks;
  graph.rank_nodes.resize(ranks);
  std::map<int, Group> groups;
  std::set<int> resource_ids;
  if (resources) {
    const char* single_lp = std::getenv("POSTSIM_NATIVE_SINGLE_LP");
    if (!single_lp || std::string(single_lp) != "1") invalid("shared transfers require a single logical partition");
  }
  for (int i = 0; i < resources; ++i) {
    int id;
    double bandwidth;
    int64_t latency;
    if (!(input >> id >> bandwidth >> latency) || id < 0 || latency < 0 ||
        !resource_ids.insert(id).second) invalid("invalid transfer resource");
#ifdef NS3_MTP
    host_transfers.configure(id, bandwidth, latency);
#endif
  }
  for (int i = 0; i < group_count; ++i) {
    int id, size;
    Group group;
    if (!(input >> id >> group.strategy >> size) || id < 0 || size < 1 || groups.count(id) ||
        (group.strategy != MockNccl::TP && group.strategy != MockNccl::DP &&
         group.strategy != MockNccl::EP && group.strategy != MockNccl::DP_EP))
      invalid("invalid communication group");
    std::set<int> members;
    for (int j = 0; j < size; ++j) {
      int rank;
      if (!(input >> rank) || rank < 0 || rank >= ranks || !members.insert(rank).second)
        invalid("invalid communicator member");
      group.members.push_back(rank);
    }
    groups.emplace(id, std::move(group));
  }
  std::getline(input, line);
  std::set<int> identifiers;
  for (int i = 0; i < count; ++i) {
    if (!std::getline(input, line)) invalid("missing node");
    std::istringstream row(line);
    Node node;
    int id, rank, notify, dependencies;
    if (!(row >> id >> rank >> node.kind >> node.duration >> node.bytes >>
          node.group >> node.sequence >> node.collective >> notify >> dependencies) || id < 1 || rank < 0 ||
        rank >= ranks || dependencies < 0 || !identifiers.insert(id).second ||
        (notify != 0 && notify != 1)) {
      invalid("invalid node fields");
    }
    node.notify = notify;
    bool timed = node.kind == "compute" || node.kind == "host";
    bool transfer = node.kind == "transfer";
    if (timed ? (node.bytes != 0 || node.collective != -1 || node.group != -1 || node.sequence != -1)
                : transfer ? (node.duration != 0 || node.bytes == 0 || node.collective != -1 || node.group != -1 || node.sequence != -1)
                : (node.duration != 0 || node.collective < 0 || node.sequence < 0 || !groups.count(node.group) ||
                   (node.kind != "all_reduce" && node.kind != "all_gather" &&
                    node.kind != "reduce_scatter" && node.kind != "all_to_all"))) {
      invalid("unsupported node kind, cost or collective");
    }
    if (!timed && !transfer) {
      const auto& members = groups.at(node.group).members;
      if (members.size() < 2 || std::find(members.begin(), members.end(), rank) == members.end())
        invalid("collective rank is outside its communicator");
    }
    for (int j = 0; j < dependencies; ++j) {
      int parent;
      if (!(row >> parent)) invalid("missing dependency");
      node.parents.push_back(parent);
    }
    {
      int links;
      if (!(row >> links) || links < 0) invalid("missing transfer path");
      std::set<int> unique;
      for (int j = 0; j < links; ++j) {
        int link;
        if (!(row >> link) || !resource_ids.count(link) || !unique.insert(link).second)
          invalid("invalid transfer path");
        node.transfer_path.push_back(link);
      }
    }
    if (transfer != !node.transfer_path.empty()) invalid("only transfers must name a resource path");
    int peers;
    if (!(row >> peers) || peers < 0) invalid("missing peer-byte matrix size");
    if (peers) {
      if (node.kind != "all_to_all" || peers != groups.at(node.group).members.size())
        invalid("peer-byte matrix must match an AllToAll communicator");
      node.peer_bytes.resize(peers, std::vector<uint64_t>(peers));
      for (auto& bytes : node.peer_bytes) {
        for (auto& value : bytes) {
          if (!(row >> value)) invalid("missing peer-byte matrix value");
        }
      }
      const auto& members = groups.at(node.group).members;
      size_t local = std::find(members.begin(), members.end(), rank) - members.begin();
      uint64_t total = 0;
      for (uint64_t value : node.peer_bytes[local]) {
        if (value > std::numeric_limits<uint64_t>::max() - total) invalid("peer-byte row overflow");
        total += value;
      }
      if (total != node.bytes) invalid("AllToAll payload must equal its rank's peer-byte row");
    } else if (!timed && !transfer && node.bytes == 0) {
      invalid("zero collective payload requires a peer-byte matrix");
    }
    if (row >> tag) invalid("unexpected node field");
    graph.rank_nodes[rank].emplace(id, std::move(node));
  }
  if (input >> tag) invalid("unexpected trailing input");
  graph.groups = std::make_shared<const std::map<int, Group>>(std::move(groups));
  return graph;
}

void PostSimDag::call(EventType event, CallData* data) {
  if (event == EventType::Fwd_Comm_Finished) {
    // Finish after DataSet::notify_stream_finished and native stream cleanup return.
    sys->register_event(this, EventType::Fwd_Comm_Finished_After_Delay, data, 0);
    return;
  }
  if (event == EventType::Fwd_Comm_Finished_After_Delay) {
    int dataset_id = static_cast<IntData*>(data)->data;
    auto found = datasets.find(dataset_id);
    if (found == datasets.end()) invalid("unknown collective completion");
    int id = found->second.first;
    DataSet* dataset = found->second.second;
    sys->increase_finished_streams(dataset->total_streams);
    delete dataset;
    datasets.erase(found);
    delete data;
    communication_busy = false;
    complete(id);
  } else if (event == EventType::Workload_Wait) {
    int id = static_cast<IntData*>(data)->data;
    delete data;
    if (nodes.at(id).kind == "transfer") {
      auto& node = nodes.at(id);
      if (!node.transfer_started) {
        node.transfer_started = true;
#ifdef NS3_MTP
        host_transfers.start(node.bytes, node.transfer_path, [this, id]() { transfer_finished(id); });
#endif
        return;
      }
      copy_busy = false;
    } else if (nodes.at(id).kind == "host") host_busy = false;
    else if (nodes.at(id).collective >= 0) communication_busy = false;
    else compute_busy = false;
    complete(id);
  }
  issue_ready();
}

void PostSimDag::transfer_finished(int id) {
  // Re-enter Sys so its completion check also runs when a graph ends in a copy.
  // The fluid pool never deletes a Sys while invoking its native callbacks.
  Tick delay = 0;
  sys->try_register_event(this, EventType::Workload_Wait, new IntData(id), delay);
}

void PostSimDag::complete(int id) {
  auto& node = nodes.at(id);
  PostSimEvents::complete(sys->id, node.notification);
  if (node.collective >= 0) ++next_collective[node.group];
  ++completed;
  for (int child : node.children) {
    if (--nodes.at(child).remaining == 0) ready.insert(child);
  }
}

void PostSimDag::issue_ready() {
  for (auto entry = ready.begin(); entry != ready.end();) {
    int id = *entry;
    auto& node = nodes.at(id);
    bool compute = node.kind == "compute";
    bool host = node.kind == "host";
    bool transfer = node.kind == "transfer";
    if (host ? host_busy : compute ? compute_busy : transfer ? copy_busy :
        (communication_busy || node.sequence != next_collective[node.group])) {
      ++entry;
      continue;
    }
    entry = ready.erase(entry);
    if (node.notify) {
      node.notification = PostSimEvents::start(sys, id, "node" + std::to_string(id),
          "dag", host ? "host" : compute ? "compute" : transfer ? "transfer" : "communication",
          node.bytes, node.duration);
    }
    if (compute || host) {
      if (host) host_busy = true;
      else compute_busy = true;
      Tick delay = node.duration;
      sys->try_register_event(this, EventType::Workload_Wait, new IntData(id), delay);
    } else if (transfer) {
      copy_busy = true;
#ifdef NS3_MTP
      Tick latency = host_transfers.latency(node.transfer_path);
      sys->try_register_event(this, EventType::Workload_Wait, new IntData(id),
                              latency);
#endif
    } else {
      communication_busy = true;
      const auto& group = groups->at(node.group);
      if (!node.peer_bytes.empty()) {
        size_t local = std::find(group.members.begin(), group.members.end(), sys->id) - group.members.begin();
        bool remote = false;
        for (size_t peer = 0; peer < group.members.size(); ++peer) {
          if (peer != local && (node.peer_bytes[local][peer] || node.peer_bytes[peer][local])) remote = true;
        }
        // A self-only participant has no network flow. Keep its DAG completion
        // event, but never fabricate a byte or skip a receive-only participant.
        if (!remote) {
          Tick delay = 0;
          sys->try_register_event(this, EventType::Workload_Wait, new IntData(id), delay);
          continue;
        }
      }
      ComType kind = node.kind == "all_gather" ? ComType::All_Gather :
                     node.kind == "reduce_scatter" ? ComType::Reduce_Scatter :
                     node.kind == "all_to_all" ? ComType::All_to_All : ComType::All_Reduce;
      DataSet* dataset = sys->generate_postsim_collective(node.group,
          static_cast<MockNccl::GroupType>(group.strategy), group.members,
          kind, node.bytes, node.collective, node.peer_bytes);
      if (!dataset->active) invalid("native collective did not create streams");
      datasets.emplace(dataset->my_id, std::make_pair(id, dataset));
      dataset->set_notifier(this, EventType::Fwd_Comm_Finished);
    }
  }
  if (!compute_busy && !host_busy && !copy_busy && !communication_busy && completed != nodes.size()) {
    invalid("cyclic or unsatisfied dependencies");
  }
  if (!finished && completed == nodes.size()) {
    if (sys->streams_injected != sys->streams_finished) invalid("unfinished native streams");
    finished = true;
    PostSimEvents::rank_finished(sys);
    sys->workload_finished();
  }
}
}  // namespace AstraSim
