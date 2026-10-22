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
  std::ifstream input(path);
  std::string tag, line;
  int ranks, count;
  if (!(input >> tag >> ranks >> count) || (tag != "POSTSIM_DAG_V1" && tag != "POSTSIM_DAG_V2") ||
      ranks != sys->all_gpus[0] || count < ranks) {
    invalid("invalid header or GPU count");
  }
  bool transfer_format = tag == "POSTSIM_DAG_V2";
  std::set<int> resource_ids;
  if (transfer_format) {
    const char* single_lp = std::getenv("POSTSIM_NATIVE_SINGLE_LP");
    if (!single_lp || std::string(single_lp) != "1") invalid("shared transfers require a single logical partition");
    int resources;
    if (!(input >> resources) || resources < 1) invalid("missing transfer resources");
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
  }
  std::getline(input, line);
  std::set<int> identifiers;
  for (int i = 0; i < count; ++i) {
    if (!std::getline(input, line)) invalid("missing node");
    std::istringstream row(line);
    Node node;
    int id, rank, notify, dependencies;
    if (!(row >> id >> rank >> node.kind >> node.duration >> node.bytes >>
          node.collective >> notify >> dependencies) || id < 1 || rank < 0 ||
        rank >= ranks || dependencies < 0 || !identifiers.insert(id).second ||
        (notify != 0 && notify != 1)) {
      invalid("invalid node fields");
    }
    node.notify = notify;
    bool timed = node.kind == "compute" || node.kind == "host";
    bool transfer = node.kind == "transfer";
    if (timed ? (node.bytes != 0 || node.collective != -1)
                : transfer ? (node.duration != 0 || node.bytes == 0 || node.collective != -1)
                : (node.duration != 0 || node.bytes == 0 || node.collective < 0 ||
                   (node.kind != "all_reduce" && node.kind != "all_gather" &&
                    node.kind != "reduce_scatter"))) {
      invalid("unsupported node kind, cost or collective");
    }
    for (int j = 0; j < dependencies; ++j) {
      int parent;
      if (!(row >> parent)) invalid("missing dependency");
      node.parents.push_back(parent);
    }
    if (transfer_format) {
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
    if (row >> tag) invalid("unexpected node field");
    if (rank == sys->id) nodes.emplace(id, std::move(node));
  }
  if (input >> tag) invalid("unexpected trailing input");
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
  if (sys->id < ranks && nodes.empty()) invalid("missing GPU graph");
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
  if (node.collective >= 0) ++next_collective;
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
        (communication_busy || node.collective != next_collective)) {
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
      // This explicit context is used only while native flow models are generated.
      sys->workload->index = node.collective;
      const std::vector<bool> dimensions(sys->physical_dims.size(), true);
      DataSet* dataset;
      if (node.kind == "all_gather") {
        // Public payload is local input; SimCCL expects the full gathered size.
        dataset = sys->generate_all_gather(node.bytes * sys->all_gpus[0], dimensions,
                                          SchedulingPolicy::None, node.collective);
      } else if (node.kind == "reduce_scatter") {
        dataset = sys->generate_reduce_scatter(node.bytes, dimensions,
                                               SchedulingPolicy::None, node.collective);
      } else {
        dataset = sys->generate_all_reduce(node.bytes, dimensions,
                                           SchedulingPolicy::None, node.collective);
      }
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
