// PostSim interface adapter; allocation and flow progress run in upstream Topology.cc.
#include "FlowSim.h"
#include "../flowsim/Topology.h"
#include "ns3/core-module.h"
#include <map>
#include <stdexcept>

struct PostSimFlowSim::Impl {
  std::shared_ptr<EventQueue> queue = std::make_shared<EventQueue>();
  Topology topology;
  std::map<LinkKey, uint64_t> delays;

  Impl(int devices, int gpus) : topology(devices, gpus) {
    Topology::set_event_queue(queue);
  }
  ~Impl() { queue->clear_all_events(); }

  struct Completion {
    uint64_t propagation_ns;
    std::function<void()> sent, received;
  };

  static void Serialized(void* argument) {
    std::unique_ptr<Completion> done(static_cast<Completion*>(argument));
    // Native qp_finish is ACK-visible; the upstream core releases links first.
    ns3::Simulator::Schedule(ns3::NanoSeconds(done->propagation_ns), done->received);
    done->sent();
  }
};

PostSimFlowSim::PostSimFlowSim(int devices, int gpus)
    : impl(std::make_unique<Impl>(devices, gpus)) {}

PostSimFlowSim::~PostSimFlowSim() = default;

void PostSimFlowSim::AddLink(LinkKey key, uint64_t bits_per_second, uint64_t delay_ns) {
  if (bits_per_second == 0)
    throw std::runtime_error("FlowSim link bandwidth must be positive");
  if (impl->delays.emplace(key, delay_ns).second) {
    // Upstream rates are GB/s = bytes/ns; directions are independent.
    // Propagation belongs to ACK visibility, not serialization occupancy.
    impl->topology.connect(key.first, key.second, bits_per_second / 8e9, 0, false);
  }
}

void PostSimFlowSim::Send(uint64_t bytes, std::vector<LinkKey> links,
                          std::function<void()> sent, std::function<void()> received) {
  uint64_t propagation_ns = 0;
  for (const auto& key : links) propagation_ns += 2 * impl->delays.at(key);
  if (links.empty() || bytes == 0) {
    ns3::Simulator::ScheduleNow(sent);
    ns3::Simulator::Schedule(ns3::NanoSeconds(propagation_ns), received);
    return;
  }
  Route route{impl->topology.get_device(links.front().first)};
  for (const auto& key : links) route.push_back(impl->topology.get_device(key.second));
  auto done = std::make_unique<Impl::Completion>(
      Impl::Completion{propagation_ns, std::move(sent), std::move(received)});
  auto chunk = std::make_unique<Chunk>(bytes, std::move(route), &Impl::Serialized, done.get());
  done.release(); // The completion callback owns this context until serialization ends.
  impl->topology.send_with_batching(std::move(chunk));
}
