// SimCCL transport bridge to the compiled upstream FlowSim core in ../flowsim.
#ifndef POSTSIM_FLOW_SIM_H
#define POSTSIM_FLOW_SIM_H

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

class PostSimFlowSim {
public:
  using LinkKey = std::pair<int, int>;

  PostSimFlowSim(int device_count, int gpu_count);
  ~PostSimFlowSim();
  void AddLink(LinkKey key, uint64_t bits_per_second, uint64_t delay_ns);
  void Send(uint64_t bytes, std::vector<LinkKey> route,
            std::function<void()> sent, std::function<void()> received);

private:
  // Keep upstream global type aliases out of the SimAI/ns-3 entry translation unit.
  struct Impl;
  std::unique_ptr<Impl> impl;
};
#endif
