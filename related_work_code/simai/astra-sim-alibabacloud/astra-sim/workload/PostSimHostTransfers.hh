// Shared PostSim host-link model. Bandwidth is bytes/ns; time is ns.
// Backend adapters supply only the clock and a cancellable timer.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace PostSim {
class HostTransfers {
 public:
  using Cancel = std::function<void()>;
  using Schedule = std::function<Cancel(int64_t, std::function<void()>)>;
  HostTransfers(std::function<int64_t()> clock, Schedule schedule)
      : clock(std::move(clock)), schedule_event(std::move(schedule)) {}
  struct Resource { double bandwidth; int64_t latency; };
  std::map<int, Resource> resources;

  void configure(int id, double bandwidth, int64_t latency) {
    if (!std::isfinite(bandwidth) || bandwidth <= 0) throw std::invalid_argument("invalid transfer bandwidth");
    auto old = resources.find(id);
    if (old != resources.end() &&
        (old->second.bandwidth != bandwidth || old->second.latency != latency)) {
      throw std::invalid_argument("ranks disagree on transfer resources");
    }
    resources[id] = {bandwidth, latency};
  }

  int64_t latency(const std::vector<int>& path) const {
    int64_t result = 0;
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
  std::function<int64_t()> clock;
  Schedule schedule_event;
  Cancel cancel;

  void advance() {
    int64_t now = clock();
    for (auto& entry : flows) entry.second.remaining -= entry.second.rate * (now - last_time);
    last_time = now;
  }

  void schedule() {
    if (cancel) { cancel(); cancel = {}; }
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
      if (!std::isfinite(delta)) throw std::invalid_argument("transfer without a resource path");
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
      if (entry.second.rate <= 0) throw std::invalid_argument("transfer cannot make progress");
      next = std::min(next, entry.second.remaining / entry.second.rate);
    }
    const int64_t delay = static_cast<int64_t>(std::max(0.0, std::ceil(next)));
    cancel = schedule_event(delay, [this]() { cancel = {}; finish(); });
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
}
