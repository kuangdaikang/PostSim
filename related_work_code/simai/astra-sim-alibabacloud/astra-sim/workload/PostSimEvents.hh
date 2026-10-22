// Optional synchronous notifications; native scheduling and cost models stay unchanged.
#ifndef POSTSIM_EVENTS_HH
#define POSTSIM_EVENTS_HH
#include "astra-sim/system/Sys.hh"
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

namespace AstraSim {
class PostSimEvents {
 public:
  static bool enabled() {
    static bool active = std::getenv("POSTSIM_NATIVE_EVENTS") != nullptr;
    return active;
  }
  static uint64_t start(Sys* sys, int layer, const std::string& name,
                        const char* phase, const char* kind, uint64_t bytes, Tick duration) {
    if (!enabled() || sys->id >= sys->num_gpus) return 0;
    static std::map<int, uint64_t> counters;
    uint64_t id = ++counters[sys->id];
    std::cout << "PostSimTask start " << sys->id << ' ' << id << ' ' << Sys::boostedTick()
              << ' ' << layer << ' ' << name << ' ' << phase << ' ' << kind << ' '
              << bytes << ' ' << duration << std::endl;
    acknowledge();
    return id;
  }
  static void complete(int rank, uint64_t id) {
    if (id == 0) return;
    std::cout << "PostSimTask complete " << rank << ' ' << id << ' ' << Sys::boostedTick() << std::endl;
    acknowledge();
  }
  static void rank_finished(Sys* sys) {
    if (!enabled() || sys->id >= sys->num_gpus) return;
    std::cout << "PostSimRank complete " << sys->id << ' ' << Sys::boostedTick() << std::endl;
    acknowledge();
  }
 private:
  static void acknowledge() {
    std::string answer;
    if (!std::getline(std::cin, answer) || answer != "continue") {
      std::cerr << "PostSim native event acknowledgement failed" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
};
}  // namespace AstraSim
#endif
