// Explicit FSDP2 work; time and communication stay in the native SimAI engine.
#ifndef POSTSIM_DAG_HH
#define POSTSIM_DAG_HH
#include "astra-sim/system/Callable.hh"
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace AstraSim {
class Sys;
class DataSet;

class PostSimDag : public Callable {
 public:
  PostSimDag(Sys* sys, const std::string& path);
  void call(EventType event, CallData* data) override;

 private:
  struct Node {
    std::string kind;
    Tick duration;
    uint64_t bytes;
    int group, sequence, collective;
    bool notify;
    std::vector<int> parents;
    std::vector<int> children;
    std::vector<int> transfer_path;
    std::vector<std::vector<uint64_t>> peer_bytes;
    int remaining = 0;
    uint64_t notification = 0;
    bool transfer_started = false;
  };
  Sys* sys;
  std::map<int, Node> nodes;
  std::set<int> ready;
  std::map<int, std::pair<int, DataSet*>> datasets;
  bool compute_busy = false;
  bool host_busy = false;
  bool copy_busy = false;
  bool communication_busy = false;
  bool finished = false;
  struct Group {
    int strategy;
    std::vector<int> members;
  };
  struct ParsedGraph {
    int gpu_count;
    std::vector<std::map<int, Node>> rank_nodes;
    std::shared_ptr<const std::map<int, Group>> groups;
  };
  static ParsedGraph load(const std::string& path, int gpu_count);
  std::shared_ptr<const std::map<int, Group>> groups;
  std::map<int, int> next_collective;
  size_t completed = 0;
  void issue_ready();
  void complete(int id);
  void transfer_finished(int id);
};
}  // namespace AstraSim
#endif
