/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/common/Logging.hh"
#include "common/CmdLineParser.hh"
#include "congestion_unaware/CongestionUnawareNetworkApi.hh"
#include <astra-network-analytical/common/EventQueue.h>
#include <astra-network-analytical/common/NetworkParser.h>
#include <astra-network-analytical/congestion_unaware/Helper.h>
#include <memory_backend/analytical/AnalyticalMemory.hh>
#include <json/json.hpp>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <deque>
#include "../../../../../../simai/astra-sim-alibabacloud/astra-sim/workload/PostSimHostTransfers.hh"

using namespace AstraSim;
using namespace Analytical;
using namespace AstraSimAnalytical;
using namespace AstraSimAnalyticalCongestionUnaware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionUnaware;
using namespace std;
using json = nlohmann::json;

struct KVTransferCompletion {
    long long id;
    size_t outstanding;
    long long* state_generation;
};

static void complete_kv_message(void* argument) {
    std::unique_ptr<std::shared_ptr<KVTransferCompletion>> owner(
        static_cast<std::shared_ptr<KVTransferCompletion>*>(argument));
    auto& transfer = **owner;
    if (--transfer.outstanding == 0) {
        ++*transfer.state_generation;
        std::cout << "PostSimTransfer " << transfer.id << " " << Sys::boostedTick() << std::endl;
    }
}

// Cancellable timers use the native queue; no secondary simulation clock.
static void complete_timer(void* argument) {
    std::unique_ptr<std::function<void()>> callback(static_cast<std::function<void()>*>(argument));
    (*callback)();
}

static PostSim::HostTransfers::Cancel schedule_timer(
        const std::shared_ptr<EventQueue>& queue, int64_t delay, std::function<void()> callback) {
    auto* pending = new std::function<void()>(std::move(callback));
    queue->schedule_event(queue->get_current_time() + delay, complete_timer, pending);
    return [queue, pending]() {
        if (queue->cancel_event(complete_timer, pending)) delete pending;
    };
}

static std::string save_json_to_tmp(const json& j, const std::string& name) {
  const char* dir = "tmp__mem";
  if (::mkdir(dir, 0755) == -1) {
    if (errno != EEXIST) {
      std::perror("mkdir tmp_mem");
      std::exit(1);
    }
  }
  std::string path = std::string(dir) + "/" + name + ".json";
  std::ofstream ofs(path);
  if (!ofs) {
    std::cerr << "Unable to write tmp file: " << path << "\n";
    std::exit(1);
  }
  ofs << j.dump(2);
  return path;
}

int main(int argc, char* argv[]) {
    // Parse command line arguments
    auto cmd_line_parser = CmdLineParser(argv[0]);
    cmd_line_parser.parse(argc, argv);

    // Get command line arguments
    const auto workload_configuration =
        cmd_line_parser.get<std::string>("workload-configuration");
    const auto comm_group_configuration =
        cmd_line_parser.get<std::string>("comm-group-configuration");
    const auto system_configuration =
        cmd_line_parser.get<std::string>("system-configuration");
    const auto memory_configuration =
        cmd_line_parser.get<std::string>("memory-configuration");
    const auto network_configuration =
        cmd_line_parser.get<std::string>("network-configuration");
    const auto logging_configuration =
        cmd_line_parser.get<std::string>("logging-configuration");
    const auto num_queues_per_dim =
        cmd_line_parser.get<int>("num-queues-per-dim");
    const auto comm_scale = cmd_line_parser.get<double>("comm-scale");
    const auto injection_scale = cmd_line_parser.get<double>("injection-scale");
    const auto rendezvous_protocol =
        cmd_line_parser.get<bool>("rendezvous-protocol");
    auto start_npu_ids =
        cmd_line_parser.get<std::vector<int>>("start-npu-ids");
    auto end_npu_ids =
        cmd_line_parser.get<std::vector<int>>("end-npu-ids");

    // clear vector if default value is used
    if (start_npu_ids.size() == 1 && start_npu_ids[0] == -1) {
      start_npu_ids.clear();
    }
    if (end_npu_ids.size() == 1 && end_npu_ids[0] == -1) {
      end_npu_ids.clear();
    }

    AstraSim::LoggerFactory::init(logging_configuration);

    // Instantiate event queue
    const auto event_queue = std::make_shared<EventQueue>();

    // Generate topology
    const auto network_parser = NetworkParser(network_configuration);
    const auto topology = construct_topology(network_parser);

    // Get topology information
    const auto npus_count = topology->get_npus_count();
    const auto npus_count_per_dim = topology->get_npus_count_per_dim();
    const auto dims_count = topology->get_dims_count();

    // Set up Network API
    CongestionUnawareNetworkApi::set_event_queue(event_queue);
    CongestionUnawareNetworkApi::set_topology(topology);

    // Optional logical link models. Physical bytes, topology and local-memory
    // reductions are unchanged. Operation-specific links support Ring only.
    const auto network_yaml = YAML::LoadFile(network_configuration);
    const auto overrides = network_yaml["collective_networks"];
    if (const auto physical = network_yaml["physical_network"]) {
        if (overrides) {
            throw std::invalid_argument("physical_network uses per-link collective_overrides, not collective_networks");
        }
        CongestionUnawareNetworkApi::set_physical_network(
            std::make_shared<PhysicalNetwork>(physical, npus_count));
    }
    if (overrides) {
        if (!overrides.IsMap()) {
            throw std::invalid_argument("collective_networks must be a map");
        }
        const std::map<std::string, ComType> names = {
            {"all_reduce", ComType::All_Reduce},
            {"all_gather", ComType::All_Gather},
            {"reduce_scatter", ComType::Reduce_Scatter}};
        const std::map<std::string, std::string> implementation_keys = {
            {"all_reduce", "all-reduce-implementation"},
            {"all_gather", "all-gather-implementation"},
            {"reduce_scatter", "reduce-scatter-implementation"}};
        json system_json;
        std::ifstream system_input(system_configuration);
        system_input >> system_json;
        for (const auto& entry : overrides) {
            const auto name = entry.first.as<std::string>();
            if (!names.count(name) || !entry.second.IsScalar()) {
                throw std::invalid_argument("Unknown collective network or invalid path");
            }
            for (const auto& implementation : system_json.at(implementation_keys.at(name))) {
                if (implementation != "ring" && implementation != "oneRing") {
                    throw std::invalid_argument("Collective link overrides require Ring");
                }
            }
            auto path = std::filesystem::path(entry.second.as<std::string>());
            if (path.is_relative()) {
                path = std::filesystem::path(network_configuration).parent_path() / path;
            }
            const auto parser = NetworkParser(path.string());
            if (parser.get_npus_counts_per_dim() != network_parser.get_npus_counts_per_dim() ||
                parser.get_topologies_per_dim() != network_parser.get_topologies_per_dim()) {
                throw std::invalid_argument("Collective network must retain topology and rank dimensions");
            }
            for (const auto bw : parser.get_bandwidths_per_dim()) {
                if (!std::isfinite(bw) || bw <= 0) {
                    throw std::invalid_argument("Invalid collective bandwidth");
                }
            }
            for (const auto latency : parser.get_latencies_per_dim()) {
                if (!std::isfinite(latency) || latency < 0) {
                    throw std::invalid_argument("Invalid collective latency");
                }
            }
            CongestionUnawareNetworkApi::set_collective_topology(
                names.at(name), construct_topology(parser));
        }
    }

    // Create ASTRA-sim related resources
    auto network_apis =
        std::vector<std::unique_ptr<CongestionUnawareNetworkApi>>();
    
    json mem_json;
    std::ifstream rm_ifs(memory_configuration);
    rm_ifs >> mem_json;

    std::vector<std::unique_ptr<AnalyticalMemory>> memory_levels;

    // Check if the configuration is for a single memory type
    const bool is_single =
      mem_json.is_object() &&
      mem_json.contains("memory-type") &&
      mem_json.contains("mem-latency") &&
      mem_json.contains("mem-bw");
    
    if (is_single) {
      std::cout << "Single Memory Configuration Detected" << std::endl;
      memory_levels.push_back(std::make_unique<AnalyticalMemory>(memory_configuration));
    } else {
      // local memory
      if (mem_json.contains("local_mem") && mem_json["local_mem"].is_object()) {
        json j = mem_json["local_mem"];
        j["memory-location"] = "LOCAL_MEMORY";
        auto path = save_json_to_tmp(j, "local_mem");
        memory_levels.push_back(std::make_unique<AnalyticalMemory>(path));
        std::remove(path.c_str()); 
      }

      // remote memory
      if (mem_json.contains("remote_mem") && mem_json["remote_mem"].is_object()) {
        json j = mem_json["remote_mem"];
        j["memory-location"] = "REMOTE_MEMORY";
        auto path = save_json_to_tmp(j, "remote_mem");
        memory_levels.push_back(std::make_unique<AnalyticalMemory>(path));
        std::remove(path.c_str()); 
      }

      // cxl memory
      if (mem_json.contains("cxl_mem") && mem_json["cxl_mem"].is_object()) {
        json j = mem_json["cxl_mem"];
        j["memory-location"] = "CXL_MEMORY";
        auto path = save_json_to_tmp(j, "cxl_mem");
        memory_levels.push_back(std::make_unique<AnalyticalMemory>(path));
        std::remove(path.c_str()); 
      }

      ::rmdir("tmp_mem");
    }

    auto memory_apis = std::vector<AstraMemoryAPI*>();
    for (auto& mem_api : memory_levels) {
      memory_apis.push_back(mem_api.get());
    }

    auto systems = std::vector<Sys*>();

    auto queues_per_dim = std::vector<int>();
    for (auto i = 0; i < dims_count; i++) {
        queues_per_dim.push_back(num_queues_per_dim);
    }

    for (int i = 0; i < npus_count; i++) {
        // create network and system
        auto network_api = std::make_unique<CongestionUnawareNetworkApi>(i);
        auto* const system =
            new Sys(i, workload_configuration, comm_group_configuration,
                    system_configuration, memory_apis, network_api.get(),
                    npus_count_per_dim, queues_per_dim, injection_scale,
                    comm_scale, rendezvous_protocol);

        // push back network and system
        network_apis.push_back(std::move(network_api));
        systems.push_back(system);
    }

    // Map instance NPU IDs for proper workload management
    // Precompute the systems handled by each controller NPU
    std::vector<std::vector<Sys*>> managed_systems(start_npu_ids.size());

    for (std::size_t idx = 0; idx < start_npu_ids.size(); ++idx) {
      int npu_id = start_npu_ids[idx];

      // Determine the upper bound for this controller:
      // - If there's a next controller, stop before it
      // - Otherwise, go until npus_count
      int upper_bound_id;
      if (idx + 1 < start_npu_ids.size()) {
        upper_bound_id = start_npu_ids[idx + 1];
      } else {
        upper_bound_id = npus_count;  // last controller handles until the end
      }

      // Collect systems in the range (npu_id+1 .. upper_bound_id-1)
      for (int sid = npu_id + 1; sid < upper_bound_id; ++sid) {
        if (sid < 0 || sid >= npus_count) {
            AstraSim::LoggerFactory::get_logger("workload")
                ->critical("Skipping invalid system id {} while building managed_systems", sid);
        }
        if (std::find(end_npu_ids.begin(), end_npu_ids.end(), sid) != end_npu_ids.end()) {
          continue;
        }
        managed_systems[idx].push_back(systems[sid]);
      }
    }

    // Initiate simulation
    for (int i = 0; i < npus_count; i++) {
        systems[i]->workload->fire();
        // For debugging
        // systems[i]->workload->et_feeder->printGraph();
    }

    // run simulation
    // while (!event_queue->finished()) {
    //     event_queue->proceed();
    // }

    // There is deliberately no per-tick "Checking NPU ..." trace here. It
    // used to print once per NPU per event-queue tick regardless of whether
    // that NPU had anything to report, and the frontend has to read every
    // such line off the pipe before it reaches the "Waiting" it is blocked
    // on: 2,397,257 of 3,072,837 lines on a 10-request 8-NPU run (78%), and
    // 12,734,237 of 12,788,005 on an MoE DP+EP run (99.6%), because the
    // volume follows event-queue ticks rather than handshakes. `git log` has
    // it if a hang ever needs it back.
    //
    // "Checking Non-Exited Systems ..." further down is *protocol*, not
    // debug: Controller.read_wait terminates its read loop on that exact
    // string. Likewise "All Request Has Been Exited" / "ERROR: Some
    // Requests Remain" for Controller.check_end. Leave all three alone.

    // ---- Idle-NPU re-ask suppression ------------------------------------
    // A finished NPU that answered "pass" will answer "pass" again until
    // something changes the frontend's scheduling decision, and only two
    // things can: another NPU reporting an iteration the frontend has not
    // processed yet -- which is what frees KV blocks, hands off a P/D
    // prefill, or completes a DP round -- or simulated time reaching a
    // request arrival the frontend already knows about. Re-asking in
    // between is guaranteed to get "pass" back.
    //
    // That is nearly all of the traffic. Classified on the simulator
    // container, "pass" was 336,894 of 337,786 answers on a 10-request
    // 8-NPU run, and 336,890 of those were sent while another instance was
    // mid-batch; on pp=4, 32,117 of 32,154.
    //
    // So: remember the state generation at which each NPU passed, bump the
    // generation when an NPU reports an iteration it has not reported
    // before, and skip an NPU whose recorded generation still matches. The
    // frontend supplies the arrival deadline it already computes, as
    // "pass <tick>", for the one case the generation cannot cover: time
    // crossing a known arrival while every other instance is mid-batch.
    //
    // Liveness is guaranteed three ways, because a suppression bug here
    // would surface as a silent hang rather than an error -- the same
    // failure mode as a mis-cut pipeline stage boundary:
    //   1. an NPU that receives a workload is un-suppressed outright, so
    //      the NPU actually doing work is always asked when it finishes,
    //      and its report bumps the generation for everyone else;
    //   2. an empty event queue clears all suppression. That is also what
    //      keeps a fully idle cluster bit-identical to before: it still
    //      advances in add_current_time()'s 1 ms quanta;
    //   3. a bounded backstop, in case 1 and 2 are ever both wrong. It
    //      should never fire, and turns a hypothetical hang into a
    //      slowdown instead.
    constexpr long long kSuppressionBackstop = 1000;
    std::vector<long long> pass_gen(npus_count, -1);      // -1 = askable
    std::vector<long long> pass_deadline(npus_count, 0);  //  0 = no deadline
    std::vector<long long> last_reported_iter(npus_count, -1);
    long long state_gen = 0;
    long long unasked_rounds = 0;
    int transfer_tag = 100000000;

    PostSim::HostTransfers host_transfers(
        [&]() { return event_queue->get_current_time(); },
        [&](int64_t delay, std::function<void()> callback) {
            return schedule_timer(event_queue, delay, std::move(callback));
        });
    std::map<std::string, int> host_links;
    struct MediaCast { long long id; int64_t duration; };
    std::vector<std::deque<MediaCast>> media_casts(npus_count);
    std::function<void(int)> start_cast;
    start_cast = [&](int rank) {
        const auto cast = media_casts[rank].front();
        std::cout << "PostSimMedia cast " << cast.id << " " << Sys::boostedTick() << std::endl;
        schedule_timer(event_queue, cast.duration, [&, rank, cast]() {
            std::cout << "PostSimMedia complete " << cast.id << " " << Sys::boostedTick() << std::endl;
            ++state_gen;
            media_casts[rank].pop_front();
            if (!media_casts[rank].empty()) start_cast(rank);
        });
    };

    // A KV handoff uses the same native send/recv API as Chakra P2P nodes,
    // independently of a rank's current compute graph. No extra GPU slot or
    // synthetic rank is introduced. The frontend owns buffer readiness.
    auto read_command = [&]() {
      std::string command;
      while (std::getline(std::cin, command)) {
        if (command.rfind("media ", 0) == 0) {
          const auto spec = json::parse(command.substr(6));
          const int rank = spec.at("rank").get<int>();
          const auto bytes = spec.at("bytes").get<uint64_t>();
          const auto cast = spec.at("cast_ns").get<int64_t>();
          if (rank < 0 || rank >= npus_count || bytes == 0 || cast < 0
              || !systems[rank]->workload->is_finished)
            throw std::runtime_error("Media preparation requires an idle rank and valid costs");
          std::vector<int> path;
          for (const auto& link : spec.at("path")) {
            const auto name = link.get<std::string>();
            auto inserted = host_links.emplace(name, host_links.size());
            const auto& resource = spec.at("resources").at(name);
            host_transfers.configure(inserted.first->second,
                resource.at("bandwidth_bytes_per_s").get<double>() / 1e9,
                resource.at("latency_ns").get<int64_t>());
            path.push_back(inserted.first->second);
          }
          if (path.empty()) throw std::runtime_error("Media upload needs a host path");
          const auto id = spec.at("id").get<long long>();
          schedule_timer(event_queue, host_transfers.latency(path), [&, rank, id, bytes, cast, path]() {
            host_transfers.start(bytes, path, [&, rank, id, cast]() {
              std::cout << "PostSimMedia uploaded " << id << " " << Sys::boostedTick() << std::endl;
              const bool idle = media_casts[rank].empty();
              media_casts[rank].push_back({id, cast});
              if (idle) start_cast(rank);
            });
          });
          continue;
        }
        if (command.rfind("transfer ", 0) != 0) return command;
        const auto spec = json::parse(command.substr(9));
        const auto& messages = spec.at("messages");
        if (!messages.is_array() || messages.empty())
          throw std::runtime_error("KV transfer needs at least one message");
        auto completion = std::make_shared<KVTransferCompletion>(KVTransferCompletion{
            spec.at("id").get<long long>(), messages.size() * 2, &state_gen});
        for (const auto& message : messages) {
          const int src = message.at(0).get<int>(), dst = message.at(1).get<int>();
          const auto bytes = message.at(2).get<uint64_t>();
          if (src < 0 || src >= npus_count || dst < 0 || dst >= npus_count || src == dst || bytes == 0
              || transfer_tag >= Sys::FrontEndSendRecvType::COLLECTIVE)
            throw std::runtime_error("Invalid KV transfer endpoints, bytes or tag");
          sim_request request{};
          request.srcRank = src;
          request.dstRank = dst;
          request.reqType = UINT8;
          systems[dst]->front_end_sim_recv(0, Sys::dummy_data, bytes, UINT8, src, transfer_tag,
              &request, Sys::FrontEndSendRecvType::NATIVE, complete_kv_message,
              new std::shared_ptr<KVTransferCompletion>(completion));
          systems[src]->front_end_sim_send(0, Sys::dummy_data, bytes, UINT8, dst, transfer_tag,
              &request, Sys::FrontEndSendRecvType::NATIVE, complete_kv_message,
              new std::shared_ptr<KVTransferCompletion>(completion));
          ++transfer_tag;
        }
      }
      return std::string("exit");
    };

    auto askable = [&](int npu_id) {
      if (pass_gen[npu_id] < 0) {
        return true;
      }
      if (pass_gen[npu_id] != state_gen) {
        return true;
      }
      if (pass_deadline[npu_id] > 0 &&
          static_cast<long long>(event_queue->get_current_time()) >=
              pass_deadline[npu_id]) {
        return true;
      }
      return false;
    };
    auto clear_suppression = [&]() {
      std::fill(pass_gen.begin(), pass_gen.end(), -1);
    };

    // A phase is injected atomically after all ranks finish. Loading ranks
    // through separate handshakes would advance time between their launches.
    bool phase_loaded = false;
    auto load_phase = [&](const std::string& prefix) {
      phase_loaded = true;
      for (int sid = 0; sid < npus_count; ++sid) {
        if (!systems[sid]->workload->is_finished ||
            !systems[sid]->workload->pending_workloads.empty()) {
          throw std::runtime_error("phase requires every rank to be finished");
        }
        if (!std::filesystem::is_regular_file(
                prefix + "." + std::to_string(sid) + ".et")) {
          throw std::runtime_error("phase is missing a rank graph");
        }
      }
      for (int sid = 0; sid < npus_count; ++sid) {
        systems[sid]->workload->is_sleep = false;
        systems[sid]->workload->add_workload(prefix, {});
      }
    };

    bool exit = false;
    while (!exit) {
      bool asked_any = false;
      if(!event_queue->finished()){
        event_queue->proceed();
      }
      else {
        // A zero-duration injected phase is ready at this same tick.
        // Poll it before introducing the normal idle-time quantum.
        if (!phase_loaded) {
          event_queue->add_current_time();
        }
        // Nothing is in flight, so no report can arrive to lift the
        // suppression; the 1 ms quantum is the only thing that moves.
        clear_suppression();
      }

      phase_loaded = false;
      for (std::size_t idx = 0; idx < end_npu_ids.size(); ++idx) {
        int npu_id = end_npu_ids[idx];
        // Only proceed if the workload has finished its iteration
        if (!systems[npu_id]->workload->is_sleep &&
            systems[npu_id]->workload->is_finished && askable(npu_id)) {
          asked_any = true;
          if (static_cast<long long>(systems[npu_id]->workload->iteration) !=
              last_reported_iter[npu_id]) {
            // An iteration the frontend has not processed yet: its
            // scheduling decision for every other NPU may now differ.
            last_reported_iter[npu_id] = systems[npu_id]->workload->iteration;
            ++state_gen;
          }
          systems[npu_id]->workload->report();
          AstraSim::LoggerFactory::get_logger("workload")->info("Waiting");

          std::string new_filename = read_command();

          if (new_filename.rfind("pass", 0) == 0) {
            // Nothing to run. Do not ask again until the frontend's answer
            // could differ: a new report from any NPU, or the arrival
            // deadline it optionally appended as "pass <tick>".
            const long long deadline = (new_filename.size() > 5)
                ? std::strtoll(new_filename.c_str() + 5, nullptr, 10)
                : 0;
            if (deadline < 0) {
              // "pass -1": the frontend changed scheduler state while
              // answering "pass" -- it joined a DP barrier round, or handed a
              // batch claim back. Such a pass is not idempotent, so re-open
              // every *other* NPU, exactly as a workload assignment does.
              // Without the bump the barrier stalls until the backstop fires,
              // which perturbed the dummy-wave count (moe_dp_pp 578 batches
              // -> 572, -4.0%).
              //
              // This NPU is suppressed at the *new* generation, not left
              // askable. Its own answer cannot change until somebody else
              // moves -- it is waiting on the rest of the round -- so leaving
              // it open just re-asked it every tick until the round closed.
              // That was 4.8 handshakes per DP wave against the 3 this
              // barrier needs (join, peer closes the round, pick up).
              ++state_gen;
              pass_gen[npu_id] = state_gen;
              pass_deadline[npu_id] = 0;
            } else {
              pass_gen[npu_id] = state_gen;
              pass_deadline[npu_id] = deadline;
            }
            continue;
          }

          // Any other answer changed the frontend's state, so every
          // suppressed NPU has to be re-asked -- not just this one. A
          // workload assignment is the case that matters: the instance's
          // other TP ranks have to pick that same batch up, and a DP peer
          // has to join the round it opens, and neither of those is
          // preceded by a report. Bumping only on reports left rank 1
          // suppressed until something else completed, which shifted
          // results on every tp>1 and DP configuration.
          ++state_gen;
          pass_gen[npu_id] = -1;

          if (new_filename == "exit") {
            // Terminate the entire simulator
            exit = true;
            break;
          }
          else if (new_filename.rfind("phase ", 0) == 0) {
            load_phase(new_filename.substr(6));
          }
          else if (new_filename == "done") {
            // This instance is done. Go to sleep until exit
            systems[npu_id]->workload->is_sleep = true;
          }
          else {
            // Add new workload to this system
            systems[npu_id]->workload
                ->add_workload(new_filename, {});
          }
        }
      }
      
      if (exit) {
        break;
      }

      for (std::size_t idx = 0; idx < start_npu_ids.size(); ++idx) {
        int npu_id = start_npu_ids[idx];
        // Only proceed if the workload has finished its iteration
        if (!systems[npu_id]->workload->is_sleep &&
            systems[npu_id]->workload->is_finished && askable(npu_id)) {
          asked_any = true;
          if (static_cast<long long>(systems[npu_id]->workload->iteration) !=
              last_reported_iter[npu_id]) {
            // An iteration the frontend has not processed yet: its
            // scheduling decision for every other NPU may now differ.
            last_reported_iter[npu_id] = systems[npu_id]->workload->iteration;
            ++state_gen;
          }
          systems[npu_id]->workload->report();
          AstraSim::LoggerFactory::get_logger("workload")->info("Waiting");

          std::string new_filename = read_command();

          if (new_filename.rfind("pass", 0) == 0) {
            // Nothing to run. Do not ask again until the frontend's answer
            // could differ: a new report from any NPU, or the arrival
            // deadline it optionally appended as "pass <tick>".
            const long long deadline = (new_filename.size() > 5)
                ? std::strtoll(new_filename.c_str() + 5, nullptr, 10)
                : 0;
            if (deadline < 0) {
              // "pass -1": the frontend changed scheduler state while
              // answering "pass" -- it joined a DP barrier round, or handed a
              // batch claim back. Such a pass is not idempotent, so re-open
              // every *other* NPU, exactly as a workload assignment does.
              // Without the bump the barrier stalls until the backstop fires,
              // which perturbed the dummy-wave count (moe_dp_pp 578 batches
              // -> 572, -4.0%).
              //
              // This NPU is suppressed at the *new* generation, not left
              // askable. Its own answer cannot change until somebody else
              // moves -- it is waiting on the rest of the round -- so leaving
              // it open just re-asked it every tick until the round closed.
              // That was 4.8 handshakes per DP wave against the 3 this
              // barrier needs (join, peer closes the round, pick up).
              ++state_gen;
              pass_gen[npu_id] = state_gen;
              pass_deadline[npu_id] = 0;
            } else {
              pass_gen[npu_id] = state_gen;
              pass_deadline[npu_id] = deadline;
            }
            continue;
          }

          // Any other answer changed the frontend's state, so every
          // suppressed NPU has to be re-asked -- not just this one. A
          // workload assignment is the case that matters: the instance's
          // other TP ranks have to pick that same batch up, and a DP peer
          // has to join the round it opens, and neither of those is
          // preceded by a report. Bumping only on reports left rank 1
          // suppressed until something else completed, which shifted
          // results on every tp>1 and DP configuration.
          ++state_gen;
          pass_gen[npu_id] = -1;

          if (new_filename == "exit") {
            // Terminate the entire simulator
            exit = true;
            break;
          }
          else if (new_filename.rfind("phase ", 0) == 0) {
            load_phase(new_filename.substr(6));
          }
          else if (new_filename == "done") {
            // This instance is done. Go to sleep until exit
            systems[npu_id]->workload->is_sleep = true;
          }
          else {
            // Add new workload to the systems handled by this npu
            systems[npu_id]->workload
                ->add_workload(new_filename, managed_systems[idx]);
          }
        }
      }

      if (asked_any) {
        unasked_rounds = 0;
      } else if (++unasked_rounds >= kSuppressionBackstop) {
        // Should be unreachable: an in-flight workload always produces a
        // report, and an empty queue clears suppression outright. Kept so a
        // suppression bug degrades to a slow run instead of a silent hang.
        unasked_rounds = 0;
        clear_suppression();
      }
    }

    // check non exited system
    cout << "Checking Non-Exited Systems ..." << endl;
    bool done = true;
    for (int npu_id = 0; npu_id < npus_count; npu_id++) {

      if (systems[npu_id]->workload->is_finished == false){
        cout << "sys[" << npu_id << "] " << endl;
        systems[npu_id]->workload->et_feeder->printGraph();
        done = false;
      }
    }
    if (done){
      cout << "---------------------------" << endl;
      cout << "All Request Has Been Exited" << endl;
      cout << "---------------------------" << endl;
    }
    else{
      cout << "---------------------------" << endl;
      cout << "ERROR: Some Requests Remain" << endl;
      cout << "---------------------------" << endl;
    }

    // terminate simulation
    AstraSim::LoggerFactory::shutdown();
    return 0;
}
