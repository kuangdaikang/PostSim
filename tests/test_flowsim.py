"""Analytical contracts against the compiled upstream FlowSim core and ns-3 clock."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from fixtures import BINARY, REPOSITORY


HEADER = REPOSITORY / "astra-sim-alibabacloud/astra-sim/network_frontend/ns3/FlowSim.h"
FLOW_CORE = HEADER.parent.parent / "flowsim"
NS3 = BINARY.parents[1]
CORE = NS3 / "lib/libns3.36.1-core-default.so"

HARNESS = r'''
#include "FlowSim.h"
#include "ns3/core-module.h"
#include <iostream>
#include <string>

void event(const std::string& name, const char* phase) {
  std::cout << name << " " << phase << " "
            << ns3::Simulator::Now().GetNanoSeconds() << "\n";
}

void send(PostSimFlowSim& network, const std::string& name, uint64_t bytes,
          std::vector<PostSimFlowSim::LinkKey> route) {
  network.Send(bytes, std::move(route), [name]() { event(name, "sent"); },
               [name]() { event(name, "received"); });
}

int main() {
  // 8 Gb/s = 1 byte/ns. Each physical direction has independent capacity.
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 8000000000ULL, 7);
    send(network, "shared_a", 100, {{0, 1}});
    send(network, "shared_b", 200, {{0, 1}});
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 8000000000ULL, 7);
    send(network, "staggered_a", 1000, {{0, 1}});
    ns3::Simulator::Schedule(ns3::NanoSeconds(250), [&]() {
      send(network, "staggered_b", 500, {{0, 1}});
    });
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 80000000000ULL, 3);
    network.AddLink({1, 2}, 16000000000ULL, 4);
    // The 2-byte/ns bottleneck leaves 8 bytes/ns for the other flow.
    send(network, "multihop", 1000, {{0, 1}, {1, 2}});
    send(network, "residual", 1000, {{0, 1}});
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    for (auto link : {PostSimFlowSim::LinkKey{0, 1}, {1, 0}, {2, 3}})
      network.AddLink(link, 8000000000ULL, 7);
    send(network, "forward", 1000, {{0, 1}});
    send(network, "reverse", 1000, {{1, 0}});
    send(network, "independent", 1000, {{2, 3}});
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 8000000000ULL, 7);
    network.Send(100, {{0, 1}}, [&]() {
      event("parent", "sent");
      send(network, "child", 100, {{0, 1}});
    }, []() { event("parent", "received"); });
    send(network, "sibling", 100, {{0, 1}});
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 8000000000ULL, 7);
    // Arrival runs before the previously scheduled completion at the same tick.
    ns3::Simulator::Schedule(ns3::NanoSeconds(100), [&]() {
      send(network, "boundary_b", 100, {{0, 1}});
    });
    send(network, "boundary_a", 100, {{0, 1}});
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
  {
    PostSimFlowSim network(4, 4);
    network.AddLink({0, 1}, 4000000000ULL, 0);
    send(network, "fractional_a", 100, {{0, 1}});
    // Arrival after half a byte was sent must not discard fractional progress.
    ns3::Simulator::Schedule(ns3::NanoSeconds(1), [&]() {
      send(network, "fractional_b", 1, {{0, 1}});
    });
    ns3::Simulator::Run();
    ns3::Simulator::Destroy();
  }
}
'''


@unittest.skipUnless(HEADER.is_file() and CORE.is_file() and shutil.which("g++"),
                     "Build the native ns-3 core before checking FlowSim")
class FlowSimTests(unittest.TestCase):
    def test_fairness_clock_propagation_and_reentrant_callbacks(self):
        expected = {
            "shared_a": (200, 214), "shared_b": (300, 314),
            "staggered_a": (1500, 1514), "staggered_b": (1250, 1264),
            "multihop": (500, 514), "residual": (125, 131),
            "forward": (1000, 1014), "reverse": (1000, 1014),
            "independent": (1000, 1014), "parent": (200, 214),
            "sibling": (200, 214), "child": (300, 314), "boundary_a": (100, 114),
            "boundary_b": (200, 214),
            "fractional_a": (202, 202), "fractional_b": (5, 5),
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, binary = directory / "flowsim.cc", directory / "flowsim"
            source.write_text(HARNESS)
            subprocess.run(["g++", "-std=c++17", "-O2", f"-I{HEADER.parent}",
                            f"-I{FLOW_CORE}", f"-I{NS3 / 'include'}", str(source),
                            str(HEADER.with_suffix(".cc")),
                            *(str(FLOW_CORE / name) for name in
                              ("Topology.cc", "Chunk.cc", "Device.cc", "EventQueue.cc")),
                            str(CORE),
                            f"-Wl,-rpath,{CORE.parent}", "-o", str(binary)],
                           check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], check=True, capture_output=True,
                                    text=True, timeout=10)
        actual = {}
        for line in result.stdout.splitlines():
            name, phase, time = line.split()
            key = (name, phase)
            self.assertNotIn(key, actual, "Each transport callback must fire once")
            actual[key] = int(time)
        self.assertEqual(actual, {(name, phase): time for name, times in expected.items()
                                 for phase, time in zip(("sent", "received"), times)})


if __name__ == "__main__":
    unittest.main()
