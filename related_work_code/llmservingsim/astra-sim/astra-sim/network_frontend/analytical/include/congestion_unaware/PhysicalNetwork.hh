/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#pragma once

#include "astra-sim/system/Common.hh"
#include <astra-network-analytical/common/Type.h>
#include <yaml-cpp/yaml.h>
#include <map>
#include <vector>

namespace AstraSimAnalyticalCongestionUnaware {

// Physical routing is independent of the logical dimensions used to expand
// collectives. Links are bidirectional; forwarding is limited to switches.
class PhysicalNetwork final {
  public:
    explicit PhysicalNetwork(const YAML::Node& config, int ranks);
    NetworkAnalytical::EventTime send(int src, int dst, uint64_t bytes,
                                     AstraSim::ComType collective) const;

  private:
    struct Cost {
        double bandwidth_bytes_per_ns;
        double latency_ns;
    };
    struct Link {
        Cost common;
        std::map<AstraSim::ComType, Cost> collective_overrides;
    };

    std::vector<Link> links;
    std::vector<std::vector<std::vector<int>>> routes;
};

}  // namespace AstraSimAnalyticalCongestionUnaware
