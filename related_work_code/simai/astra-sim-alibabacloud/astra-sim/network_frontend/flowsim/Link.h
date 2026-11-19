#pragma once

#include <memory>
#include <vector>
#include "Type.h"
#include "Chunk.h"

/**
 * Link models physical links between two devices.
 */
class Link {
 public:
  /**
   * Constructor.
   *
   * @param bandwidth bandwidth of the link
   * @param latency latency of the link
   */
  Link(Bandwidth bandwidth, Latency latency) noexcept
      : bandwidth(bandwidth), latency(latency) {}

  /**
   * Get the bandwidth of the link.
   *
   * @return bandwidth of the link
   */
  [[nodiscard]] Bandwidth get_bandwidth() const noexcept {
    return bandwidth;
  }

  /**
   * Get the latency of the link.
   *
   * @return latency of the link in nanoseconds
   */
  [[nodiscard]] Latency get_latency() const noexcept {
    return latency;
  }

  std::vector<Chunk*> active_chunks;

  // Index into the current Topology max-min allocation pass.
  size_t allocation_index = 0;

 private:
  Bandwidth bandwidth;
  Latency latency;

  // Cached fair-share bandwidth (updated each time link states are refreshed)
  double cached_share = 0.0;

 public:
  void set_cached_share(double val) noexcept { cached_share = val; }
  double get_cached_share() const noexcept { return cached_share; }

};
