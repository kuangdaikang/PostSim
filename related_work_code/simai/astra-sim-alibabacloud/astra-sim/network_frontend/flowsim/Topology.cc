#include "Topology.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <set>
#include <unordered_set>
#include <cmath> // Required for std::isfinite
#include <algorithm> // Required for std::find
#include <iomanip> // Required for std::fixed and std::setprecision
#include <cstdlib>
#include <cstdint>

std::shared_ptr<EventQueue> Topology::event_queue = nullptr;

// PostSim supplies effective payload bandwidth; packet-header inflation would
// count its efficiency loss twice. Propagation is handled by the transport bridge.

void Topology::set_event_queue(std::shared_ptr<EventQueue> event_queue) noexcept {
    assert(event_queue != nullptr);
    Topology::event_queue = std::move(event_queue);
}

Topology::Topology(int devices_count, int npus_count) noexcept 
    : npus_count(-1), devices_count(-1), dims_count(-1), 
      last_batch_time_(0), batch_timeout_event_id_(0) {
    npus_count_per_dim = {};
    this->devices_count = devices_count;
    this->npus_count = npus_count;
    for (int i = 0; i < devices_count; ++i) {
        devices.push_back(std::make_shared<Device>(i));
    }
}

Topology::~Topology() {
    event_queue->cancel_event(completion_event_id_);
    event_queue->cancel_event(batch_timeout_event_id_);
}

void Topology::advance_active_chunks() {
    const auto now = event_queue->get_current_time();
    if (now == last_advance_time_) return;
    for (Chunk* chunk : active_chunks) {
        const auto elapsed = now - chunk->get_transmission_start_time();
        chunk->update_remaining_size(elapsed * chunk->get_rate());
        chunk->set_transmission_start_time(now);
    }
    last_advance_time_ = now;
}

int Topology::get_devices_count() const noexcept {
    assert(devices_count > 0);
    assert(npus_count > 0);
    assert(devices_count >= npus_count);
    return devices_count;
}

int Topology::get_npus_count() const noexcept {
    assert(devices_count > 0);
    assert(npus_count > 0);
    assert(devices_count >= npus_count);
    return npus_count;
}

int Topology::get_dims_count() const noexcept {
    assert(dims_count > 0);
    return dims_count;
}

std::vector<int> Topology::get_npus_count_per_dim() const noexcept {
    assert(npus_count_per_dim.size() == dims_count);
    return npus_count_per_dim;
}

std::vector<Bandwidth> Topology::get_bandwidth_per_dim() const noexcept {
    assert(bandwidth_per_dim.size() == dims_count);
    return bandwidth_per_dim;
}

void Topology::send(std::unique_ptr<Chunk> chunk) noexcept {
    assert(chunk != nullptr);

    // Store chunk ownership
    active_chunks_ptrs.push_back(std::move(chunk));
    Chunk* chunk_ptr = active_chunks_ptrs.back().get();
    
    // Set the transmission start time
    chunk_ptr->set_transmission_start_time(event_queue->get_current_time());
    
    // Add to simulation (this will calculate rates and schedule completion)
    add_chunk_to_links(chunk_ptr);
}


void Topology::connect(DeviceId src, DeviceId dest, Bandwidth bandwidth, Latency latency, bool bidirectional) noexcept {
    assert(0 <= src && src < devices_count);
    assert(0 <= dest && dest < devices_count);
    assert(bandwidth > 0);
    assert(latency >= 0);

    auto link = std::make_shared<Link>(bandwidth, latency);
    link_map[std::make_pair(src, dest)] = link;

    if (bidirectional) {
        auto reverse_link = std::make_shared<Link>(bandwidth, latency);
        link_map[std::make_pair(dest, src)] = reverse_link;
    }
}

std::shared_ptr<Device> Topology::get_device(int index) {
    return this->devices.at(index);
}

// Proven chunk-based simulation methods (from flowsim-old)

void Topology::update_link_states() {
    if (active_links.empty()) return;
    struct LinkShare {
        Link* link;
        double remaining_bandwidth;
        size_t unfixed_count;
    };
    std::vector<LinkShare> shares;
    shares.reserve(active_links.size());
    for (const auto& key : active_links) {
        Link* link = link_map.at(key).get();
        link->allocation_index = shares.size();
        shares.push_back({link, link->get_bandwidth(), link->active_chunks.size()});
    }
    const uint64_t epoch = ++rate_update_epoch_;
    size_t fixed_count = 0;
    std::vector<size_t> bottleneck_links;
    bottleneck_links.reserve(shares.size());
    while (fixed_count < active_chunks.size()) {
        double rate = std::numeric_limits<double>::max();
        bottleneck_links.clear();
        // Link states are in lexicographic key order. A contiguous scalar scan
        // avoids maintaining stale heap entries as shared constraints change.
        for (size_t index = 0; index < shares.size(); ++index) {
            const auto& share = shares[index];
            if (share.unfixed_count == 0) continue;
            const double candidate = share.remaining_bandwidth / share.unfixed_count;
            if (candidate < rate) {
                rate = candidate;
                bottleneck_links.clear();
                bottleneck_links.push_back(index);
            } else if (candidate == rate) {
                bottleneck_links.push_back(index);
            }
        }
        assert(!bottleneck_links.empty() && rate > 0 && std::isfinite(rate));
        for (size_t index : bottleneck_links) {
            for (Chunk* chunk : shares[index].link->active_chunks) {
                if (chunk->is_rate_fixed(epoch)) continue;
                chunk->mark_rate_fixed(epoch);
                chunk->set_rate(rate);
                ++fixed_count;
                for (Link* link : chunk->get_active_links()) {
                    auto& share = shares[link->allocation_index];
                    share.remaining_bandwidth -= rate;
                    --share.unfixed_count;
                }
            }
        }
    }
}

double Topology::calculate_path_latency(Chunk* chunk) {
    const auto& route = chunk->get_route();
    double total_latency = 0.0;
    
    auto it = route.begin();
    while (it != route.end()) {
        auto src_device = (*it)->get_id();
        ++it;
        if (it == route.end()) {
            break;
        }
        auto dest_device = (*it)->get_id();
        
        auto link_key = std::make_pair(src_device, dest_device);
        auto link_it = link_map.find(link_key);
        
        if (link_it != link_map.end()) {
            total_latency += link_it->second->get_latency();
        }
    }
    
    return total_latency;
}

void Topology::add_chunk_to_links(Chunk* chunk) {
    // Settle service at the old rates before admitting a new flow.
    advance_active_chunks();
    
    // Add to active chunks list
    active_chunks.push_back(chunk);
    
    // Associate chunk with links
    associate_chunk_with_links(chunk);
    
    // Set initial transmission start time
    chunk->set_transmission_start_time(event_queue->get_current_time());
    
    // Calculate rates for all chunks and schedule only the next minimal-completion set
    update_link_states();
    schedule_next_min_completion_set();
}

void Topology::associate_chunk_with_links(Chunk* chunk) {
    const auto& route = chunk->get_route();
    int hop_count = 0;
    auto it = route.begin();
    
    while (it != route.end()) {
        auto src_device = (*it)->get_id();
        ++it;
        if (it == route.end()) {
            break;
        }
        auto dest_device = (*it)->get_id();
        auto link_key = std::make_pair(src_device, dest_device);
        
        // Add chunk to link's active chunks
        if (link_map.find(link_key) != link_map.end()) {
            link_map[link_key]->active_chunks.push_back(chunk);
            
            active_links.insert(link_key);
            
            // Track link for efficient removal
            chunk->add_active_link(link_map[link_key].get(), link_key);
        }
        
        hop_count++;
    }
}

// Batching Implementation (Performance Optimization)

void Topology::process_batch_of_chunks() {
    if (pending_chunks_.empty()) {
        return;
    }
    
    // Reset batching state
    batch_timeout_event_id_ = 0;
    last_batch_time_ = 0;
    
    // Settle existing flows before changing their bandwidth shares.
    advance_active_chunks();
    const auto current_time = event_queue->get_current_time();
    
    // Process all pending chunks in this temporal batch
    
    for (Chunk* chunk : pending_chunks_) {
        // Set the transmission start time
            chunk->set_transmission_start_time(current_time);
        // Add to active chunks list
        active_chunks.push_back(chunk);
        
        // Associate with links
        associate_chunk_with_links(chunk);
    }
    
    // Calculate rates for all chunks
    update_link_states();
    
    // Store chunks for completion event scheduling before clearing pending list
    std::vector<Chunk*> newly_added_chunks = pending_chunks_;
    
    // Clear pending chunks since they're now active
    pending_chunks_.clear();
    
    // Schedule only the next minimal-completion set
    schedule_next_min_completion_set();
    
    // Clear the batch
    pending_chunks_.clear();
}

void Topology::batch_timeout_callback(void* arg) noexcept {
    Topology* topology = static_cast<Topology*>(arg);
    topology->process_batch_of_chunks();
}

// Schedule only the next minimal-completion set among active chunks.
void Topology::schedule_next_min_completion_set() {
    event_queue->cancel_event(completion_event_id_);
    completion_event_id_ = 0;
    if (active_chunks.empty()) return;
    const auto current_time = event_queue->get_current_time();
    uint64_t min_completion_time = std::numeric_limits<uint64_t>::max();
    for (Chunk* chunk : active_chunks) {
        const double rate = chunk->get_rate();
        assert(rate > 0 && "Invalid rate when scheduling next completion");
        const double transmission_time = chunk->get_remaining_size() / rate;
        // Complete serialization here. The bridge adds route/ACK latency after
        // releasing capacity. Ceil retains service at fractional byte rates.
        const uint64_t completion_time = current_time +
            static_cast<uint64_t>(std::ceil(transmission_time));
        min_completion_time = std::min(min_completion_time, completion_time);
    }
    // The first callback already releases every flow completed at this time.
    // One topology event replaces the otherwise immediately cancelled copies.
    completion_event_id_ = event_queue->schedule_event(
        min_completion_time, chunk_completion_callback, this);
}

// RESTORED: Working temporal batching that gave correct ~3μs FCT results
void Topology::send_with_batching(std::unique_ptr<Chunk> chunk) noexcept {
    assert(chunk != nullptr);
    
    const auto current_time = event_queue->get_current_time();
    
    // Store chunk ownership
    active_chunks_ptrs.push_back(std::move(chunk));
    Chunk* chunk_ptr = active_chunks_ptrs.back().get();
    
    // Add to pending batch (temporal batching)
    pending_chunks_.push_back(chunk_ptr);

    // If no batch processing event is scheduled, start a new batching window
    if (batch_timeout_event_id_ == 0) {
        last_batch_time_ = current_time;
        uint64_t schedule_time = current_time + BATCH_TIMEOUT_NS;
        batch_timeout_event_id_ = event_queue->schedule_event(schedule_time, batch_timeout_callback, this);
    }
}

// Release every flow serialized at this time before invoking user callbacks.
// Callbacks may immediately submit dependent flows into this same topology.
void Topology::chunk_completion_callback(void* arg) noexcept {
    Topology* topology = static_cast<Topology*>(arg);
    topology->completion_event_id_ = 0;
    topology->advance_active_chunks();

    std::list<std::unique_ptr<Chunk>> completed;
    std::unordered_set<Chunk*> completed_chunks;
    std::set<std::pair<DeviceId, DeviceId>> released_links;
    for (auto it = topology->active_chunks_ptrs.begin();
         it != topology->active_chunks_ptrs.end();) {
        Chunk* candidate = it->get();
        if (candidate->get_remaining_size() > 0) {
            ++it;
            continue;
        }
        completed_chunks.insert(candidate);
        for (const auto& key : candidate->get_active_link_keys())
            released_links.insert(key);
        auto done = it++;
        completed.splice(completed.end(), topology->active_chunks_ptrs, done);
    }
    // Remove this completion batch in one pass per list. Deleting each flow
    // separately rescanned the same shared links quadratically for collectives.
    auto is_completed = [&](Chunk* active) {
        return completed_chunks.find(active) != completed_chunks.end();
    };
    auto& active = topology->active_chunks;
    active.erase(std::remove_if(active.begin(), active.end(), is_completed), active.end());
    for (const auto& key : released_links) {
        auto& chunks = topology->link_map.at(key)->active_chunks;
        chunks.erase(std::remove_if(chunks.begin(), chunks.end(), is_completed), chunks.end());
        if (chunks.empty()) topology->active_links.erase(key);
    }
    topology->update_link_states();
    topology->schedule_next_min_completion_set();
    for (const auto& done : completed) done->invoke_callback();
}
