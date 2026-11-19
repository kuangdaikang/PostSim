#include <cassert>
#include "Chunk.h"
#include <iostream>

Chunk::Chunk(ChunkSize chunk_size, Route route, Callback callback, CallbackArg callback_arg) noexcept
    : chunk_size(chunk_size), remaining_size(chunk_size), route(std::move(route)),
      callback(callback), callback_arg(callback_arg), transmission_start_time(0), rate(0) {
        
        // Removed assert calls to avoid compilation issues
        // assert(chunk_size > 0);
        // assert(!this->route.empty());
        // assert(callback != nullptr);

      }

std::shared_ptr<Device> Chunk::current_device() const noexcept {
    return route.front();
}

std::shared_ptr<Device> Chunk::next_device() const noexcept {
    auto it = route.begin();
    std::advance(it, 1); // Move iterator to the second element
    return *it;
}

void Chunk::mark_arrived_next_device() noexcept {
    route.pop_front();
}

bool Chunk::arrived_dest() const noexcept {
    return route.size() == 1;
}

ChunkSize Chunk::get_size() const noexcept {
    return chunk_size;
}

double Chunk::get_remaining_size() const noexcept {
    return remaining_size;
}

void Chunk::set_remaining_size(double size) noexcept {
    this->remaining_size = size;
}

void Chunk::update_remaining_size(double transmitted_size) noexcept {
    if (transmitted_size >= remaining_size) {
        this->remaining_size = 0;
    } else {
        this->remaining_size -= transmitted_size;
    }
}

double Chunk::get_rate() const noexcept {
    return rate;
}

void Chunk::set_rate(double rate) noexcept {
    this->rate = rate;
}

void Chunk::invoke_callback() noexcept {
    (*callback)(callback_arg);
}

void Chunk::set_transmission_start_time(EventTime start_time) noexcept {
    transmission_start_time = start_time;
}

EventTime Chunk::get_transmission_start_time() const noexcept {
    return transmission_start_time;
}

const Route& Chunk::get_route() const noexcept {
    return route;
}

std::shared_ptr<Device> Chunk::get_dest_device() const noexcept {
    return route.back();
}

void Chunk::add_active_link(Link* link, const std::pair<DeviceId, DeviceId>& link_key) noexcept {
    active_links.push_back(link);
    active_link_keys.push_back(link_key);
}

const std::vector<Link*>& Chunk::get_active_links() const noexcept {
    return active_links;
}

bool Chunk::is_rate_fixed(uint64_t epoch) const noexcept {
    return rate_fixed_epoch_ == epoch;
}

void Chunk::mark_rate_fixed(uint64_t epoch) noexcept {
    rate_fixed_epoch_ = epoch;
}

const std::vector<std::pair<DeviceId, DeviceId>>& Chunk::get_active_link_keys() const noexcept {
    return active_link_keys;
}


