#include "EventQueue.h"
#include <cassert>

EventTime EventQueue::get_current_time() const noexcept {
  return ns3::Simulator::Now().GetNanoSeconds();
}

bool EventQueue::finished() const noexcept {
  return event_map.empty();
}

EventId EventQueue::schedule_event(EventTime event_time, Callback callback,
                                  CallbackArg callback_arg) noexcept {
  const auto now = get_current_time();
  assert(event_time >= now);
  const EventId id = next_event_id++;
  event_map.emplace(id, ns3::Simulator::Schedule(
      ns3::NanoSeconds(event_time - now), [this, id, callback, callback_arg]() {
        event_map.erase(id);
        callback(callback_arg);
      }));
  return id;
}

void EventQueue::cancel_event(EventId id) noexcept {
  auto it = event_map.find(id);
  if (it != event_map.end()) {
    ns3::Simulator::Remove(it->second);
    event_map.erase(it);
  }
}

void EventQueue::clear_all_events() noexcept {
  for (const auto& event : event_map) ns3::Simulator::Remove(event.second);
  event_map.clear();
}
