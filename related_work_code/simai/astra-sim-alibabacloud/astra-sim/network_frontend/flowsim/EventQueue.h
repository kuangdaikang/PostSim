// Upstream EventQueue API adapted to the shared ns-3 clock. No private run loop.
#ifndef _EVENTQUEUE_
#define _EVENTQUEUE_

#include "Type.h"
#include "ns3/core-module.h"
#include <unordered_map>

class EventQueue {
 public:
  EventQueue() noexcept = default;
  ~EventQueue() { clear_all_events(); }
  [[nodiscard]] EventTime get_current_time() const noexcept;
  [[nodiscard]] bool finished() const noexcept;
  void clear_all_events() noexcept;
  EventId schedule_event(EventTime event_time, Callback callback,
                         CallbackArg callback_arg) noexcept;
  void cancel_event(EventId event_id) noexcept;

 private:
  // Zero remains the upstream Topology sentinel for no scheduled event.
  EventId next_event_id = 1;
  std::unordered_map<EventId, ns3::EventId> event_map;
};
#endif
