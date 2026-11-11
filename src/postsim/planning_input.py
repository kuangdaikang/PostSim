"""Fixed policy-action and world-model work, without functional outcomes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorldConsumer:
    request_index: int
    sample_id: str
    media_id: str
    frame_start: int = 0
    frame_count: int | None = None

    def consumed_frames(self, predicted_frames):
        return predicted_frames if self.frame_count is None else self.frame_count


@dataclass(frozen=True)
class WorldCall:
    replica: int
    action_sample_ids: tuple[str, ...]
    predicted_frames: int
    consumers: tuple[WorldConsumer, ...]

    @property
    def batch(self):
        return len(self.action_sample_ids)


@dataclass(frozen=True)
class PlanningStep:
    sample_ids: tuple[str, ...]
    world_calls: tuple[WorldCall, ...]


def _sample_ids(value):
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise ValueError("Planning sample IDs must be a nonempty list of nonempty strings")
    return tuple(value)


def normalize_planning(raw, samples):
    if not isinstance(raw, list):
        raise ValueError("Round planning must be a list of fixed steps")
    steps = []
    try:
        for entry in raw:
            fields = dict(entry)
            fields["sample_ids"] = _sample_ids(fields["sample_ids"])
            calls = []
            if not isinstance(fields["world_calls"], list):
                raise ValueError("Planning world_calls must be a list")
            for item in fields["world_calls"]:
                call = dict(item)
                call["action_sample_ids"] = _sample_ids(call["action_sample_ids"])
                if not isinstance(call["consumers"], list):
                    raise ValueError("World-call consumers must be a list")
                call["consumers"] = tuple(WorldConsumer(**consumer) for consumer in call["consumers"])
                calls.append(WorldCall(**call))
            fields["world_calls"] = tuple(calls)
            steps.append(PlanningStep(**fields))
    except (TypeError, KeyError) as error:
        raise ValueError(f"Invalid fixed planning fields: {error}") from error
    if not steps:
        return ()
    owner = {}
    media = {sample.sample_id: {item.media_id for item in sample.media} for sample in samples}
    for index, step in enumerate(steps):
        for sample_id in step.sample_ids:
            if sample_id not in media or sample_id in owner:
                raise ValueError("Each planning sample must occur in exactly one action step")
            owner[sample_id] = index
    if set(owner) != set(media):
        raise ValueError("Planning action steps must include every round sample exactly once")
    produced = set()
    for index, step in enumerate(steps):
        for call in step.world_calls:
            if type(call.replica) is not int or call.replica < 0:
                raise ValueError("World-call replica must be a nonnegative integer")
            if type(call.predicted_frames) is not int or call.predicted_frames < 1:
                raise ValueError("World-call predicted_frames must be a positive integer")
            if not set(call.action_sample_ids) <= set(step.sample_ids):
                raise ValueError("World-call actions must come from the current planning step")
            for consumer in call.consumers:
                if type(consumer.request_index) is not int or not 0 <= consumer.request_index < call.batch:
                    raise ValueError("World consumer request_index must lie within its call batch")
                count = consumer.consumed_frames(call.predicted_frames)
                if (type(consumer.frame_start) is not int or consumer.frame_start < 0
                        or type(count) is not int or count < 1
                        or consumer.frame_start + count > call.predicted_frames):
                    raise ValueError("World consumer frame window must lie within the predicted frames")
                if (not isinstance(consumer.sample_id, str) or consumer.sample_id not in owner
                        or owner[consumer.sample_id] <= index):
                    raise ValueError("World-model output may only feed a later planning step")
                key = consumer.sample_id, consumer.media_id
                if not isinstance(consumer.media_id, str) or consumer.media_id not in media[consumer.sample_id]:
                    raise ValueError("World consumer must identify an existing sample media item")
                if key in produced:
                    raise ValueError("A sample media item must have exactly one world-output producer")
                produced.add(key)
    return tuple(steps)
