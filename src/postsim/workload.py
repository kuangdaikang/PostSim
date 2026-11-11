"""Fixed inputs for one complete run; model versions belong to execution."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from .contracts import MediaInput, OutcomePlan, Request
from .errors import CoverageMissing
from .planning_input import PlanningStep, normalize_planning


@dataclass(frozen=True)
class SampleInput:
    sample_id: str
    group_id: str
    prompt_tokens: int
    output_tokens: int
    media: tuple[MediaInput, ...] = ()


def _sample_input(raw):
    data = dict(raw)
    media = []
    for entry in data.pop("media", []):
        item = MediaInput(**entry)
        if not isinstance(item.media_id, str) or not item.media_id or item.kind not in ("image", "video"):
            raise ValueError("Media needs a nonempty ID and image/video kind")
        if len(item.grid_thw) != 3 or any(type(n) is not int or n < 1 for n in item.grid_thw):
            raise ValueError("Media grid_thw must contain three positive integers")
        if not item.token_spans or any(len(span) != 2 or type(span[0]) is not int or span[0] < 0
                or type(span[1]) is not int or span[1] < 1 for span in item.token_spans):
            raise ValueError("Media token_spans must contain nonnegative prompt offsets and positive lengths")
        media.append(MediaInput(item.media_id, item.kind, tuple(item.grid_thw),
                                tuple(tuple(span) for span in item.token_spans)))
    sample = SampleInput(**data, media=tuple(media))
    if len({item.media_id for item in media}) != len(media):
        raise ValueError("Media IDs must be unique within each sample")
    spans = sorted(span for item in media for span in item.token_spans)
    end = 0
    for offset, count in spans:
        if offset < end or offset + count > sample.prompt_tokens:
            raise ValueError("Visual token spans must be disjoint and lie within the prompt")
        end = offset + count
    return sample


@dataclass(frozen=True)
class RoundInput:
    samples: tuple[SampleInput, ...]
    epochs: tuple[tuple[tuple[str, ...], ...], ...]
    planning: tuple[PlanningStep, ...] = ()


class Workload:
    provenance = "fixed_workload"

    def __init__(self, rounds: list[dict], *, algorithm="grpo"):
        if algorithm not in ("grpo", "ppo"):
            raise ValueError("Workload algorithm must be grpo or ppo")
        self.algorithm = algorithm
        if not isinstance(rounds, list) or not rounds:
            raise ValueError("workload.rounds must be a nonempty list")
        self._samples = {}
        normalized = []
        for round_id, entry in enumerate(rounds):
            try:
                samples = tuple(_sample_input(sample) for sample in entry["samples"])
            except TypeError as exc:
                raise ValueError(f"Invalid sample fields in round {round_id}: {exc}") from exc
            ids = [sample.sample_id for sample in samples]
            if not ids or any(not isinstance(s, str) or not s for s in ids) or len(set(ids)) != len(ids):
                raise ValueError(f"Round {round_id} needs nonempty, unique sample IDs")
            groups = Counter()
            for sample in samples:
                if not isinstance(sample.group_id, str) or not sample.group_id:
                    raise ValueError("group_id must be a nonempty string")
                if any(type(n) is not int or n < 1 for n in (sample.prompt_tokens, sample.output_tokens)):
                    raise ValueError("prompt_tokens and output_tokens must be positive integers")
                groups[sample.group_id] += 1
                self._samples[(round_id, sample.sample_id)] = sample
            if algorithm == "grpo" and any(count < 2 for count in groups.values()):
                raise ValueError("GRPO needs at least two responses per group")
            raw_epochs = entry["training"]["epochs"]
            if (not isinstance(raw_epochs, list)
                    or any(not isinstance(epoch, list) or any(not isinstance(batch, list)
                           or any(not isinstance(s, str) for s in batch) for batch in epoch)
                           for epoch in raw_epochs)):
                raise ValueError("training.epochs must list epochs of minibatches of sample IDs")
            epochs = tuple(tuple(tuple(batch) for batch in epoch) for epoch in raw_epochs)
            if not epochs or any(not epoch or any(not batch or not set(batch) <= set(ids)
                                                 for batch in epoch) for epoch in epochs):
                raise ValueError(f"Round {round_id} needs nonempty epochs/minibatches referencing known sample IDs")
            normalized.append(RoundInput(samples, epochs, normalize_planning(entry.get("planning", []), samples)))
        self.rounds = tuple(normalized)

    @classmethod
    def from_path(cls, path: Path) -> "Workload":
        return cls(json.loads(path.read_text())["rounds"])

    def resolve(self, request: Request) -> OutcomePlan:
        try:
            sample = self._samples[(request.round_id, request.sample_id)]
        except KeyError as exc:
            raise CoverageMissing(f"No workload input for round={request.round_id}, "
                                  f"sample={request.sample_id}") from exc
        return OutcomePlan(request, sample.output_tokens, self.provenance)
