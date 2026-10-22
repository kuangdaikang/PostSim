"""Fixed inputs for one complete run; model versions belong to execution."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .contracts import OutcomePlan, Request
from .errors import CoverageMissing


@dataclass(frozen=True)
class SampleInput:
    sample_id: str
    group_id: str
    prompt_tokens: int
    output_tokens: int
    reward: float
    attempt: int = 0


@dataclass(frozen=True)
class RoundInput:
    samples: tuple[SampleInput, ...]
    epochs: tuple[tuple[tuple[str, ...], ...], ...]


class Workload:
    provenance = "fixed_workload"

    def __init__(self, rounds: list[dict]):
        if not isinstance(rounds, list) or not rounds:
            raise ValueError("workload.rounds must be a nonempty list")
        self._samples = {}
        normalized = []
        for round_id, entry in enumerate(rounds):
            try:
                samples = tuple(SampleInput(**sample) for sample in entry["samples"])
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
                if type(sample.reward) not in (int, float) or not math.isfinite(sample.reward):
                    raise ValueError("reward must be finite")
                if type(sample.attempt) is not int or sample.attempt < 0:
                    raise ValueError("attempt must be a nonnegative integer")
                groups[sample.group_id] += 1
                self._samples[(round_id, sample.sample_id, sample.attempt)] = sample
            if any(count < 2 for count in groups.values()):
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
            normalized.append(RoundInput(samples, epochs))
        self.rounds = tuple(normalized)

    @classmethod
    def from_path(cls, path: Path) -> "Workload":
        return cls(json.loads(path.read_text())["rounds"])

    def resolve(self, request: Request) -> OutcomePlan:
        try:
            sample = self._samples[(request.round_id, request.sample_id, request.attempt)]
        except KeyError as exc:
            raise CoverageMissing(f"No workload input for round={request.round_id}, "
                                  f"sample={request.sample_id}, attempt={request.attempt}") from exc
        return OutcomePlan(request, sample.output_tokens, float(sample.reward), self.provenance)
