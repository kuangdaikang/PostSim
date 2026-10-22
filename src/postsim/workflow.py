"""Explicit synchronous dependency rules; numeric learning is external."""
from .contracts import Command, GeneratedSample, Request, ScoredSample, UpdateStep
from .errors import StateConflict
from .state import VersionState
from .workload import Workload


class SyncGRPO:
    def __init__(self, workload: Workload, *, policy_forwards=False, reference=True, rollout_sleep=False):
        self.workload = workload
        # The original four-role path remains an explicit integration fixture.
        middle = ()
        if policy_forwards:
            middle = ("old_log_prob",) + (("reference",) if reference else ()) + ("advantage",)
        self.phases = ("generate", *(("sleep",) if rollout_sleep else ()), "score", *middle, "update", "publish")
        self.completed_phases = set()
        self.round_id = 0
        self.phase = "generate"
        self.generated: dict[str, GeneratedSample] = {}
        self.scored: dict[str, ScoredSample] = {}

    @property
    def groups(self):
        groups = {}
        for sample in self.workload.rounds[self.round_id].samples:
            groups.setdefault(sample.group_id, []).append(sample.sample_id)
        return groups

    @property
    def finished(self) -> bool:
        return self.round_id == len(self.workload.rounds)

    def requests(self, versions: VersionState) -> tuple[Request, ...]:
        if self.phase != "generate":
            raise StateConflict("Requests may only be formed at generation")
        return tuple(Request(s.sample_id, s.group_id, self.round_id, s.prompt_tokens,
                             versions.published_version, s.attempt)
                     for s in self.workload.rounds[self.round_id].samples)

    def next_command(self, versions: VersionState) -> Command:
        if self.finished:
            raise StateConflict("Workflow already finished")
        round_input = self.workload.rounds[self.round_id]
        ids = tuple(s.sample_id for s in round_input.samples)
        output = None
        steps = ()
        version = versions.published_version if self.phase == "generate" else versions.training_version
        if self.phase == "reference":
            version = 0  # The frozen reference policy never follows actor updates.
        if self.phase == "update":
            if not set(ids) <= self.scored.keys():
                raise StateConflict("Update inputs have not been scored")
            if not set(self.phases[1:self.phases.index("update")]) <= self.completed_phases:
                raise StateConflict("Required score/sleep/policy forwards/advantages have not completed")
            steps = tuple(UpdateStep(epoch_id, batch_id, batch)
                          for epoch_id, epoch in enumerate(round_input.epochs)
                          for batch_id, batch in enumerate(epoch))
            output = version + len(steps)
        return Command(f"round{self.round_id}.{self.phase}", self.phase, self.round_id,
                       ids, version, output, steps)

    def completed(self, command: Command, generated: tuple[GeneratedSample, ...] = (),
                  scored: tuple[ScoredSample, ...] = ()) -> None:
        if command.role != self.phase or command.round_id != self.round_id:
            raise StateConflict("Unexpected workflow completion")
        if self.phase == "generate":
            if tuple(x.request.sample_id for x in generated) != command.sample_ids:
                raise StateConflict("Generated sample membership mismatch")
            self.generated = {x.request.sample_id: x for x in generated}
        elif self.phase == "score":
            if tuple(x.generated.request.sample_id for x in scored) != command.sample_ids:
                raise StateConflict("Scored sample membership mismatch")
            self.scored = {x.generated.request.sample_id: x for x in scored}
        self.completed_phases.add(self.phase)
        if self.phase == "publish":
            self.round_id += 1
            self.generated.clear()
            self.scored.clear()
            self.completed_phases.clear()
            self.phase = "generate"
        else:
            self.phase = self.phases[self.phases.index(self.phase) + 1]
