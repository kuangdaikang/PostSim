"""Explicit synchronous dependency rules; numeric learning is external."""
from dataclasses import replace

from .contracts import Command, GeneratedSample, Request, UpdateStep
from .errors import StateConflict
from .state import VersionState
from .workload import Workload


class SyncRL:
    def __init__(self, workload: Workload, *, algorithm="grpo", reference=True, rollout_sleep=False,
                 critic_steps=(), critic_warmup=0):
        self.workload = workload
        if workload.algorithm != algorithm:
            raise StateConflict("Workflow and workload algorithms differ")
        self.critic_steps = critic_steps
        if workload.algorithm == "ppo" and not critic_steps:
            raise StateConflict("PPO needs prepared critic updates")
        if type(critic_warmup) is not int or critic_warmup < 0:
            raise StateConflict("critic_warmup must be a nonnegative integer")
        self.critic_warmup = critic_warmup
        middle = ("old_log_prob",) + (("reference",) if reference else ())
        if workload.algorithm == "ppo":
            middle += ("values", "advantage", "update_critic")
        else:
            middle += ("advantage",)
        self._phases = ("generate", *(("sleep",) if rollout_sleep else ()), "score", *middle, "update", "publish")
        self.completed_phases = set()
        self.round_id = 0
        self.phase = "generate"
        self.generated: dict[str, GeneratedSample] = {}
        self.scored_sample_ids: set[str] = set()

    @property
    def phases(self):
        # verl starts at global step 1; sync still publishes on warmup steps.
        if self.round_id + 1 < self.critic_warmup:
            return tuple(phase for phase in self._phases if phase != "update")
        return self._phases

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
        entry = self.workload.rounds[self.round_id]
        samples = {s.sample_id: s for s in entry.samples}
        return tuple(Request(s.sample_id, s.group_id, self.round_id,
                             s.generation_prompt_tokens if s.generation_prompt_tokens is not None else s.prompt_tokens,
                             versions.published_version,
                             s.generation_media if s.generation_media is not None else s.media)
                     for s in (samples[sid] for sid in entry.generation_sample_ids))

    def next_command(self, versions: VersionState) -> Command:
        if self.finished:
            raise StateConflict("Workflow already finished")
        round_input = self.workload.rounds[self.round_id]
        ids = (round_input.generation_sample_ids if self.phase == "generate"
               else tuple(s.sample_id for s in round_input.samples))
        output = None
        steps = ()
        component = "critic" if self.phase in ("values", "update_critic") else "actor"
        version = versions.published_version if self.phase == "generate" else versions.for_component(component)
        if self.phase == "reference":
            version = 0  # The frozen reference policy never follows actor updates.
        if self.phase in ("update", "update_critic"):
            if not set(ids) <= self.scored_sample_ids:
                raise StateConflict("Update inputs have not been scored")
            if not set(self.phases[1:self.phases.index(self.phase)]) <= self.completed_phases:
                raise StateConflict("Required score/sleep/policy forwards/advantages have not completed")
            if component == "critic":
                steps = tuple(UpdateStep(step["epoch_id"], step["minibatch_id"],
                                         tuple(s for rank in step["ranks"] for s in rank["sample_ids"]))
                              for step in self.critic_steps if step["round_id"] == self.round_id)
                if not steps:
                    raise StateConflict(f"No critic update for round {self.round_id}")
            else:
                steps = tuple(UpdateStep(epoch_id, batch_id, batch)
                              for epoch_id, epoch in enumerate(round_input.epochs)
                              for batch_id, batch in enumerate(epoch))
            output = version + len(steps)
        return Command(f"round{self.round_id}.{self.phase}", self.phase, self.round_id,
                       ids, version, output, steps, component)

    def completed(self, command: Command, generated: tuple[GeneratedSample, ...] = ()) -> None:
        if command.role != self.phase or command.round_id != self.round_id:
            raise StateConflict("Unexpected workflow completion")
        if self.phase == "generate":
            if tuple(x.request.sample_id for x in generated) != command.sample_ids:
                raise StateConflict("Generated sample membership mismatch")
            by_id = {x.request.sample_id: x for x in generated}
            # Rollout tokenization and submission order can differ from the
            # captured training tensors. Later roles consume those tensors.
            self.generated = {sample.sample_id: replace(by_id[sample.sample_id],
                request=replace(by_id[sample.sample_id].request,
                                prompt_tokens=sample.prompt_tokens, media=sample.media))
                for sample in self.workload.rounds[self.round_id].samples}
        elif self.phase == "score":
            if command.sample_ids != tuple(self.generated):
                raise StateConflict("Score inputs do not match generated sample membership")
            self.scored_sample_ids.update(command.sample_ids)
        self.completed_phases.add(self.phase)
        if self.phase == "publish":
            self.round_id += 1
            self.generated.clear()
            self.scored_sample_ids.clear()
            self.completed_phases.clear()
            self.phase = "generate"
        else:
            self.phase = self.phases[self.phases.index(self.phase) + 1]
