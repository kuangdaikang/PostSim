"""Dispatch synchronous role work to its execution model."""
from dataclasses import replace


class RoleModels:
    def __init__(self, by_role, *, default_communication_group="world"):
        self.by_role = by_role
        self.default_communication_group = default_communication_group

    def prepare(self, command, outcomes, samples):
        plans = self.by_role[command.role].prepare(command, outcomes, samples)
        if self.default_communication_group == "world":
            return plans
        return tuple(replace(plan, operations=tuple(
            replace(op, communication_group=self.default_communication_group)
            if op.communication_group == "world" else op for op in plan.operations)) for plan in plans)
