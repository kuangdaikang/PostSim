"""Role composition and deterministic contract fixtures."""
from .contracts import ExecutionPlan, Operation
from .errors import Unsupported


class RoleModels:
    def __init__(self, by_role):
        self.by_role = by_role

    def prepare(self, command, outcomes, samples):
        return self.by_role[command.role].prepare(command, outcomes, samples)


class FixtureRoleModels:
    def __init__(self, config: dict):
        self.costs = config["costs"]
        self.workspace = config["workspace_bytes"]
        for value in [*self.costs.values(), *self.workspace.values()]:
            if type(value) is not int or value < 0:
                raise ValueError("Fixture costs and bytes must be nonnegative integers")
        self.rank = config.get("rank", 0)
        if self.rank != 0:
            raise Unsupported("The first synchronous native adapter exposes rank 0 only")

    def prepare(self, command, outcomes, samples):
        if command.role == "generate":
            if not outcomes:
                raise ValueError("Generation requires outcome plans for this run")
            duration = max(p.output_tokens for p in outcomes) * self.costs["token_ns"]
            reads, writes = ("rollout_weights",), ()
        elif command.role == "score":
            duration = self.costs["score_ns"]
            reads, writes = (), ()
        elif command.role == "update":
            duration = self.costs["update_ns"]
            if duration < 1:
                raise Unsupported("Fixture updates need positive duration")
            return tuple(ExecutionPlan(
                command, (Operation(f"{command.command_id}:step{i}", "compute", self.rank, duration),),
                ((f"workspace:{command.command_id}:step{i}", "gpu:0", self.workspace["update"]),),
                (), ("training_weights", "optimizer"), "synthetic_fixture", fragment_id=f"step{i}",
                optimizer_step=i) for i, _ in enumerate(command.steps))
        elif command.role == "publish":
            duration = self.costs["publish_ns"]
            reads, writes = ("training_weights",), ("rollout_weights",)
        else:
            raise Unsupported(f"No fixture for role {command.role}")
        if duration < 1:
            raise Unsupported("This fixture uses positive-duration native completion boundaries")
        allocation = (f"workspace:{command.command_id}", "gpu:0", self.workspace[command.role])
        return (ExecutionPlan(command, (Operation(command.command_id, "compute", self.rank, duration),),
                              (allocation,), reads, writes, "synthetic_fixture"),)
